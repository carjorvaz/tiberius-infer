use ti_format::safetensors::SafetensorsDtype;

pub use crate::exl3_loader::{
    is_valid_trellis_bits, is_valid_trellis_half_bits, TrellisCodebook, MXFP8_GROUP_SIZE,
    TRELLIS_PMCGX_MULT2, TRELLIS_PMUL1X_MULT1, TRELLIS_PMUL1X_MULT2,
};

pub type Exl3Codebook = TrellisCodebook;

pub const EXL3_TILE_DIM: usize = 16;
pub const EXL3_TILE_ELEMS: usize = 256;
pub const EXL3_HADAMARD_DIM: usize = 128;
pub const EXL3_SWIZZLE_TILES_PER_BAND: usize = 4;
pub const EXL3_SWIZZLE_BAND_OUTS: usize = EXL3_TILE_DIM * EXL3_SWIZZLE_TILES_PER_BAND;
pub const EXL3_CODEBOOK_SCALE: f32 = 1.243_710_88;

pub const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
pub const EXL3_MUL1_S_BASE_F16: u16 = 0x6400;
pub const EXL3_MUL1_A_F16: u16 = 0x1EEE;
pub const EXL3_MUL1_B_F16: u16 = 0xC931;
pub const EXL3_MUL1_LUT_LEN: usize = 1024;
pub const EXL3_MUL1_MAX_SUM: usize = 1020;

pub const EXL3_MCG_MULT: u32 = 0xCBAC_1FED;
pub const EXL3_PMCGX_MULT2: u32 = TRELLIS_PMCGX_MULT2;
pub const EXL3_PMUL1X_MULT1: u32 = TRELLIS_PMUL1X_MULT1;
pub const EXL3_PMUL1X_MULT2: u32 = TRELLIS_PMUL1X_MULT2;
pub const EXL3_THREE_INST_MULT: u32 = 89_226_354;
pub const EXL3_THREE_INST_ADD: u32 = 64_248_484;
pub const EXL3_MCG_MASK: u32 = 0x8FFF_8FFF;
pub const EXL3_MCG_XOR: u32 = 0x3B60_3B60;

pub const EXL3_MUL1_U8_BIAS: i32 = 128;
pub const EXL3_MUL1_U8_SCALE: f32 = 3.5 / 127.0;

pub const EXL3_FWHT128_INV_SQRT: f32 = 0.088_388_35;
pub const INT8_G64_GROUP: usize = 64;
pub const FP8_BLOCK128_DIM: usize = 128;

#[inline(always)]
pub const fn codebook_kernel_id(codebook: TrellisCodebook) -> i32 {
    match codebook {
        TrellisCodebook::Mul1E4m3 => 0,
        TrellisCodebook::Mul1F16 => 1,
        TrellisCodebook::Mcg => 2,
        TrellisCodebook::ThreeInst => 3,
        TrellisCodebook::McgE4m3 => 4,
        TrellisCodebook::Mul1F16Exact => 5,
        TrellisCodebook::Pmul1x => 6,
        TrellisCodebook::Pmul1xF16 => 7,
        TrellisCodebook::PmcgX => 8,
        TrellisCodebook::PmcgXF16 => 9,
    }
}

pub fn decode_safetensors_vec_f32(
    raw: &[u8],
    dtype: SafetensorsDtype,
    out: &mut [f32],
) -> Result<(), String> {
    let expected = out
        .len()
        .checked_mul(dtype.elem_bytes())
        .ok_or_else(|| "decode_safetensors_vec_f32 size overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "decode_safetensors_vec_f32 raw len {} != expected {expected} for {dtype:?}",
            raw.len()
        ));
    }
    match dtype {
        SafetensorsDtype::F32 => {
            for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            Ok(())
        }
        SafetensorsDtype::F16 => {
            for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_bits_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
            Ok(())
        }
        SafetensorsDtype::BF16 => {
            for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
                let bits = (u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16;
                *dst = f32::from_bits(bits);
            }
            Ok(())
        }
        SafetensorsDtype::F8E4M3 => {
            for (dst, &b) in out.iter_mut().zip(raw.iter()) {
                *dst = E4M3_TO_F32[b as usize];
            }
            Ok(())
        }
        other => Err(format!("unsupported float vector dtype {other:?}")),
    }
}

#[inline(always)]
pub fn trellis_tile_u16_words(bits: u8) -> Result<usize, String> {
    if !is_valid_trellis_bits(bits) {
        return Err(format!(
            "unsupported EXL3 trellis bits {bits} (expected 1|2|3|4|5|6|8)"
        ));
    }
    Ok(EXL3_TILE_DIM * (bits as usize))
}

#[inline(always)]
pub fn trellis_tile_bytes(bits: u8) -> Result<usize, String> {
    Ok(trellis_tile_u16_words(bits)? * 2)
}

#[inline(always)]
pub fn trellis_tile_bytes_half(half_bits: u8) -> Result<usize, String> {
    if !is_valid_trellis_half_bits(half_bits) {
        return Err(format!(
            "unsupported EXL3 half_bits {half_bits} (expected 1..=12 or 16)"
        ));
    }
    Ok(EXL3_TILE_DIM * (half_bits as usize))
}

#[inline(always)]
pub const fn f16_bits_to_f32_bits(h: u16) -> u32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    }
}

#[inline(always)]
pub const fn f16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits(f16_bits_to_f32_bits(h))
}

#[inline(always)]
pub const fn f32_bits_to_f16_rne(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    if exp == 255 {
        if man != 0 {
            return sign | 0x7e00 | (((man >> 13) & 0x03ff) as u16);
        }
        return sign | 0x7c00;
    }
    let mut e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let full_m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut q = full_m >> shift;
        let rem = full_m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let mut q = man >> 13;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
        if q >= 0x0400 {
            q = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((e as u16) << 10) | (q as u16)
}

#[inline(always)]
pub const fn f32_to_f16_rne(v: f32) -> u16 {
    f32_bits_to_f16_rne(v.to_bits())
}

#[inline(always)]
pub const fn e4m3_to_f16_bits(b: u8) -> u16 {
    let sign = ((b & 0x80) as u16) << 8;
    let exp = ((b >> 3) & 0x0f) as i32;
    let man = (b & 0x07) as u16;
    if exp == 15 && man == 7 {
        return sign | 0x7e00;
    }
    if exp == 0 {
        if man == 0 {
            return sign;
        }
        let mut e = -9i32;
        let mut m = man;
        while (m & 0x08) == 0 {
            m <<= 1;
            e -= 1;
        }
        let f16_exp = ((e + 3 + 15) as u16) << 10;
        let f16_man = (m & 0x07) << 7;
        return sign | f16_exp | f16_man;
    }
    let f16_exp = ((exp + 8) as u16) << 10;
    let f16_man = man << 7;
    sign | f16_exp | f16_man
}

#[inline(always)]
pub const fn e4m3_to_f32(b: u8) -> f32 {
    f16_bits_to_f32(e4m3_to_f16_bits(b))
}

#[inline(always)]
pub const fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else if e == 255 {
        f32::from_bits(0x7fc0_0000)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

#[inline(always)]
pub const fn f32_bits_to_e4m3_rne_sat(bits: u32) -> u8 {
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | if man != 0 { 0x7f } else { 0x7e };
    }
    let exp32 = exp - 127;
    if exp32 < -10 {
        return sign;
    }
    if exp32 == -10 {
        return sign | if man != 0 { 1 } else { 0 };
    }
    if exp32 <= -7 {
        let shift = (-6 - exp32) as u32;
        let full_m = (1u32 << 23) | man;
        let rshift = 20 + shift;
        let mut q = full_m >> rshift;
        let rem = full_m & ((1u32 << rshift) - 1);
        let half = 1u32 << (rshift - 1);
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        if q >= 8 {
            return sign | (1u8 << 3);
        }
        return sign | (q as u8);
    }
    let mut exp8 = exp32 + 7;
    if exp8 > 15 {
        return sign | 0x7e;
    }
    let mut q = man >> 20;
    let rem = man & 0x000f_ffff;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (q & 1) != 0) {
        q += 1;
        if q >= 8 {
            q = 0;
            exp8 += 1;
        }
    }
    if exp8 > 15 || (exp8 == 15 && q >= 7) {
        return sign | 0x7e;
    }
    sign | ((exp8 as u8) << 3) | (q as u8)
}

#[inline(always)]
pub const fn f32_to_e4m3_rne_sat(v: f32) -> u8 {
    f32_bits_to_e4m3_rne_sat(v.to_bits())
}

#[inline(always)]
pub const fn f16_bits_to_e4m3_rne_sat(h: u16) -> u8 {
    f32_bits_to_e4m3_rne_sat(f16_bits_to_f32_bits(h))
}

const fn build_e4m3_to_f16_bits() -> [u16; 256] {
    let mut out = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        out[i] = e4m3_to_f16_bits(i as u8);
        i += 1;
    }
    out
}

const fn build_e4m3_to_f32() -> [f32; 256] {
    let mut out = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        out[i] = e4m3_to_f32(i as u8);
        i += 1;
    }
    out
}

const fn build_e8m0_to_f32() -> [f32; 256] {
    let mut out = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        out[i] = e8m0_to_f32(i as u8);
        i += 1;
    }
    out
}

const fn mul1_f16_bits_for_sum(t: usize) -> u16 {
    let clamped = if t > EXL3_MUL1_MAX_SUM {
        EXL3_MUL1_MAX_SUM
    } else {
        t
    };
    let s = f16_bits_to_f32(EXL3_MUL1_S_BASE_F16 + (clamped as u16));
    let a = f16_bits_to_f32(EXL3_MUL1_A_F16);
    let b = f16_bits_to_f32(EXL3_MUL1_B_F16);
    f32_to_f16_rne(s * a + b)
}

const fn build_mul1_f16_bits() -> [u16; EXL3_MUL1_LUT_LEN] {
    let mut out = [0u16; EXL3_MUL1_LUT_LEN];
    let mut t = 0usize;
    while t < EXL3_MUL1_LUT_LEN {
        out[t] = mul1_f16_bits_for_sum(t);
        t += 1;
    }
    out
}

const fn build_mul1_f32() -> [f32; EXL3_MUL1_LUT_LEN] {
    let mut out = [0.0f32; EXL3_MUL1_LUT_LEN];
    let mut t = 0usize;
    while t < EXL3_MUL1_LUT_LEN {
        out[t] = f16_bits_to_f32(MUL1_F16_BITS[t]);
        t += 1;
    }
    out
}

const fn build_mul1_f16_exact_f32() -> [f32; EXL3_MUL1_LUT_LEN] {
    let mut out = [0.0f32; EXL3_MUL1_LUT_LEN];
    let c = f16_bits_to_f32(EXL3_MUL1_A_F16);
    let mut t = 0usize;
    while t < EXL3_MUL1_LUT_LEN {
        let clamped = if t > EXL3_MUL1_MAX_SUM {
            EXL3_MUL1_MAX_SUM
        } else {
            t
        };
        out[t] = ((clamped as i32) - 510) as f32 * c;
        t += 1;
    }
    out
}

const fn build_mul1_e4m3_u8() -> [u8; EXL3_MUL1_LUT_LEN] {
    let mut out = [0u8; EXL3_MUL1_LUT_LEN];
    let mut t = 0usize;
    while t < EXL3_MUL1_LUT_LEN {
        out[t] = f16_bits_to_e4m3_rne_sat(MUL1_F16_BITS[t]);
        t += 1;
    }
    out
}

const fn build_mul1_e4m3_f16_bits() -> [u16; EXL3_MUL1_LUT_LEN] {
    let mut out = [0u16; EXL3_MUL1_LUT_LEN];
    let mut t = 0usize;
    while t < EXL3_MUL1_LUT_LEN {
        out[t] = E4M3_TO_F16_BITS[MUL1_E4M3_U8[t] as usize];
        t += 1;
    }
    out
}

const fn build_mul1_e4m3_f32() -> [f32; EXL3_MUL1_LUT_LEN] {
    let mut out = [0.0f32; EXL3_MUL1_LUT_LEN];
    let mut t = 0usize;
    while t < EXL3_MUL1_LUT_LEN {
        out[t] = E4M3_TO_F32[MUL1_E4M3_U8[t] as usize];
        t += 1;
    }
    out
}

const fn round_f32_to_u8_clamped(v: f32) -> u8 {
    if v <= 0.0 {
        return 0;
    }
    if v >= 255.0 {
        return 255;
    }
    let floor_i = v as i32;
    let frac = v - (floor_i as f32);
    let rounded = if frac > 0.5 || (frac == 0.5 && (floor_i & 1) != 0) {
        floor_i + 1
    } else {
        floor_i
    };
    if rounded <= 0 {
        0
    } else if rounded >= 255 {
        255
    } else {
        rounded as u8
    }
}

const fn build_mul1_u8_biased() -> [u8; EXL3_MUL1_LUT_LEN] {
    let mut out = [0u8; EXL3_MUL1_LUT_LEN];
    let mut t = 0usize;
    while t < EXL3_MUL1_LUT_LEN {
        let scaled = (MUL1_E4M3_F32[t] / EXL3_MUL1_U8_SCALE) + (EXL3_MUL1_U8_BIAS as f32);
        out[t] = round_f32_to_u8_clamped(scaled);
        t += 1;
    }
    out
}

const fn build_tensor_core_perm() -> [u8; EXL3_TILE_ELEMS] {
    let mut perm = [0u8; EXL3_TILE_ELEMS];
    let mut t = 0usize;
    while t < 32 {
        let r0 = (t & 3) * 2;
        let r1 = r0 + 1;
        let r2 = r0 + 8;
        let r3 = r0 + 9;
        let c0 = t >> 2;
        let c1 = c0 + 8;
        perm[t * 8] = (r0 * 16 + c0) as u8;
        perm[t * 8 + 1] = (r1 * 16 + c0) as u8;
        perm[t * 8 + 2] = (r2 * 16 + c0) as u8;
        perm[t * 8 + 3] = (r3 * 16 + c0) as u8;
        perm[t * 8 + 4] = (r0 * 16 + c1) as u8;
        perm[t * 8 + 5] = (r1 * 16 + c1) as u8;
        perm[t * 8 + 6] = (r2 * 16 + c1) as u8;
        perm[t * 8 + 7] = (r3 * 16 + c1) as u8;
        t += 1;
    }
    perm
}

const fn build_tensor_core_perm_inv() -> [u8; EXL3_TILE_ELEMS] {
    let mut inv = [0u8; EXL3_TILE_ELEMS];
    let mut i = 0usize;
    while i < EXL3_TILE_ELEMS {
        inv[TENSOR_CORE_PERM[i] as usize] = i as u8;
        i += 1;
    }
    inv
}

pub const E4M3_TO_F16_BITS: [u16; 256] = build_e4m3_to_f16_bits();
pub const E4M3_TO_F32: [f32; 256] = build_e4m3_to_f32();
pub const E8M0_TO_F32: [f32; 256] = build_e8m0_to_f32();
pub const MUL1_F16_BITS: [u16; EXL3_MUL1_LUT_LEN] = build_mul1_f16_bits();
pub const MUL1_F32: [f32; EXL3_MUL1_LUT_LEN] = build_mul1_f32();
pub const MUL1_F16_EXACT_F32: [f32; EXL3_MUL1_LUT_LEN] = build_mul1_f16_exact_f32();
pub const MUL1_E4M3_U8: [u8; EXL3_MUL1_LUT_LEN] = build_mul1_e4m3_u8();
pub const MUL1_E4M3_F16_BITS: [u16; EXL3_MUL1_LUT_LEN] = build_mul1_e4m3_f16_bits();
pub const MUL1_E4M3_F32: [f32; EXL3_MUL1_LUT_LEN] = build_mul1_e4m3_f32();
pub const MUL1_U8_BIASED: [u8; EXL3_MUL1_LUT_LEN] = build_mul1_u8_biased();
pub const TENSOR_CORE_PERM: [u8; EXL3_TILE_ELEMS] = build_tensor_core_perm();
pub const TENSOR_CORE_PERM_INV: [u8; EXL3_TILE_ELEMS] = build_tensor_core_perm_inv();

#[inline(always)]
pub const fn mul1_byte_sum(q: u16) -> u32 {
    let h = (q as u32).wrapping_mul(EXL3_MUL1_MULT);
    (h & 0xff) + ((h >> 8) & 0xff) + ((h >> 16) & 0xff) + (h >> 24)
}

#[inline(always)]
pub const fn mul1_f16_signed_int(q: u16) -> i16 {
    (mul1_byte_sum(q) as i32 - 510) as i16
}

#[inline(always)]
pub const fn decode_mul1_f16_bits(q: u16) -> u16 {
    MUL1_F16_BITS[mul1_byte_sum(q) as usize]
}

#[inline(always)]
pub const fn decode_mul1_f32(q: u16) -> f32 {
    MUL1_F32[mul1_byte_sum(q) as usize]
}

#[inline(always)]
pub const fn decode_mul1_f16_exact_f32(q: u16) -> f32 {
    MUL1_F16_EXACT_F32[mul1_byte_sum(q) as usize]
}

#[inline(always)]
pub const fn decode_mul1_e4m3_u8(q: u16) -> u8 {
    MUL1_E4M3_U8[mul1_byte_sum(q) as usize]
}

#[inline(always)]
pub const fn decode_mul1_e4m3_f16_bits(q: u16) -> u16 {
    MUL1_E4M3_F16_BITS[mul1_byte_sum(q) as usize]
}

#[inline(always)]
pub const fn decode_mul1_e4m3_f32(q: u16) -> f32 {
    MUL1_E4M3_F32[mul1_byte_sum(q) as usize]
}

#[inline(always)]
pub const fn decode_mcg_f16_bits(q: u16) -> u16 {
    let x = (q as u32).wrapping_mul(EXL3_MCG_MULT);
    let b = (x & EXL3_MCG_MASK) ^ EXL3_MCG_XOR;
    let sum = f16_bits_to_f32((b & 0xffff) as u16) + f16_bits_to_f32((b >> 16) as u16);
    f32_to_f16_rne(sum)
}

#[inline(always)]
pub const fn decode_mcg_f32(q: u16) -> f32 {
    f16_bits_to_f32(decode_mcg_f16_bits(q))
}

#[inline(always)]
pub const fn decode_mcg_e4m3_u8(q: u16) -> u8 {
    f16_bits_to_e4m3_rne_sat(decode_mcg_f16_bits(q))
}

#[inline(always)]
pub const fn decode_mcg_e4m3_f16_bits(q: u16) -> u16 {
    E4M3_TO_F16_BITS[decode_mcg_e4m3_u8(q) as usize]
}

#[inline(always)]
pub const fn decode_mcg_e4m3_f32(q: u16) -> f32 {
    E4M3_TO_F32[decode_mcg_e4m3_u8(q) as usize]
}

#[inline(always)]
pub const fn decode_three_inst_f16_bits(q: u16) -> u16 {
    let x = (q as u32)
        .wrapping_mul(EXL3_THREE_INST_MULT)
        .wrapping_add(EXL3_THREE_INST_ADD);
    let b = (x & EXL3_MCG_MASK) ^ EXL3_MCG_XOR;
    let sum = f16_bits_to_f32((b & 0xffff) as u16) + f16_bits_to_f32((b >> 16) as u16);
    f32_to_f16_rne(sum)
}

#[inline(always)]
pub const fn decode_three_inst_f32(q: u16) -> f32 {
    f16_bits_to_f32(decode_three_inst_f16_bits(q))
}

#[inline(always)]
pub const fn pmul1x_byte_sums(w: u32) -> (u32, u32) {
    let m = w & 0x000f_ffff;
    let x1 = m.wrapping_mul(EXL3_PMUL1X_MULT1);
    let x2 = m.wrapping_mul(EXL3_PMUL1X_MULT2);
    let s0 = (x1 & 0xff) + ((x1 >> 8) & 0xff) + ((x2 >> 16) & 0xff) + (x2 >> 24);
    let s1 = ((x1 >> 16) & 0xff) + (x1 >> 24) + (x2 & 0xff) + ((x2 >> 8) & 0xff);
    (s0, s1)
}

#[inline(always)]
pub const fn decode_pmul1x_f16_bits(w: u32) -> [u16; 2] {
    let (s0, s1) = pmul1x_byte_sums(w);
    [MUL1_F16_BITS[s0 as usize], MUL1_F16_BITS[s1 as usize]]
}

#[inline(always)]
pub const fn decode_pmul1x_e4m3_u8(w: u32) -> [u8; 2] {
    let (s0, s1) = pmul1x_byte_sums(w);
    [MUL1_E4M3_U8[s0 as usize], MUL1_E4M3_U8[s1 as usize]]
}

#[inline(always)]
pub const fn decode_pmul1x_e4m3_f16_bits(w: u32) -> [u16; 2] {
    let (s0, s1) = pmul1x_byte_sums(w);
    [
        MUL1_E4M3_F16_BITS[s0 as usize],
        MUL1_E4M3_F16_BITS[s1 as usize],
    ]
}

#[inline(always)]
pub const fn decode_pmul1x_e4m3_f32(w: u32) -> [f32; 2] {
    let (s0, s1) = pmul1x_byte_sums(w);
    [MUL1_E4M3_F32[s0 as usize], MUL1_E4M3_F32[s1 as usize]]
}

#[inline(always)]
pub const fn decode_pmul1x_f16_exact_f32(w: u32) -> [f32; 2] {
    let (s0, s1) = pmul1x_byte_sums(w);
    [
        MUL1_F16_EXACT_F32[s0 as usize],
        MUL1_F16_EXACT_F32[s1 as usize],
    ]
}

#[inline(always)]
pub const fn decode_pmcgx_f16_bits(w: u32) -> [u16; 2] {
    let m = w & 0x000f_ffff;
    let x1 = (m.wrapping_mul(EXL3_MCG_MULT) & EXL3_MCG_MASK) ^ EXL3_MCG_XOR;
    let x2 = (m.wrapping_mul(EXL3_PMCGX_MULT2) & EXL3_MCG_MASK) ^ EXL3_MCG_XOR;
    let h0 = f32_to_f16_rne(
        f16_bits_to_f32((x1 & 0xffff) as u16) + f16_bits_to_f32((x2 >> 16) as u16),
    );
    let h1 = f32_to_f16_rne(
        f16_bits_to_f32((x1 >> 16) as u16) + f16_bits_to_f32((x2 & 0xffff) as u16),
    );
    [h0, h1]
}

#[inline(always)]
pub const fn decode_pmcgx_e4m3_u8(w: u32) -> [u8; 2] {
    let [h0, h1] = decode_pmcgx_f16_bits(w);
    [f16_bits_to_e4m3_rne_sat(h0), f16_bits_to_e4m3_rne_sat(h1)]
}

#[inline(always)]
pub const fn decode_pmcgx_e4m3_f16_bits(w: u32) -> [u16; 2] {
    let [e0, e1] = decode_pmcgx_e4m3_u8(w);
    [E4M3_TO_F16_BITS[e0 as usize], E4M3_TO_F16_BITS[e1 as usize]]
}

#[inline(always)]
pub const fn decode_pmcgx_e4m3_f32(w: u32) -> [f32; 2] {
    let [e0, e1] = decode_pmcgx_e4m3_u8(w);
    [E4M3_TO_F32[e0 as usize], E4M3_TO_F32[e1 as usize]]
}

#[inline(always)]
pub const fn decode_pmcgx_f16_f32(w: u32) -> [f32; 2] {
    let [h0, h1] = decode_pmcgx_f16_bits(w);
    [f16_bits_to_f32(h0), f16_bits_to_f32(h1)]
}

#[inline(always)]
pub const fn decode_pair_codebook_f32(codebook: TrellisCodebook, w: u32) -> [f32; 2] {
    match codebook {
        TrellisCodebook::Pmul1x => decode_pmul1x_e4m3_f32(w),
        TrellisCodebook::Pmul1xF16 => decode_pmul1x_f16_exact_f32(w),
        TrellisCodebook::PmcgX => decode_pmcgx_e4m3_f32(w),
        TrellisCodebook::PmcgXF16 => decode_pmcgx_f16_f32(w),
        _ => [0.0, 0.0],
    }
}

#[inline(always)]
pub const fn decode_pair_codebook_f16_bits(codebook: TrellisCodebook, w: u32) -> [u16; 2] {
    match codebook {
        TrellisCodebook::Pmul1x => decode_pmul1x_e4m3_f16_bits(w),
        TrellisCodebook::Pmul1xF16 => {
            let [v0, v1] = decode_pmul1x_f16_exact_f32(w);
            [f32_to_f16_rne(v0), f32_to_f16_rne(v1)]
        }
        TrellisCodebook::PmcgX => decode_pmcgx_e4m3_f16_bits(w),
        TrellisCodebook::PmcgXF16 => decode_pmcgx_f16_bits(w),
        _ => [0, 0],
    }
}

#[inline(always)]
pub const fn decode_codebook_f16_bits(codebook: TrellisCodebook, q: u16) -> u16 {
    match codebook {
        TrellisCodebook::Mul1E4m3 => decode_mul1_e4m3_f16_bits(q),
        TrellisCodebook::Mul1F16 => decode_mul1_f16_bits(q),
        TrellisCodebook::Mul1F16Exact => f32_to_f16_rne(decode_mul1_f16_exact_f32(q)),
        TrellisCodebook::Mcg => decode_mcg_f16_bits(q),
        TrellisCodebook::McgE4m3 => decode_mcg_e4m3_f16_bits(q),
        TrellisCodebook::ThreeInst => decode_three_inst_f16_bits(q),
        TrellisCodebook::Pmul1x
        | TrellisCodebook::Pmul1xF16
        | TrellisCodebook::PmcgX
        | TrellisCodebook::PmcgXF16 => 0,
    }
}

#[inline(always)]
pub const fn decode_codebook_f32(codebook: TrellisCodebook, q: u16) -> f32 {
    match codebook {
        TrellisCodebook::Mul1E4m3 => decode_mul1_e4m3_f32(q),
        TrellisCodebook::Mul1F16 => decode_mul1_f32(q),
        TrellisCodebook::Mul1F16Exact => decode_mul1_f16_exact_f32(q),
        TrellisCodebook::Mcg => decode_mcg_f32(q),
        TrellisCodebook::McgE4m3 => decode_mcg_e4m3_f32(q),
        TrellisCodebook::ThreeInst => decode_three_inst_f32(q),
        TrellisCodebook::Pmul1x
        | TrellisCodebook::Pmul1xF16
        | TrellisCodebook::PmcgX
        | TrellisCodebook::PmcgXF16 => 0.0,
    }
}

#[inline(always)]
pub fn read_trellis_state_u16_unchecked_len(tile_bytes: &[u8], bits: u8, idx: usize) -> u16 {
    let b = bits as usize;
    let total_bits = 256 * b;
    let n_u32 = 8 * b;
    let end = b * (idx + 1);
    let start = if end >= 16 {
        end - 16
    } else {
        total_bits + end - 16
    };
    let w0 = start >> 5;
    let w1 = if w0 + 1 == n_u32 { 0 } else { w0 + 1 };
    let off = start & 31;
    let b0 = w0 * 4;
    let b1 = w1 * 4;
    let u0 = u32::from_le_bytes([
        tile_bytes[b0],
        tile_bytes[b0 + 1],
        tile_bytes[b0 + 2],
        tile_bytes[b0 + 3],
    ]) as u64;
    let u1 = u32::from_le_bytes([
        tile_bytes[b1],
        tile_bytes[b1 + 1],
        tile_bytes[b1 + 2],
        tile_bytes[b1 + 3],
    ]) as u64;
    ((((u0 << 32) | u1) >> (48 - off)) & 0xffff) as u16
}

#[inline(always)]
pub fn read_trellis_pair_state_u20_unchecked_len(
    tile_bytes: &[u8],
    half_bits: u8,
    pair_idx: usize,
) -> u32 {
    let hb = half_bits as usize;
    let total_bits = 128 * hb;
    let n_u32 = 4 * hb;
    let end = hb * (pair_idx + 1);
    let start = if end >= 20 {
        end - 20
    } else {
        total_bits + end - 20
    };
    let w0 = start >> 5;
    let w1 = if w0 + 1 == n_u32 { 0 } else { w0 + 1 };
    let off = start & 31;
    let b0 = w0 * 4;
    let b1 = w1 * 4;
    let u0 = u32::from_le_bytes([
        tile_bytes[b0],
        tile_bytes[b0 + 1],
        tile_bytes[b0 + 2],
        tile_bytes[b0 + 3],
    ]) as u64;
    let u1 = u32::from_le_bytes([
        tile_bytes[b1],
        tile_bytes[b1 + 1],
        tile_bytes[b1 + 2],
        tile_bytes[b1 + 3],
    ]) as u64;
    ((((u0 << 32) | u1) >> (44 - off)) & 0x000f_ffff) as u32
}

#[inline(always)]
// SAFETY: Caller guarantees tile_ptr points to at least 32 * BITS readable bytes and idx < 256.
pub unsafe fn read_trellis_state_u16_const<const BITS: u8>(
    tile_ptr: *const u8,
    idx: usize,
) -> u16 {
    let b = BITS as usize;
    let total_bits = 256 * b;
    let n_u32 = 8 * b;
    let end = b * (idx + 1);
    let start = if end >= 16 {
        end - 16
    } else {
        total_bits + end - 16
    };
    let w0 = start >> 5;
    let w1 = if w0 + 1 == n_u32 { 0 } else { w0 + 1 };
    let off = start & 31;
    // SAFETY: w0 < n_u32 and w1 < n_u32 so w0*4+4 <= 32*BITS and w1*4+4 <= 32*BITS.
    let (u0, u1) = unsafe {
        (
            core::ptr::read_unaligned(tile_ptr.add(w0 * 4) as *const u32).to_le() as u64,
            core::ptr::read_unaligned(tile_ptr.add(w1 * 4) as *const u32).to_le() as u64,
        )
    };
    ((((u0 << 32) | u1) >> (48 - off)) & 0xffff) as u16
}

#[inline(always)]
// SAFETY: Caller guarantees tile_ptr points to at least 32 * BITS readable bytes and pair_idx < 128.
pub unsafe fn read_trellis_pair_state_u20_const<const BITS: u8>(
    tile_ptr: *const u8,
    pair_idx: usize,
) -> u32 {
    let hb = (BITS as usize) * 2;
    let total_bits = 128 * hb;
    let n_u32 = 4 * hb;
    let end = hb * (pair_idx + 1);
    let start = if end >= 20 {
        end - 20
    } else {
        total_bits + end - 20
    };
    let w0 = start >> 5;
    let w1 = if w0 + 1 == n_u32 { 0 } else { w0 + 1 };
    let off = start & 31;
    // SAFETY: w0 < n_u32 and w1 < n_u32 so w0*4+4 <= 32*BITS and w1*4+4 <= 32*BITS.
    let (u0, u1) = unsafe {
        (
            core::ptr::read_unaligned(tile_ptr.add(w0 * 4) as *const u32).to_le() as u64,
            core::ptr::read_unaligned(tile_ptr.add(w1 * 4) as *const u32).to_le() as u64,
        )
    };
    ((((u0 << 32) | u1) >> (44 - off)) & 0x000f_ffff) as u32
}

pub fn read_trellis_state_u16(tile_bytes: &[u8], bits: u8, idx: usize) -> Result<u16, String> {
    let expected = trellis_tile_bytes(bits)?;
    if tile_bytes.len() != expected {
        return Err(format!(
            "trellis tile len {} != expected {} for bits={bits}",
            tile_bytes.len(),
            expected
        ));
    }
    if idx >= EXL3_TILE_ELEMS {
        return Err(format!("trellis tile idx {idx} >= {EXL3_TILE_ELEMS}"));
    }
    Ok(read_trellis_state_u16_unchecked_len(tile_bytes, bits, idx))
}

pub fn read_trellis_pair_state_u20(
    tile_bytes: &[u8],
    half_bits: u8,
    pair_idx: usize,
) -> Result<u32, String> {
    let expected = trellis_tile_bytes_half(half_bits)?;
    if tile_bytes.len() != expected {
        return Err(format!(
            "trellis pair tile len {} != expected {} for half_bits={half_bits}",
            tile_bytes.len(),
            expected
        ));
    }
    if pair_idx >= 128 {
        return Err(format!("trellis pair_idx {pair_idx} >= 128"));
    }
    Ok(read_trellis_pair_state_u20_unchecked_len(
        tile_bytes, half_bits, pair_idx,
    ))
}

pub fn unpack_trellis_tile_states(
    tile_bytes: &[u8],
    bits: u8,
    out_states: &mut [u16; EXL3_TILE_ELEMS],
) -> Result<(), String> {
    let expected = trellis_tile_bytes(bits)?;
    if tile_bytes.len() != expected {
        return Err(format!(
            "trellis tile len {} != expected {} for bits={bits}",
            tile_bytes.len(),
            expected
        ));
    }
    for (idx, dst) in out_states.iter_mut().enumerate() {
        *dst = read_trellis_state_u16_unchecked_len(tile_bytes, bits, idx);
    }
    Ok(())
}

pub fn pack_trellis_tile_from_steps(
    step_bits: &[u8; EXL3_TILE_ELEMS],
    bits: u8,
    out_tile: &mut [u8],
) -> Result<(), String> {
    let expected = trellis_tile_bytes(bits)?;
    if out_tile.len() != expected {
        return Err(format!(
            "pack_trellis_tile_from_steps out_tile len {} != expected {expected}",
            out_tile.len()
        ));
    }
    let b_usize = bits as usize;
    let n_u32 = 8 * b_usize;
    let mut words = [0u32; 64];
    for (idx, &raw_step) in step_bits.iter().enumerate() {
        let base_bit = idx * b_usize;
        for k in 0..b_usize {
            let bit = ((raw_step >> (b_usize - 1 - k)) & 1) as u32;
            let p = base_bit + k;
            words[p >> 5] |= bit << (31 - (p & 31));
        }
    }
    for (m, &w) in words[..n_u32].iter().enumerate() {
        let le = w.to_le_bytes();
        out_tile[m * 4..m * 4 + 4].copy_from_slice(&le);
    }
    Ok(())
}

pub fn pack_trellis_tile_from_states(
    states: &[u16; EXL3_TILE_ELEMS],
    bits: u8,
    out_tile: &mut [u8],
) -> Result<(), String> {
    let _ = trellis_tile_bytes(bits)?;
    let overlap_bits = 16 - (bits as u32);
    let overlap_mask = ((1u32 << overlap_bits) - 1) as u16;
    let step_mask = ((1u16 << bits) - 1) as u8;
    let mut steps = [0u8; EXL3_TILE_ELEMS];
    for idx in 0..EXL3_TILE_ELEMS {
        let prev = states[(idx + 255) & 255];
        if (states[idx] >> bits) != (prev & overlap_mask) {
            return Err(format!(
                "inconsistent tail-biting trellis transition at idx={idx} for bits={bits}"
            ));
        }
        steps[idx] = (states[idx] as u8) & step_mask;
    }
    pack_trellis_tile_from_steps(&steps, bits, out_tile)
}

pub fn decode_trellis_tile_half_f32(
    tile_bytes: &[u8],
    half_bits: u8,
    codebook: TrellisCodebook,
    out_kn: &mut [f32; EXL3_TILE_ELEMS],
) -> Result<(), String> {
    let expected = trellis_tile_bytes_half(half_bits)?;
    if tile_bytes.len() != expected {
        return Err(format!(
            "trellis tile len {} != expected {} for half_bits={half_bits}",
            tile_bytes.len(),
            expected
        ));
    }
    if codebook.is_pair() {
        for p in 0..128 {
            let w = read_trellis_pair_state_u20_unchecked_len(tile_bytes, half_bits, p);
            let [v0, v1] = decode_pair_codebook_f32(codebook, w);
            out_kn[TENSOR_CORE_PERM[2 * p] as usize] = v0;
            out_kn[TENSOR_CORE_PERM[2 * p + 1] as usize] = v1;
        }
    } else {
        if half_bits % 2 != 0 {
            return Err(format!(
                "non-pair codebook {codebook:?} rejects half-integer half_bits={half_bits}"
            ));
        }
        let bits = half_bits / 2;
        for idx in 0..EXL3_TILE_ELEMS {
            let q = read_trellis_state_u16_unchecked_len(tile_bytes, bits, idx);
            let pos = TENSOR_CORE_PERM[idx] as usize;
            out_kn[pos] = decode_codebook_f32(codebook, q);
        }
    }
    Ok(())
}

pub fn decode_trellis_tile_f32(
    tile_bytes: &[u8],
    bits: u8,
    codebook: TrellisCodebook,
    out_kn: &mut [f32; EXL3_TILE_ELEMS],
) -> Result<(), String> {
    if !is_valid_trellis_bits(bits) {
        return Err(format!("unsupported EXL3 trellis bits {bits}"));
    }
    decode_trellis_tile_half_f32(tile_bytes, bits * 2, codebook, out_kn)
}

pub fn decode_trellis_tile_f16_bits(
    tile_bytes: &[u8],
    bits: u8,
    codebook: TrellisCodebook,
    out_kn: &mut [u16; EXL3_TILE_ELEMS],
) -> Result<(), String> {
    let expected = trellis_tile_bytes(bits)?;
    if tile_bytes.len() != expected {
        return Err(format!(
            "trellis tile len {} != expected {} for bits={bits}",
            tile_bytes.len(),
            expected
        ));
    }
    if codebook.is_pair() {
        let half_bits = bits * 2;
        for p in 0..128 {
            let w = read_trellis_pair_state_u20_unchecked_len(tile_bytes, half_bits, p);
            let [h0, h1] = decode_pair_codebook_f16_bits(codebook, w);
            out_kn[TENSOR_CORE_PERM[2 * p] as usize] = h0;
            out_kn[TENSOR_CORE_PERM[2 * p + 1] as usize] = h1;
        }
    } else {
        for idx in 0..EXL3_TILE_ELEMS {
            let q = read_trellis_state_u16_unchecked_len(tile_bytes, bits, idx);
            let pos = TENSOR_CORE_PERM[idx] as usize;
            out_kn[pos] = decode_codebook_f16_bits(codebook, q);
        }
    }
    Ok(())
}

pub fn decode_exlr8_out_major_unit_f32(
    unit_bytes: &[u8],
    k_in: usize,
    bits: u8,
    codebook: TrellisCodebook,
    out_kn: &mut [f32],
) -> Result<(), String> {
    let tb = trellis_tile_bytes(bits)?;
    if k_in == 0 || k_in % EXL3_TILE_DIM != 0 {
        return Err(format!("out_major unit k_in={k_in} not multiple of 16"));
    }
    let k_tiles = k_in / EXL3_TILE_DIM;
    let expected_bytes = k_tiles * 8 * tb;
    if unit_bytes.len() != expected_bytes || out_kn.len() != k_in * EXL3_HADAMARD_DIM {
        return Err(format!(
            "out_major unit len mismatch bytes={} (exp {expected_bytes}) out={}",
            unit_bytes.len(),
            out_kn.len()
        ));
    }
    let mut tile = [0.0f32; EXL3_TILE_ELEMS];
    for kt in 0..k_tiles {
        for c in 0..8 {
            let off = (kt * 8 + c) * tb;
            decode_trellis_tile_f32(&unit_bytes[off..off + tb], bits, codebook, &mut tile)?;
            for r in 0..16 {
                let dst_row = (kt * 16 + r) * EXL3_HADAMARD_DIM + c * 16;
                out_kn[dst_row..dst_row + 16].copy_from_slice(&tile[r * 16..r * 16 + 16]);
            }
        }
    }
    Ok(())
}

pub fn decode_exlr8_in_major_unit_f32(
    unit_bytes: &[u8],
    n_out: usize,
    bits: u8,
    codebook: TrellisCodebook,
    out_kn: &mut [f32],
) -> Result<(), String> {
    let tb = trellis_tile_bytes(bits)?;
    if n_out == 0 || n_out % EXL3_HADAMARD_DIM != 0 {
        return Err(format!("in_major unit n_out={n_out} not multiple of 128"));
    }
    let n_blocks = n_out / EXL3_HADAMARD_DIM;
    let expected_bytes = n_blocks * 64 * tb;
    if unit_bytes.len() != expected_bytes || out_kn.len() != EXL3_HADAMARD_DIM * n_out {
        return Err(format!(
            "in_major unit len mismatch bytes={} (exp {expected_bytes}) out={}",
            unit_bytes.len(),
            out_kn.len()
        ));
    }
    let mut tile = [0.0f32; EXL3_TILE_ELEMS];
    for b in 0..n_blocks {
        for r_tile in 0..8 {
            for c_tile in 0..8 {
                let off = (b * 64 + r_tile * 8 + c_tile) * tb;
                decode_trellis_tile_f32(&unit_bytes[off..off + tb], bits, codebook, &mut tile)?;
                for r in 0..16 {
                    let dst_row = (r_tile * 16 + r) * n_out + b * EXL3_HADAMARD_DIM + c_tile * 16;
                    out_kn[dst_row..dst_row + 16].copy_from_slice(&tile[r * 16..r * 16 + 16]);
                }
            }
        }
    }
    Ok(())
}

pub fn validate_trellis_matrix_shape(
    raw_len: usize,
    k: usize,
    n: usize,
    bits: u8,
) -> Result<(usize, usize, usize), String> {
    let tile_bytes = trellis_tile_bytes(bits)?;
    if k == 0 || n == 0 || k % EXL3_TILE_DIM != 0 || n % EXL3_TILE_DIM != 0 {
        return Err(format!(
            "EXL3 trellis shape k={k} n={n} must be positive multiples of {EXL3_TILE_DIM}"
        ));
    }
    let k_tiles = k / EXL3_TILE_DIM;
    let n_tiles = n / EXL3_TILE_DIM;
    let expected = k_tiles
        .checked_mul(n_tiles)
        .and_then(|t| t.checked_mul(tile_bytes))
        .ok_or_else(|| "EXL3 trellis byte size overflow".to_string())?;
    if raw_len != expected {
        return Err(format!(
            "EXL3 trellis byte len {raw_len} != expected {expected} (k={k}, n={n}, bits={bits})"
        ));
    }
    Ok((k_tiles, n_tiles, tile_bytes))
}

#[inline(always)]
pub const fn swizzle_band_count(n_tiles: usize) -> usize {
    n_tiles.div_ceil(EXL3_SWIZZLE_TILES_PER_BAND)
}

#[inline(always)]
pub const fn swizzle_band_n_tiles(n_tiles: usize, band: usize) -> usize {
    let start = band * EXL3_SWIZZLE_TILES_PER_BAND;
    if start >= n_tiles {
        0
    } else {
        let rem = n_tiles - start;
        if rem < EXL3_SWIZZLE_TILES_PER_BAND {
            rem
        } else {
            EXL3_SWIZZLE_TILES_PER_BAND
        }
    }
}

pub fn swizzled_band_slice<'a>(
    swizzled: &'a [u8],
    k_tiles: usize,
    n_tiles: usize,
    tile_bytes: usize,
    band: usize,
) -> Result<(&'a [u8], usize), String> {
    let n_bands = swizzle_band_count(n_tiles);
    if band >= n_bands {
        return Err(format!("swizzled band {band} >= band_count {n_bands}"));
    }
    let band_nt = swizzle_band_n_tiles(n_tiles, band);
    let nt_start = band * EXL3_SWIZZLE_TILES_PER_BAND;
    let byte_start = nt_start
        .checked_mul(k_tiles)
        .and_then(|v| v.checked_mul(tile_bytes))
        .ok_or_else(|| "swizzled band start overflow".to_string())?;
    let byte_len = band_nt
        .checked_mul(k_tiles)
        .and_then(|v| v.checked_mul(tile_bytes))
        .ok_or_else(|| "swizzled band len overflow".to_string())?;
    let byte_end = byte_start
        .checked_add(byte_len)
        .ok_or_else(|| "swizzled band end overflow".to_string())?;
    if byte_end > swizzled.len() {
        return Err(format!(
            "swizzled band {band} range {byte_start}..{byte_end} exceeds len {}",
            swizzled.len()
        ));
    }
    Ok((&swizzled[byte_start..byte_end], band_nt))
}

pub fn swizzle_trellis_tiles_8band(
    raw: &[u8],
    k: usize,
    n: usize,
    bits: u8,
) -> Result<Vec<u8>, String> {
    let (k_tiles, n_tiles, tile_bytes) = validate_trellis_matrix_shape(raw.len(), k, n, bits)?;
    let mut out = vec![0u8; raw.len()];
    let n_bands = swizzle_band_count(n_tiles);
    for band in 0..n_bands {
        let nt_base = band * EXL3_SWIZZLE_TILES_PER_BAND;
        let band_nt = swizzle_band_n_tiles(n_tiles, band);
        let dst_band_base = nt_base * k_tiles * tile_bytes;
        for kt in 0..k_tiles {
            for sub in 0..band_nt {
                let nt = nt_base + sub;
                let src_off = (kt * n_tiles + nt) * tile_bytes;
                let dst_off = dst_band_base + (kt * band_nt + sub) * tile_bytes;
                out[dst_off..dst_off + tile_bytes]
                    .copy_from_slice(&raw[src_off..src_off + tile_bytes]);
            }
        }
    }
    Ok(out)
}

pub fn unswizzle_trellis_tiles_8band(
    swizzled: &[u8],
    k: usize,
    n: usize,
    bits: u8,
) -> Result<Vec<u8>, String> {
    let (k_tiles, n_tiles, tile_bytes) =
        validate_trellis_matrix_shape(swizzled.len(), k, n, bits)?;
    let mut out = vec![0u8; swizzled.len()];
    let n_bands = swizzle_band_count(n_tiles);
    for band in 0..n_bands {
        let nt_base = band * EXL3_SWIZZLE_TILES_PER_BAND;
        let band_nt = swizzle_band_n_tiles(n_tiles, band);
        let src_band_base = nt_base * k_tiles * tile_bytes;
        for kt in 0..k_tiles {
            for sub in 0..band_nt {
                let nt = nt_base + sub;
                let src_off = src_band_base + (kt * band_nt + sub) * tile_bytes;
                let dst_off = (kt * n_tiles + nt) * tile_bytes;
                out[dst_off..dst_off + tile_bytes]
                    .copy_from_slice(&swizzled[src_off..src_off + tile_bytes]);
            }
        }
    }
    Ok(out)
}

pub fn fwht128_block_inplace_scalar(block: &mut [f32; EXL3_HADAMARD_DIM]) {
    let mut h = 1usize;
    while h < EXL3_HADAMARD_DIM {
        let step = h * 2;
        let mut i = 0usize;
        while i < EXL3_HADAMARD_DIM {
            let mut j = 0usize;
            while j < h {
                let u = block[i + j];
                let v = block[i + j + h];
                block[i + j] = u + v;
                block[i + j + h] = u - v;
                j += 1;
            }
            i += step;
        }
        h = step;
    }
    for v in block.iter_mut() {
        *v *= EXL3_FWHT128_INV_SQRT;
    }
}

pub fn fwht128_inplace_scalar(x: &mut [f32]) -> Result<(), String> {
    if x.is_empty() || x.len() % EXL3_HADAMARD_DIM != 0 {
        return Err(format!(
            "fwht128_inplace_scalar len {} must be positive multiple of {EXL3_HADAMARD_DIM}",
            x.len()
        ));
    }
    for chunk in x.chunks_exact_mut(EXL3_HADAMARD_DIM) {
        let mut tmp = [0.0f32; EXL3_HADAMARD_DIM];
        tmp.copy_from_slice(chunk);
        fwht128_block_inplace_scalar(&mut tmp);
        chunk.copy_from_slice(&tmp);
    }
    Ok(())
}

pub fn apply_suh_fwht128_scalar(x: &[f32], suh: &[f32], out: &mut [f32]) -> Result<(), String> {
    if x.len() != suh.len() || x.len() != out.len() {
        return Err(format!(
            "apply_suh_fwht128_scalar len mismatch x={} suh={} out={}",
            x.len(),
            suh.len(),
            out.len()
        ));
    }
    for i in 0..x.len() {
        out[i] = x[i] * suh[i];
    }
    fwht128_inplace_scalar(out)
}

pub fn apply_fwht128_svh_scalar(z: &[f32], svh: &[f32], out: &mut [f32]) -> Result<(), String> {
    if z.len() != svh.len() || z.len() != out.len() {
        return Err(format!(
            "apply_fwht128_svh_scalar len mismatch z={} svh={} out={}",
            z.len(),
            svh.len(),
            out.len()
        ));
    }
    out.copy_from_slice(z);
    fwht128_inplace_scalar(out)?;
    for i in 0..out.len() {
        out[i] *= svh[i];
    }
    Ok(())
}

pub fn decode_int8_g64_group(
    qs: &[i8; INT8_G64_GROUP],
    scale_f16: u16,
    out: &mut [f32; INT8_G64_GROUP],
) {
    let scale = f16_bits_to_f32(scale_f16);
    for i in 0..INT8_G64_GROUP {
        out[i] = (qs[i] as f32) * scale;
    }
}

pub fn decode_int8_g64_row_scalar(
    qrow: &[i8],
    scales_f16: &[u16],
    out: &mut [f32],
) -> Result<(), String> {
    let cols = qrow.len();
    if cols == 0 || cols % INT8_G64_GROUP != 0 {
        return Err(format!(
            "Int8G64 cols {cols} must be positive multiple of {INT8_G64_GROUP}"
        ));
    }
    let groups = cols / INT8_G64_GROUP;
    if scales_f16.len() != groups || out.len() != cols {
        return Err(format!(
            "Int8G64 row len mismatch cols={cols} scales={} out={}",
            scales_f16.len(),
            out.len()
        ));
    }
    for g in 0..groups {
        let s = f16_bits_to_f32(scales_f16[g]);
        let base = g * INT8_G64_GROUP;
        for i in 0..INT8_G64_GROUP {
            out[base + i] = (qrow[base + i] as f32) * s;
        }
    }
    Ok(())
}

pub fn decode_fp8_e4m3_block128_row_scalar(
    qrow: &[u8],
    row: usize,
    cols: usize,
    scale_inv: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if cols == 0 || qrow.len() != cols || out.len() != cols {
        return Err(format!(
            "Fp8E4m3Block128 row len mismatch cols={cols} qrow={} out={}",
            qrow.len(),
            out.len()
        ));
    }
    let scale_cols = cols.div_ceil(FP8_BLOCK128_DIM);
    let br = row / FP8_BLOCK128_DIM;
    let scale_row_off = br
        .checked_mul(scale_cols)
        .ok_or_else(|| "Fp8E4m3Block128 scale row offset overflow".to_string())?;
    let scale_row_end = scale_row_off
        .checked_add(scale_cols)
        .ok_or_else(|| "Fp8E4m3Block128 scale row end overflow".to_string())?;
    if scale_row_end > scale_inv.len() {
        return Err(format!(
            "Fp8E4m3Block128 scale_inv len {} < needed {scale_row_end}",
            scale_inv.len()
        ));
    }
    for bc in 0..scale_cols {
        let s = scale_inv[scale_row_off + bc];
        let c0 = bc * FP8_BLOCK128_DIM;
        let c1 = (c0 + FP8_BLOCK128_DIM).min(cols);
        for c in c0..c1 {
            out[c] = E4M3_TO_F32[qrow[c] as usize] * s;
        }
    }
    Ok(())
}

pub fn decode_mxfp8_row_scalar(
    qrow: &[u8],
    e8m0_row: &[u8],
    out: &mut [f32],
) -> Result<(), String> {
    let cols = qrow.len();
    if cols == 0 || cols % MXFP8_GROUP_SIZE != 0 {
        return Err(format!(
            "MxFp8 cols {cols} must be positive multiple of {MXFP8_GROUP_SIZE}"
        ));
    }
    let groups = cols / MXFP8_GROUP_SIZE;
    if e8m0_row.len() != groups || out.len() != cols {
        return Err(format!(
            "MxFp8 row len mismatch cols={cols} e8m0={} out={}",
            e8m0_row.len(),
            out.len()
        ));
    }
    for g in 0..groups {
        let s = E8M0_TO_F32[e8m0_row[g] as usize];
        let base = g * MXFP8_GROUP_SIZE;
        for i in 0..MXFP8_GROUP_SIZE {
            out[base + i] = E4M3_TO_F32[qrow[base + i] as usize] * s;
        }
    }
    Ok(())
}

pub fn apply_lowrank_residual_bf16_scalar(
    x: &[f32],
    lowrank_a_bf16: &[u8],
    lowrank_b_bf16: &[u8],
    dim: usize,
    rank: usize,
    out_inout: &mut [f32],
) -> Result<(), String> {
    if dim == 0 || rank == 0 || x.len() != dim || out_inout.len() != dim {
        return Err(format!(
            "lowrank_residual shape mismatch dim={dim} rank={rank} x={} out={}",
            x.len(),
            out_inout.len()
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
    let mut mid = vec![0.0f32; rank];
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
