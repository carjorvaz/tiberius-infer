use ti_format::gguf::GgmlType;
use ti_moe::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

pub const QK4_0: usize = 32;
pub const QK2_0: usize = 64;
pub const QK8_0: usize = 32;
pub const QK8_1: usize = 32;
pub const QK_K: usize = 256;

pub const BLOCK_Q2_0_BYTES: usize = 18;
pub const BLOCK_Q2_K_BYTES: usize = 84;
pub const BLOCK_Q3_K_BYTES: usize = 110;
pub const BLOCK_IQ1_S_BYTES: usize = 50;
pub const BLOCK_IQ1_M_BYTES: usize = 56;
pub const BLOCK_IQ2_XXS_BYTES: usize = 66;
pub const BLOCK_IQ2_XS_BYTES: usize = 74;
pub const BLOCK_IQ2_S_BYTES: usize = 82;
pub const BLOCK_IQ3_XXS_BYTES: usize = 98;
pub const BLOCK_IQ3_S_BYTES: usize = 110;
pub const BLOCK_IQ4_XS_BYTES: usize = 136;

pub const IQ1S_DELTA: f32 = 0.125;
pub const IQ1M_DELTA: f32 = 0.125;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

const _: () = assert!(core::mem::size_of::<BlockQ4_0>() == 18);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; QK8_0],
}

const _: () = assert!(core::mem::size_of::<BlockQ8_0>() == 34);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_1 {
    pub d: f32,
    pub s: f32,
    pub qs: [i8; QK8_1],
}

impl Default for BlockQ8_1 {
    fn default() -> Self {
        Self {
            d: 0.0,
            s: 0.0,
            qs: [0; QK8_1],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ8_1>() == 40);

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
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
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        return sign | ((m + half) >> shift) as u16;
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

#[inline(always)]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline(always)]
fn unpack_q3_k_scales(scales: &[u8]) -> [i8; 16] {
    let a0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let a1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let a2 = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);
    const KM1: u32 = 0x0303_0303;
    const KM2: u32 = 0x0f0f_0f0f;
    let u0 = ((a0 & KM2) | ((a2 & KM1) << 4)).to_le_bytes();
    let u1 = ((a1 & KM2) | (((a2 >> 2) & KM1) << 4)).to_le_bytes();
    let u2 = (((a0 >> 4) & KM2) | (((a2 >> 4) & KM1) << 4)).to_le_bytes();
    let u3 = (((a1 >> 4) & KM2) | (((a2 >> 6) & KM1) << 4)).to_le_bytes();
    [
        (u0[0] as i8) - 32,
        (u0[1] as i8) - 32,
        (u0[2] as i8) - 32,
        (u0[3] as i8) - 32,
        (u1[0] as i8) - 32,
        (u1[1] as i8) - 32,
        (u1[2] as i8) - 32,
        (u1[3] as i8) - 32,
        (u2[0] as i8) - 32,
        (u2[1] as i8) - 32,
        (u2[2] as i8) - 32,
        (u2[3] as i8) - 32,
        (u3[0] as i8) - 32,
        (u3[1] as i8) - 32,
        (u3[2] as i8) - 32,
        (u3[3] as i8) - 32,
    ]
}

#[inline(always)]
fn check_block_row(
    fn_name: &str,
    nelems: usize,
    raw_len: usize,
    block_elems: usize,
    block_bytes: usize,
) -> Result<usize, String> {
    if nelems % block_elems != 0 {
        return Err(format!(
            "{fn_name}: len={nelems} not multiple of {block_elems}"
        ));
    }
    let nb = nelems / block_elems;
    let expected = nb
        .checked_mul(block_bytes)
        .ok_or_else(|| format!("{fn_name}: byte size overflow"))?;
    if raw_len != expected {
        return Err(format!(
            "{fn_name}: raw.len()={raw_len} != expected {expected}"
        ));
    }
    Ok(nb)
}

pub fn dequantize_row_f32(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if raw.len() != out.len().saturating_mul(4) {
        return Err(format!(
            "dequantize_row_f32: raw.len()={} != out.len()*4={}",
            raw.len(),
            out.len().saturating_mul(4)
        ));
    }
    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

pub fn dequantize_row_f16(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if raw.len() != out.len().saturating_mul(2) {
        return Err(format!(
            "dequantize_row_f16: raw.len()={} != out.len()*2={}",
            raw.len(),
            out.len().saturating_mul(2)
        ));
    }
    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *dst = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    Ok(())
}

pub fn dequantize_row_bf16(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if raw.len() != out.len().saturating_mul(2) {
        return Err(format!(
            "dequantize_row_bf16: raw.len()={} != out.len()*2={}",
            raw.len(),
            out.len().saturating_mul(2)
        ));
    }
    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *dst = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    Ok(())
}

pub fn dequantize_row_q4_0(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % QK4_0 != 0 {
        return Err(format!("dequantize_row_q4_0: len={} not multiple of 32", out.len()));
    }
    let nb = out.len() / QK4_0;
    if raw.len() != nb * 18 {
        return Err(format!(
            "dequantize_row_q4_0: raw.len()={} != expected {}",
            raw.len(),
            nb * 18
        ));
    }
    for (i, dst) in out.chunks_exact_mut(QK4_0).enumerate() {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for j in 0..16 {
            let b = qs[j];
            let lo = (b & 0x0f) as i32 - 8;
            let hi = (b >> 4) as i32 - 8;
            dst[j] = d * (lo as f32);
            dst[16 + j] = d * (hi as f32);
        }
    }
    Ok(())
}

pub fn dequantize_row_q8_0(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % QK8_0 != 0 {
        return Err(format!("dequantize_row_q8_0: len={} not multiple of 32", out.len()));
    }
    let nb = out.len() / QK8_0;
    if raw.len() != nb * 34 {
        return Err(format!(
            "dequantize_row_q8_0: raw.len()={} != expected {}",
            raw.len(),
            nb * 34
        ));
    }
    for (i, dst) in out.chunks_exact_mut(QK8_0).enumerate() {
        let blk = &raw[i * 34..(i + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..QK8_0 {
            dst[j] = d * (blk[2 + j] as i8 as f32);
        }
    }
    Ok(())
}

pub fn dequantize_row_q4_k(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % QK_K != 0 {
        return Err(format!("dequantize_row_q4_k: len={} not multiple of 256", out.len()));
    }
    let nb = out.len() / QK_K;
    if raw.len() != nb * 144 {
        return Err(format!(
            "dequantize_row_q4_k: raw.len()={} != expected {}",
            raw.len(),
            nb * 144
        ));
    }
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 144..(i + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let mut q = &blk[16..144];
        let mut is = 0usize;
        let mut pos = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (m0 as f32);
            let (sc1, m_1) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (m_1 as f32);
            for l in 0..32 {
                dst[pos + l] = d1 * ((q[l] & 0x0f) as f32) - m1;
            }
            for l in 0..32 {
                dst[pos + 32 + l] = d2 * ((q[l] >> 4) as f32) - m2;
            }
            pos += 64;
            q = &q[32..];
            is += 2;
        }
    }
    Ok(())
}

pub fn dequantize_row_q5_k(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % QK_K != 0 {
        return Err(format!("dequantize_row_q5_k: len={} not multiple of 256", out.len()));
    }
    let nb = out.len() / QK_K;
    if raw.len() != nb * 176 {
        return Err(format!(
            "dequantize_row_q5_k: raw.len()={} != expected {}",
            raw.len(),
            nb * 176
        ));
    }
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 176..(i + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let mut ql = &blk[48..176];
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut pos = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (m0 as f32);
            let (sc1, m_1) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (m_1 as f32);
            for l in 0..32 {
                let q = (ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                dst[pos + l] = d1 * (q as f32) - m1;
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[pos + 32 + l] = d2 * (q as f32) - m2;
            }
            pos += 64;
            ql = &ql[32..];
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(())
}

pub fn dequantize_row_q6_k(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % QK_K != 0 {
        return Err(format!("dequantize_row_q6_k: len={} not multiple of 256", out.len()));
    }
    let nb = out.len() / QK_K;
    if raw.len() != nb * 210 {
        return Err(format!(
            "dequantize_row_q6_k: raw.len()={} != expected {}",
            raw.len(),
            nb * 210
        ));
    }
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 210..(i + 1) * 210];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql = &ql_all[half * 64..];
            let qh = &qh_all[half * 32..];
            let sc = &sc_all[half * 8..];
            let yb = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | (((qh[l]) & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                dst[yb + l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                dst[yb + l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                dst[yb + l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                dst[yb + l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_q2_0(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_q2_0",
        out.len(),
        raw.len(),
        QK2_0,
        BLOCK_Q2_0_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK2_0).enumerate() {
        let blk = &raw[i * BLOCK_Q2_0_BYTES..(i + 1) * BLOCK_Q2_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for b in 0..16 {
            let byte = qs[b];
            dst[b * 4] = d * (((byte & 3) as i32 - 1) as f32);
            dst[b * 4 + 1] = d * ((((byte >> 2) & 3) as i32 - 1) as f32);
            dst[b * 4 + 2] = d * ((((byte >> 4) & 3) as i32 - 1) as f32);
            dst[b * 4 + 3] = d * ((((byte >> 6) & 3) as i32 - 1) as f32);
        }
    }
    Ok(())
}

pub fn dequantize_row_q2_k(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_q2_k",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_Q2_K_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_Q2_K_BYTES..(i + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0f) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                for l in 0..16 {
                    dst[y_off + l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                }
                y_off += 16;

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0f) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    dst[y_off + l] = dl1 * (((q[16 + l] >> shift) & 3) as f32) - ml1;
                }
                y_off += 16;
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_q3_k(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_q3_k",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_Q3_K_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_Q3_K_BYTES..(i + 1) * BLOCK_Q3_K_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc = unpack_q3_k_scales(&blk[96..108]);
        let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        let mut m = 1u8;
        let mut is = 0usize;
        let mut y = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let dl0 = d_all * (sc[is] as f32);
                is += 1;
                for l in 0..16 {
                    let q2 = ((q[l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dst[y + l] = dl0 * (q3 as f32);
                }
                y += 16;
                let dl1 = d_all * (sc[is] as f32);
                is += 1;
                for l in 0..16 {
                    let q2 = ((q[16 + l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    dst[y + l] = dl1 * (q3 as f32);
                }
                y += 16;
                m = m.wrapping_shl(1);
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_iq1_s(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_iq1_s",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ1_S_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ1_S_BYTES..(i + 1) * BLOCK_IQ1_S_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let qh = &blk[34..50];
        let mut y = 0usize;
        for ib in 0..(QK_K / 32) {
            let qh_ib = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
            let dl = d * (2 * ((qh_ib >> 12) & 7) + 1) as f32;
            let delta = if (qh_ib & 0x8000) != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4 {
                let idx = (qs[4 * ib + l] as usize)
                    | ((((qh_ib >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    dst[y + j] = dl * ((grid[j] as i8 as f32) + delta);
                }
                y += 8;
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_iq1_m(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_iq1_m",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ1_M_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ1_M_BYTES..(i + 1) * BLOCK_IQ1_M_BYTES];
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let scale_u16 = (sc[0] >> 12)
            | ((sc[1] >> 8) & 0x00f0)
            | ((sc[2] >> 4) & 0x0f00)
            | (sc[3] & 0xf000);
        let d = f16_to_f32(scale_u16);
        let mut y = 0usize;
        for ib in 0..(QK_K / 32) {
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            let qh = &qh_all[ib * 2..ib * 2 + 2];
            let shift_base = 6 * (ib % 2);
            let dl1 = d * (2 * ((sc[ib / 2] >> shift_base) & 7) + 1) as f32;
            let dl2 = d * (2 * ((sc[ib / 2] >> (shift_base + 3)) & 7) + 1) as f32;
            let idx = [
                (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if (qh[0] & 0x08) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if (qh[0] & 0x80) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if (qh[1] & 0x08) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if (qh[1] & 0x80) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            ];
            for l in 0..4 {
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                let dl = if l < 2 { dl1 } else { dl2 };
                let del = delta[l];
                for j in 0..8 {
                    dst[y + j] = dl * ((grid[j] as i8 as f32) + del);
                }
                y += 8;
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_iq2_xxs(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_iq2_xxs",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ2_XXS_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ2_XXS_BYTES..(i + 1) * BLOCK_IQ2_XXS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let aux1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let aux8 = aux0.to_le_bytes();
            let db = d * (0.5f32 + ((aux1 >> 28) as f32)) * 0.25f32;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db * (grid[j] as f32) * s;
                }
                y += 8;
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_iq2_xs(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_iq2_xs",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ2_XS_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ2_XS_BYTES..(i + 1) * BLOCK_IQ2_XS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales = &blk[66..74];
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let db = [
                d * (0.5f32 + ((scales[ib32] & 0x0f) as f32)) * 0.25f32,
                d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32,
            ];
            for l in 0..4 {
                let qoff = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[qoff], blk[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let dl = db[l / 2];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = dl * (grid[j] as f32) * s;
                }
                y += 8;
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_iq2_s(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_iq2_s",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ2_S_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ2_S_BYTES..(i + 1) * BLOCK_IQ2_S_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let db = [
                d * (0.5f32 + ((scales[ib32] & 0x0f) as f32)) * 0.25f32,
                d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32,
            ];
            let qh_b = qh[ib32] as usize;
            for l in 0..4 {
                let idx = (qs[4 * ib32 + l] as usize) | ((qh_b << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                let dl = db[l / 2];
                for j in 0..8 {
                    let s = if (sbyte & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = dl * (grid[j] as f32) * s;
                }
                y += 8;
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_iq3_xxs(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_iq3_xxs",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ3_XXS_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ3_XXS_BYTES..(i + 1) * BLOCK_IQ3_XXS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let scales_and_signs = &blk[66..98];
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let s_off = 4 * ib32;
            let aux32 = u32::from_le_bytes([
                scales_and_signs[s_off],
                scales_and_signs[s_off + 1],
                scales_and_signs[s_off + 2],
                scales_and_signs[s_off + 3],
            ]);
            let db = d * (0.5f32 + ((aux32 >> 28) as f32)) * 0.5f32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db * (grid1[j] as f32) * s1;
                    dst[y + j + 4] = db * (grid2[j] as f32) * s2;
                }
                y += 8;
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_iq3_s(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_iq3_s",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ3_S_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ3_S_BYTES..(i + 1) * BLOCK_IQ3_S_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let s_nib = if (ib32 & 1) == 0 {
                scales[ib32 / 2] & 0x0f
            } else {
                scales[ib32 / 2] >> 4
            };
            let db = d * (1 + 2 * (s_nib as i32)) as f32;
            let qh_b = qh[ib32] as usize;
            for l in 0..4 {
                let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for j in 0..4 {
                    let s1 = if (sbyte & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    let s2 = if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db * (g1[j] as f32) * s1;
                    dst[y + j + 4] = db * (g2[j] as f32) * s2;
                }
                y += 8;
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_iq4_xs(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let _nb = check_block_row(
        "dequantize_row_iq4_xs",
        out.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ4_XS_BYTES,
    )?;
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ4_XS_BYTES..(i + 1) * BLOCK_IQ4_XS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..(QK_K / 32) {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * ((ls as i32) - 32) as f32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            for j in 0..16 {
                dst[ib * 32 + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32);
                dst[ib * 32 + 16 + j] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
            }
        }
    }
    Ok(())
}

pub fn dequantize_row_any(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match ty {
        GgmlType::F32 => dequantize_row_f32(raw, out),
        GgmlType::F16 => dequantize_row_f16(raw, out),
        GgmlType::BF16 => dequantize_row_bf16(raw, out),
        GgmlType::Q2_0 => dequantize_row_q2_0(raw, out),
        GgmlType::Q4_0 => dequantize_row_q4_0(raw, out),
        GgmlType::Q8_0 => dequantize_row_q8_0(raw, out),
        GgmlType::Q2_K => dequantize_row_q2_k(raw, out),
        GgmlType::Q3_K => dequantize_row_q3_k(raw, out),
        GgmlType::Q4_K => dequantize_row_q4_k(raw, out),
        GgmlType::Q5_K => dequantize_row_q5_k(raw, out),
        GgmlType::Q6_K => dequantize_row_q6_k(raw, out),
        GgmlType::IQ1_S => dequantize_row_iq1_s(raw, out),
        GgmlType::IQ1_M => dequantize_row_iq1_m(raw, out),
        GgmlType::IQ2_XXS => dequantize_row_iq2_xxs(raw, out),
        GgmlType::IQ2_XS => dequantize_row_iq2_xs(raw, out),
        GgmlType::IQ2_S => dequantize_row_iq2_s(raw, out),
        GgmlType::IQ3_XXS => dequantize_row_iq3_xxs(raw, out),
        GgmlType::IQ3_S => dequantize_row_iq3_s(raw, out),
        GgmlType::IQ4_XS => dequantize_row_iq4_xs(raw, out),
        other => Err(format!("unsupported ggml_type {other:?} in ti-muse")),
    }
}

pub fn quantize_row_q8_0(x: &[f32], out_raw: &mut [u8]) -> Result<(), String> {
    if x.len() % QK8_0 != 0 {
        return Err(format!("quantize_row_q8_0: len={} not multiple of 32", x.len()));
    }
    let nb = x.len() / QK8_0;
    if out_raw.len() != nb * 34 {
        return Err(format!(
            "quantize_row_q8_0: out_raw.len()={} != expected {}",
            out_raw.len(),
            nb * 34
        ));
    }
    for (i, chunk) in x.chunks_exact(QK8_0).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let d_h = f32_to_f16(d);
        let d_eff = f16_to_f32(d_h);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let dst = &mut out_raw[i * 34..(i + 1) * 34];
        let db = d_h.to_le_bytes();
        dst[0] = db[0];
        dst[1] = db[1];
        for j in 0..QK8_0 {
            let q = (chunk[j] * inv_d).round_ties_even().clamp(-127.0, 127.0) as i8;
            dst[2 + j] = q as u8;
        }
    }
    Ok(())
}

pub fn quantize_row_q8_1(x: &[f32], out: &mut [BlockQ8_1]) -> Result<(), String> {
    if x.len() % QK8_1 != 0 {
        return Err(format!("quantize_row_q8_1: len={} not multiple of 32", x.len()));
    }
    let nb = x.len() / QK8_1;
    if out.len() != nb {
        return Err(format!(
            "quantize_row_q8_1: out.len()={} != nb={}",
            out.len(),
            nb
        ));
    }
    for (blk, chunk) in out.iter_mut().zip(x.chunks_exact(QK8_1)) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut sum_q = 0i32;
        for j in 0..QK8_1 {
            let q = (chunk[j] * inv_d).round_ties_even().clamp(-127.0, 127.0) as i8;
            blk.qs[j] = q;
            sum_q += q as i32;
        }
        blk.d = d;
        blk.s = d * (sum_q as f32);
    }
    Ok(())
}

pub fn quantize_row_q4_0(x: &[f32], out_raw: &mut [u8]) -> Result<(), String> {
    if x.len() % QK4_0 != 0 {
        return Err(format!("quantize_row_q4_0: len={} not multiple of 32", x.len()));
    }
    let nb = x.len() / QK4_0;
    if out_raw.len() != nb * 18 {
        return Err(format!(
            "quantize_row_q4_0: out_raw.len()={} != expected {}",
            out_raw.len(),
            nb * 18
        ));
    }
    for (i, chunk) in x.chunks_exact(QK4_0).enumerate() {
        let mut max_v = 0.0f32;
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_v = v;
            }
        }
        let d = max_v / -8.0;
        let d_h = f32_to_f16(d);
        let d_eff = f16_to_f32(d_h);
        let id = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
        let dst = &mut out_raw[i * 18..(i + 1) * 18];
        let db = d_h.to_le_bytes();
        dst[0] = db[0];
        dst[1] = db[1];
        for j in 0..16 {
            let x0 = chunk[j] * id;
            let x1 = chunk[16 + j] * id;
            let xi0 = ((x0 + 8.5) as i32).clamp(0, 15) as u8;
            let xi1 = ((x1 + 8.5) as i32).clamp(0, 15) as u8;
            dst[2 + j] = xi0 | (xi1 << 4);
        }
    }
    Ok(())
}

pub fn quantize_row_q4_k(x: &[f32], out_raw: &mut [u8]) -> Result<(), String> {
    if x.len() % QK_K != 0 {
        return Err(format!("quantize_row_q4_k: len={} not multiple of 256", x.len()));
    }
    let nb = x.len() / QK_K;
    if out_raw.len() != nb * 144 {
        return Err(format!(
            "quantize_row_q4_k: out_raw.len()={} != expected {}",
            out_raw.len(),
            nb * 144
        ));
    }
    for (i, block) in x.chunks_exact(QK_K).enumerate() {
        let mut sc_f = [0.0f32; 8];
        let mut mn_f = [0.0f32; 8];
        let mut max_sc = 0.0f32;
        let mut max_mn = 0.0f32;
        for g in 0..8 {
            let sub = &block[g * 32..(g + 1) * 32];
            let mut vmin = 0.0f32;
            let mut vmax = 0.0f32;
            for &v in sub {
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }
            let sc = (vmax - vmin) / 15.0;
            let mn = -vmin;
            sc_f[g] = sc;
            mn_f[g] = mn;
            if sc > max_sc {
                max_sc = sc;
            }
            if mn > max_mn {
                max_mn = mn;
            }
        }
        let d_h = f32_to_f16(max_sc / 63.0);
        let dmin_h = f32_to_f16(max_mn / 63.0);
        let d_eff = f16_to_f32(d_h);
        let dmin_eff = f16_to_f32(dmin_h);
        let mut sc_q = [0u8; 8];
        let mut mn_q = [0u8; 8];
        for g in 0..8 {
            sc_q[g] = if d_eff > 0.0 {
                (sc_f[g] / d_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            mn_q[g] = if dmin_eff > 0.0 {
                (mn_f[g] / dmin_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }
        let dst = &mut out_raw[i * 144..(i + 1) * 144];
        let db = d_h.to_le_bytes();
        let dmb = dmin_h.to_le_bytes();
        dst[0] = db[0];
        dst[1] = db[1];
        dst[2] = dmb[0];
        dst[3] = dmb[1];
        let scales = &mut dst[4..16];
        for j in 0..4 {
            scales[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
            scales[j + 4] = (mn_q[j] & 63) | ((mn_q[j + 4] >> 4) << 6);
            scales[j + 8] = (sc_q[j + 4] & 0x0f) | ((mn_q[j + 4] & 0x0f) << 4);
        }
        let qs = &mut dst[16..144];
        for pair in 0..4 {
            let d1 = d_eff * (sc_q[pair * 2] as f32);
            let m1 = dmin_eff * (mn_q[pair * 2] as f32);
            let d2 = d_eff * (sc_q[pair * 2 + 1] as f32);
            let m2 = dmin_eff * (mn_q[pair * 2 + 1] as f32);
            let inv1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let inv2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            let base_x = pair * 64;
            let base_q = pair * 32;
            for l in 0..32 {
                let q0 = ((block[base_x + l] + m1) * inv1)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                let q1 = ((block[base_x + 32 + l] + m2) * inv2)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                qs[base_q + l] = q0 | (q1 << 4);
            }
        }
    }
    Ok(())
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err(format!("dot_f32 len mismatch: {} vs {}", a.len(), b.len()));
    }
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as f64) * (y as f64);
    }
    Ok(sum as f32)
}

pub fn dot_q4_0_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    if x.len() % QK4_0 != 0 {
        return Err(format!("dot_q4_0_f32: len={} not multiple of 32", x.len()));
    }
    let nb = x.len() / QK4_0;
    if raw.len() != nb * 18 {
        return Err(format!(
            "dot_q4_0_f32: raw.len()={} != expected {}",
            raw.len(),
            nb * 18
        ));
    }
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK4_0).enumerate() {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let qs = &blk[2..18];
        let mut s = 0.0f64;
        for j in 0..16 {
            let b = qs[j];
            let lo = ((b & 0x0f) as i32 - 8) as f64;
            let hi = ((b >> 4) as i32 - 8) as f64;
            s += lo * (xc[j] as f64) + hi * (xc[16 + j] as f64);
        }
        acc += d * s;
    }
    Ok(acc as f32)
}

pub fn dot_q8_0_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    if x.len() % QK8_0 != 0 {
        return Err(format!("dot_q8_0_f32: len={} not multiple of 32", x.len()));
    }
    let nb = x.len() / QK8_0;
    if raw.len() != nb * 34 {
        return Err(format!(
            "dot_q8_0_f32: raw.len()={} != expected {}",
            raw.len(),
            nb * 34
        ));
    }
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK8_0).enumerate() {
        let blk = &raw[i * 34..(i + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let mut s = 0.0f64;
        for j in 0..QK8_0 {
            s += (blk[2 + j] as i8 as f64) * (xc[j] as f64);
        }
        acc += d * s;
    }
    Ok(acc as f32)
}

pub fn dot_q4_k_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    if x.len() % QK_K != 0 {
        return Err(format!("dot_q4_k_f32: len={} not multiple of 256", x.len()));
    }
    let nb = x.len() / QK_K;
    if raw.len() != nb * 144 {
        return Err(format!(
            "dot_q4_k_f32: raw.len()={} != expected {}",
            raw.len(),
            nb * 144
        ));
    }
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * 144..(i + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
        let scales = &blk[4..16];
        let mut q = &blk[16..144];
        let mut is = 0usize;
        let mut pos = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let d1 = d * (sc0 as f64);
            let m1 = dmin * (m0 as f64);
            let (sc1, m_1) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc1 as f64);
            let m2 = dmin * (m_1 as f64);
            let mut s1 = 0.0f64;
            let mut sx1 = 0.0f64;
            for l in 0..32 {
                let xv = xc[pos + l] as f64;
                s1 += ((q[l] & 0x0f) as f64) * xv;
                sx1 += xv;
            }
            let mut s2 = 0.0f64;
            let mut sx2 = 0.0f64;
            for l in 0..32 {
                let xv = xc[pos + 32 + l] as f64;
                s2 += ((q[l] >> 4) as f64) * xv;
                sx2 += xv;
            }
            acc += d1 * s1 - m1 * sx1 + d2 * s2 - m2 * sx2;
            pos += 64;
            q = &q[32..];
            is += 2;
        }
    }
    Ok(acc as f32)
}

pub fn dot_q5_k_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    if x.len() % QK_K != 0 {
        return Err(format!("dot_q5_k_f32: len={} not multiple of 256", x.len()));
    }
    let nb = x.len() / QK_K;
    if raw.len() != nb * 176 {
        return Err(format!(
            "dot_q5_k_f32: raw.len()={} != expected {}",
            raw.len(),
            nb * 176
        ));
    }
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * 176..(i + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let mut ql = &blk[48..176];
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut pos = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let d1 = d * (sc0 as f64);
            let m1 = dmin * (m0 as f64);
            let (sc1, m_1) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc1 as f64);
            let m2 = dmin * (m_1 as f64);
            let mut s1 = 0.0f64;
            let mut sx1 = 0.0f64;
            for l in 0..32 {
                let qv = ((ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 }) as f64;
                let xv = xc[pos + l] as f64;
                s1 += qv * xv;
                sx1 += xv;
            }
            let mut s2 = 0.0f64;
            let mut sx2 = 0.0f64;
            for l in 0..32 {
                let qv = ((ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 }) as f64;
                let xv = xc[pos + 32 + l] as f64;
                s2 += qv * xv;
                sx2 += xv;
            }
            acc += d1 * s1 - m1 * sx1 + d2 * s2 - m2 * sx2;
            pos += 64;
            ql = &ql[32..];
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(acc as f32)
}

pub fn dot_q6_k_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    if x.len() % QK_K != 0 {
        return Err(format!("dot_q6_k_f32: len={} not multiple of 256", x.len()));
    }
    let nb = x.len() / QK_K;
    if raw.len() != nb * 210 {
        return Err(format!(
            "dot_q6_k_f32: raw.len()={} != expected {}",
            raw.len(),
            nb * 210
        ));
    }
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * 210..(i + 1) * 210];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
        for half in 0..2 {
            let ql = &ql_all[half * 64..];
            let qh = &qh_all[half * 32..];
            let sc = &sc_all[half * 8..];
            let yb = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | (((qh[l]) & 3) << 4)) as i32 - 32) as f64;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as f64;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as f64;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as f64;
                acc += d
                    * ((sc[is] as i8 as f64) * q1 * (xc[yb + l] as f64)
                        + (sc[is + 2] as i8 as f64) * q2 * (xc[yb + l + 32] as f64)
                        + (sc[is + 4] as i8 as f64) * q3 * (xc[yb + l + 64] as f64)
                        + (sc[is + 6] as i8 as f64) * q4 * (xc[yb + l + 96] as f64));
            }
        }
    }
    Ok(acc as f32)
}

pub fn dot_q2_0_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row("dot_q2_0_f32", x.len(), raw.len(), QK2_0, BLOCK_Q2_0_BYTES)?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK2_0).enumerate() {
        let blk = &raw[i * BLOCK_Q2_0_BYTES..(i + 1) * BLOCK_Q2_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let qs = &blk[2..18];
        let mut s = 0.0f64;
        for b in 0..16 {
            let byte = qs[b];
            s += (((byte & 3) as i32 - 1) as f64) * (xc[b * 4] as f64)
                + ((((byte >> 2) & 3) as i32 - 1) as f64) * (xc[b * 4 + 1] as f64)
                + ((((byte >> 4) & 3) as i32 - 1) as f64) * (xc[b * 4 + 2] as f64)
                + ((((byte >> 6) & 3) as i32 - 1) as f64) * (xc[b * 4 + 3] as f64);
        }
        acc += d * s;
    }
    Ok(acc as f32)
}

pub fn dot_q2_k_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row("dot_q2_k_f32", x.len(), raw.len(), QK_K, BLOCK_Q2_K_BYTES)?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_Q2_K_BYTES..(i + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]])) as f64;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]])) as f64;
        let mut is = 0usize;
        let mut pos = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0f) as f64);
                let ml0 = dmin * ((sc0 >> 4) as f64);
                let mut s0 = 0.0f64;
                let mut sx0 = 0.0f64;
                for l in 0..16 {
                    let xv = xc[pos + l] as f64;
                    s0 += (((q[l] >> shift) & 3) as f64) * xv;
                    sx0 += xv;
                }
                acc += dl0 * s0 - ml0 * sx0;
                pos += 16;

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0f) as f64);
                let ml1 = dmin * ((sc1 >> 4) as f64);
                let mut s1 = 0.0f64;
                let mut sx1 = 0.0f64;
                for l in 0..16 {
                    let xv = xc[pos + l] as f64;
                    s1 += (((q[16 + l] >> shift) & 3) as f64) * xv;
                    sx1 += xv;
                }
                acc += dl1 * s1 - ml1 * sx1;
                pos += 16;
            }
        }
    }
    Ok(acc as f32)
}

pub fn dot_q3_k_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row("dot_q3_k_f32", x.len(), raw.len(), QK_K, BLOCK_Q3_K_BYTES)?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_Q3_K_BYTES..(i + 1) * BLOCK_Q3_K_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc = unpack_q3_k_scales(&blk[96..108]);
        let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]])) as f64;
        let mut m = 1u8;
        let mut is = 0usize;
        let mut pos = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let dl0 = d_all * (sc[is] as f64);
                is += 1;
                let mut s0 = 0.0f64;
                for l in 0..16 {
                    let q2 = ((q[l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    s0 += (q3 as f64) * (xc[pos + l] as f64);
                }
                acc += dl0 * s0;
                pos += 16;

                let dl1 = d_all * (sc[is] as f64);
                is += 1;
                let mut s1 = 0.0f64;
                for l in 0..16 {
                    let q2 = ((q[16 + l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    s1 += (q3 as f64) * (xc[pos + l] as f64);
                }
                acc += dl1 * s1;
                pos += 16;
                m = m.wrapping_shl(1);
            }
        }
    }
    Ok(acc as f32)
}

pub fn dot_iq1_s_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row("dot_iq1_s_f32", x.len(), raw.len(), QK_K, BLOCK_IQ1_S_BYTES)?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ1_S_BYTES..(i + 1) * BLOCK_IQ1_S_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let qs = &blk[2..34];
        let qh = &blk[34..50];
        let mut pos = 0usize;
        for ib in 0..(QK_K / 32) {
            let qh_ib = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
            let dl = d * (2 * ((qh_ib >> 12) & 7) + 1) as f64;
            let delta = if (qh_ib & 0x8000) != 0 {
                -(IQ1S_DELTA as f64)
            } else {
                IQ1S_DELTA as f64
            };
            let mut sub = 0.0f64;
            for l in 0..4 {
                let idx = (qs[4 * ib + l] as usize)
                    | ((((qh_ib >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    sub += ((grid[j] as i8 as f64) + delta) * (xc[pos + j] as f64);
                }
                pos += 8;
            }
            acc += dl * sub;
        }
    }
    Ok(acc as f32)
}

pub fn dot_iq1_m_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row("dot_iq1_m_f32", x.len(), raw.len(), QK_K, BLOCK_IQ1_M_BYTES)?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ1_M_BYTES..(i + 1) * BLOCK_IQ1_M_BYTES];
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let scale_u16 = (sc[0] >> 12)
            | ((sc[1] >> 8) & 0x00f0)
            | ((sc[2] >> 4) & 0x0f00)
            | (sc[3] & 0xf000);
        let d = f16_to_f32(scale_u16) as f64;
        let mut pos = 0usize;
        for ib in 0..(QK_K / 32) {
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            let qh = &qh_all[ib * 2..ib * 2 + 2];
            let shift_base = 6 * (ib % 2);
            let dl1 = d * (2 * ((sc[ib / 2] >> shift_base) & 7) + 1) as f64;
            let dl2 = d * (2 * ((sc[ib / 2] >> (shift_base + 3)) & 7) + 1) as f64;
            let idx = [
                (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if (qh[0] & 0x08) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                if (qh[0] & 0x80) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                if (qh[1] & 0x08) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                if (qh[1] & 0x80) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
            ];
            for l in 0..4 {
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                let dl = if l < 2 { dl1 } else { dl2 };
                let del = delta[l];
                let mut sub = 0.0f64;
                for j in 0..8 {
                    sub += ((grid[j] as i8 as f64) + del) * (xc[pos + j] as f64);
                }
                acc += dl * sub;
                pos += 8;
            }
        }
    }
    Ok(acc as f32)
}

pub fn dot_iq2_xxs_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row(
        "dot_iq2_xxs_f32",
        x.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ2_XXS_BYTES,
    )?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ2_XXS_BYTES..(i + 1) * BLOCK_IQ2_XXS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let mut pos = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let aux1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let aux8 = aux0.to_le_bytes();
            let db = d * (0.5f64 + ((aux1 >> 28) as f64)) * 0.25f64;
            let mut sub = 0.0f64;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f64 } else { 1.0f64 };
                    sub += (grid[j] as f64) * s * (xc[pos + j] as f64);
                }
                pos += 8;
            }
            acc += db * sub;
        }
    }
    Ok(acc as f32)
}

pub fn dot_iq2_xs_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row(
        "dot_iq2_xs_f32",
        x.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ2_XS_BYTES,
    )?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ2_XS_BYTES..(i + 1) * BLOCK_IQ2_XS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let scales = &blk[66..74];
        let mut pos = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let db = [
                d * (0.5f64 + ((scales[ib32] & 0x0f) as f64)) * 0.25f64,
                d * (0.5f64 + ((scales[ib32] >> 4) as f64)) * 0.25f64,
            ];
            for l in 0..4 {
                let qoff = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[qoff], blk[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let dl = db[l / 2];
                let mut sub = 0.0f64;
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f64 } else { 1.0f64 };
                    sub += (grid[j] as f64) * s * (xc[pos + j] as f64);
                }
                acc += dl * sub;
                pos += 8;
            }
        }
    }
    Ok(acc as f32)
}

pub fn dot_iq2_s_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row("dot_iq2_s_f32", x.len(), raw.len(), QK_K, BLOCK_IQ2_S_BYTES)?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ2_S_BYTES..(i + 1) * BLOCK_IQ2_S_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut pos = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let db = [
                d * (0.5f64 + ((scales[ib32] & 0x0f) as f64)) * 0.25f64,
                d * (0.5f64 + ((scales[ib32] >> 4) as f64)) * 0.25f64,
            ];
            let qh_b = qh[ib32] as usize;
            for l in 0..4 {
                let idx = (qs[4 * ib32 + l] as usize) | ((qh_b << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                let dl = db[l / 2];
                let mut sub = 0.0f64;
                for j in 0..8 {
                    let s = if (sbyte & KMASK_IQ2XS[j]) != 0 { -1.0f64 } else { 1.0f64 };
                    sub += (grid[j] as f64) * s * (xc[pos + j] as f64);
                }
                acc += dl * sub;
                pos += 8;
            }
        }
    }
    Ok(acc as f32)
}

pub fn dot_iq3_xxs_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row(
        "dot_iq3_xxs_f32",
        x.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ3_XXS_BYTES,
    )?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ3_XXS_BYTES..(i + 1) * BLOCK_IQ3_XXS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let qs = &blk[2..66];
        let scales_and_signs = &blk[66..98];
        let mut pos = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let s_off = 4 * ib32;
            let aux32 = u32::from_le_bytes([
                scales_and_signs[s_off],
                scales_and_signs[s_off + 1],
                scales_and_signs[s_off + 2],
                scales_and_signs[s_off + 3],
            ]);
            let db = d * (0.5f64 + ((aux32 >> 28) as f64)) * 0.5f64;
            let mut sub = 0.0f64;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f64 } else { 1.0f64 };
                    let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0f64 } else { 1.0f64 };
                    sub += (grid1[j] as f64) * s1 * (xc[pos + j] as f64)
                        + (grid2[j] as f64) * s2 * (xc[pos + j + 4] as f64);
                }
                pos += 8;
            }
            acc += db * sub;
        }
    }
    Ok(acc as f32)
}

pub fn dot_iq3_s_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row("dot_iq3_s_f32", x.len(), raw.len(), QK_K, BLOCK_IQ3_S_BYTES)?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ3_S_BYTES..(i + 1) * BLOCK_IQ3_S_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut pos = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let s_nib = if (ib32 & 1) == 0 {
                scales[ib32 / 2] & 0x0f
            } else {
                scales[ib32 / 2] >> 4
            };
            let db = d * (1 + 2 * (s_nib as i32)) as f64;
            let qh_b = qh[ib32] as usize;
            let mut sub = 0.0f64;
            for l in 0..4 {
                let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for j in 0..4 {
                    let s1 = if (sbyte & KMASK_IQ2XS[j]) != 0 { -1.0f64 } else { 1.0f64 };
                    let s2 = if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -1.0f64 } else { 1.0f64 };
                    sub += (g1[j] as f64) * s1 * (xc[pos + j] as f64)
                        + (g2[j] as f64) * s2 * (xc[pos + j + 4] as f64);
                }
                pos += 8;
            }
            acc += db * sub;
        }
    }
    Ok(acc as f32)
}

pub fn dot_iq4_xs_f32(raw: &[u8], x: &[f32]) -> Result<f32, String> {
    let _nb = check_block_row(
        "dot_iq4_xs_f32",
        x.len(),
        raw.len(),
        QK_K,
        BLOCK_IQ4_XS_BYTES,
    )?;
    let mut acc = 0.0f64;
    for (i, xc) in x.chunks_exact(QK_K).enumerate() {
        let blk = &raw[i * BLOCK_IQ4_XS_BYTES..(i + 1) * BLOCK_IQ4_XS_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..(QK_K / 32) {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * ((ls as i32) - 32) as f64;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let mut sub = 0.0f64;
            for j in 0..16 {
                sub += (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f64) * (xc[ib * 32 + j] as f64)
                    + (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f64)
                        * (xc[ib * 32 + 16 + j] as f64);
            }
            acc += dl * sub;
        }
    }
    Ok(acc as f32)
}

pub fn dot_any_f32(ty: GgmlType, raw: &[u8], x: &[f32]) -> Result<f32, String> {
    match ty {
        GgmlType::F32 => {
            if raw.len() != x.len().saturating_mul(4) {
                return Err(format!(
                    "dot_any_f32(F32): raw.len()={} != {}",
                    raw.len(),
                    x.len().saturating_mul(4)
                ));
            }
            let mut sum = 0.0f64;
            for (chunk, &xv) in raw.chunks_exact(4).zip(x.iter()) {
                let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                sum += (w as f64) * (xv as f64);
            }
            Ok(sum as f32)
        }
        GgmlType::F16 => {
            if raw.len() != x.len().saturating_mul(2) {
                return Err(format!(
                    "dot_any_f32(F16): raw.len()={} != {}",
                    raw.len(),
                    x.len().saturating_mul(2)
                ));
            }
            let mut sum = 0.0f64;
            for (chunk, &xv) in raw.chunks_exact(2).zip(x.iter()) {
                let w = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                sum += (w as f64) * (xv as f64);
            }
            Ok(sum as f32)
        }
        GgmlType::BF16 => {
            if raw.len() != x.len().saturating_mul(2) {
                return Err(format!(
                    "dot_any_f32(BF16): raw.len()={} != {}",
                    raw.len(),
                    x.len().saturating_mul(2)
                ));
            }
            let mut sum = 0.0f64;
            for (chunk, &xv) in raw.chunks_exact(2).zip(x.iter()) {
                let w = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                sum += (w as f64) * (xv as f64);
            }
            Ok(sum as f32)
        }
        GgmlType::Q2_0 => dot_q2_0_f32(raw, x),
        GgmlType::Q4_0 => dot_q4_0_f32(raw, x),
        GgmlType::Q8_0 => dot_q8_0_f32(raw, x),
        GgmlType::Q2_K => dot_q2_k_f32(raw, x),
        GgmlType::Q3_K => dot_q3_k_f32(raw, x),
        GgmlType::Q4_K => dot_q4_k_f32(raw, x),
        GgmlType::Q5_K => dot_q5_k_f32(raw, x),
        GgmlType::Q6_K => dot_q6_k_f32(raw, x),
        GgmlType::IQ1_S => dot_iq1_s_f32(raw, x),
        GgmlType::IQ1_M => dot_iq1_m_f32(raw, x),
        GgmlType::IQ2_XXS => dot_iq2_xxs_f32(raw, x),
        GgmlType::IQ2_XS => dot_iq2_xs_f32(raw, x),
        GgmlType::IQ2_S => dot_iq2_s_f32(raw, x),
        GgmlType::IQ3_XXS => dot_iq3_xxs_f32(raw, x),
        GgmlType::IQ3_S => dot_iq3_s_f32(raw, x),
        GgmlType::IQ4_XS => dot_iq4_xs_f32(raw, x),
        other => Err(format!("dot_any_f32: unsupported ggml_type {other:?}")),
    }
}

pub fn gemv_any_f32(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if x.len() != cols {
        return Err(format!("gemv_any_f32: x.len()={} != cols={cols}", x.len()));
    }
    if out.len() != rows {
        return Err(format!("gemv_any_f32: out.len()={} != rows={rows}", out.len()));
    }
    let row_bytes = ty.nbytes(cols).map_err(|e| format!("gemv row_bytes: {e}"))?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "gemv raw size overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "gemv_any_f32: raw.len()={} != rows*row_bytes={expected}",
            raw.len()
        ));
    }
    for r in 0..rows {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        out[r] = dot_any_f32(ty, row, x)?;
    }
    Ok(())
}

pub fn rmsnorm_no_weight(x: &[f32], eps: f32, out: &mut [f32]) -> Result<(), String> {
    if x.is_empty() || x.len() != out.len() {
        return Err(format!(
            "rmsnorm_no_weight: invalid lens x={} out={}",
            x.len(),
            out.len()
        ));
    }
    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (1.0 / ((sum_sq / (x.len() as f64)) + (eps as f64)).sqrt()) as f32;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        *dst = v * inv_rms;
    }
    Ok(())
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<(), String> {
    if x.is_empty() || x.len() != w.len() || x.len() != out.len() {
        return Err(format!(
            "rmsnorm: invalid lens x={} w={} out={}",
            x.len(),
            w.len(),
            out.len()
        ));
    }
    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (1.0 / ((sum_sq / (x.len() as f64)) + (eps as f64)).sqrt()) as f32;
    for ((dst, &v), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
        *dst = (v * inv_rms) * wv;
    }
    Ok(())
}

pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) -> Result<(), String> {
    if x.is_empty() || x.len() != w.len() {
        return Err(format!(
            "rmsnorm_inplace: invalid lens x={} w={}",
            x.len(),
            w.len()
        ));
    }
    let mut sum_sq = 0.0f64;
    for &v in x.iter() {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (1.0 / ((sum_sq / (x.len() as f64)) + (eps as f64)).sqrt()) as f32;
    for (v, &wv) in x.iter_mut().zip(w.iter()) {
        *v = (*v * inv_rms) * wv;
    }
    Ok(())
}

pub fn apply_rope_norm_inplace(vec: &mut [f32], pos: usize, freq_base: f32) -> Result<(), String> {
    let hd = vec.len();
    if hd == 0 || hd % 2 != 0 {
        return Err(format!("apply_rope_norm_inplace: invalid head_dim={hd}"));
    }
    let half = hd / 2;
    let pos_f = pos as f64;
    let base_f = freq_base as f64;
    let hd_f = hd as f64;
    for k in 0..half {
        let freq = base_f.powf(-2.0 * (k as f64) / hd_f);
        let theta = pos_f * freq;
        let c = theta.cos() as f32;
        let s = theta.sin() as f32;
        let x0 = vec[2 * k];
        let x1 = vec[2 * k + 1];
        vec[2 * k] = x0 * c - x1 * s;
        vec[2 * k + 1] = x0 * s + x1 * c;
    }
    Ok(())
}

pub fn apply_rope_neox_inplace(vec: &mut [f32], pos: usize, freq_base: f32) -> Result<(), String> {
    let hd = vec.len();
    if hd == 0 || hd % 2 != 0 {
        return Err(format!("apply_rope_neox_inplace: invalid head_dim={hd}"));
    }
    let half = hd / 2;
    let pos_f = pos as f64;
    let base_f = freq_base as f64;
    let hd_f = hd as f64;
    for k in 0..half {
        let freq = base_f.powf(-2.0 * (k as f64) / hd_f);
        let theta = pos_f * freq;
        let c = theta.cos() as f32;
        let s = theta.sin() as f32;
        let x0 = vec[k];
        let x1 = vec[k + half];
        vec[k] = x0 * c - x1 * s;
        vec[k + half] = x0 * s + x1 * c;
    }
    Ok(())
}

pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f64;
    for v in logits.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e as f64;
    }
    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}
