use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::GgmlType;
use ti_moe::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;
pub const QK4_0: usize = 32;
pub const QK4_NL: usize = 32;
pub const QK2_0: usize = 64;
pub const BLOCK_Q2_0_BYTES: usize = 18;
pub const BLOCK_Q2_K_BYTES: usize = 84;
pub const IQ1_DELTA: f32 = 0.125;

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

#[inline]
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

pub fn dequantize_row_q2_0_scalar(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let k = out.len();
    if k % QK2_0 != 0 {
        return Err(format!(
            "dequantize_row_q2_0_scalar: len {k} not multiple of {QK2_0}"
        ));
    }
    let nb = k / QK2_0;
    let expected = nb
        .checked_mul(BLOCK_Q2_0_BYTES)
        .ok_or_else(|| "Q2_0 byte size overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_q2_0_scalar: raw len {} != expected {expected}",
            raw.len()
        ));
    }
    for bi in 0..nb {
        let blk = &raw[bi * BLOCK_Q2_0_BYTES..(bi + 1) * BLOCK_Q2_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let dst = &mut out[bi * QK2_0..(bi + 1) * QK2_0];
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

pub fn dequantize_row_q2_0(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let k = out.len();
    if k % QK2_0 != 0 {
        return Err(format!(
            "dequantize_row_q2_0: len {k} not multiple of {QK2_0}"
        ));
    }
    let nb = k / QK2_0;
    let expected = nb
        .checked_mul(BLOCK_Q2_0_BYTES)
        .ok_or_else(|| "Q2_0 byte size overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_q2_0: raw len {} != expected {expected}",
            raw.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512BW+F support and raw/out lengths match nb blocks.
        unsafe {
            avx512::dequantize_row_q2_0_avx512(raw.as_ptr(), out.as_mut_ptr(), nb);
        }
        return Ok(());
    }
    dequantize_row_q2_0_scalar(raw, out)
}

pub fn dot_q2_0_f32_scalar(raw_row: &[u8], x: &[f32]) -> Result<f32, String> {
    let k = x.len();
    if k % QK2_0 != 0 {
        return Err(format!(
            "dot_q2_0_f32_scalar: len {k} not multiple of {QK2_0}"
        ));
    }
    let nb = k / QK2_0;
    let expected = nb
        .checked_mul(BLOCK_Q2_0_BYTES)
        .ok_or_else(|| "Q2_0 byte size overflow".to_string())?;
    if raw_row.len() != expected {
        return Err(format!(
            "dot_q2_0_f32_scalar: raw len {} != expected {expected}",
            raw_row.len()
        ));
    }
    let mut acc = 0.0f64;
    for bi in 0..nb {
        let blk = &raw_row[bi * BLOCK_Q2_0_BYTES..(bi + 1) * BLOCK_Q2_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let qs = &blk[2..18];
        let xb = &x[bi * QK2_0..(bi + 1) * QK2_0];
        let mut b_acc = 0.0f64;
        for b in 0..16 {
            let byte = qs[b];
            b_acc += (((byte & 3) as i32 - 1) as f64) * (xb[b * 4] as f64);
            b_acc += ((((byte >> 2) & 3) as i32 - 1) as f64) * (xb[b * 4 + 1] as f64);
            b_acc += ((((byte >> 4) & 3) as i32 - 1) as f64) * (xb[b * 4 + 2] as f64);
            b_acc += ((((byte >> 6) & 3) as i32 - 1) as f64) * (xb[b * 4 + 3] as f64);
        }
        acc += d * b_acc;
    }
    Ok(acc as f32)
}

pub fn dot_q2_0_f32(raw_row: &[u8], x: &[f32]) -> Result<f32, String> {
    let k = x.len();
    if k % QK2_0 != 0 {
        return Err(format!("dot_q2_0_f32: len {k} not multiple of {QK2_0}"));
    }
    let nb = k / QK2_0;
    let expected = nb
        .checked_mul(BLOCK_Q2_0_BYTES)
        .ok_or_else(|| "Q2_0 byte size overflow".to_string())?;
    if raw_row.len() != expected {
        return Err(format!(
            "dot_q2_0_f32: raw len {} != expected {expected}",
            raw_row.len()
        ));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni verifies Cascade Lake AVX-512BW+F+FMA support and raw_row/x cover nb blocks.
        let v = unsafe { avx512::dot_q2_0_f32_avx512(raw_row.as_ptr(), x.as_ptr(), nb) };
        return Ok(v);
    }
    dot_q2_0_f32_scalar(raw_row, x)
}

pub fn dot_f32_slice(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err(format!("dot_f32_slice len {} != {}", a.len(), b.len()));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if ti_moe::isa::has_cascadelake_vnni() && a.len() >= 16 {
        // SAFETY: has_cascadelake_vnni verifies AVX-512F+FMA and a/b both cover a.len() f32s.
        return Ok(unsafe { avx512::dot_f32_avx512(a.as_ptr(), b.as_ptr(), a.len()) });
    }
    let mut acc = 0.0f64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        acc += (av as f64) * (bv as f64);
    }
    Ok(acc as f32)
}

pub fn dequantize_row_any(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let k = out.len();
    let expected = ty.nbytes(k).map_err(|e| e.to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "dequantize_row_any({ty:?}, k={k}): raw len {} != expected {expected}",
            raw.len()
        ));
    }
    match ty {
        GgmlType::F32 => {
            for i in 0..k {
                let b = [raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]];
                out[i] = f32::from_le_bytes(b);
            }
            Ok(())
        }
        GgmlType::F16 => {
            for i in 0..k {
                out[i] = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
            Ok(())
        }
        GgmlType::BF16 => {
            for i in 0..k {
                out[i] = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
            Ok(())
        }
        GgmlType::Q2_0 => dequantize_row_q2_0(raw, out),
        GgmlType::Q4_0 => {
            let nb = k / QK4_0;
            for bi in 0..nb {
                let blk = &raw[bi * 18..(bi + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let base = bi * QK4_0;
                for j in 0..16 {
                    let b = qs[j];
                    out[base + j] = d * (((b & 0x0f) as i32 - 8) as f32);
                    out[base + 16 + j] = d * (((b >> 4) as i32 - 8) as f32);
                }
            }
            Ok(())
        }
        GgmlType::Q8_0 => {
            let nb = k / QK8_0;
            for bi in 0..nb {
                let blk = &raw[bi * 34..(bi + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let base = bi * QK8_0;
                for j in 0..QK8_0 {
                    out[base + j] = d * (blk[2 + j] as i8 as f32);
                }
            }
            Ok(())
        }
        GgmlType::IQ4_NL => {
            let nb = k / QK4_NL;
            for bi in 0..nb {
                let blk = &raw[bi * 18..(bi + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let base = bi * QK4_NL;
                for j in 0..16 {
                    let b = qs[j];
                    out[base + j] = d * (KVALUES_IQ4NL[(b & 0x0f) as usize] as f32);
                    out[base + 16 + j] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
                }
            }
            Ok(())
        }
        GgmlType::IQ4_XS => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 136..(bi + 1) * 136];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                        | (((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * ((ls as i32) - 32) as f32;
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    let base = bi * QK_K + ib * 32;
                    for j in 0..16 {
                        out[base + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32);
                        out[base + 16 + j] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
                    }
                }
            }
            Ok(())
        }
        GgmlType::Q2_K => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * BLOCK_Q2_K_BYTES..(bi + 1) * BLOCK_Q2_K_BYTES];
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
                let dst = &mut out[bi * QK_K..(bi + 1) * QK_K];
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
        GgmlType::Q4_K => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 144..(bi + 1) * 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let (sc0, m0) = get_scale_min_k4(is, scales);
                    let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc0 as f32);
                    let min1 = dmin * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let min2 = dmin * (m1 as f32);
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    let base = bi * QK_K + chunk * 64;
                    for l in 0..32 {
                        out[base + l] = d1 * ((q[l] & 0x0f) as f32) - min1;
                        out[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
            Ok(())
        }
        GgmlType::Q5_K => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 176..(bi + 1) * 176];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let ql = &blk[48..176];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let u1 = 1u8 << (2 * chunk);
                    let u2 = 2u8 << (2 * chunk);
                    let (sc0, m0) = get_scale_min_k4(is, scales);
                    let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc0 as f32);
                    let min1 = dmin * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let min2 = dmin * (m1 as f32);
                    let q = &ql[chunk * 32..chunk * 32 + 32];
                    let base = bi * QK_K + chunk * 64;
                    for l in 0..32 {
                        let q_lo = (q[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q_hi = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[base + l] = d1 * (q_lo as f32) - min1;
                        out[base + 32 + l] = d2 * (q_hi as f32) - min2;
                    }
                }
            }
            Ok(())
        }
        GgmlType::Q6_K => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 210..(bi + 1) * 210];
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for half in 0..2 {
                    let ql = &ql_all[half * 64..half * 64 + 64];
                    let qh = &qh_all[half * 32..half * 32 + 32];
                    let sc = &sc_all[half * 8..half * 8 + 8];
                    let base = bi * QK_K + half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                        out[base + l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                        out[base + l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                        out[base + l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                        out[base + l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ1_S => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 50..(bi + 1) * 50];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let qh = &blk[34..50];
                let mut y = bi * QK_K;
                for ib in 0..8 {
                    let qh_ib = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
                    let dl = d * (2 * ((qh_ib >> 12) & 7) + 1) as f32;
                    let delta = if (qh_ib & 0x8000) != 0 {
                        -IQ1_DELTA
                    } else {
                        IQ1_DELTA
                    };
                    for l in 0..4 {
                        let idx = (qs[4 * ib + l] as usize)
                            | ((((qh_ib >> (3 * l)) & 7) as usize) << 8);
                        let grid = IQ1S_GRID[idx].to_le_bytes();
                        for j in 0..8 {
                            out[y + j] = dl * ((grid[j] as i8 as f32) + delta);
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ1_M => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 56..(bi + 1) * 56];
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
                let mut y = bi * QK_K;
                for ib in 0..8 {
                    let qs = &qs_all[ib * 4..ib * 4 + 4];
                    let qh = &qh_all[ib * 2..ib * 2 + 2];
                    let shift_base = 6 * (ib % 2);
                    let dl1 = d * (2 * ((sc[ib / 2] >> shift_base) & 0x7) + 1) as f32;
                    let dl2 = d * (2 * ((sc[ib / 2] >> (shift_base + 3)) & 0x7) + 1) as f32;
                    let idx = [
                        (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                        (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                        (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                        (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
                    ];
                    let delta = [
                        if (qh[0] & 0x08) != 0 { -IQ1_DELTA } else { IQ1_DELTA },
                        if (qh[0] & 0x80) != 0 { -IQ1_DELTA } else { IQ1_DELTA },
                        if (qh[1] & 0x08) != 0 { -IQ1_DELTA } else { IQ1_DELTA },
                        if (qh[1] & 0x80) != 0 { -IQ1_DELTA } else { IQ1_DELTA },
                    ];
                    for l in 0..4 {
                        let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                        let dl = if l < 2 { dl1 } else { dl2 };
                        let del = delta[l];
                        for j in 0..8 {
                            out[y + j] = dl * ((grid[j] as i8 as f32) + del);
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ2_XXS => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 66..(bi + 1) * 66];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let mut y = bi * QK_K;
                for ib32 in 0..8 {
                    let off = 2 + ib32 * 8;
                    let aux0 = u32::from_le_bytes([
                        blk[off],
                        blk[off + 1],
                        blk[off + 2],
                        blk[off + 3],
                    ]);
                    let aux1 = u32::from_le_bytes([
                        blk[off + 4],
                        blk[off + 5],
                        blk[off + 6],
                        blk[off + 7],
                    ]);
                    let aux8 = aux0.to_le_bytes();
                    let db = d * (0.5f32 + ((aux1 >> 28) as f32)) * 0.25f32;
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let s = if (signs & KMASK_IQ2XS[j]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            out[y + j] = db * (grid[j] as f32) * s;
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ2_XS => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 74..(bi + 1) * 74];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let scales = &blk[66..74];
                let mut y = bi * QK_K;
                for ib32 in 0..8 {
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
                            let s = if (signs & KMASK_IQ2XS[j]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            out[y + j] = dl * (grid[j] as f32) * s;
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ2_S => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 82..(bi + 1) * 82];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let signs = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                let mut y = bi * QK_K;
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5f32 + ((scales[ib32] & 0x0f) as f32)) * 0.25f32,
                        d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32,
                    ];
                    for l in 0..4 {
                        let idx = (qs[4 * ib32 + l] as usize)
                            | ((((qh[ib32] >> (2 * l)) & 3) as usize) << 8);
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let sbyte = signs[4 * ib32 + l];
                        let dl = db[l / 2];
                        for j in 0..8 {
                            let s = if (sbyte & KMASK_IQ2XS[j]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            out[y + j] = dl * (grid[j] as f32) * s;
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ3_S => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 110..(bi + 1) * 110];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                let mut y = bi * QK_K;
                for ib32 in 0..8 {
                    let s_nib = if (ib32 & 1) == 0 {
                        scales[ib32 / 2] & 0x0f
                    } else {
                        scales[ib32 / 2] >> 4
                    };
                    let db = d * (1 + 2 * (s_nib as i32)) as f32;
                    let qh_b = qh[ib32] as usize;
                    for l in 0..4 {
                        let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                        let idx2 =
                            (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sb = signs[4 * ib32 + l];
                        for j in 0..4 {
                            let s1 = if (sb & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (sb & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (g1[j] as f32) * s1;
                            out[y + j + 4] = db * (g2[j] as f32) * s2;
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ3_XXS => {
            let nb = k / QK_K;
            for bi in 0..nb {
                let blk = &raw[bi * 98..(bi + 1) * 98];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let aux = &blk[66..98];
                let mut y = bi * QK_K;
                for ib32 in 0..8 {
                    let aux32 = u32::from_le_bytes([
                        aux[ib32 * 4],
                        aux[ib32 * 4 + 1],
                        aux[ib32 * 4 + 2],
                        aux[ib32 * 4 + 3],
                    ]);
                    let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                    for l in 0..4 {
                        let g1 = IQ3XXS_GRID[qs[ib32 * 8 + l * 2] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[ib32 * 8 + l * 2 + 1] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        for j in 0..4 {
                            let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs & KMASK_IQ2XS[4 + j]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (g1[j] as f32) * s1;
                            out[y + 4 + j] = db * (g2[j] as f32) * s2;
                        }
                        y += 8;
                    }
                }
            }
            Ok(())
        }
        other => Err(format!("unsupported Inkling2 quant type {other:?}")),
    }
}

pub fn quant_dot_row_f32(ty: GgmlType, raw_row: &[u8], x: &[f32]) -> Result<f32, String> {
    if ty == GgmlType::Q2_0 {
        return dot_q2_0_f32(raw_row, x);
    }
    if ty == GgmlType::F32 {
        if raw_row.len() != x.len() * 4 {
            return Err("F32 row length mismatch".to_string());
        }
        let mut acc = 0.0f64;
        for (i, &xv) in x.iter().enumerate() {
            let w = f32::from_le_bytes([
                raw_row[i * 4],
                raw_row[i * 4 + 1],
                raw_row[i * 4 + 2],
                raw_row[i * 4 + 3],
            ]);
            acc += (w as f64) * (xv as f64);
        }
        return Ok(acc as f32);
    }
    const STACK_DEQ: usize = 4096;
    if x.len() <= STACK_DEQ {
        let mut stack_deq = [0.0f32; STACK_DEQ];
        let deq = &mut stack_deq[..x.len()];
        dequantize_row_any(ty, raw_row, deq)?;
        return dot_f32_slice(deq, x);
    }
    let mut deq = vec![0.0f32; x.len()];
    dequantize_row_any(ty, raw_row, &mut deq)?;
    dot_f32_slice(&deq, x)
}

#[inline(always)]
pub fn situ_activation_f32(gate: f32, up: f32, beta: f32, linear_beta: f32) -> f32 {
    let g = gate as f64;
    let u = up as f64;
    let b = beta as f64;
    let sig = 1.0f64 / (1.0f64 + (-g).exp());
    let act = b * (g / b).tanh() * sig;
    let u_cap = if linear_beta > 0.0 {
        let lb = linear_beta as f64;
        lb * (u / lb).tanh()
    } else {
        u
    };
    (act * u_cap) as f32
}

pub fn route_sigmoid_bias_inkling2(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
) -> Result<Vec<(usize, f32)>, String> {
    let n = logits.len();
    if n == 0 || top_k == 0 || top_k > n {
        return Err(format!("invalid router dims: n={n} top_k={top_k}"));
    }
    if let Some(b) = bias {
        if b.len() != n {
            return Err(format!("router bias len {} != n_expert {n}", b.len()));
        }
    }

    let mut probs = Vec::with_capacity(n);
    let mut scored = Vec::with_capacity(n);
    for e in 0..n {
        let p = 1.0f64 / (1.0f64 + (-(logits[e] as f64)).exp());
        let sel = if let Some(b) = bias {
            p + (b[e] as f64)
        } else {
            p
        };
        probs.push(p);
        scored.push((e, sel));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);

    let mut sum_w = 0.0f64;
    for &(e, _) in &scored {
        sum_w += probs[e];
    }
    let denom = sum_w + (norm_eps as f64);
    let scale = route_scale as f64;
    let mut out = Vec::with_capacity(top_k);
    for &(e, _) in &scored {
        let w = (probs[e] / denom) * scale;
        out.push((e, w as f32));
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct Inkling2ExpertBank {
    pub ggml_type_gate_up: GgmlType,
    pub ggml_type_down: GgmlType,
    pub n_expert: usize,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub gate_up_raw: Vec<u8>,
    pub down_raw: Vec<u8>,
    pub gate_up_row_bytes: usize,
    pub down_row_bytes: usize,
}

impl Inkling2ExpertBank {
    pub fn from_raw(
        ggml_type_gate_up: GgmlType,
        gate_up_raw: Vec<u8>,
        ggml_type_down: GgmlType,
        down_raw: Vec<u8>,
        n_expert: usize,
        n_embd: usize,
        n_ff_exp: usize,
    ) -> Result<Self, String> {
        let gate_up_row_bytes = ggml_type_gate_up
            .nbytes(n_embd)
            .map_err(|e| e.to_string())?;
        let down_row_bytes = ggml_type_down
            .nbytes(n_ff_exp)
            .map_err(|e| e.to_string())?;
        let exp_gu = n_expert
            .checked_mul(2 * n_ff_exp)
            .and_then(|v| v.checked_mul(gate_up_row_bytes))
            .ok_or("gate_up size overflow")?;
        let exp_dn = n_expert
            .checked_mul(n_embd)
            .and_then(|v| v.checked_mul(down_row_bytes))
            .ok_or("down size overflow")?;
        if gate_up_raw.len() != exp_gu {
            return Err(format!(
                "gate_up_raw len {} != expected {exp_gu}",
                gate_up_raw.len()
            ));
        }
        if down_raw.len() != exp_dn {
            return Err(format!(
                "down_raw len {} != expected {exp_dn}",
                down_raw.len()
            ));
        }
        Ok(Self {
            ggml_type_gate_up,
            ggml_type_down,
            n_expert,
            n_embd,
            n_ff_exp,
            gate_up_raw,
            down_raw,
            gate_up_row_bytes,
            down_row_bytes,
        })
    }

    pub fn eval_single_expert(
        &self,
        expert_id: usize,
        x: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        if expert_id >= self.n_expert {
            return Err(format!(
                "expert_id {expert_id} >= n_expert {}",
                self.n_expert
            ));
        }
        if x.len() != self.n_embd || out.len() != self.n_embd {
            return Err("expert eval dimension mismatch".to_string());
        }

        let gu_stride = 2 * self.n_ff_exp * self.gate_up_row_bytes;
        let gu_base = expert_id * gu_stride;
        let mut hidden = vec![0.0f32; self.n_ff_exp];
        for j in 0..self.n_ff_exp {
            let g_off = gu_base + j * self.gate_up_row_bytes;
            let u_off = gu_base + (self.n_ff_exp + j) * self.gate_up_row_bytes;
            let gate = quant_dot_row_f32(
                self.ggml_type_gate_up,
                &self.gate_up_raw[g_off..g_off + self.gate_up_row_bytes],
                x,
            )?;
            let up = quant_dot_row_f32(
                self.ggml_type_gate_up,
                &self.gate_up_raw[u_off..u_off + self.gate_up_row_bytes],
                x,
            )?;
            hidden[j] = situ_activation_f32(gate, up, situ_beta, situ_linear_beta);
        }

        let dn_stride = self.n_embd * self.down_row_bytes;
        let dn_base = expert_id * dn_stride;
        for r in 0..self.n_embd {
            let r_off = dn_base + r * self.down_row_bytes;
            out[r] = quant_dot_row_f32(
                self.ggml_type_down,
                &self.down_raw[r_off..r_off + self.down_row_bytes],
                &hidden,
            )?;
        }
        Ok(())
    }

    pub fn eval_routed_moe(
        &self,
        selected: &[(usize, f32)],
        x: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
        pool: Option<&PinnedWorkerPool>,
        out: &mut [f32],
    ) -> Result<(), String> {
        if x.len() != self.n_embd || out.len() != self.n_embd {
            return Err("routed MoE dimension mismatch".to_string());
        }
        let k = selected.len();
        if k == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let mut per_expert_out = vec![vec![0.0f32; self.n_embd]; k];
        if let Some(p) = pool {
            if p.n_threads() > 1 && k > 1 {
                struct Ctx<'a> {
                    bank: &'a Inkling2ExpertBank,
                    selected: &'a [(usize, f32)],
                    x: &'a [f32],
                    situ_beta: f32,
                    situ_linear_beta: f32,
                    outs_ptr: usize,
                    errs_ptr: usize,
                }
                let mut errs: Vec<Option<String>> = vec![None; k];
                let ctx = Ctx {
                    bank: self,
                    selected,
                    x,
                    situ_beta,
                    situ_linear_beta,
                    outs_ptr: per_expert_out.as_mut_ptr() as usize,
                    errs_ptr: errs.as_mut_ptr() as usize,
                };
                fn work(c: &Ctx<'_>, idx: usize) {
                    // SAFETY: idx in 0..k indexes a disjoint element in per_expert_out and errs owned by caller for the duration of parallel_for.
                    let dst = unsafe { &mut *(c.outs_ptr as *mut Vec<f32>).add(idx) };
                    // SAFETY: idx in 0..k indexes a disjoint Option<String> slot in errs owned by caller for the duration of parallel_for.
                    let err_slot = unsafe { &mut *(c.errs_ptr as *mut Option<String>).add(idx) };
                    let (eid, _) = c.selected[idx];
                    if let Err(e) = c.bank.eval_single_expert(
                        eid,
                        c.x,
                        c.situ_beta,
                        c.situ_linear_beta,
                        dst,
                    ) {
                        *err_slot = Some(e);
                    }
                }
                p.parallel_for(k, &ctx, work);
                for err in errs.into_iter().flatten() {
                    return Err(err);
                }
            } else {
                for (i, &(eid, _)) in selected.iter().enumerate() {
                    self.eval_single_expert(
                        eid,
                        x,
                        situ_beta,
                        situ_linear_beta,
                        &mut per_expert_out[i],
                    )?;
                }
            }
        } else {
            for (i, &(eid, _)) in selected.iter().enumerate() {
                self.eval_single_expert(
                    eid,
                    x,
                    situ_beta,
                    situ_linear_beta,
                    &mut per_expert_out[i],
                )?;
            }
        }

        for r in 0..self.n_embd {
            let mut acc = 0.0f64;
            for (i, &(_, w)) in selected.iter().enumerate() {
                acc += (w as f64) * (per_expert_out[i][r] as f64);
            }
            out[r] = acc as f32;
        }
        Ok(())
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512 {
    use core::arch::x86_64::*;

    use super::{f16_to_f32, BLOCK_Q2_0_BYTES, QK2_0};

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn q2_0_consts() -> (__m512i, __m512i, __m512i, __m512i, __m512i) {
        const IDX_LO: [u16; 32] = [
            0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12,
            12, 12, 12, 12, 12,
        ];
        const IDX_HI: [u16; 32] = [
            16, 16, 16, 16, 16, 16, 16, 16, 20, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24, 24,
            24, 24, 24, 28, 28, 28, 28, 28, 28, 28, 28,
        ];
        const SH: [u16; 32] = [
            0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14, 0, 2,
            4, 6, 8, 10, 12, 14,
        ];
        // SAFETY: Static 64-byte tables match 512-bit unaligned loads on AVX-512F/BW.
        unsafe {
            (
                _mm512_loadu_si512(IDX_LO.as_ptr() as *const __m512i),
                _mm512_loadu_si512(IDX_HI.as_ptr() as *const __m512i),
                _mm512_loadu_si512(SH.as_ptr() as *const __m512i),
                _mm512_set1_epi16(3),
                _mm512_set1_epi16(1),
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    // SAFETY: Caller ensures Cascade Lake AVX-512F/BW/VL and qs points to 16 readable bytes.
    unsafe fn unpack_q2_0_2x32_i16(
        qs: *const u8,
        idx_lo: __m512i,
        idx_hi: __m512i,
        sh: __m512i,
        m3: __m512i,
        one16: __m512i,
    ) -> (__m512i, __m512i) {
        // SAFETY: qs spans 16 readable bytes of a Q2_0 block.
        unsafe {
            let packed = _mm_loadu_si128(qs as *const __m128i);
            let q = _mm512_cvtepu16_epi64(packed);
            let lo32 = _mm512_sub_epi16(
                _mm512_and_si512(
                    _mm512_srlv_epi16(_mm512_permutexvar_epi16(idx_lo, q), sh),
                    m3,
                ),
                one16,
            );
            let hi32 = _mm512_sub_epi16(
                _mm512_and_si512(
                    _mm512_srlv_epi16(_mm512_permutexvar_epi16(idx_hi, q), sh),
                    m3,
                ),
                one16,
            );
            (lo32, hi32)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+F, raw covers nb*18 bytes, out covers nb*64 f32s.
    pub unsafe fn dequantize_row_q2_0_avx512(raw: *const u8, out: *mut f32, nb: usize) {
        // SAFETY: All pointer offsets lie within validated nb*18 and nb*64 bounds.
        unsafe {
            let (idx_lo, idx_hi, sh, m3, one16) = q2_0_consts();
            for bi in 0..nb {
                let blk = raw.add(bi * BLOCK_Q2_0_BYTES);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let vd = _mm512_set1_ps(d);
                let (lo32, hi32) =
                    unpack_q2_0_2x32_i16(blk.add(2), idx_lo, idx_hi, sh, m3, one16);
                let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(lo32)));
                let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                    _mm512_extracti64x4_epi64::<1>(lo32),
                ));
                let f2 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(hi32)));
                let f3 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                    _mm512_extracti64x4_epi64::<1>(hi32),
                ));
                let dst = out.add(bi * QK2_0);
                _mm512_storeu_ps(dst, _mm512_mul_ps(vd, f0));
                _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(vd, f1));
                _mm512_storeu_ps(dst.add(32), _mm512_mul_ps(vd, f2));
                _mm512_storeu_ps(dst.add(48), _mm512_mul_ps(vd, f3));
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
    // SAFETY: Caller guarantees Cascade Lake AVX-512BW+F+FMA, raw covers nb*18 bytes, x covers nb*64 f32s.
    pub unsafe fn dot_q2_0_f32_avx512(raw: *const u8, x: *const f32, nb: usize) -> f32 {
        // SAFETY: All pointer offsets lie within validated nb*18 and nb*64 bounds.
        unsafe {
            let (idx_lo, idx_hi, sh, m3, one16) = q2_0_consts();
            let mut acc = _mm512_setzero_pd();
            for bi in 0..nb {
                let blk = raw.add(bi * BLOCK_Q2_0_BYTES);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)])) as f64;
                let vd = _mm512_set1_pd(d);
                let (lo32, hi32) =
                    unpack_q2_0_2x32_i16(blk.add(2), idx_lo, idx_hi, sh, m3, one16);
                let c0 = _mm512_castsi512_si256(lo32);
                let c1 = _mm512_extracti64x4_epi64::<1>(lo32);
                let c2 = _mm512_castsi512_si256(hi32);
                let c3 = _mm512_extracti64x4_epi64::<1>(hi32);
                let xb = x.add(bi * QK2_0);
                let mut b0 = _mm512_setzero_pd();
                let mut b1 = _mm512_setzero_pd();
                b0 = _mm512_fmadd_pd(
                    _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(c0))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(xb)),
                    b0,
                );
                b1 = _mm512_fmadd_pd(
                    _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(c0))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(xb.add(8))),
                    b1,
                );
                b0 = _mm512_fmadd_pd(
                    _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(c1))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(xb.add(16))),
                    b0,
                );
                b1 = _mm512_fmadd_pd(
                    _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(c1))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(xb.add(24))),
                    b1,
                );
                b0 = _mm512_fmadd_pd(
                    _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(c2))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(xb.add(32))),
                    b0,
                );
                b1 = _mm512_fmadd_pd(
                    _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(c2))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(xb.add(40))),
                    b1,
                );
                b0 = _mm512_fmadd_pd(
                    _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(c3))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(xb.add(48))),
                    b0,
                );
                b1 = _mm512_fmadd_pd(
                    _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(c3))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(xb.add(56))),
                    b1,
                );
                acc = _mm512_fmadd_pd(vd, _mm512_add_pd(b0, b1), acc);
            }
            let mut lanes = [0.0f64; 8];
            _mm512_storeu_pd(lanes.as_mut_ptr(), acc);
            let mut sum = 0.0f64;
            for v in lanes {
                sum += v;
            }
            sum as f32
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
    // SAFETY: Caller guarantees Cascade Lake AVX-512F+FMA and a/b each cover n readable f32 elements.
    pub unsafe fn dot_f32_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
        // SAFETY: All pointer offsets lie within 0..n.
        unsafe {
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= n {
                acc0 = _mm512_fmadd_pd(
                    _mm512_cvtps_pd(_mm256_loadu_ps(a.add(i))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(b.add(i))),
                    acc0,
                );
                acc1 = _mm512_fmadd_pd(
                    _mm512_cvtps_pd(_mm256_loadu_ps(a.add(i + 8))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(b.add(i + 8))),
                    acc1,
                );
                i += 16;
            }
            if i + 8 <= n {
                acc0 = _mm512_fmadd_pd(
                    _mm512_cvtps_pd(_mm256_loadu_ps(a.add(i))),
                    _mm512_cvtps_pd(_mm256_loadu_ps(b.add(i))),
                    acc0,
                );
                i += 8;
            }
            let mut lanes = [0.0f64; 8];
            _mm512_storeu_pd(lanes.as_mut_ptr(), _mm512_add_pd(acc0, acc1));
            let mut sum = 0.0f64;
            for v in lanes {
                sum += v;
            }
            while i < n {
                sum += (*a.add(i) as f64) * (*b.add(i) as f64);
                i += 1;
            }
            sum as f32
        }
    }
}
