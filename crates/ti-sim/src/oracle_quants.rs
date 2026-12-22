use ti_format::gguf::GgmlType;
use ti_moe::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

pub const QK_K: usize = 256;
pub const QK2_0: usize = 64;
pub const QK4_0: usize = 32;
pub const QK4_NL: usize = 32;
pub const QK8_0: usize = 32;
pub const BLOCK_Q2_K_BYTES: usize = 84;
pub const BLOCK_Q3_K_BYTES: usize = 110;
pub const BLOCK_IQ1_S_BYTES: usize = 50;
pub const IQ1M_DELTA_F64: f64 = 0.125;
pub const IQ1S_DELTA_F64: f64 = 0.125;

pub fn oracle_f16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * 2.0f64.powi(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

pub fn oracle_bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
}

pub fn oracle_get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn independent_dequant_f32_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k_cols];
    for i in 0..k_cols {
        out[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()) as f64;
    }
    out
}

pub fn independent_dequant_f16_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k_cols];
    for i in 0..k_cols {
        out[i] = oracle_f16_to_f64(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
    out
}

pub fn independent_dequant_bf16_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k_cols];
    for i in 0..k_cols {
        out[i] = oracle_bf16_to_f64(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
    out
}

pub fn independent_dequant_q8_0_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k_cols];
    let nb = k_cols / QK8_0;
    for i in 0..nb {
        let blk = &raw[i * 34..(i + 1) * 34];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..QK8_0 {
            out[i * QK8_0 + j] = d * (blk[2 + j] as i8 as f64);
        }
    }
    out
}

pub fn independent_dequant_q4_0_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k_cols];
    let nb = k_cols / QK4_0;
    for i in 0..nb {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..16 {
            let b = blk[2 + j];
            out[i * QK4_0 + j] = d * (((b & 0x0F) as i32 - 8) as f64);
            out[i * QK4_0 + 16 + j] = d * (((b >> 4) as i32 - 8) as f64);
        }
    }
    out
}

pub fn independent_dequant_q2_0_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k_cols];
    let nb = k_cols / QK2_0;
    for i in 0..nb {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        for b in 0..16 {
            let byte = blk[2 + b];
            for k in 0..4 {
                let q = (((byte >> (2 * k)) & 3) as i32) - 1;
                out[i * QK2_0 + b * 4 + k] = d * (q as f64);
            }
        }
    }
    out
}

pub fn independent_dequant_iq4_nl_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k_cols];
    let nb = k_cols / QK4_NL;
    for i in 0..nb {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..16 {
            let b = blk[2 + j];
            out[i * QK4_NL + j] = d * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f64);
            out[i * QK4_NL + 16 + j] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f64);
        }
    }
    out
}

pub fn independent_dequant_iq4_xs_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 136..(i + 1) * 136];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) as u16)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * ((ls as i32) - 32) as f64;
            let q = &qs[ib * 16..(ib + 1) * 16];
            for j in 0..16 {
                out[i * QK_K + ib * 32 + j] =
                    dl * (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f64);
                out[i * QK_K + ib * 32 + 16 + j] =
                    dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f64);
            }
        }
    }
    out
}

pub const QK_MXFP4: usize = 32;

const ORACLE_MXFP4_E2M1: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub fn independent_dequant_mxfp4_f64(raw: &[u8], nb_k: usize) -> Vec<f64> {
    let n_blks = nb_k * (QK_K / QK_MXFP4);
    let mut out = vec![0.0f64; n_blks * QK_MXFP4];
    for b in 0..n_blks {
        let blk = &raw[b * 17..(b + 1) * 17];
        let e = blk[0] as i32;
        let scale = 2.0f64.powi(e - 127);
        let base = b * QK_MXFP4;
        for j in 0..16 {
            let byte = blk[1 + j];
            out[base + j] = scale * ORACLE_MXFP4_E2M1[(byte & 0x0F) as usize];
            out[base + 16 + j] = scale * ORACLE_MXFP4_E2M1[(byte >> 4) as usize];
        }
    }
    out
}

pub fn independent_dequant_iq3_s_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 110..(i + 1) * 110];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let s_nib = if (ib32 & 1) == 0 {
                scales[ib32 / 2] & 0x0F
            } else {
                scales[ib32 / 2] >> 4
            };
            let db = d * (1 + 2 * (s_nib as i32)) as f64;
            let qh_b = qh[ib32] as usize;
            for l in 0..4 {
                let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sb = signs[4 * ib32 + l];
                for j in 0..4 {
                    let s1 = if (sb & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    let s2 = if (sb & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (g1[j] as f64) * s1;
                    out[y + j + 4] = db * (g2[j] as f64) * s2;
                }
                y += 8;
            }
        }
    }
    out
}

pub fn independent_dequant_iq3_xxs_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 98..(i + 1) * 98];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let aux = &blk[66..98];
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes([
                aux[ib32 * 4],
                aux[ib32 * 4 + 1],
                aux[ib32 * 4 + 2],
                aux[ib32 * 4 + 3],
            ]);
            let db = d * (0.5 + ((aux32 >> 28) as f64)) * 0.5;
            for l in 0..4 {
                let g1 = IQ3XXS_GRID[qs[ib32 * 8 + l * 2] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[ib32 * 8 + l * 2 + 1] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (g1[j] as f64) * s1;
                    let s2 = if (signs & KMASK_IQ2XS[4 + j]) != 0 { -1.0 } else { 1.0 };
                    out[y + 4 + j] = db * (g2[j] as f64) * s2;
                }
                y += 8;
            }
        }
    }
    out
}

pub fn independent_dequant_iq2_s_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 82..(i + 1) * 82];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let sc = scales[ib32];
            let db0 = d * (0.5 + ((sc & 0x0F) as f64)) * 0.25;
            let db1 = d * (0.5 + ((sc >> 4) as f64)) * 0.25;
            for l in 0..4 {
                let idx = (qs[ib32 * 4 + l] as usize)
                    | ((((qh[ib32] >> (2 * l)) & 3) as usize) << 8);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sgn = signs[ib32 * 4 + l];
                let db = if l < 2 { db0 } else { db1 };
                for j in 0..8 {
                    let s = if (sgn & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (grid[j] as f64) * s;
                }
                y += 8;
            }
        }
    }
    out
}

pub fn independent_dequant_iq2_xs_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 74..(i + 1) * 74];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs_bytes = &blk[2..66];
        let scales = &blk[66..74];
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let sc = scales[ib32];
            let db0 = d * (0.5 + ((sc & 0x0F) as f64)) * 0.25;
            let db1 = d * (0.5 + ((sc >> 4) as f64)) * 0.25;
            for l in 0..4 {
                let q = u16::from_le_bytes([
                    qs_bytes[ib32 * 8 + l * 2],
                    qs_bytes[ib32 * 8 + l * 2 + 1],
                ]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let db = if l < 2 { db0 } else { db1 };
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (grid[j] as f64) * s;
                }
                y += 8;
            }
        }
    }
    out
}

pub fn independent_dequant_iq2_xxs_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 66..(i + 1) * 66];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let aux1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let aux8 = aux0.to_le_bytes();
            let db = d * (0.5 + ((aux1 >> 28) as f64)) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (grid[j] as f64) * s;
                }
                y += 8;
            }
        }
    }
    out
}

pub fn independent_dequant_iq1_m_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 56..(i + 1) * 56];
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let scale_u16 = (sc[0] >> 12)
            | ((sc[1] >> 8) & 0x00F0)
            | ((sc[2] >> 4) & 0x0F00)
            | (sc[3] & 0xF000);
        let d = oracle_f16_to_f64(scale_u16);
        let mut y = i * QK_K;
        for ib in 0..8 {
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            let qh = &qh_all[ib * 2..ib * 2 + 2];
            let shift_base = 6 * (ib % 2);
            let dl1 = d * (2 * ((sc[ib / 2] >> shift_base) & 0x7) + 1) as f64;
            let dl2 = d * (2 * ((sc[ib / 2] >> (shift_base + 3)) & 0x7) + 1) as f64;
            let idx = [
                (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if (qh[0] & 0x08) != 0 { -IQ1M_DELTA_F64 } else { IQ1M_DELTA_F64 },
                if (qh[0] & 0x80) != 0 { -IQ1M_DELTA_F64 } else { IQ1M_DELTA_F64 },
                if (qh[1] & 0x08) != 0 { -IQ1M_DELTA_F64 } else { IQ1M_DELTA_F64 },
                if (qh[1] & 0x80) != 0 { -IQ1M_DELTA_F64 } else { IQ1M_DELTA_F64 },
            ];
            for l in 0..4 {
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                let dl = if l < 2 { dl1 } else { dl2 };
                for j in 0..8 {
                    out[y + j] = dl * ((grid[j] as i8 as f64) + delta[l]);
                }
                y += 8;
            }
        }
    }
    out
}

pub fn independent_dequant_iq1_s_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * BLOCK_IQ1_S_BYTES..(i + 1) * BLOCK_IQ1_S_BYTES];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs_all = &blk[2..34];
        let qh_all = &blk[34..50];
        let mut y = i * QK_K;
        for ib in 0..8 {
            let qh = u16::from_le_bytes([qh_all[ib * 2], qh_all[ib * 2 + 1]]);
            let dl = d * ((2 * ((qh >> 12) & 7) + 1) as f64);
            let delta = if (qh & 0x8000) != 0 {
                -IQ1S_DELTA_F64
            } else {
                IQ1S_DELTA_F64
            };
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            for l in 0..4 {
                let idx = (qs[l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    out[y + j] = dl * ((grid[j] as i8 as f64) + delta);
                }
                y += 8;
            }
        }
    }
    out
}

pub fn independent_dequant_q3_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for b in 0..nb {
        let blk = &raw[b * BLOCK_Q3_K_BYTES..(b + 1) * BLOCK_Q3_K_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc_raw = &blk[96..108];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[108], blk[109]]));
        let mut scales = [0i32; 16];
        for j in 0..4 {
            scales[j] = (((sc_raw[j] & 0x0F) | ((sc_raw[8 + j] & 0x03) << 4)) as i32) - 32;
            scales[4 + j] =
                (((sc_raw[4 + j] & 0x0F) | (((sc_raw[8 + j] >> 2) & 0x03) << 4)) as i32) - 32;
            scales[8 + j] =
                ((((sc_raw[j] >> 4) & 0x0F) | (((sc_raw[8 + j] >> 4) & 0x03) << 4)) as i32) - 32;
            scales[12 + j] =
                ((((sc_raw[4 + j] >> 4) & 0x0F) | (((sc_raw[8 + j] >> 6) & 0x03) << 4)) as i32)
                    - 32;
        }
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let m = 1u8 << (half * 4 + j);
                let dl0 = d * (scales[is] as f64);
                is += 1;
                for l in 0..16 {
                    let qv = (((q[l] >> shift) & 3) as i32)
                        - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dst[y_off + l] = dl0 * (qv as f64);
                }
                y_off += 16;
                let dl1 = d * (scales[is] as f64);
                is += 1;
                for l in 0..16 {
                    let qv = (((q[16 + l] >> shift) & 3) as i32)
                        - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    dst[y_off + l] = dl1 * (qv as f64);
                }
                y_off += 16;
            }
        }
    }
    out
}

pub fn independent_dequant_q2_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for b in 0..nb {
        let blk = &raw[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = oracle_f16_to_f64(u16::from_le_bytes([blk[82], blk[83]]));
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f64);
                let ml0 = dmin * ((sc0 >> 4) as f64);
                for l in 0..16 {
                    dst[y_off + l] = dl0 * (((q[l] >> shift) & 3) as f64) - ml0;
                }
                y_off += 16;
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f64);
                let ml1 = dmin * ((sc1 >> 4) as f64);
                for l in 0..16 {
                    dst[y_off + l] = dl1 * (((q[16 + l] >> shift) & 3) as f64) - ml1;
                }
                y_off += 16;
            }
        }
    }
    out
}

pub fn independent_dequant_q4_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 144..(i + 1) * 144];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = oracle_f16_to_f64(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc0, m0) = oracle_get_scale_min_k4(is, scales);
            let (sc1, m1) = oracle_get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc0 as f64);
            let min1 = dmin * (m0 as f64);
            let d2 = d * (sc1 as f64);
            let min2 = dmin * (m1 as f64);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let base = i * QK_K + chunk * 64;
            for l in 0..32 {
                out[base + l] = d1 * ((q[l] & 0x0F) as f64) - min1;
                out[base + 32 + l] = d2 * ((q[l] >> 4) as f64) - min2;
            }
        }
    }
    out
}

pub fn independent_dequant_q5_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 176..(i + 1) * 176];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = oracle_f16_to_f64(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let ql = &blk[48..176];
        for chunk in 0..4 {
            let is = chunk * 2;
            let u1 = 1u8 << (2 * chunk);
            let u2 = 2u8 << (2 * chunk);
            let (sc0, m0) = oracle_get_scale_min_k4(is, scales);
            let (sc1, m1) = oracle_get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc0 as f64);
            let min1 = dmin * (m0 as f64);
            let d2 = d * (sc1 as f64);
            let min2 = dmin * (m1 as f64);
            let q = &ql[chunk * 32..chunk * 32 + 32];
            let base = i * QK_K + chunk * 64;
            for l in 0..32 {
                let q_lo = (q[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q_hi = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[base + l] = d1 * (q_lo as f64) - min1;
                out[base + 32 + l] = d2 * (q_hi as f64) - min2;
            }
        }
    }
    out
}

pub fn independent_dequant_q6_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 210..(i + 1) * 210];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql = &ql_all[half * 64..half * 64 + 64];
            let qh = &qh_all[half * 32..half * 32 + 32];
            let sc = &sc_all[half * 8..half * 8 + 8];
            let base = i * QK_K + half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                out[base + l] = d * (sc[is] as i8 as f64) * (q1 as f64);
                out[base + l + 32] = d * (sc[is + 2] as i8 as f64) * (q2 as f64);
                out[base + l + 64] = d * (sc[is + 4] as i8 as f64) * (q3 as f64);
                out[base + l + 96] = d * (sc[is + 6] as i8 as f64) * (q4 as f64);
            }
        }
    }
    out
}

pub fn independent_dequant_f64(ty: GgmlType, raw: &[u8], k_cols: usize) -> Vec<f64> {
    match ty {
        GgmlType::F32 => independent_dequant_f32_f64(raw, k_cols),
        GgmlType::F16 => independent_dequant_f16_f64(raw, k_cols),
        GgmlType::BF16 => independent_dequant_bf16_f64(raw, k_cols),
        GgmlType::Q8_0 => independent_dequant_q8_0_f64(raw, k_cols),
        GgmlType::Q4_0 => independent_dequant_q4_0_f64(raw, k_cols),
        GgmlType::Q2_0 => independent_dequant_q2_0_f64(raw, k_cols),
        GgmlType::IQ4_NL => independent_dequant_iq4_nl_f64(raw, k_cols),
        GgmlType::IQ4_XS => independent_dequant_iq4_xs_f64(raw, k_cols / QK_K),
        GgmlType::IQ3_S => independent_dequant_iq3_s_f64(raw, k_cols / QK_K),
        GgmlType::MXFP4 => independent_dequant_mxfp4_f64(raw, k_cols / QK_K),
        GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(raw, k_cols / QK_K),
        GgmlType::IQ2_S => independent_dequant_iq2_s_f64(raw, k_cols / QK_K),
        GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(raw, k_cols / QK_K),
        GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(raw, k_cols / QK_K),
        GgmlType::IQ1_M => independent_dequant_iq1_m_f64(raw, k_cols / QK_K),
        GgmlType::IQ1_S => independent_dequant_iq1_s_f64(raw, k_cols / QK_K),
        GgmlType::Q2_K => independent_dequant_q2_k_f64(raw, k_cols / QK_K),
        GgmlType::Q3_K => independent_dequant_q3_k_f64(raw, k_cols / QK_K),
        GgmlType::Q4_K => independent_dequant_q4_k_f64(raw, k_cols / QK_K),
        GgmlType::Q5_K => independent_dequant_q5_k_f64(raw, k_cols / QK_K),
        GgmlType::Q6_K => independent_dequant_q6_k_f64(raw, k_cols / QK_K),
        other => panic!("unsupported quant {other:?}"),
    }
}
