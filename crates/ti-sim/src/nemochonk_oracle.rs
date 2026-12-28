use ti_format::gguf::GgmlType;
use ti_nemochonk::config::{NemoChonkRuntimeConfig, NEMOCHONK_RELU2_TANH_CLAMP};
use ti_nemochonk::quants::{
    dequantize_row_any, matvec_row_major_any, relu2_tanh_clamp_f32, BLOCK_MXFP4_BYTES,
    BLOCK_Q4_K_BYTES, QK_K, QK_MXFP4,
};
use ti_nemochonk::repack_r4::{
    build_relu2_sparse_masks_f32, col_major_bf16_bytes, col_major_mxfp4_bytes,
    col_major_q4_k_bytes, col_major_q8_0_bytes, dequantize_col_major_bf16_to_f32,
    dequantize_col_major_mxfp4_to_f32, dequantize_col_major_q4_k_to_f32,
    dequantize_col_major_q8_0_to_f32, moe_mid_sparse_alias_layout, repack_bf16_to_col_major_into,
    repack_mxfp4_wdown_to_col_major_into, repack_q4_k_to_col_major_into,
    repack_q8_0_to_col_major_into, sparse_matmul_mxfp4_raw_wdown_batch,
    sparse_matmul_mxfp4_raw_wdown_into, unrepack_col_major_bf16_into,
    unrepack_col_major_mxfp4_wdown_into, unrepack_col_major_q4_k_into,
    unrepack_col_major_q8_0_into, ColMajorBF16, ColMajorMxfp4WDown, ColMajorQ4_K, ColMajorQ8_0,
    MOE_MID_SPARSE_MASK_ALIGN_BYTES,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};

pub const SUITE: &str = "nemochonk_oracle";

pub const ORACLE_MXFP4_E2M1: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub const ORACLE_Q8_0_BLOCK_ELEMS: usize = 32;
pub const ORACLE_Q8_0_BLOCK_BYTES: usize = 34;

#[inline]
fn fold_digest(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

#[inline]
pub fn oracle_pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((exp + 1023) as u64) << 52)
}

#[inline]
pub fn oracle_f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * oracle_pow2_f64(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (frac as f64) * oracle_pow2_f64(-10)) * oracle_pow2_f64(exp - 15)
    }
}

#[inline]
pub fn oracle_f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let unbiased = exp - 127;
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32;
        let sub = (mant >> (shift + 13)) as u16;
        return sign | sub;
    }
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let round = (frac + 0x0000_0FFF + ((frac >> 13) & 1)) >> 13;
    if round >= 0x400 {
        sign | (((unbiased + 16) as u16) << 10)
    } else {
        sign | h_exp | (round as u16)
    }
}

#[inline]
pub fn oracle_f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let bias = 0x0000_7FFFu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(bias) >> 16) as u16
}

#[inline]
pub fn oracle_bf16_bits_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
}

#[inline]
pub fn oracle_e8m0_scale_f64(e: u8) -> f64 {
    if e == 0 {
        oracle_pow2_f64(-127)
    } else {
        oracle_pow2_f64((e as i32) - 127)
    }
}

#[inline]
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

#[inline]
pub fn oracle_relu2_tanh16_f64(x: f64, clamp: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if clamp > 0.0 {
        let c = clamp * (x / clamp).tanh();
        c * c
    } else {
        x * x
    }
}

#[inline]
pub fn rel_l2_f32_vs_f64(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = (g as f64) - w;
        diff_sq += d * d;
        ref_sq += w * w;
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

pub fn oracle_make_mxfp4_raw(
    rng: &mut SimRng,
    out_dim: usize,
    inter_dim: usize,
) -> Vec<u8> {
    assert_eq!(inter_dim % QK_MXFP4, 0);
    let nb = inter_dim / QK_MXFP4;
    let mut raw = vec![0u8; out_dim * nb * BLOCK_MXFP4_BYTES];
    for r in 0..out_dim {
        for b in 0..nb {
            let off = (r * nb + b) * BLOCK_MXFP4_BYTES;
            raw[off] = 121u8.wrapping_add((rng.next_u32() % 9) as u8);
            rng.fill_bytes(&mut raw[off + 1..off + BLOCK_MXFP4_BYTES]);
        }
    }
    raw
}

pub fn oracle_make_q8_0_raw(
    rng: &mut SimRng,
    out_dim: usize,
    inter_dim: usize,
) -> Vec<u8> {
    assert_eq!(inter_dim % ORACLE_Q8_0_BLOCK_ELEMS, 0);
    let nb = inter_dim / ORACLE_Q8_0_BLOCK_ELEMS;
    let mut raw = vec![0u8; out_dim * nb * ORACLE_Q8_0_BLOCK_BYTES];
    for r in 0..out_dim {
        for b in 0..nb {
            let off = (r * nb + b) * ORACLE_Q8_0_BLOCK_BYTES;
            let mag = 0.004f32 + 0.012f32 * rng.next_f32();
            let d_bits = oracle_f32_to_f16_bits(if rng.chance(1, 2) { mag } else { -mag });
            raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            rng.fill_bytes(&mut raw[off + 2..off + ORACLE_Q8_0_BLOCK_BYTES]);
        }
    }
    raw
}

pub fn oracle_make_q4_k_raw(
    rng: &mut SimRng,
    out_dim: usize,
    inter_dim: usize,
) -> Vec<u8> {
    assert_eq!(inter_dim % QK_K, 0);
    let nb = inter_dim / QK_K;
    let mut raw = vec![0u8; out_dim * nb * BLOCK_Q4_K_BYTES];
    for r in 0..out_dim {
        for b in 0..nb {
            let off = (r * nb + b) * BLOCK_Q4_K_BYTES;
            let d_val = 0.0006f32 + 0.0012f32 * rng.next_f32();
            let dm_val = d_val * (3.5f32 + 2.5f32 * rng.next_f32());
            raw[off..off + 2].copy_from_slice(&oracle_f32_to_f16_bits(d_val).to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&oracle_f32_to_f16_bits(dm_val).to_le_bytes());
            rng.fill_bytes(&mut raw[off + 4..off + BLOCK_Q4_K_BYTES]);
        }
    }
    raw
}

pub fn oracle_make_bf16_raw(
    rng: &mut SimRng,
    out_dim: usize,
    inter_dim: usize,
) -> Vec<u8> {
    let mut raw = Vec::with_capacity(out_dim * inter_dim * 2);
    for _ in 0..(out_dim * inter_dim) {
        let bits = oracle_f32_to_bf16_bits(rng.signed_f32(0.5));
        raw.extend_from_slice(&bits.to_le_bytes());
    }
    raw
}

pub fn oracle_dequant_mxfp4_matrix_f64(
    raw: &[u8],
    out_dim: usize,
    inter_dim: usize,
) -> Vec<f64> {
    assert_eq!(inter_dim % QK_MXFP4, 0);
    let nb = inter_dim / QK_MXFP4;
    let row_bytes = nb * BLOCK_MXFP4_BYTES;
    assert_eq!(raw.len(), out_dim * row_bytes);
    let mut out = vec![0.0f64; out_dim * inter_dim];
    for r in 0..out_dim {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..nb {
            let blk = &row[b * BLOCK_MXFP4_BYTES..(b + 1) * BLOCK_MXFP4_BYTES];
            let scale = oracle_e8m0_scale_f64(blk[0]);
            let dst = &mut out[r * inter_dim + b * QK_MXFP4..r * inter_dim + (b + 1) * QK_MXFP4];
            for j in 0..16 {
                let byte = blk[1 + j];
                dst[j] = scale * ORACLE_MXFP4_E2M1[(byte & 0x0F) as usize];
                dst[16 + j] = scale * ORACLE_MXFP4_E2M1[(byte >> 4) as usize];
            }
        }
    }
    out
}

pub fn oracle_dequant_q8_0_matrix_f64(
    raw: &[u8],
    out_dim: usize,
    inter_dim: usize,
) -> Vec<f64> {
    assert_eq!(inter_dim % ORACLE_Q8_0_BLOCK_ELEMS, 0);
    let nb = inter_dim / ORACLE_Q8_0_BLOCK_ELEMS;
    let row_bytes = nb * ORACLE_Q8_0_BLOCK_BYTES;
    assert_eq!(raw.len(), out_dim * row_bytes);
    let mut out = vec![0.0f64; out_dim * inter_dim];
    for r in 0..out_dim {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..nb {
            let blk = &row[b * ORACLE_Q8_0_BLOCK_BYTES..(b + 1) * ORACLE_Q8_0_BLOCK_BYTES];
            let d = oracle_f16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            let dst = &mut out[r * inter_dim + b * ORACLE_Q8_0_BLOCK_ELEMS
                ..r * inter_dim + (b + 1) * ORACLE_Q8_0_BLOCK_ELEMS];
            for j in 0..ORACLE_Q8_0_BLOCK_ELEMS {
                dst[j] = d * ((blk[2 + j] as i8) as f64);
            }
        }
    }
    out
}

pub fn oracle_dequant_q4_k_matrix_f64(
    raw: &[u8],
    out_dim: usize,
    inter_dim: usize,
) -> Vec<f64> {
    assert_eq!(inter_dim % QK_K, 0);
    let nb = inter_dim / QK_K;
    let row_bytes = nb * BLOCK_Q4_K_BYTES;
    assert_eq!(raw.len(), out_dim * row_bytes);
    let mut out = vec![0.0f64; out_dim * inter_dim];
    for r in 0..out_dim {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..nb {
            let blk = &row[b * BLOCK_Q4_K_BYTES..(b + 1) * BLOCK_Q4_K_BYTES];
            let d = oracle_f16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = oracle_f16_bits_to_f64(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            let dst = &mut out[r * inter_dim + b * QK_K..r * inter_dim + (b + 1) * QK_K];
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc0, m0) = oracle_get_scale_min_k4(is, scales);
                let (sc1, m1) = oracle_get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc0 as f64);
                let min1 = dmin * (m0 as f64);
                let d2 = d * (sc1 as f64);
                let min2 = dmin * (m1 as f64);
                for l in 0..32 {
                    let q = qs[chunk * 32 + l];
                    dst[chunk * 64 + l] = d1 * ((q & 0x0F) as f64) - min1;
                    dst[chunk * 64 + 32 + l] = d2 * ((q >> 4) as f64) - min2;
                }
            }
        }
    }
    out
}

pub fn oracle_dequant_bf16_matrix_f64(
    raw: &[u8],
    out_dim: usize,
    inter_dim: usize,
) -> Vec<f64> {
    assert_eq!(raw.len(), out_dim * inter_dim * 2);
    let mut out = vec![0.0f64; out_dim * inter_dim];
    for i in 0..(out_dim * inter_dim) {
        out[i] = oracle_bf16_bits_to_f64(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
    out
}

pub fn oracle_dequant_col_mxfp4_f64(
    col_bytes: &[u8],
    out_dim: usize,
    inter_dim: usize,
) -> Vec<f64> {
    assert_eq!(inter_dim % QK_MXFP4, 0);
    let nb_cols = inter_dim / QK_MXFP4;
    let col_nb = (out_dim / QK_MXFP4) * 16 + (out_dim % QK_MXFP4).div_ceil(2);
    let group_bytes = out_dim + QK_MXFP4 * col_nb;
    assert_eq!(col_bytes.len(), nb_cols * group_bytes);
    let n_full_r32 = out_dim / QK_MXFP4;
    let full_rows = n_full_r32 * QK_MXFP4;
    let mut out = vec![0.0f64; out_dim * inter_dim];
    for bg in 0..nb_cols {
        let g = &col_bytes[bg * group_bytes..(bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at(out_dim);
        for c in 0..QK_MXFP4 {
            let col = &cols_data[c * col_nb..(c + 1) * col_nb];
            let k = bg * QK_MXFP4 + c;
            for r_blk in 0..n_full_r32 {
                let r_base = r_blk * QK_MXFP4;
                let chunk_off = r_blk * 16;
                for i in 0..16 {
                    let b = col[chunk_off + i];
                    let r0 = r_base + i;
                    let r1 = r_base + 16 + i;
                    out[r0 * inter_dim + k] =
                        oracle_e8m0_scale_f64(scales[r0]) * ORACLE_MXFP4_E2M1[(b & 0x0F) as usize];
                    out[r1 * inter_dim + k] =
                        oracle_e8m0_scale_f64(scales[r1]) * ORACLE_MXFP4_E2M1[(b >> 4) as usize];
                }
            }
            let tail_off = n_full_r32 * 16;
            let rem = out_dim - full_rows;
            let n_pairs = rem.div_ceil(2);
            for pair in 0..n_pairs {
                let b = col[tail_off + pair];
                let r0 = full_rows + pair * 2;
                out[r0 * inter_dim + k] =
                    oracle_e8m0_scale_f64(scales[r0]) * ORACLE_MXFP4_E2M1[(b & 0x0F) as usize];
                if r0 + 1 < out_dim {
                    let r1 = r0 + 1;
                    out[r1 * inter_dim + k] =
                        oracle_e8m0_scale_f64(scales[r1]) * ORACLE_MXFP4_E2M1[(b >> 4) as usize];
                }
            }
        }
    }
    out
}

pub fn oracle_dequant_col_q8_0_f64(
    col_bytes: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f64> {
    assert_eq!(in_dim % ORACLE_Q8_0_BLOCK_ELEMS, 0);
    let nb_cols = in_dim / ORACLE_Q8_0_BLOCK_ELEMS;
    let group_bytes = out_dim * ORACLE_Q8_0_BLOCK_BYTES;
    let scale_bytes = out_dim * 2;
    assert_eq!(col_bytes.len(), nb_cols * group_bytes);
    let mut out = vec![0.0f64; out_dim * in_dim];
    for bg in 0..nb_cols {
        let g = &col_bytes[bg * group_bytes..(bg + 1) * group_bytes];
        let (scales, cols_data) = g.split_at(scale_bytes);
        let k_base = bg * ORACLE_Q8_0_BLOCK_ELEMS;
        for r in 0..out_dim {
            let d = oracle_f16_bits_to_f64(u16::from_le_bytes([scales[r * 2], scales[r * 2 + 1]]));
            for c in 0..ORACLE_Q8_0_BLOCK_ELEMS {
                out[r * in_dim + k_base + c] = d * ((cols_data[c * out_dim + r] as i8) as f64);
            }
        }
    }
    out
}

pub fn oracle_dequant_col_q4_k_f64(
    col_bytes: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f64> {
    assert_eq!(in_dim % QK_K, 0);
    let nsb = in_dim / QK_K;
    let col_nb = (out_dim / 32) * 16 + (out_dim % 32).div_ceil(2);
    let hdr_bytes = out_dim * 16;
    let sb_bytes = hdr_bytes + QK_K * col_nb;
    assert_eq!(col_bytes.len(), nsb * sb_bytes);
    let sc0_off = out_dim * 4;
    let sc1_off = out_dim * 8;
    let sc2_off = out_dim * 12;
    let n_full_r32 = out_dim / 32;
    let full_rows = n_full_r32 * 32;
    let mut out = vec![0.0f64; out_dim * in_dim];
    for sb in 0..nsb {
        let g = &col_bytes[sb * sb_bytes..(sb + 1) * sb_bytes];
        let (hdr, cols_data) = g.split_at(hdr_bytes);
        let k_base = sb * QK_K;
        for r in 0..out_dim {
            let d = oracle_f16_bits_to_f64(u16::from_le_bytes([hdr[r * 4], hdr[r * 4 + 1]]));
            let dmin = oracle_f16_bits_to_f64(u16::from_le_bytes([hdr[r * 4 + 2], hdr[r * 4 + 3]]));
            let mut sc_bytes = [0u8; 12];
            sc_bytes[0..4].copy_from_slice(&hdr[sc0_off + r * 4..sc0_off + r * 4 + 4]);
            sc_bytes[4..8].copy_from_slice(&hdr[sc1_off + r * 4..sc1_off + r * 4 + 4]);
            sc_bytes[8..12].copy_from_slice(&hdr[sc2_off + r * 4..sc2_off + r * 4 + 4]);
            let (byte_off, is_hi) = if r < full_rows {
                let r_blk = r / 32;
                let r_in = r % 32;
                (r_blk * 16 + (r_in & 15), r_in >= 16)
            } else {
                let rem_i = r - full_rows;
                (n_full_r32 * 16 + (rem_i / 2), (rem_i & 1) != 0)
            };
            for j in 0..8 {
                let (sc_j, mn_j) = oracle_get_scale_min_k4(j, &sc_bytes);
                let dl = d * (sc_j as f64);
                let ml = dmin * (mn_j as f64);
                for l in 0..32 {
                    let c = j * 32 + l;
                    let p = cols_data[c * col_nb + byte_off];
                    let q = if is_hi { p >> 4 } else { p & 0x0F };
                    out[r * in_dim + k_base + c] = dl * (q as f64) - ml;
                }
            }
        }
    }
    out
}

pub fn oracle_dequant_col_bf16_f64(
    col_bytes: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f64> {
    assert_eq!(col_bytes.len(), out_dim * in_dim * 2);
    let stride = out_dim * 2;
    let mut out = vec![0.0f64; out_dim * in_dim];
    for k in 0..in_dim {
        let col = &col_bytes[k * stride..(k + 1) * stride];
        for r in 0..out_dim {
            let h = u16::from_le_bytes([col[r * 2], col[r * 2 + 1]]);
            out[r * in_dim + k] = oracle_bf16_bits_to_f64(h);
        }
    }
    out
}

pub fn oracle_build_sparse_activations(
    rng: &mut SimRng,
    m: usize,
    inter_dim: usize,
    zero_pct: u32,
) -> (Vec<f32>, Vec<u32>, Vec<u32>, Vec<f64>) {
    assert_eq!(inter_dim % 32, 0);
    let nb = inter_dim / 32;
    let mut x = vec![0.0f32; m * inter_dim];
    let mut masks = vec![0u32; m * nb];
    let mut union_mask = vec![0u32; nb];
    let mut sum_sub = vec![0.0f64; m * nb];
    for mi in 0..m {
        for bg in 0..nb {
            let mut bm = 0u32;
            let mut s = 0.0f64;
            for lane in 0..32 {
                let idx = mi * inter_dim + bg * 32 + lane;
                let pre = if zero_pct == 0 {
                    0.25f32 + rng.next_f32() * 2.2f32
                } else if zero_pct >= 100 {
                    -(0.1f32 + rng.next_f32() * 2.0f32)
                } else if (rng.next_u32() % 100) < zero_pct {
                    -(0.05f32 + rng.next_f32() * 2.0f32)
                } else {
                    0.20f32 + rng.next_f32() * 2.5f32
                };
                let act = if cfg!(miri) {
                    if pre <= 0.0 {
                        0.0f32
                    } else {
                        (pre * pre).min(NEMOCHONK_RELU2_TANH_CLAMP)
                    }
                } else {
                    relu2_tanh_clamp_f32(pre, NEMOCHONK_RELU2_TANH_CLAMP)
                };
                x[idx] = act;
                if act != 0.0 {
                    bm |= 1u32 << lane;
                }
                s += act as f64;
            }
            masks[mi * nb + bg] = bm;
            union_mask[bg] |= bm;
            sum_sub[mi * nb + bg] = s;
        }
    }
    (x, masks, union_mask, sum_sub)
}

pub fn oracle_dense_matmat_f64(
    w_row_major: &[f64],
    out_dim: usize,
    inter_dim: usize,
    x: &[f32],
    m: usize,
) -> Vec<f64> {
    assert_eq!(w_row_major.len(), out_dim * inter_dim);
    assert_eq!(x.len(), m * inter_dim);
    let mut y = vec![0.0f64; m * out_dim];
    for mi in 0..m {
        let xm = &x[mi * inter_dim..(mi + 1) * inter_dim];
        let ym = &mut y[mi * out_dim..(mi + 1) * out_dim];
        for r in 0..out_dim {
            let wr = &w_row_major[r * inter_dim..(r + 1) * inter_dim];
            let mut acc = 0.0f64;
            for c in 0..inter_dim {
                acc += wr[c] * (xm[c] as f64);
            }
            ym[r] = acc;
        }
    }
    y
}

pub fn oracle_sparse_masked_matmat_f64(
    w_row_major: &[f64],
    out_dim: usize,
    inter_dim: usize,
    x: &[f32],
    union_mask: &[u32],
    m: usize,
) -> Vec<f64> {
    assert_eq!(inter_dim % 32, 0);
    let nb = inter_dim / 32;
    assert_eq!(union_mask.len(), nb);
    let mut y = vec![0.0f64; m * out_dim];
    for bg in 0..nb {
        let mut um = union_mask[bg];
        while um != 0 {
            let lane = um.trailing_zeros() as usize;
            um &= um - 1;
            let c = bg * 32 + lane;
            for mi in 0..m {
                let xv = x[mi * inter_dim + c] as f64;
                if xv == 0.0 {
                    continue;
                }
                let ym = &mut y[mi * out_dim..(mi + 1) * out_dim];
                for r in 0..out_dim {
                    ym[r] += w_row_major[r * inter_dim + c] * xv;
                }
            }
        }
    }
    y
}

pub fn verify_col_wdown_sparse_diff(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "diff_nemochonk_col_wdown_sparse";
    let mut rng = SimRng::new(seed ^ 0xA120_C014);
    let mut checks = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let sparsity_levels: [u32; 4] = [0, 50, 87, 100];

    let mxfp4_shapes: [(usize, usize); 2] = [(64, 128), (70, 160)];
    for (si, &(out_dim, inter_dim)) in mxfp4_shapes.iter().enumerate() {
        let raw = oracle_make_mxfp4_raw(&mut rng, out_dim, inter_dim);
        let w_f64 = oracle_dequant_mxfp4_matrix_f64(&raw, out_dim, inter_dim);

        let col_bytes_len = col_major_mxfp4_bytes(out_dim, inter_dim).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, si as u64, "col_major_mxfp4_bytes", e)
        })?;
        let zero_extra_ok = col_bytes_len == raw.len();
        let mut col_buf = vec![0u8; col_bytes_len];
        repack_mxfp4_wdown_to_col_major_into(&raw, out_dim, inter_dim, &mut col_buf).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, si as u64, "repack_mxfp4_col", e),
        )?;
        let col_deq_f64 = oracle_dequant_col_mxfp4_f64(&col_buf, out_dim, inter_dim);
        let mut col_deq_f32 = vec![0.0f32; out_dim * inter_dim];
        dequantize_col_major_mxfp4_to_f32(&col_buf, out_dim, inter_dim, &mut col_deq_f32)
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, si as u64, "dequant_col_mxfp4", e)
            })?;
        let layout_exact = col_deq_f64
            .iter()
            .zip(w_f64.iter())
            .all(|(a, b)| (a - b).abs() == 0.0);
        let prod_dq_err = rel_l2_f32_vs_f64(&col_deq_f32, &w_f64);

        let mut rt_raw = vec![0u8; raw.len()];
        unrepack_col_major_mxfp4_wdown_into(&col_buf, out_dim, inter_dim, &mut rt_raw).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, si as u64, "unrepack_mxfp4_col", e),
        )?;
        let col_mat = ColMajorMxfp4WDown::from_row_major(&raw, out_dim, inter_dim).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, si as u64, "ColMajorMxfp4WDown", e),
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            (si as u64) * 10,
            zero_extra_ok
                && layout_exact
                && prod_dq_err <= 1e-6
                && rt_raw == raw
                && col_mat.data == col_buf,
            "ColMajorMxfp4WDown preserves 0 B extra VRAM layout, bit-exact roundtrip, and pure-f64 dequant identity",
            || {
                format!(
                    "shape=({out_dim},{inter_dim}) zero_extra={zero_extra_ok} layout={layout_exact} dq={prod_dq_err:.3e}"
                )
            },
        )?;
        checks += 1;

        for (zi, &zpct) in sparsity_levels.iter().enumerate() {
            let m = if zi % 2 == 0 { 1usize } else { 4usize };
            let (x, exp_masks, exp_umask, exp_sum) =
                oracle_build_sparse_activations(&mut rng, m, inter_dim, zpct);
            let nb = inter_dim / 32;
            let mut got_masks = vec![0u32; m * nb];
            let mut got_umask = vec![0u32; nb];
            let mut got_sum = vec![0.0f32; m * nb];
            build_relu2_sparse_masks_f32(
                &x,
                m,
                inter_dim,
                &mut got_masks,
                &mut got_umask,
                Some(&mut got_sum),
            )
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 50 + zi as u64, "sparse_masks", e)
            })?;
            let sum_err = rel_l2_f32_vs_f64(&got_sum, &exp_sum);
            let dense_ref = oracle_dense_matmat_f64(&w_f64, out_dim, inter_dim, &x, m);
            let masked_ref =
                oracle_sparse_masked_matmat_f64(&w_f64, out_dim, inter_dim, &x, &exp_umask, m);
            let mask_id_err = rel_l2_f32_vs_f64(
                &masked_ref.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &dense_ref,
            );

            let mut out_col = vec![0.0f32; m * out_dim];
            let mut out_raw_sp = vec![0.0f32; m * out_dim];
            let exp_active: usize = exp_masks.iter().map(|&bm| bm.count_ones() as usize).sum();
            let stats_ok = if m == 1 {
                let stats = col_mat
                    .sparse_matvec_into(&x, &mut out_col)
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 80 + zi as u64, "mxfp4_m1", e)
                    })?;
                let (_raw_st, _) = sparse_matmul_mxfp4_raw_wdown_into(
                    &raw,
                    out_dim,
                    inter_dim,
                    &x,
                    &mut out_raw_sp,
                )
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 90 + zi as u64, "raw_sparse_m1", e)
                })?;
                stats.active_cols == exp_active
                    && stats.skipped_cols + stats.active_cols == stats.total_cols
                    && (zpct != 100 || (stats.bytes_read == 0 && out_col.iter().all(|&v| v == 0.0)))
            } else {
                let stats = col_mat
                    .as_view()
                    .sparse_matmul_into_batch(&x, m, &mut out_col, out_dim)
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 100 + zi as u64, "mxfp4_batch", e)
                    })?;
                let (_raw_st, _) = sparse_matmul_mxfp4_raw_wdown_batch(
                    &raw,
                    out_dim,
                    inter_dim,
                    &x,
                    m,
                    &mut out_raw_sp,
                    out_dim,
                )
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 110 + zi as u64, "raw_batch", e)
                })?;
                stats.active_cols == exp_active
                    && stats.skipped_cols + stats.active_cols == stats.total_cols
                    && (zpct != 100 || (stats.bytes_read == 0 && out_col.iter().all(|&v| v == 0.0)))
            };
            let err_col = rel_l2_f32_vs_f64(&out_col, &dense_ref);
            let err_raw = rel_l2_f32_vs_f64(&out_raw_sp, &dense_ref);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (si as u64) * 20 + (zi as u64) + 1,
                got_masks == exp_masks
                    && got_umask == exp_umask
                    && sum_err <= 1e-6
                    && stats_ok
                    && mask_id_err <= 1e-6
                    && err_col <= 1e-6
                    && err_raw <= 1e-6,
                "ColMajorMxfp4WDown sparse matvec/batch and sparse bitmask builder match pure-f64 dense oracle <= 1e-6 across 0/50/87/100% sparsity",
                || {
                    format!(
                        "shape=({out_dim},{inter_dim}) m={m} zpct={zpct} stats={stats_ok} sum={sum_err:.3e} col={err_col:.3e} raw={err_raw:.3e}"
                    )
                },
            )?;
            checks += 1;
            fold_digest(&mut digest, out_col[0].to_bits() as u64);
        }
    }

    let q8_shapes: [(usize, usize); 2] = [(64, 128), (67, 96)];
    for (si, &(out_dim, in_dim)) in q8_shapes.iter().enumerate() {
        let raw = oracle_make_q8_0_raw(&mut rng, out_dim, in_dim);
        let w_f64 = oracle_dequant_q8_0_matrix_f64(&raw, out_dim, in_dim);
        let col_bytes_len = col_major_q8_0_bytes(out_dim, in_dim).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 200 + si as u64, "q8_0_bytes", e)
        })?;
        let mut col_buf = vec![0u8; col_bytes_len];
        repack_q8_0_to_col_major_into(&raw, out_dim, in_dim, &mut col_buf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 205 + si as u64, "repack_q8_0", e)
        })?;
        let col_deq_f64 = oracle_dequant_col_q8_0_f64(&col_buf, out_dim, in_dim);
        let mut col_deq_f32 = vec![0.0f32; out_dim * in_dim];
        dequantize_col_major_q8_0_to_f32(&col_buf, out_dim, in_dim, &mut col_deq_f32).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, 210 + si as u64, "dequant_q8_0", e),
        )?;
        let mut rt_raw = vec![0u8; raw.len()];
        unrepack_col_major_q8_0_into(&col_buf, out_dim, in_dim, &mut rt_raw).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 215 + si as u64, "unrepack_q8_0", e)
        })?;
        let col_q8 = ColMajorQ8_0::from_row_major(&raw, out_dim, in_dim).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 220 + si as u64, "ColMajorQ8_0", e)
        })?;
        let col_rt = col_q8.unrepack_to_row_major().map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 225 + si as u64, "ColMajorQ8_0_rt", e)
        })?;
        let layout_exact = col_deq_f64
            .iter()
            .zip(w_f64.iter())
            .all(|(a, b)| (a - b).abs() == 0.0);
        let dq_err = rel_l2_f32_vs_f64(&col_deq_f32, &w_f64);
        check_invariant(
            SUITE,
            scenario,
            seed,
            230 + si as u64,
            col_bytes_len == raw.len()
                && col_q8.total_bytes() == raw.len()
                && layout_exact
                && dq_err <= 1e-6
                && rt_raw == raw
                && col_rt == raw
                && col_q8.data == col_buf,
            "ColMajorQ8_0 preserves exact 0 B extra VRAM layout, bit-exact roundtrip, and pure-f64 dequant identity",
            || format!("shape=({out_dim},{in_dim}) dq={dq_err:.3e} layout={layout_exact}"),
        )?;
        checks += 1;

        for (zi, &zpct) in sparsity_levels.iter().enumerate() {
            let m = if zi % 2 == 0 { 1usize } else { 4usize };
            let (x, exp_masks, _umask, _sum) =
                oracle_build_sparse_activations(&mut rng, m, in_dim, zpct);
            let dense_ref = oracle_dense_matmat_f64(&w_f64, out_dim, in_dim, &x, m);
            let mut out_col = vec![0.0f32; m * out_dim];
            let exp_active: usize = exp_masks.iter().map(|&bm| bm.count_ones() as usize).sum();
            let stats = if m == 1 {
                col_q8.sparse_matvec_into(&x, &mut out_col)
            } else {
                col_q8.sparse_matmul_into_batch(&x, m, &mut out_col)
            }
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 240 + zi as u64, "q8_0_sparse", e)
            })?;
            let err_col = rel_l2_f32_vs_f64(&out_col, &dense_ref);
            let stats_ok = stats.active_cols == exp_active
                && stats.skipped_cols + stats.active_cols == stats.total_cols
                && (zpct != 100 || (stats.bytes_read == 0 && out_col.iter().all(|&v| v == 0.0)));
            let mut row_ok = true;
            if m == 1 {
                let mut y_row = vec![0.0f32; out_dim];
                matvec_row_major_any(GgmlType::Q8_0, &raw, out_dim, in_dim, &x, &mut y_row)
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 250 + zi as u64, "q8_0_row", e)
                    })?;
                row_ok = rel_l2_f32_vs_f64(&y_row, &dense_ref) <= 1e-5;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                260 + (si as u64) * 10 + (zi as u64),
                stats_ok && row_ok && err_col <= 1e-6,
                "ColMajorQ8_0 sparse matvec/batch matches pure-f64 dense oracle <= 1e-6 across 0/50/87/100% sparsity",
                || format!("shape=({out_dim},{in_dim}) m={m} zpct={zpct} stats={stats_ok} err={err_col:.3e}"),
            )?;
            checks += 1;
            fold_digest(&mut digest, out_col[0].to_bits() as u64);
        }
    }

    let q4k_shapes: [(usize, usize); 2] = [(64, 256), (70, 256)];
    for (si, &(out_dim, in_dim)) in q4k_shapes.iter().enumerate() {
        let raw = oracle_make_q4_k_raw(&mut rng, out_dim, in_dim);
        let w_f64 = oracle_dequant_q4_k_matrix_f64(&raw, out_dim, in_dim);
        let col_bytes_len = col_major_q4_k_bytes(out_dim, in_dim).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 300 + si as u64, "q4_k_bytes", e)
        })?;
        let mut col_buf = vec![0u8; col_bytes_len];
        repack_q4_k_to_col_major_into(&raw, out_dim, in_dim, &mut col_buf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 305 + si as u64, "repack_q4_k", e)
        })?;
        let col_deq_f64 = oracle_dequant_col_q4_k_f64(&col_buf, out_dim, in_dim);
        let mut col_deq_f32 = vec![0.0f32; out_dim * in_dim];
        dequantize_col_major_q4_k_to_f32(&col_buf, out_dim, in_dim, &mut col_deq_f32).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, 310 + si as u64, "dequant_q4_k", e),
        )?;
        let mut rt_raw = vec![0u8; raw.len()];
        unrepack_col_major_q4_k_into(&col_buf, out_dim, in_dim, &mut rt_raw).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 315 + si as u64, "unrepack_q4_k", e)
        })?;
        let col_q4k = ColMajorQ4_K::from_row_major(&raw, out_dim, in_dim).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 320 + si as u64, "ColMajorQ4_K", e)
        })?;
        let col_rt = col_q4k.unrepack_to_row_major().map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 325 + si as u64, "ColMajorQ4_K_rt", e)
        })?;
        let layout_exact = col_deq_f64
            .iter()
            .zip(w_f64.iter())
            .all(|(a, b)| (a - b).abs() == 0.0);
        let dq_err = rel_l2_f32_vs_f64(&col_deq_f32, &w_f64);
        check_invariant(
            SUITE,
            scenario,
            seed,
            330 + si as u64,
            col_bytes_len == raw.len()
                && col_q4k.total_bytes() == raw.len()
                && layout_exact
                && dq_err <= 1e-6
                && rt_raw == raw
                && col_rt == raw
                && col_q4k.data == col_buf,
            "ColMajorQ4_K preserves exact 0 B extra VRAM layout, bit-exact roundtrip, and pure-f64 dequant identity",
            || format!("shape=({out_dim},{in_dim}) dq={dq_err:.3e} layout={layout_exact}"),
        )?;
        checks += 1;

        for (zi, &zpct) in sparsity_levels.iter().enumerate() {
            let m = if zi % 2 == 0 { 1usize } else { 4usize };
            let (x, exp_masks, _umask, _sum) =
                oracle_build_sparse_activations(&mut rng, m, in_dim, zpct);
            let dense_ref = oracle_dense_matmat_f64(&w_f64, out_dim, in_dim, &x, m);
            let mut out_col = vec![0.0f32; m * out_dim];
            let exp_active: usize = exp_masks.iter().map(|&bm| bm.count_ones() as usize).sum();
            let stats = if m == 1 {
                col_q4k.sparse_matvec_into(&x, &mut out_col)
            } else {
                col_q4k.sparse_matmul_into_batch(&x, m, &mut out_col)
            }
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 340 + zi as u64, "q4_k_sparse", e)
            })?;
            let err_col = rel_l2_f32_vs_f64(&out_col, &dense_ref);
            let stats_ok = stats.active_cols == exp_active
                && stats.skipped_cols + stats.active_cols == stats.total_cols
                && (zpct != 100 || (stats.bytes_read == 0 && out_col.iter().all(|&v| v == 0.0)));
            let mut row_ok = true;
            if m == 1 {
                let mut dq0 = vec![0.0f32; in_dim];
                let row_bytes = (in_dim / QK_K) * BLOCK_Q4_K_BYTES;
                dequantize_row_any(GgmlType::Q4_K, &raw[..row_bytes], &mut dq0).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 350 + zi as u64, "q4_k_dq0", e)
                })?;
                let mut y_row = vec![0.0f32; out_dim];
                matvec_row_major_any(GgmlType::Q4_K, &raw, out_dim, in_dim, &x, &mut y_row)
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 355 + zi as u64, "q4_k_row", e)
                    })?;
                row_ok = rel_l2_f32_vs_f64(&dq0, &w_f64[..in_dim]) <= 1e-6
                    && rel_l2_f32_vs_f64(&y_row, &dense_ref) <= 1e-5;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                360 + (si as u64) * 10 + (zi as u64),
                stats_ok && row_ok && err_col <= 1e-6,
                "ColMajorQ4_K sparse matvec/batch matches pure-f64 dense oracle <= 1e-6 across 0/50/87/100% sparsity",
                || format!("shape=({out_dim},{in_dim}) m={m} zpct={zpct} stats={stats_ok} err={err_col:.3e}"),
            )?;
            checks += 1;
            fold_digest(&mut digest, out_col[0].to_bits() as u64);
        }
    }

    let bf16_shapes: [(usize, usize); 2] = [(64, 128), (67, 96)];
    for (si, &(out_dim, in_dim)) in bf16_shapes.iter().enumerate() {
        let raw = oracle_make_bf16_raw(&mut rng, out_dim, in_dim);
        let w_f64 = oracle_dequant_bf16_matrix_f64(&raw, out_dim, in_dim);
        let col_bytes_len = col_major_bf16_bytes(out_dim, in_dim).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 400 + si as u64, "bf16_bytes", e)
        })?;
        let mut col_buf = vec![0u8; col_bytes_len];
        repack_bf16_to_col_major_into(&raw, out_dim, in_dim, &mut col_buf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 405 + si as u64, "repack_bf16", e)
        })?;
        let col_deq_f64 = oracle_dequant_col_bf16_f64(&col_buf, out_dim, in_dim);
        let mut col_deq_f32 = vec![0.0f32; out_dim * in_dim];
        dequantize_col_major_bf16_to_f32(&col_buf, out_dim, in_dim, &mut col_deq_f32).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, 410 + si as u64, "dequant_bf16", e),
        )?;
        let mut rt_raw = vec![0u8; raw.len()];
        unrepack_col_major_bf16_into(&col_buf, out_dim, in_dim, &mut rt_raw).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 415 + si as u64, "unrepack_bf16", e)
        })?;
        let col_bf16 = ColMajorBF16::from_row_major(&raw, out_dim, in_dim).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 420 + si as u64, "ColMajorBF16", e)
        })?;
        let col_rt = col_bf16.unrepack_to_row_major().map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 425 + si as u64, "ColMajorBF16_rt", e)
        })?;
        let layout_exact = col_deq_f64
            .iter()
            .zip(w_f64.iter())
            .all(|(a, b)| (a - b).abs() == 0.0);
        let dq_err = rel_l2_f32_vs_f64(&col_deq_f32, &w_f64);
        check_invariant(
            SUITE,
            scenario,
            seed,
            430 + si as u64,
            col_bytes_len == raw.len()
                && col_bf16.total_bytes() == raw.len()
                && layout_exact
                && dq_err == 0.0
                && rt_raw == raw
                && col_rt == raw
                && col_bf16.data == col_buf,
            "ColMajorBF16 preserves exact 0 B extra VRAM layout, bit-exact roundtrip, and exact BF16 dequant identity",
            || format!("shape=({out_dim},{in_dim}) dq={dq_err:.3e} layout={layout_exact}"),
        )?;
        checks += 1;

        for (zi, &zpct) in sparsity_levels.iter().enumerate() {
            let m = if zi % 2 == 0 { 1usize } else { 4usize };
            let (x, exp_masks, _umask, _sum) =
                oracle_build_sparse_activations(&mut rng, m, in_dim, zpct);
            let dense_ref = oracle_dense_matmat_f64(&w_f64, out_dim, in_dim, &x, m);
            let mut out_col = vec![0.0f32; m * out_dim];
            let exp_active: usize = exp_masks.iter().map(|&bm| bm.count_ones() as usize).sum();
            let stats = if m == 1 {
                col_bf16.sparse_matvec_into(&x, &mut out_col)
            } else {
                col_bf16.sparse_matmul_into_batch(&x, m, &mut out_col)
            }
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 440 + zi as u64, "bf16_sparse", e)
            })?;
            let err_col = rel_l2_f32_vs_f64(&out_col, &dense_ref);
            let stats_ok = stats.active_cols == exp_active
                && stats.skipped_cols + stats.active_cols == stats.total_cols
                && (zpct != 100 || (stats.bytes_read == 0 && out_col.iter().all(|&v| v == 0.0)));
            check_invariant(
                SUITE,
                scenario,
                seed,
                460 + (si as u64) * 10 + (zi as u64),
                stats_ok && err_col <= 1e-6,
                "ColMajorBF16 sparse matvec/batch matches pure-f64 dense oracle <= 1e-6 across 0/50/87/100% sparsity",
                || format!("shape=({out_dim},{in_dim}) m={m} zpct={zpct} stats={stats_ok} err={err_col:.3e}"),
            )?;
            checks += 1;
            fold_digest(&mut digest, out_col[0].to_bits() as u64);
        }
    }

    Ok((checks, digest))
}

pub fn run_bmc_nemochonk_col_wdown() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_nemochonk_col_wdown";
    let mut stats = BmcStats::default();

    let relu_cases: [f32; 9] = [-100.0, -1.0, -1e-6, -0.0, 0.0, 1e-3, 1.5, 4.0, 20.0];
    let mut relu_ok = true;
    for &x in &relu_cases {
        let got = relu2_tanh_clamp_f32(x, NEMOCHONK_RELU2_TANH_CLAMP);
        let want = oracle_relu2_tanh16_f64(x as f64, NEMOCHONK_RELU2_TANH_CLAMP as f64);
        if x <= 0.0 {
            if got.to_bits() != 0.0f32.to_bits() {
                relu_ok = false;
            }
        } else {
            let tol = if cfg!(miri) { 1e-4 } else { 1e-5 };
            if ((got as f64) - want).abs() > tol * want.abs().max(1.0) {
                relu_ok = false;
            }
        }
        stats.states_explored += 1;
        stats.transitions_checked += 1;
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        relu_ok,
        "nc_relu2_tanh16 produces exact +0.0f32 for every x <= 0.0 and matches pure-f64 oracle for x > 0.0",
        || "relu2_tanh16 zero/positive invariant failed".to_string(),
    )?;
    stats.checks_passed += 1;

    let dim_ok = col_major_mxfp4_bytes(768, 4096) == Ok(1_671_168)
        && col_major_mxfp4_bytes(1536, 7168) == Ok(5_849_088)
        && col_major_mxfp4_bytes(0, 32).is_err()
        && col_major_mxfp4_bytes(32, 30).is_err()
        && col_major_q8_0_bytes(3072, 3072) == Ok(3072 * (3072 / 32) * 34)
        && col_major_q8_0_bytes(4096, 4096) == Ok(4096 * (4096 / 32) * 34)
        && col_major_q8_0_bytes(0, 32).is_err()
        && col_major_q8_0_bytes(32, 31).is_err()
        && col_major_q4_k_bytes(3072, 3072) == Ok(3072 * (3072 / 256) * 144)
        && col_major_q4_k_bytes(0, 256).is_err()
        && col_major_q4_k_bytes(32, 128).is_err()
        && col_major_bf16_bytes(3072, 3072) == Ok(3072 * 3072 * 2)
        && col_major_bf16_bytes(0, 32).is_err()
        && col_major_bf16_bytes(32, 0).is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        2,
        dim_ok,
        "ColMajor MXFP4/Q8_0/Q4_K/BF16 exact Nano+Flash 0-extra-VRAM sizes and invalid-dim rejections hold",
        || format!("dim_ok={dim_ok}"),
    )?;
    stats.states_explored += 14;
    stats.transitions_checked += 14;
    stats.checks_passed += 1;

    let cfg_def = NemoChonkRuntimeConfig::default();
    let cfg_off = NemoChonkRuntimeConfig::parse_from(|k| {
        if k == "TI_NEMOCHONK_SPARSE_WDOWN" {
            Some("0".to_string())
        } else {
            None
        }
    });
    let cfg_on = NemoChonkRuntimeConfig::parse_from(|k| {
        if k == "TI_NEMOCHONK_SPARSE_WDOWN" {
            Some("1".to_string())
        } else {
            None
        }
    });
    let cfg_bad = NemoChonkRuntimeConfig::parse_from(|k| {
        if k == "TI_NEMOCHONK_SPARSE_WDOWN" {
            Some("maybe".to_string())
        } else {
            None
        }
    });
    let cfg_ok = !cfg_def.sparse_wdown
        && cfg_def.vram_cap_mib <= 21_504
        && cfg_off.as_ref().is_ok_and(|c| !c.sparse_wdown)
        && cfg_on.as_ref().is_ok_and(|c| c.sparse_wdown)
        && cfg_bad.is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        3,
        cfg_ok,
        "TI_NEMOCHONK_SPARSE_WDOWN defaults to false, parses 0/1 deterministically, rejects invalid values, and preserves 21.0 GiB VRAM cap",
        || format!("cfg_ok={cfg_ok}"),
    )?;
    stats.states_explored += 4;
    stats.transitions_checked += 4;
    stats.checks_passed += 1;

    let mut alias_ok = moe_mid_sparse_alias_layout(0, 4096, 1 << 20).is_none()
        && moe_mid_sparse_alias_layout(10, 0, 1 << 20).is_none()
        && moe_mid_sparse_alias_layout(10, 30, 1 << 20).is_none();
    for &(n_slots, fe) in &[(1usize, 32usize), (10, 4096), (40, 4096), (22, 7168)] {
        let f32_bytes = n_slots * fe * 4;
        let mask_bytes = n_slots * (fe / 32) * 4;
        let exp_off =
            (f32_bytes + MOE_MID_SPARSE_MASK_ALIGN_BYTES - 1) & !(MOE_MID_SPARSE_MASK_ALIGN_BYTES - 1);
        let exp_total = exp_off + mask_bytes;
        let exact = moe_mid_sparse_alias_layout(n_slots, fe, exp_total);
        let short = moe_mid_sparse_alias_layout(n_slots, fe, exp_total - 1);
        alias_ok &= exact == Some((exp_off, exp_total))
            && exp_off % MOE_MID_SPARSE_MASK_ALIGN_BYTES == 0
            && short.is_none();
        stats.states_explored += 2;
        stats.transitions_checked += 2;
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        4,
        alias_ok,
        "moe_mid_sparse_alias_layout enforces 256 B alignment, 0 B extra allocation boundary, and rejects invalid dims",
        || format!("alias_ok={alias_ok}"),
    )?;
    stats.checks_passed += 1;

    let mut mask_edge_ok = true;
    for lane in 0..32usize {
        let mut x = vec![0.0f32; 32];
        x[lane] = if lane % 2 == 0 { 1.0 } else { -0.0 };
        let mut m_out = [0u32; 1];
        let mut u_out = [0u32; 1];
        let mut s_out = [0.0f32; 1];
        let ok = build_relu2_sparse_masks_f32(&x, 1, 32, &mut m_out, &mut u_out, Some(&mut s_out))
            .is_ok();
        let exp_bit = if lane % 2 == 0 { 1u32 << lane } else { 0u32 };
        let exp_sum = if lane % 2 == 0 { 1.0f32 } else { 0.0f32 };
        mask_edge_ok &= ok && m_out[0] == exp_bit && u_out[0] == exp_bit && s_out[0] == exp_sum;
        stats.states_explored += 1;
        stats.transitions_checked += 1;
    }
    mask_edge_ok &= build_relu2_sparse_masks_f32(&[0.0; 16], 1, 16, &mut [0; 1], &mut [0; 1], None)
        .is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        5,
        mask_edge_ok,
        "build_relu2_sparse_masks_f32 sets exact bit per active lane, treats -0.0 as exact zero, and rejects non-multiple-of-32 k",
        || format!("mask_edge_ok={mask_edge_ok}"),
    )?;
    stats.checks_passed += 1;

    let mut odd_ok = true;
    let mut rng = SimRng::new(0xA120_0DD5);
    for &out_dim in &[1usize, 3, 33] {
        let raw_mx = oracle_make_mxfp4_raw(&mut rng, out_dim, 32);
        let col_mx = ColMajorMxfp4WDown::from_row_major(&raw_mx, out_dim, 32)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "odd_mxfp4", e))?;
        let rt_mx = col_mx
            .unrepack_to_row_major()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "odd_mxfp4_rt", e))?;
        let mut dq_mx = vec![0.0f32; out_dim * 32];
        col_mx
            .dequantize_to_f32(&mut dq_mx)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "odd_mxfp4_dq", e))?;
        let ref_mx = oracle_dequant_mxfp4_matrix_f64(&raw_mx, out_dim, 32);
        odd_ok &= rt_mx == raw_mx && rel_l2_f32_vs_f64(&dq_mx, &ref_mx) <= 1e-6;

        let raw_q4 = oracle_make_q4_k_raw(&mut rng, out_dim, 256);
        let col_q4 = ColMajorQ4_K::from_row_major(&raw_q4, out_dim, 256)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 7, "odd_q4k", e))?;
        let rt_q4 = col_q4
            .unrepack_to_row_major()
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 7, "odd_q4k_rt", e))?;
        let mut dq_q4 = vec![0.0f32; out_dim * 256];
        col_q4
            .dequantize_to_f32(&mut dq_q4)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 7, "odd_q4k_dq", e))?;
        let ref_q4 = oracle_dequant_q4_k_matrix_f64(&raw_q4, out_dim, 256);
        odd_ok &= rt_q4 == raw_q4 && rel_l2_f32_vs_f64(&dq_q4, &ref_q4) <= 1e-6;
        stats.states_explored += 2;
        stats.transitions_checked += 2;
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        6,
        odd_ok,
        "Odd out_dim tail-nibble packing (out_dim in {1,3,33}) roundtrips bit-exact and dequantizes identically for MXFP4 and Q4_K",
        || format!("odd_ok={odd_ok}"),
    )?;
    stats.checks_passed += 1;

    Ok(stats)
}

pub fn run_miri_nemochonk_col_wdown(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_nemochonk_col_wdown";
    let mut rng = SimRng::new(seed ^ 0xA120_C01D);
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let mut all_ok = true;

    let out_mx = 32usize;
    let in_mx = 64usize;
    let raw_mx = oracle_make_mxfp4_raw(&mut rng, out_mx, in_mx);
    let w_mx = oracle_dequant_mxfp4_matrix_f64(&raw_mx, out_mx, in_mx);
    let col_mx = ColMajorMxfp4WDown::from_row_major(&raw_mx, out_mx, in_mx)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "miri_mxfp4", e))?;
    all_ok &= col_mx.total_bytes() == raw_mx.len()
        && col_mx.unrepack_to_row_major().is_ok_and(|rt| rt == raw_mx);

    let out_q8 = 18usize;
    let in_q8 = 64usize;
    let raw_q8 = oracle_make_q8_0_raw(&mut rng, out_q8, in_q8);
    let w_q8 = oracle_dequant_q8_0_matrix_f64(&raw_q8, out_q8, in_q8);
    let col_q8 = ColMajorQ8_0::from_row_major(&raw_q8, out_q8, in_q8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "miri_q8", e))?;
    all_ok &= col_q8.total_bytes() == raw_q8.len()
        && col_q8.unrepack_to_row_major().is_ok_and(|rt| rt == raw_q8);

    let out_q4 = 16usize;
    let in_q4 = 256usize;
    let raw_q4 = oracle_make_q4_k_raw(&mut rng, out_q4, in_q4);
    let w_q4 = oracle_dequant_q4_k_matrix_f64(&raw_q4, out_q4, in_q4);
    let col_q4 = ColMajorQ4_K::from_row_major(&raw_q4, out_q4, in_q4)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "miri_q4k", e))?;
    all_ok &= col_q4.total_bytes() == raw_q4.len()
        && col_q4.unrepack_to_row_major().is_ok_and(|rt| rt == raw_q4);

    let out_bf = 18usize;
    let in_bf = 64usize;
    let raw_bf = oracle_make_bf16_raw(&mut rng, out_bf, in_bf);
    let w_bf = oracle_dequant_bf16_matrix_f64(&raw_bf, out_bf, in_bf);
    let col_bf = ColMajorBF16::from_row_major(&raw_bf, out_bf, in_bf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "miri_bf16", e))?;
    all_ok &= col_bf.total_bytes() == raw_bf.len()
        && col_bf.unrepack_to_row_major().is_ok_and(|rt| rt == raw_bf);

    for &zpct in &[0u32, 50, 87, 100] {
        let mut x64 = vec![0.0f32; 64];
        for v in &mut x64 {
            if zpct == 0 || (zpct < 100 && (rng.next_u32() % 100) >= zpct) {
                *v = 0.25f32 + rng.next_f32() * 2.0f32;
            }
        }
        let mut m_out = [0u32; 2];
        let mut u_out = [0u32; 2];
        all_ok &= build_relu2_sparse_masks_f32(&x64, 1, 64, &mut m_out, &mut u_out, None).is_ok();

        let mut g_mx = vec![0.0f32; out_mx];
        let st_mx = col_mx.sparse_matvec_into(&x64, &mut g_mx);
        let want_mx = oracle_dense_matmat_f64(&w_mx, out_mx, in_mx, &x64, 1);
        all_ok &= st_mx.is_ok()
            && rel_l2_f32_vs_f64(&g_mx, &want_mx) <= 1e-6
            && (zpct != 100 || g_mx.iter().all(|&v| v == 0.0));
        fold_digest(&mut digest, g_mx[0].to_bits() as u64);

        let mut g_q8 = vec![0.0f32; out_q8];
        let st_q8 = col_q8.sparse_matvec_into(&x64, &mut g_q8);
        let want_q8 = oracle_dense_matmat_f64(&w_q8, out_q8, in_q8, &x64, 1);
        all_ok &= st_q8.is_ok()
            && rel_l2_f32_vs_f64(&g_q8, &want_q8) <= 1e-6
            && (zpct != 100 || g_q8.iter().all(|&v| v == 0.0));
        fold_digest(&mut digest, g_q8[0].to_bits() as u64);

        let mut g_bf = vec![0.0f32; out_bf];
        let st_bf = col_bf.sparse_matvec_into(&x64, &mut g_bf);
        let want_bf = oracle_dense_matmat_f64(&w_bf, out_bf, in_bf, &x64, 1);
        all_ok &= st_bf.is_ok()
            && rel_l2_f32_vs_f64(&g_bf, &want_bf) <= 1e-6
            && (zpct != 100 || g_bf.iter().all(|&v| v == 0.0));
        fold_digest(&mut digest, g_bf[0].to_bits() as u64);

        let mut x256 = vec![0.0f32; 256];
        for v in &mut x256 {
            if zpct == 0 || (zpct < 100 && (rng.next_u32() % 100) >= zpct) {
                *v = 0.25f32 + rng.next_f32() * 2.0f32;
            }
        }
        let mut g_q4 = vec![0.0f32; out_q4];
        let st_q4 = col_q4.sparse_matvec_into(&x256, &mut g_q4);
        let want_q4 = oracle_dense_matmat_f64(&w_q4, out_q4, in_q4, &x256, 1);
        all_ok &= st_q4.is_ok()
            && rel_l2_f32_vs_f64(&g_q4, &want_q4) <= 1e-6
            && (zpct != 100 || g_q4.iter().all(|&v| v == 0.0));
        fold_digest(&mut digest, g_q4[0].to_bits() as u64);
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        all_ok,
        "Miri ColMajor MXFP4/Q8_0/Q4_K/BF16 repack, roundtrip, and sparse matvec across 0/50/87/100% sparsity are UB-free and match pure-f64 <= 1e-6",
        || format!("all_ok={all_ok}"),
    )?;
    Ok((4, digest))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().max(1) };
    let seeds = &cfg.seeds[..max_seeds];
    let first_seed = seeds[0];
    let (c0, d0) = verify_col_wdown_sparse_diff(first_seed)?;
    report.seeds_run += 1;
    report.ticks_total += 32;
    report.checks_passed += c0;

    if seeds.len() > 1 {
        let rest: Vec<u64> = seeds[1..].to_vec();
        let res = run_seeds_parallel(&rest, sim_threads(), |_idx, seed| {
            verify_col_wdown_sparse_diff(seed)
        })?;
        for (c, _) in res {
            report.seeds_run += 1;
            report.ticks_total += 32;
            report.checks_passed += c;
        }
    }

    let (_, d0_replay) = verify_col_wdown_sparse_diff(first_seed)?;
    check_invariant(
        SUITE,
        "deterministic_replay",
        first_seed,
        0,
        d0_replay == d0,
        "nemochonk_oracle deterministic replay matches bit-exact",
        || format!("replay=0x{d0_replay:016x} exp=0x{d0:016x}"),
    )?;
    report.checks_passed += 1;
    Ok(report)
}
