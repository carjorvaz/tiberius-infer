use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_muse::forward_cpu::{
    argmax_logits, dflash2_conv_cpu, dflash2_draft_block_cpu, dflash2_inject_cpu,
    forward_token_cpu, run_dflash2_greedy_step_cpu, DFlash2CpuModel, DFlash2KvCache, MuseCpuModel,
    MuseKvCache,
};
use ti_muse::quants::{
    apply_rope_neox_inplace, apply_rope_norm_inplace, dequantize_row_any, dot_any_f32,
    gemv_any_f32, quantize_row_q4_0, quantize_row_q4_k, quantize_row_q8_0, quantize_row_q8_1,
    rmsnorm, rmsnorm_no_weight, sigmoid_f32, silu_f32, softmax_inplace, BlockQ8_1,
};

use crate::harness::{
    check_close_f64, check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure,
    SimReport, SimRng, TempFileGuard,
};
use crate::oracle_quants::independent_dequant_f64;

pub const SUITE: &str = "diff_muse";

pub const ORACLE_QK_K: usize = 256;
pub const ORACLE_Q4_K_BYTES: usize = 144;
pub const ORACLE_Q5_K_BYTES: usize = 176;
pub const ORACLE_Q6_K_BYTES: usize = 210;
pub const ORACLE_QK4_0: usize = 32;
pub const ORACLE_Q4_0_BYTES: usize = 18;
pub const ORACLE_QK8_0: usize = 32;
pub const ORACLE_Q8_0_BYTES: usize = 34;

pub const MUSE_POST_NORM_EPS_F64: f64 = 1e-8;
pub const MUSE_DEFAULT_RMS_EPS_F64: f64 = 1e-5;
pub const MUSE_DEFAULT_ROPE_FREQ_BASE_F64: f64 = 500_000.0;
pub const MUSE_DEFAULT_LOGIT_SCALE_F64: f64 = 0.196_116_135_138_184_04;
pub const MUSE_DEFAULT_SOFTCAP_F64: f64 = 20.0;
pub const MUSE_DEFAULT_QK_SCALE_F64: f64 = 3.87;

#[inline]
pub fn rel_l2_f64(got: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let d = g - e;
        diff_sq += d * d;
        ref_sq += e * e;
    }
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

#[inline]
pub fn argmax_f64(xs: &[f64]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[inline]
pub fn argmax_f32(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[inline]
pub fn top1_margin_f64(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return f64::INFINITY;
    }
    let mut first = f64::NEG_INFINITY;
    let mut second = f64::NEG_INFINITY;
    for &v in xs {
        if v >= first {
            second = first;
            first = v;
        } else if v > second {
            second = v;
        }
    }
    first - second
}

#[inline]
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

#[inline]
pub fn oracle_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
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
            sign | 0x7C00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[inline]
fn oracle_get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn oracle_dequant_f32_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(raw.len(), k_cols * 4);
    let mut out = Vec::with_capacity(k_cols);
    for i in 0..k_cols {
        let v = f32::from_le_bytes([
            raw[i * 4],
            raw[i * 4 + 1],
            raw[i * 4 + 2],
            raw[i * 4 + 3],
        ]);
        out.push(v as f64);
    }
    out
}

pub fn oracle_dequant_q8_0_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(k_cols % ORACLE_QK8_0, 0);
    let nb = k_cols / ORACLE_QK8_0;
    assert_eq!(raw.len(), nb * ORACLE_Q8_0_BYTES);
    let mut out = vec![0.0f64; k_cols];
    for i in 0..nb {
        let blk = &raw[i * ORACLE_Q8_0_BYTES..(i + 1) * ORACLE_Q8_0_BYTES];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..ORACLE_QK8_0 {
            out[i * ORACLE_QK8_0 + j] = d * (blk[2 + j] as i8 as f64);
        }
    }
    out
}

pub fn oracle_dequant_q4_0_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(k_cols % ORACLE_QK4_0, 0);
    let nb = k_cols / ORACLE_QK4_0;
    assert_eq!(raw.len(), nb * ORACLE_Q4_0_BYTES);
    let mut out = vec![0.0f64; k_cols];
    for i in 0..nb {
        let blk = &raw[i * ORACLE_Q4_0_BYTES..(i + 1) * ORACLE_Q4_0_BYTES];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let base = i * ORACLE_QK4_0;
        for j in 0..16 {
            let b = blk[2 + j];
            let lo = ((b & 0x0F) as i32) - 8;
            let hi = ((b >> 4) as i32) - 8;
            out[base + j] = d * (lo as f64);
            out[base + 16 + j] = d * (hi as f64);
        }
    }
    out
}

pub fn oracle_dequant_q4_k_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(k_cols % ORACLE_QK_K, 0);
    let nb = k_cols / ORACLE_QK_K;
    assert_eq!(raw.len(), nb * ORACLE_Q4_K_BYTES);
    let mut out = vec![0.0f64; k_cols];
    for i in 0..nb {
        let blk = &raw[i * ORACLE_Q4_K_BYTES..(i + 1) * ORACLE_Q4_K_BYTES];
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
            let base = i * ORACLE_QK_K + chunk * 64;
            for l in 0..32 {
                out[base + l] = d1 * ((q[l] & 0x0F) as f64) - min1;
                out[base + 32 + l] = d2 * ((q[l] >> 4) as f64) - min2;
            }
        }
    }
    out
}

pub fn oracle_dequant_q5_k_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(k_cols % ORACLE_QK_K, 0);
    let nb = k_cols / ORACLE_QK_K;
    assert_eq!(raw.len(), nb * ORACLE_Q5_K_BYTES);
    let mut out = vec![0.0f64; k_cols];
    for i in 0..nb {
        let blk = &raw[i * ORACLE_Q5_K_BYTES..(i + 1) * ORACLE_Q5_K_BYTES];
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
            let base = i * ORACLE_QK_K + chunk * 64;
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

pub fn oracle_dequant_q6_k_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(k_cols % ORACLE_QK_K, 0);
    let nb = k_cols / ORACLE_QK_K;
    assert_eq!(raw.len(), nb * ORACLE_Q6_K_BYTES);
    let mut out = vec![0.0f64; k_cols];
    for i in 0..nb {
        let blk = &raw[i * ORACLE_Q6_K_BYTES..(i + 1) * ORACLE_Q6_K_BYTES];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql = &ql_all[half * 64..half * 64 + 64];
            let qh = &qh_all[half * 32..half * 32 + 32];
            let sc = &sc_all[half * 8..half * 8 + 8];
            let base = i * ORACLE_QK_K + half * 128;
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

pub fn oracle_dequant_f16_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(raw.len(), k_cols * 2);
    let mut out = Vec::with_capacity(k_cols);
    for i in 0..k_cols {
        let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        out.push(oracle_f16_to_f64(bits));
    }
    out
}

pub fn oracle_dequant_bf16_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(raw.len(), k_cols * 2);
    let mut out = Vec::with_capacity(k_cols);
    for i in 0..k_cols {
        let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        out.push(f32::from_bits((bits as u32) << 16) as f64);
    }
    out
}

pub fn oracle_dequant_row_f64(ty: GgmlType, raw: &[u8], k_cols: usize) -> Vec<f64> {
    match ty {
        GgmlType::F32 => oracle_dequant_f32_f64(raw, k_cols),
        GgmlType::F16 => oracle_dequant_f16_f64(raw, k_cols),
        GgmlType::BF16 => oracle_dequant_bf16_f64(raw, k_cols),
        GgmlType::Q8_0 => oracle_dequant_q8_0_f64(raw, k_cols),
        GgmlType::Q4_0 => oracle_dequant_q4_0_f64(raw, k_cols),
        GgmlType::Q4_K => oracle_dequant_q4_k_f64(raw, k_cols),
        GgmlType::Q5_K => oracle_dequant_q5_k_f64(raw, k_cols),
        GgmlType::Q6_K => oracle_dequant_q6_k_f64(raw, k_cols),
        GgmlType::IQ3_S
        | GgmlType::IQ3_XXS
        | GgmlType::Q3_K
        | GgmlType::IQ4_XS
        | GgmlType::Q2_K
        | GgmlType::IQ2_S
        | GgmlType::IQ2_XS
        | GgmlType::IQ2_XXS
        | GgmlType::IQ1_M
        | GgmlType::IQ1_S
        | GgmlType::Q2_0 => {
            let expected = ty.nbytes(k_cols).expect("valid GSQ-RCO row size");
            assert_eq!(raw.len(), expected);
            independent_dequant_f64(ty, raw, k_cols)
        }
        other => panic!("unsupported Muse oracle dequant type {other:?}"),
    }
}

pub fn oracle_dequant_matrix_f64(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f64>, String> {
    let rb = ty.nbytes(cols).map_err(|e| e.to_string())?;
    let expected = rows
        .checked_mul(rb)
        .ok_or_else(|| "oracle_dequant_matrix_f64 size overflow".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "oracle_dequant_matrix_f64 {rows}x{cols} ({ty:?}) len {} != {expected}",
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let dec = oracle_dequant_row_f64(ty, &raw[r * rb..(r + 1) * rb], cols);
        out.extend_from_slice(&dec);
    }
    Ok(out)
}

#[inline]
pub fn oracle_sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn oracle_silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

pub fn oracle_rmsnorm_no_weight_f64(x: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    let mut sum_sq = 0.0f64;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0 / (sum_sq / (n as f64) + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub fn oracle_rmsnorm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), w.len());
    let n = x.len();
    let mut sum_sq = 0.0f64;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0 / (sum_sq / (n as f64) + eps).sqrt();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(x[i] * inv * w[i]);
    }
    out
}

pub fn oracle_matvec_f64(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    let mut out = vec![0.0f64; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

pub fn oracle_rope_norm_interleaved_f64(
    vec: &mut [f64],
    head_dim: usize,
    pos: usize,
    freq_base: f64,
) {
    assert_eq!(vec.len() % head_dim, 0);
    assert_eq!(head_dim % 2, 0);
    let n_heads = vec.len() / head_dim;
    let half = head_dim / 2;
    let pos_f = pos as f64;
    for h in 0..n_heads {
        let base = h * head_dim;
        for k in 0..half {
            let inv_freq = freq_base.powf(-(2.0 * (k as f64)) / (head_dim as f64));
            let theta = pos_f * inv_freq;
            let (s, c) = theta.sin_cos();
            let x0 = vec[base + 2 * k];
            let x1 = vec[base + 2 * k + 1];
            vec[base + 2 * k] = x0 * c - x1 * s;
            vec[base + 2 * k + 1] = x0 * s + x1 * c;
        }
    }
}

pub fn oracle_rope_neox_rotate_half_f64(
    vec: &mut [f64],
    head_dim: usize,
    pos: usize,
    freq_base: f64,
) {
    assert_eq!(vec.len() % head_dim, 0);
    assert_eq!(head_dim % 2, 0);
    let n_heads = vec.len() / head_dim;
    let half = head_dim / 2;
    let pos_f = pos as f64;
    for h in 0..n_heads {
        let base = h * head_dim;
        for k in 0..half {
            let inv_freq = freq_base.powf(-(2.0 * (k as f64)) / (head_dim as f64));
            let theta = pos_f * inv_freq;
            let (s, c) = theta.sin_cos();
            let x0 = vec[base + k];
            let x1 = vec[base + half + k];
            vec[base + k] = x0 * c - x1 * s;
            vec[base + half + k] = x0 * s + x1 * c;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_dflash2_conv_f64(
    hidden: &[Vec<f64>],
    dynamic: &[Vec<f64>],
    base: &[f64],
    d: usize,
    conv_k: usize,
    conv_g: usize,
    side: usize,
) -> Vec<Vec<f64>> {
    let block_size = hidden.len();
    assert_eq!(dynamic.len(), block_size);
    assert_eq!(d % conv_g, 0);
    assert!(side < 2);
    let n_groups = d / conv_g;
    assert_eq!(base.len(), d * conv_k * 2);
    let n_taps = conv_k.min(block_size);
    let mut out = vec![vec![0.0f64; d]; block_size];
    for p in 0..block_size {
        assert_eq!(hidden[p].len(), d);
        assert_eq!(dynamic[p].len(), n_groups * conv_k * 2);
        for c in 0..d {
            let g = c / conv_g;
            let mut acc = 0.0f64;
            for tap in 0..n_taps {
                if p >= tap {
                    let b_val = base[side * (conv_k * d) + tap * d + c];
                    let d_val = dynamic[p][side * (conv_k * n_groups) + tap * n_groups + g];
                    acc += (b_val + d_val) * hidden[p - tap][c];
                }
            }
            out[p][c] = acc;
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct OracleMuseLayerF64 {
    pub is_swa: bool,
    pub attn_norm: Vec<f64>,
    pub attn_post_norm: Vec<f64>,
    pub attn_q: Vec<f64>,
    pub attn_k: Vec<f64>,
    pub attn_v: Vec<f64>,
    pub attn_gate: Vec<f64>,
    pub attn_output: Vec<f64>,
    pub attn_q_norm: Vec<f64>,
    pub attn_k_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub ffn_post_norm: Vec<f64>,
    pub ffn_gate: Vec<f64>,
    pub ffn_up: Vec<f64>,
    pub ffn_down: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleMuseModelF64 {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub vocab_size: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_freq_base: f64,
    pub rms_eps: f64,
    pub post_norm_eps: f64,
    pub logit_scale: f64,
    pub final_logit_softcapping: f64,
    pub token_embd: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub output: Vec<f64>,
    pub layers: Vec<OracleMuseLayerF64>,
}

#[derive(Clone, Debug)]
pub struct OracleMuseKvLayerF64 {
    pub k_rows: Vec<Vec<f64>>,
    pub v_rows: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct OracleMuseStateF64 {
    pub pos: usize,
    pub kv_layers: Vec<OracleMuseKvLayerF64>,
}

#[derive(Clone, Debug)]
pub struct OracleMuseStepOutputF64 {
    pub embd_norm: Vec<f64>,
    pub attn_norm_0: Vec<f64>,
    pub q_normed_0: Vec<f64>,
    pub q_rope_0: Vec<f64>,
    pub attn_gate_sig_0: Vec<f64>,
    pub attn_post_norm_0: Vec<f64>,
    pub ffn_post_norm_0: Vec<f64>,
    pub layer_inputs: Vec<Vec<f64>>,
    pub layer_outputs: Vec<Vec<f64>>,
    pub result_norm: Vec<f64>,
    pub logits: Vec<f64>,
    pub greedy_tok: usize,
    pub top1_margin: f64,
}

fn gguf_req_u64(m: &GgufModel, key: &str) -> Result<usize, String> {
    let v = m
        .meta(key)
        .ok_or_else(|| format!("missing GGUF KV {key}"))?;
    match v {
        ti_format::gguf::GgufValue::U32(x) => Ok(*x as usize),
        ti_format::gguf::GgufValue::I32(x) if *x >= 0 => Ok(*x as usize),
        ti_format::gguf::GgufValue::U64(x) => Ok(*x as usize),
        ti_format::gguf::GgufValue::I64(x) if *x >= 0 => Ok(*x as usize),
        other => Err(format!("unexpected type for {key}: {other:?}")),
    }
}

fn gguf_opt_f64(m: &GgufModel, key: &str, default_val: f64) -> Result<f64, String> {
    let Some(v) = m.meta(key) else {
        return Ok(default_val);
    };
    match v {
        ti_format::gguf::GgufValue::F32(x) => Ok(*x as f64),
        ti_format::gguf::GgufValue::F64(x) => Ok(*x),
        other => Err(format!("unexpected float type for {key}: {other:?}")),
    }
}

fn gguf_req_bool_vec(m: &GgufModel, key: &str) -> Result<Vec<bool>, String> {
    let v = m
        .meta(key)
        .ok_or_else(|| format!("missing GGUF KV {key}"))?;
    match v {
        ti_format::gguf::GgufValue::Array(ti_format::gguf::GgufArray::Bool(a)) => Ok(a.clone()),
        ti_format::gguf::GgufValue::Array(ti_format::gguf::GgufArray::U32(a)) => {
            Ok(a.iter().map(|&x| x != 0).collect())
        }
        ti_format::gguf::GgufValue::Array(ti_format::gguf::GgufArray::I32(a)) => {
            Ok(a.iter().map(|&x| x != 0).collect())
        }
        other => Err(format!("unexpected bool array for {key}: {other:?}")),
    }
}

fn gguf_req_usize_vec(m: &GgufModel, key: &str) -> Result<Vec<usize>, String> {
    let v = m
        .meta(key)
        .ok_or_else(|| format!("missing GGUF KV {key}"))?;
    match v {
        ti_format::gguf::GgufValue::Array(ti_format::gguf::GgufArray::U32(a)) => {
            Ok(a.iter().map(|&x| x as usize).collect())
        }
        ti_format::gguf::GgufValue::Array(ti_format::gguf::GgufArray::I32(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for &x in a {
                if x < 0 {
                    return Err(format!("negative element {x} in {key}"));
                }
                out.push(x as usize);
            }
            Ok(out)
        }
        ti_format::gguf::GgufValue::Array(ti_format::gguf::GgufArray::U64(a)) => {
            Ok(a.iter().map(|&x| x as usize).collect())
        }
        other => Err(format!("unexpected int array for {key}: {other:?}")),
    }
}

fn read_gguf_vec_f64(m: &GgufModel, name: &str, expected_len: usize) -> Result<Vec<f64>, String> {
    let info = m
        .tensor_info(name)
        .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
    let bytes = m
        .tensor_bytes(name)
        .ok_or_else(|| format!("unmapped GGUF tensor {name}"))?;
    Ok(oracle_dequant_row_f64(info.ggml_type, bytes, expected_len))
}

fn read_gguf_mat_f64(
    m: &GgufModel,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f64>, String> {
    let info = m
        .tensor_info(name)
        .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
    let bytes = m
        .tensor_bytes(name)
        .ok_or_else(|| format!("unmapped GGUF tensor {name}"))?;
    oracle_dequant_matrix_f64(info.ggml_type, bytes, rows, cols)
}

impl OracleMuseModelF64 {
    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let n_layer = gguf_req_u64(m, "muse-glimmer.block_count")?;
        let n_embd = gguf_req_u64(m, "muse-glimmer.embedding_length")?;
        let n_ff = gguf_req_u64(m, "muse-glimmer.feed_forward_length")?;
        let n_head = gguf_req_u64(m, "muse-glimmer.attention.head_count")?;
        let n_head_kv = gguf_req_u64(m, "muse-glimmer.attention.head_count_kv")?;
        let head_dim = gguf_req_u64(m, "muse-glimmer.attention.key_length")?;
        let sliding_window = gguf_req_u64(m, "muse-glimmer.attention.sliding_window")?;
        let swa_pattern = gguf_req_bool_vec(m, "muse-glimmer.attention.sliding_window_pattern")?;
        if swa_pattern.len() != n_layer {
            return Err(format!(
                "swa_pattern len {} != n_layer {n_layer}",
                swa_pattern.len()
            ));
        }
        let rope_freq_base =
            gguf_opt_f64(m, "muse-glimmer.rope.freq_base", MUSE_DEFAULT_ROPE_FREQ_BASE_F64)?;
        let rms_eps = gguf_opt_f64(
            m,
            "muse-glimmer.attention.layer_norm_rms_epsilon",
            MUSE_DEFAULT_RMS_EPS_F64,
        )?;
        let logit_scale =
            gguf_opt_f64(m, "muse-glimmer.logit_scale", MUSE_DEFAULT_LOGIT_SCALE_F64)?;
        let final_logit_softcapping = gguf_opt_f64(
            m,
            "muse-glimmer.final_logit_softcapping",
            MUSE_DEFAULT_SOFTCAP_F64,
        )?;

        let emb_info = m
            .tensor_info("token_embd.weight")
            .ok_or_else(|| "missing token_embd.weight".to_string())?;
        let vocab_size = emb_info.dims.get(1).copied().unwrap_or(0) as usize;
        let token_embd = read_gguf_mat_f64(m, "token_embd.weight", vocab_size, n_embd)?;
        let output_norm = read_gguf_vec_f64(m, "output_norm.weight", n_embd)?;
        let output = read_gguf_mat_f64(m, "output.weight", vocab_size, n_embd)?;

        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            layers.push(OracleMuseLayerF64 {
                is_swa: swa_pattern[il],
                attn_norm: read_gguf_vec_f64(m, &format!("blk.{il}.attn_norm.weight"), n_embd)?,
                attn_post_norm: read_gguf_vec_f64(
                    m,
                    &format!("blk.{il}.post_attention_norm.weight"),
                    n_embd,
                )?,
                attn_q: read_gguf_mat_f64(m, &format!("blk.{il}.attn_q.weight"), q_dim, n_embd)?,
                attn_k: read_gguf_mat_f64(m, &format!("blk.{il}.attn_k.weight"), kv_dim, n_embd)?,
                attn_v: read_gguf_mat_f64(m, &format!("blk.{il}.attn_v.weight"), kv_dim, n_embd)?,
                attn_gate: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.attn_gate.weight"),
                    q_dim,
                    n_embd,
                )?,
                attn_output: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.attn_output.weight"),
                    n_embd,
                    q_dim,
                )?,
                attn_q_norm: read_gguf_vec_f64(
                    m,
                    &format!("blk.{il}.attn_q_norm.weight"),
                    head_dim,
                )?,
                attn_k_norm: read_gguf_vec_f64(
                    m,
                    &format!("blk.{il}.attn_k_norm.weight"),
                    head_dim,
                )?,
                ffn_norm: read_gguf_vec_f64(m, &format!("blk.{il}.ffn_norm.weight"), n_embd)?,
                ffn_post_norm: read_gguf_vec_f64(
                    m,
                    &format!("blk.{il}.post_ffw_norm.weight"),
                    n_embd,
                )?,
                ffn_gate: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.ffn_gate.weight"),
                    n_ff,
                    n_embd,
                )?,
                ffn_up: read_gguf_mat_f64(m, &format!("blk.{il}.ffn_up.weight"), n_ff, n_embd)?,
                ffn_down: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.ffn_down.weight"),
                    n_embd,
                    n_ff,
                )?,
            });
        }

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            vocab_size,
            n_head,
            n_head_kv,
            head_dim,
            sliding_window,
            rope_freq_base,
            rms_eps,
            post_norm_eps: MUSE_POST_NORM_EPS_F64,
            logit_scale,
            final_logit_softcapping,
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    pub fn new_state(&self) -> OracleMuseStateF64 {
        OracleMuseStateF64 {
            pos: 0,
            kv_layers: (0..self.n_layer)
                .map(|_| OracleMuseKvLayerF64 {
                    k_rows: Vec::new(),
                    v_rows: Vec::new(),
                })
                .collect(),
        }
    }

    pub fn forward_token(
        &self,
        st: &mut OracleMuseStateF64,
        tok: usize,
    ) -> OracleMuseStepOutputF64 {
        assert!(tok < self.vocab_size);
        let d = self.n_embd;
        let hd = self.head_dim;
        let q_dim = self.n_head * hd;
        let kv_dim = self.n_head_kv * hd;
        let gqa_group = self.n_head / self.n_head_kv;
        let kq_scale = 1.0 / (hd as f64).sqrt();
        let pos = st.pos;

        let raw_emb = &self.token_embd[tok * d..(tok + 1) * d];
        let mut h = oracle_rmsnorm_no_weight_f64(raw_emb, self.rms_eps);
        let embd_norm = h.clone();

        let mut attn_norm_0 = Vec::new();
        let mut q_normed_0 = Vec::new();
        let mut q_rope_0 = Vec::new();
        let mut attn_gate_sig_0 = Vec::new();
        let mut attn_post_norm_0 = Vec::new();
        let mut ffn_post_norm_0 = Vec::new();
        let mut layer_inputs = Vec::with_capacity(self.n_layer);
        let mut layer_outputs = Vec::with_capacity(self.n_layer);

        for il in 0..self.n_layer {
            let layer = &self.layers[il];
            layer_inputs.push(h.clone());
            let inp_sa = h.clone();

            let attn_inp = oracle_rmsnorm_f64(&h, &layer.attn_norm, self.rms_eps);
            if il == 0 {
                attn_norm_0 = attn_inp.clone();
            }

            let mut q = oracle_matvec_f64(&layer.attn_q, q_dim, d, &attn_inp);
            let mut k = oracle_matvec_f64(&layer.attn_k, kv_dim, d, &attn_inp);
            let v = oracle_matvec_f64(&layer.attn_v, kv_dim, d, &attn_inp);

            for head in 0..self.n_head {
                let normed =
                    oracle_rmsnorm_f64(&q[head * hd..(head + 1) * hd], &layer.attn_q_norm, self.rms_eps);
                q[head * hd..(head + 1) * hd].copy_from_slice(&normed);
            }
            for kh in 0..self.n_head_kv {
                let normed =
                    oracle_rmsnorm_f64(&k[kh * hd..(kh + 1) * hd], &layer.attn_k_norm, self.rms_eps);
                k[kh * hd..(kh + 1) * hd].copy_from_slice(&normed);
            }
            if il == 0 {
                q_normed_0 = q.clone();
            }

            if layer.is_swa {
                oracle_rope_norm_interleaved_f64(&mut q, hd, pos, self.rope_freq_base);
                oracle_rope_norm_interleaved_f64(&mut k, hd, pos, self.rope_freq_base);
            }
            if il == 0 {
                q_rope_0 = q.clone();
            }

            st.kv_layers[il].k_rows.push(k);
            st.kv_layers[il].v_rows.push(v);

            let kv_start = if layer.is_swa {
                pos.saturating_sub(self.sliding_window.saturating_sub(1))
            } else {
                0
            };

            let mut sdpa_out = vec![0.0f64; q_dim];
            for head in 0..self.n_head {
                let kv_h = head / gqa_group;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(pos + 1 - kv_start);
                let mut max_s = f64::NEG_INFINITY;
                for ik in kv_start..=pos {
                    let kh_vec = &st.kv_layers[il].k_rows[ik][kv_h * hd..(kv_h + 1) * hd];
                    let mut dot = 0.0f64;
                    for i in 0..hd {
                        dot += qh[i] * kh_vec[i];
                    }
                    let sc = dot * kq_scale;
                    if sc > max_s {
                        max_s = sc;
                    }
                    scores.push(sc);
                }
                let mut exps = Vec::with_capacity(scores.len());
                let mut sum_e = 0.0f64;
                for sc in scores {
                    let e = (sc - max_s).exp();
                    sum_e += e;
                    exps.push(e);
                }
                let inv_sum = 1.0 / sum_e;
                let dst = &mut sdpa_out[head * hd..(head + 1) * hd];
                for (m, ik) in (kv_start..=pos).enumerate() {
                    let p = exps[m] * inv_sum;
                    let vh_vec = &st.kv_layers[il].v_rows[ik][kv_h * hd..(kv_h + 1) * hd];
                    for i in 0..hd {
                        dst[i] += p * vh_vec[i];
                    }
                }
            }

            let gate_raw = oracle_matvec_f64(&layer.attn_gate, q_dim, d, &attn_inp);
            let gate_sig: Vec<f64> = gate_raw.into_iter().map(oracle_sigmoid_f64).collect();
            if il == 0 {
                attn_gate_sig_0 = gate_sig.clone();
            }
            let gated: Vec<f64> = sdpa_out
                .iter()
                .zip(gate_sig.iter())
                .map(|(&a, &g)| a * g)
                .collect();
            let attn_proj = oracle_matvec_f64(&layer.attn_output, d, q_dim, &gated);
            let attn_post = oracle_rmsnorm_f64(&attn_proj, &layer.attn_post_norm, self.post_norm_eps);
            if il == 0 {
                attn_post_norm_0 = attn_post.clone();
            }
            let ffn_inp: Vec<f64> = inp_sa
                .iter()
                .zip(attn_post.iter())
                .map(|(&a, &b)| a + b)
                .collect();

            let ffn_pre = oracle_rmsnorm_f64(&ffn_inp, &layer.ffn_norm, self.rms_eps);
            let fg = oracle_matvec_f64(&layer.ffn_gate, self.n_ff, d, &ffn_pre);
            let fu = oracle_matvec_f64(&layer.ffn_up, self.n_ff, d, &ffn_pre);
            let fmid: Vec<f64> = fg
                .iter()
                .zip(fu.iter())
                .map(|(&g, &u)| oracle_silu_f64(g) * u)
                .collect();
            let fout = oracle_matvec_f64(&layer.ffn_down, d, self.n_ff, &fmid);
            let ffn_post = oracle_rmsnorm_f64(&fout, &layer.ffn_post_norm, self.post_norm_eps);
            if il == 0 {
                ffn_post_norm_0 = ffn_post.clone();
            }
            h = ffn_inp
                .iter()
                .zip(ffn_post.iter())
                .map(|(&a, &b)| a + b)
                .collect();
            layer_outputs.push(h.clone());
        }

        let result_norm = oracle_rmsnorm_f64(&h, &self.output_norm, self.rms_eps);
        let mut logits = oracle_matvec_f64(&self.output, self.vocab_size, d, &result_norm);
        for v in &mut logits {
            *v *= self.logit_scale;
            if self.final_logit_softcapping > 0.0 {
                *v = self.final_logit_softcapping * (*v / self.final_logit_softcapping).tanh();
            }
        }
        let greedy_tok = argmax_f64(&logits);
        let top1_margin = top1_margin_f64(&logits);
        st.pos += 1;

        OracleMuseStepOutputF64 {
            embd_norm,
            attn_norm_0,
            q_normed_0,
            q_rope_0,
            attn_gate_sig_0,
            attn_post_norm_0,
            ffn_post_norm_0,
            layer_inputs,
            layer_outputs,
            result_norm,
            logits,
            greedy_tok,
            top1_margin,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OracleDFlash2LayerF64 {
    pub is_swa: bool,
    pub attn_norm: Vec<f64>,
    pub attn_conv_base: Vec<f64>,
    pub attn_conv_proj: Vec<f64>,
    pub attn_q: Vec<f64>,
    pub attn_k: Vec<f64>,
    pub attn_v: Vec<f64>,
    pub attn_output: Vec<f64>,
    pub attn_q_norm: Vec<f64>,
    pub attn_k_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub ffn_conv_base: Vec<f64>,
    pub ffn_conv_proj: Vec<f64>,
    pub ffn_gate: Vec<f64>,
    pub ffn_up: Vec<f64>,
    pub ffn_down: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleDFlash2ModelF64 {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub vocab_size: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_freq_base: f64,
    pub rms_eps: f64,
    pub block_size: usize,
    pub mask_token_id: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layers: Vec<usize>,
    pub fc: Vec<f64>,
    pub enc_output_norm: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub selector_hidden: Vec<f64>,
    pub selector_prev: Vec<f64>,
    pub selector_next: Vec<f64>,
    pub layers: Vec<OracleDFlash2LayerF64>,
}

#[derive(Clone, Debug)]
pub struct OracleDFlash2KvEntryF64 {
    pub pos: usize,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleDFlash2StateF64 {
    pub kv_layers: Vec<Vec<OracleDFlash2KvEntryF64>>,
}

#[derive(Clone, Debug)]
pub struct OracleDFlash2DraftOutputF64 {
    pub block_logits: Vec<Vec<f64>>,
    pub candidates: Vec<Vec<usize>>,
    pub draft_tokens: Vec<usize>,
    pub min_selector_margin: f64,
}

impl OracleDFlash2ModelF64 {
    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let n_layer = gguf_req_u64(m, "dflash.block_count")?;
        let n_embd = gguf_req_u64(m, "dflash.embedding_length")?;
        let n_ff = gguf_req_u64(m, "dflash.feed_forward_length")?;
        let n_head = gguf_req_u64(m, "dflash.attention.head_count")?;
        let n_head_kv = gguf_req_u64(m, "dflash.attention.head_count_kv")?;
        let head_dim = gguf_req_u64(m, "dflash.attention.key_length")?;
        let sliding_window = gguf_req_u64(m, "dflash.attention.sliding_window")?;
        let swa_pattern = gguf_req_bool_vec(m, "dflash.attention.sliding_window_pattern")?;
        if swa_pattern.len() != n_layer {
            return Err(format!(
                "dflash swa_pattern len {} != n_layer {n_layer}",
                swa_pattern.len()
            ));
        }
        let rope_freq_base =
            gguf_opt_f64(m, "dflash.rope.freq_base", MUSE_DEFAULT_ROPE_FREQ_BASE_F64)?;
        let rms_eps = gguf_opt_f64(
            m,
            "dflash.attention.layer_norm_rms_epsilon",
            MUSE_DEFAULT_RMS_EPS_F64,
        )?;
        let block_size = gguf_req_u64(m, "dflash.block_size")?;
        let conv_kernel_size = gguf_req_u64(m, "dflash.conv_kernel_size")?;
        let conv_group_size = gguf_req_u64(m, "dflash.conv_group_size")?;
        let selector_rank = gguf_req_u64(m, "dflash.selector_rank")?;
        let selector_top_k = gguf_req_u64(m, "dflash.selector_top_k")?;
        let target_layers = gguf_req_usize_vec(m, "dflash.target_layers")?;
        let mask_token_id = gguf_req_u64(m, "tokenizer.ggml.mask_token_id")?;

        let prev_info = m
            .tensor_info("selector_predecessor.weight")
            .ok_or_else(|| "missing selector_predecessor.weight".to_string())?;
        let vocab_size = prev_info.dims.get(1).copied().unwrap_or(0) as usize;
        let fc_in = target_layers.len() * n_embd;
        let fc = read_gguf_mat_f64(m, "fc.weight", n_embd, fc_in)?;
        let enc_output_norm = read_gguf_vec_f64(m, "enc.output_norm.weight", n_embd)?;
        let output_norm = read_gguf_vec_f64(m, "output_norm.weight", n_embd)?;
        let selector_hidden =
            read_gguf_mat_f64(m, "selector_hidden.weight", selector_rank, n_embd)?;
        let selector_prev =
            read_gguf_mat_f64(m, "selector_predecessor.weight", vocab_size, selector_rank)?;
        let selector_next =
            read_gguf_mat_f64(m, "selector_successor.weight", vocab_size, selector_rank)?;

        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let n_groups = n_embd / conv_group_size;
        let conv_proj_out = 2 * conv_kernel_size * n_groups;
        let conv_base_len = n_embd * conv_kernel_size * 2;
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            layers.push(OracleDFlash2LayerF64 {
                is_swa: swa_pattern[il],
                attn_norm: read_gguf_vec_f64(m, &format!("blk.{il}.attn_norm.weight"), n_embd)?,
                attn_conv_base: read_gguf_vec_f64(
                    m,
                    &format!("blk.{il}.attn_conv_base"),
                    conv_base_len,
                )?,
                attn_conv_proj: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.attn_conv_proj.weight"),
                    conv_proj_out,
                    n_embd,
                )?,
                attn_q: read_gguf_mat_f64(m, &format!("blk.{il}.attn_q.weight"), q_dim, n_embd)?,
                attn_k: read_gguf_mat_f64(m, &format!("blk.{il}.attn_k.weight"), kv_dim, n_embd)?,
                attn_v: read_gguf_mat_f64(m, &format!("blk.{il}.attn_v.weight"), kv_dim, n_embd)?,
                attn_output: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.attn_output.weight"),
                    n_embd,
                    q_dim,
                )?,
                attn_q_norm: read_gguf_vec_f64(
                    m,
                    &format!("blk.{il}.attn_q_norm.weight"),
                    head_dim,
                )?,
                attn_k_norm: read_gguf_vec_f64(
                    m,
                    &format!("blk.{il}.attn_k_norm.weight"),
                    head_dim,
                )?,
                ffn_norm: read_gguf_vec_f64(m, &format!("blk.{il}.ffn_norm.weight"), n_embd)?,
                ffn_conv_base: read_gguf_vec_f64(
                    m,
                    &format!("blk.{il}.ffn_conv_base"),
                    conv_base_len,
                )?,
                ffn_conv_proj: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.ffn_conv_proj.weight"),
                    conv_proj_out,
                    n_embd,
                )?,
                ffn_gate: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.ffn_gate.weight"),
                    n_ff,
                    n_embd,
                )?,
                ffn_up: read_gguf_mat_f64(m, &format!("blk.{il}.ffn_up.weight"), n_ff, n_embd)?,
                ffn_down: read_gguf_mat_f64(
                    m,
                    &format!("blk.{il}.ffn_down.weight"),
                    n_embd,
                    n_ff,
                )?,
            });
        }

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            vocab_size,
            n_head,
            n_head_kv,
            head_dim,
            sliding_window,
            rope_freq_base,
            rms_eps,
            block_size,
            mask_token_id,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            target_layers,
            fc,
            enc_output_norm,
            output_norm,
            selector_hidden,
            selector_prev,
            selector_next,
            layers,
        })
    }

    pub fn new_state(&self) -> OracleDFlash2StateF64 {
        OracleDFlash2StateF64 {
            kv_layers: (0..self.n_layer).map(|_| Vec::new()).collect(),
        }
    }

    pub fn inject_target_step(
        &self,
        st: &mut OracleDFlash2StateF64,
        pos: usize,
        target_layer_inputs: &[Vec<f64>],
    ) {
        let d = self.n_embd;
        let hd = self.head_dim;
        let kv_dim = self.n_head_kv * hd;
        let mut concat = Vec::with_capacity(self.target_layers.len() * d);
        for &tl in &self.target_layers {
            concat.extend_from_slice(&target_layer_inputs[tl]);
        }
        let fc_out = oracle_matvec_f64(&self.fc, d, concat.len(), &concat);
        let inp_g = oracle_rmsnorm_f64(&fc_out, &self.enc_output_norm, self.rms_eps);

        for il in 0..self.n_layer {
            let layer = &self.layers[il];
            let mut k = oracle_matvec_f64(&layer.attn_k, kv_dim, d, &inp_g);
            let v = oracle_matvec_f64(&layer.attn_v, kv_dim, d, &inp_g);
            for kh in 0..self.n_head_kv {
                let normed =
                    oracle_rmsnorm_f64(&k[kh * hd..(kh + 1) * hd], &layer.attn_k_norm, self.rms_eps);
                k[kh * hd..(kh + 1) * hd].copy_from_slice(&normed);
            }
            oracle_rope_neox_rotate_half_f64(&mut k, hd, pos, self.rope_freq_base);
            st.kv_layers[il].push(OracleDFlash2KvEntryF64 { pos, k, v });
        }
    }

    pub fn draft_block(
        &self,
        target: &OracleMuseModelF64,
        st: &OracleDFlash2StateF64,
        anchor_tok: usize,
        pos0: usize,
        block_size: usize,
    ) -> OracleDFlash2DraftOutputF64 {
        assert!(block_size >= 2 && block_size <= self.block_size);
        let d = self.n_embd;
        let hd = self.head_dim;
        let q_dim = self.n_head * hd;
        let kv_dim = self.n_head_kv * hd;
        let gqa_group = self.n_head / self.n_head_kv;
        let kq_scale = 1.0 / (hd as f64).sqrt();
        let n_groups = d / self.conv_group_size;
        let conv_proj_out = 2 * self.conv_kernel_size * n_groups;

        let mut tokens = vec![self.mask_token_id; block_size];
        tokens[0] = anchor_tok;
        let mut inp_l: Vec<Vec<f64>> = tokens
            .iter()
            .map(|&t| target.token_embd[t * d..(t + 1) * d].to_vec())
            .collect();

        for il in 0..self.n_layer {
            let layer = &self.layers[il];
            let noise_norm: Vec<Vec<f64>> = inp_l
                .iter()
                .map(|x| oracle_rmsnorm_f64(x, &layer.attn_norm, self.rms_eps))
                .collect();
            let attn_dynamic: Vec<Vec<f64>> = noise_norm
                .iter()
                .map(|x| oracle_matvec_f64(&layer.attn_conv_proj, conv_proj_out, d, x))
                .collect();
            let conv_in = oracle_dflash2_conv_f64(
                &noise_norm,
                &attn_dynamic,
                &layer.attn_conv_base,
                d,
                self.conv_kernel_size,
                self.conv_group_size,
                0,
            );

            let mut qs = Vec::with_capacity(block_size);
            let mut ks = Vec::with_capacity(block_size);
            let mut vs = Vec::with_capacity(block_size);
            for p in 0..block_size {
                let mut q = oracle_matvec_f64(&layer.attn_q, q_dim, d, &conv_in[p]);
                let mut k = oracle_matvec_f64(&layer.attn_k, kv_dim, d, &conv_in[p]);
                let v = oracle_matvec_f64(&layer.attn_v, kv_dim, d, &conv_in[p]);
                for head in 0..self.n_head {
                    let nq = oracle_rmsnorm_f64(
                        &q[head * hd..(head + 1) * hd],
                        &layer.attn_q_norm,
                        self.rms_eps,
                    );
                    q[head * hd..(head + 1) * hd].copy_from_slice(&nq);
                }
                for kh in 0..self.n_head_kv {
                    let nk = oracle_rmsnorm_f64(
                        &k[kh * hd..(kh + 1) * hd],
                        &layer.attn_k_norm,
                        self.rms_eps,
                    );
                    k[kh * hd..(kh + 1) * hd].copy_from_slice(&nk);
                }
                oracle_rope_neox_rotate_half_f64(&mut q, hd, pos0 + p, self.rope_freq_base);
                oracle_rope_neox_rotate_half_f64(&mut k, hd, pos0 + p, self.rope_freq_base);
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            let mut attn_proj_rows = Vec::with_capacity(block_size);
            for p in 0..block_size {
                let pos_q = pos0 + p;
                let mut sdpa_out = vec![0.0f64; q_dim];
                let mut valid_kv: Vec<(&[f64], &[f64])> = Vec::new();
                for entry in &st.kv_layers[il] {
                    if !layer.is_swa || pos_q < entry.pos + self.sliding_window {
                        valid_kv.push((entry.k.as_slice(), entry.v.as_slice()));
                    }
                }
                for j in 0..block_size {
                    let pos_k = pos0 + j;
                    if !layer.is_swa || pos_q < pos_k + self.sliding_window {
                        valid_kv.push((ks[j].as_slice(), vs[j].as_slice()));
                    }
                }
                for head in 0..self.n_head {
                    let kv_h = head / gqa_group;
                    let qh = &qs[p][head * hd..(head + 1) * hd];
                    let mut scores = Vec::with_capacity(valid_kv.len());
                    let mut max_s = f64::NEG_INFINITY;
                    for &(k_row, _) in &valid_kv {
                        let kh_vec = &k_row[kv_h * hd..(kv_h + 1) * hd];
                        let mut dot = 0.0f64;
                        for i in 0..hd {
                            dot += qh[i] * kh_vec[i];
                        }
                        let sc = dot * kq_scale;
                        if sc > max_s {
                            max_s = sc;
                        }
                        scores.push(sc);
                    }
                    let mut exps = Vec::with_capacity(scores.len());
                    let mut sum_e = 0.0f64;
                    for sc in scores {
                        let e = (sc - max_s).exp();
                        sum_e += e;
                        exps.push(e);
                    }
                    let inv_sum = 1.0 / sum_e;
                    let dst = &mut sdpa_out[head * hd..(head + 1) * hd];
                    for (m, &(_, v_row)) in valid_kv.iter().enumerate() {
                        let prob = exps[m] * inv_sum;
                        let vh_vec = &v_row[kv_h * hd..(kv_h + 1) * hd];
                        for i in 0..hd {
                            dst[i] += prob * vh_vec[i];
                        }
                    }
                }
                attn_proj_rows.push(oracle_matvec_f64(&layer.attn_output, d, q_dim, &sdpa_out));
            }

            let attn_conv_out = oracle_dflash2_conv_f64(
                &attn_proj_rows,
                &attn_dynamic,
                &layer.attn_conv_base,
                d,
                self.conv_kernel_size,
                self.conv_group_size,
                1,
            );
            let ffn_inp: Vec<Vec<f64>> = (0..block_size)
                .map(|p| {
                    inp_l[p]
                        .iter()
                        .zip(attn_conv_out[p].iter())
                        .map(|(&a, &b)| a + b)
                        .collect()
                })
                .collect();

            let ffn_normed: Vec<Vec<f64>> = ffn_inp
                .iter()
                .map(|x| oracle_rmsnorm_f64(x, &layer.ffn_norm, self.rms_eps))
                .collect();
            let ffn_dynamic: Vec<Vec<f64>> = ffn_normed
                .iter()
                .map(|x| oracle_matvec_f64(&layer.ffn_conv_proj, conv_proj_out, d, x))
                .collect();
            let ffn_conv_in = oracle_dflash2_conv_f64(
                &ffn_normed,
                &ffn_dynamic,
                &layer.ffn_conv_base,
                d,
                self.conv_kernel_size,
                self.conv_group_size,
                0,
            );
            let ffn_mid_out: Vec<Vec<f64>> = ffn_conv_in
                .iter()
                .map(|x| {
                    let g = oracle_matvec_f64(&layer.ffn_gate, self.n_ff, d, x);
                    let u = oracle_matvec_f64(&layer.ffn_up, self.n_ff, d, x);
                    let m: Vec<f64> = g
                        .iter()
                        .zip(u.iter())
                        .map(|(&gv, &uv)| oracle_silu_f64(gv) * uv)
                        .collect();
                    oracle_matvec_f64(&layer.ffn_down, d, self.n_ff, &m)
                })
                .collect();
            let ffn_conv_out = oracle_dflash2_conv_f64(
                &ffn_mid_out,
                &ffn_dynamic,
                &layer.ffn_conv_base,
                d,
                self.conv_kernel_size,
                self.conv_group_size,
                1,
            );
            inp_l = (0..block_size)
                .map(|p| {
                    ffn_inp[p]
                        .iter()
                        .zip(ffn_conv_out[p].iter())
                        .map(|(&a, &b)| a + b)
                        .collect()
                })
                .collect();
        }

        let embd: Vec<Vec<f64>> = inp_l
            .iter()
            .map(|x| oracle_rmsnorm_f64(x, &self.output_norm, self.rms_eps))
            .collect();
        let block_logits: Vec<Vec<f64>> = embd
            .iter()
            .map(|e| oracle_matvec_f64(&target.output, self.vocab_size, d, e))
            .collect();

        let top_k = self.selector_top_k;
        let rank = self.selector_rank;
        let mut candidates: Vec<Vec<usize>> = Vec::with_capacity(block_size);
        let mut unaries: Vec<Vec<f64>> = Vec::with_capacity(block_size);
        let mut gates: Vec<Vec<f64>> = Vec::with_capacity(block_size);
        let mut min_selector_margin = f64::INFINITY;
        for p in 0..block_size {
            let mut order: Vec<(usize, f64)> =
                block_logits[p].iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if top_k < order.len() {
                let bnd = (order[top_k - 1].1 - order[top_k].1).abs();
                if bnd < min_selector_margin {
                    min_selector_margin = bnd;
                }
            }
            order.truncate(top_k);
            candidates.push(order.iter().map(|&(id, _)| id).collect());
            unaries.push(order.iter().map(|&(_, sc)| sc).collect());
            gates.push(oracle_matvec_f64(&self.selector_hidden, rank, d, &embd[p]));
        }

        let mut draft_tokens = Vec::with_capacity(block_size - 1);
        let mut prev_tok = anchor_tok;
        for p in 1..block_size {
            let prev_vec = &self.selector_prev[prev_tok * rank..(prev_tok + 1) * rank];
            let cond: Vec<f64> = prev_vec
                .iter()
                .zip(gates[p].iter())
                .map(|(&pv, &gv)| pv * gv)
                .collect();
            let mut scores = Vec::with_capacity(top_k);
            for c in 0..top_k {
                let cid = candidates[p][c];
                let next_vec = &self.selector_next[cid * rank..(cid + 1) * rank];
                let mut dot = 0.0f64;
                for r in 0..rank {
                    dot += next_vec[r] * cond[r];
                }
                scores.push(unaries[p][c] + dot);
            }
            let margin = top1_margin_f64(&scores);
            if margin < min_selector_margin {
                min_selector_margin = margin;
            }
            let best_c = argmax_f64(&scores);
            prev_tok = candidates[p][best_c];
            draft_tokens.push(prev_tok);
        }

        OracleDFlash2DraftOutputF64 {
            block_logits,
            candidates,
            draft_tokens,
            min_selector_margin,
        }
    }
}

enum SynthKv {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    BoolArr(Vec<bool>),
    U32Arr(Vec<u32>),
    StrArr(Vec<String>),
}

struct SynthTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

pub struct SynthMuseGgufBuilder {
    kvs: Vec<(String, SynthKv)>,
    tensors: Vec<SynthTensor>,
    trailing_unit_dims: bool,
}

impl SynthMuseGgufBuilder {
    pub fn new(trailing_unit_dims: bool) -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
            trailing_unit_dims,
        }
    }

    pub fn add_u32(&mut self, k: &str, v: u32) {
        self.kvs.push((k.to_string(), SynthKv::U32(v)));
    }

    pub fn add_f32(&mut self, k: &str, v: f32) {
        self.kvs.push((k.to_string(), SynthKv::F32(v)));
    }

    pub fn add_bool(&mut self, k: &str, v: bool) {
        self.kvs.push((k.to_string(), SynthKv::Bool(v)));
    }

    pub fn add_str(&mut self, k: &str, v: &str) {
        self.kvs.push((k.to_string(), SynthKv::Str(v.to_string())));
    }

    pub fn add_bool_arr(&mut self, k: &str, v: Vec<bool>) {
        self.kvs.push((k.to_string(), SynthKv::BoolArr(v)));
    }

    pub fn add_u32_arr(&mut self, k: &str, v: Vec<u32>) {
        self.kvs.push((k.to_string(), SynthKv::U32Arr(v)));
    }

    pub fn add_str_arr(&mut self, k: &str, v: Vec<String>) {
        self.kvs.push((k.to_string(), SynthKv::StrArr(v)));
    }

    pub fn add_tensor(&mut self, name: String, mut dims: Vec<u64>, ty: GgmlType, data: Vec<u8>) {
        if self.trailing_unit_dims {
            while dims.len() < 4 {
                dims.push(1);
            }
        }
        self.tensors.push(SynthTensor {
            name,
            dims,
            ty,
            data,
        });
    }

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    pub fn finish(self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            Self::write_str(&mut buf, k);
            match v {
                SynthKv::U32(x) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                SynthKv::F32(x) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                SynthKv::Bool(x) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*x));
                }
                SynthKv::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    Self::write_str(&mut buf, s);
                }
                SynthKv::BoolArr(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for &b in a {
                        buf.push(u8::from(b));
                    }
                }
                SynthKv::U32Arr(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for &x in a {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                SynthKv::StrArr(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for s in a {
                        Self::write_str(&mut buf, s);
                    }
                }
            }
        }

        let align = 32usize;
        let mut rel_off = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let aligned = rel_off.next_multiple_of(align);
            offsets.push(aligned);
            rel_off = aligned + t.data.len();
        }
        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            Self::write_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(t.ty as u32).to_le_bytes());
            buf.extend_from_slice(&(off as u64).to_le_bytes());
        }

        let pad = buf.len().next_multiple_of(align) - buf.len();
        buf.resize(buf.len() + pad, 0);
        let data_start = buf.len();
        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            let target = data_start + off;
            if buf.len() < target {
                buf.resize(target, 0);
            }
            buf.extend_from_slice(&t.data);
        }
        buf
    }
}

pub fn make_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn make_norm_f32(rng: &mut SimRng, n: usize, center: f32, spread: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n)
        .map(|_| center + rng.signed_f32(spread))
        .collect();
    make_f32_bytes(&vals)
}

pub fn make_synth_q4_k_matrix(rng: &mut SimRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % ORACLE_QK_K, 0);
    let nb = cols / ORACLE_QK_K;
    let mut out = vec![0u8; rows * nb * ORACLE_Q4_K_BYTES];
    for b in 0..(rows * nb) {
        let blk = &mut out[b * ORACLE_Q4_K_BYTES..(b + 1) * ORACLE_Q4_K_BYTES];
        let d = scale * (0.04 + 0.06 * rng.next_f32());
        let dmin = d * (7.2 + 0.6 * rng.next_f32());
        blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
        blk[2..4].copy_from_slice(&oracle_f32_to_f16(dmin).to_le_bytes());
        for j in 0..8usize {
            let sc = 10u8 + (rng.next_u32() % 20) as u8;
            let mn = sc;
            if j < 4 {
                blk[4 + j] = sc & 63;
                blk[8 + j] = mn & 63;
            } else {
                blk[4 + j - 4] |= (sc >> 4) << 6;
                blk[8 + j - 4] |= (mn >> 4) << 6;
                blk[12 + j - 4] = (sc & 0x0F) | ((mn & 0x0F) << 4);
            }
        }
        rng.fill_bytes(&mut blk[16..144]);
    }
    out
}

pub fn make_synth_q4_0_matrix(rng: &mut SimRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % ORACLE_QK4_0, 0);
    let nb = cols / ORACLE_QK4_0;
    let mut out = vec![0u8; rows * nb * ORACLE_Q4_0_BYTES];
    for b in 0..(rows * nb) {
        let blk = &mut out[b * ORACLE_Q4_0_BYTES..(b + 1) * ORACLE_Q4_0_BYTES];
        let d = scale * (0.05 + 0.08 * rng.next_f32());
        blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
        rng.fill_bytes(&mut blk[2..18]);
    }
    out
}

pub fn make_synth_q8_0_matrix(rng: &mut SimRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % ORACLE_QK8_0, 0);
    let nb = cols / ORACLE_QK8_0;
    let mut out = vec![0u8; rows * nb * ORACLE_Q8_0_BYTES];
    for b in 0..(rows * nb) {
        let blk = &mut out[b * ORACLE_Q8_0_BYTES..(b + 1) * ORACLE_Q8_0_BYTES];
        let d = scale * (0.004 + 0.008 * rng.next_f32());
        blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
        for j in 0..ORACLE_QK8_0 {
            let q = ((rng.next_u32() % 241) as i32) - 120;
            blk[2 + j] = (q as i8) as u8;
        }
    }
    out
}

pub fn make_synth_q5_k_matrix(rng: &mut SimRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % ORACLE_QK_K, 0);
    let nb = cols / ORACLE_QK_K;
    let mut out = vec![0u8; rows * nb * ORACLE_Q5_K_BYTES];
    for b in 0..(rows * nb) {
        let blk = &mut out[b * ORACLE_Q5_K_BYTES..(b + 1) * ORACLE_Q5_K_BYTES];
        let d = scale * (0.02 + 0.03 * rng.next_f32());
        let dmin = d * 15.0;
        blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
        blk[2..4].copy_from_slice(&oracle_f32_to_f16(dmin).to_le_bytes());
        for j in 0..8usize {
            let sc = 10u8 + (rng.next_u32() % 20) as u8;
            let mn = sc;
            if j < 4 {
                blk[4 + j] = sc & 63;
                blk[8 + j] = mn & 63;
            } else {
                blk[4 + j - 4] |= (sc >> 4) << 6;
                blk[8 + j - 4] |= (mn >> 4) << 6;
                blk[12 + j - 4] = (sc & 0x0F) | ((mn & 0x0F) << 4);
            }
        }
        rng.fill_bytes(&mut blk[16..176]);
    }
    out
}

pub fn make_synth_q6_k_matrix(rng: &mut SimRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(cols % ORACLE_QK_K, 0);
    let nb = cols / ORACLE_QK_K;
    let mut out = vec![0u8; rows * nb * ORACLE_Q6_K_BYTES];
    for b in 0..(rows * nb) {
        let blk = &mut out[b * ORACLE_Q6_K_BYTES..(b + 1) * ORACLE_Q6_K_BYTES];
        rng.fill_bytes(&mut blk[0..192]);
        for j in 0..16usize {
            let sc = ((rng.next_u32() % 21) as i32) - 10;
            blk[192 + j] = (sc as i8) as u8;
        }
        let d = scale * (0.005 + 0.008 * rng.next_f32());
        blk[208..210].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
    }
    out
}

pub const MUSE_GSQ_RCO_DTYPES: [GgmlType; 11] = [
    GgmlType::IQ3_S,
    GgmlType::IQ3_XXS,
    GgmlType::Q3_K,
    GgmlType::IQ4_XS,
    GgmlType::Q2_K,
    GgmlType::IQ2_S,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_XXS,
    GgmlType::IQ1_M,
    GgmlType::IQ1_S,
    GgmlType::Q2_0,
];

pub fn make_synth_bf16_matrix(rng: &mut SimRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        let v = rng.signed_f32(scale);
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

pub fn make_synth_gsq_matrix(
    ty: GgmlType,
    rng: &mut SimRng,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Vec<u8> {
    let (bs, bsz) = ty.block_info();
    assert_eq!(cols % bs, 0);
    let nb = cols / bs;
    let total_blocks = rows * nb;
    let mut out = vec![0u8; total_blocks * bsz];
    for b in 0..total_blocks {
        let blk = &mut out[b * bsz..(b + 1) * bsz];
        match ty {
            GgmlType::Q2_0 => {
                let d = scale * (0.12 + 0.14 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                rng.fill_bytes(&mut blk[2..18]);
            }
            GgmlType::Q2_K => {
                for j in 0..16 {
                    let sc = 2u8 + (rng.next_u32() % 10) as u8;
                    blk[j] = (sc & 0x0F) | ((sc & 0x0F) << 4);
                }
                rng.fill_bytes(&mut blk[16..80]);
                let d = scale * (0.04 + 0.04 * rng.next_f32());
                let dmin = d * 1.5;
                blk[80..82].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                blk[82..84].copy_from_slice(&oracle_f32_to_f16(dmin).to_le_bytes());
            }
            GgmlType::Q3_K => {
                rng.fill_bytes(&mut blk[0..108]);
                let d = scale * (0.008 + 0.010 * rng.next_f32());
                blk[108..110].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
            }
            GgmlType::IQ4_XS => {
                let d = scale * (0.001 + 0.001 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                rng.fill_bytes(&mut blk[2..136]);
            }
            GgmlType::IQ3_S => {
                let d = scale * (0.006 + 0.008 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                rng.fill_bytes(&mut blk[2..110]);
            }
            GgmlType::IQ3_XXS => {
                let d = scale * (0.015 + 0.020 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                rng.fill_bytes(&mut blk[2..98]);
            }
            GgmlType::IQ2_S => {
                let d = scale * (0.020 + 0.025 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                rng.fill_bytes(&mut blk[2..82]);
            }
            GgmlType::IQ2_XS => {
                let d = scale * (0.020 + 0.025 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                rng.fill_bytes(&mut blk[2..74]);
            }
            GgmlType::IQ2_XXS => {
                let d = scale * (0.020 + 0.025 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                rng.fill_bytes(&mut blk[2..66]);
            }
            GgmlType::IQ1_M => {
                rng.fill_bytes(&mut blk[0..48]);
                let d = scale * (0.04 + 0.05 * rng.next_f32());
                let d_u16 = oracle_f32_to_f16(d);
                for k in 0..4usize {
                    let lo12 = (rng.next_u32() as u16) & 0x0FFF;
                    let nib = (d_u16 >> (4 * k)) & 0x000F;
                    let w = lo12 | (nib << 12);
                    blk[48 + k * 2..50 + k * 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            GgmlType::IQ1_S => {
                let d = scale * (0.04 + 0.05 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                rng.fill_bytes(&mut blk[2..50]);
            }
            GgmlType::Q8_0 => {
                let d = scale * (0.004 + 0.008 * rng.next_f32());
                blk[0..2].copy_from_slice(&oracle_f32_to_f16(d).to_le_bytes());
                for j in 0..ORACLE_QK8_0 {
                    let q = ((rng.next_u32() % 241) as i32) - 120;
                    blk[2 + j] = (q as i8) as u8;
                }
            }
            other => panic!("make_synth_gsq_matrix unsupported type {other:?}"),
        }
    }
    out
}

pub const MINI_MUSE_LAYERS: usize = 4;
pub const MINI_MUSE_D: usize = 256;
pub const MINI_MUSE_FF: usize = 256;
pub const MINI_MUSE_VOCAB: usize = 32;
pub const MINI_MUSE_HEADS: usize = 8;
pub const MINI_MUSE_KV_HEADS: usize = 2;
pub const MINI_MUSE_HD: usize = 32;
pub const MINI_MUSE_SWA: usize = 4;

pub const MINI_DFLASH2_LAYERS: usize = 2;
pub const MINI_DFLASH2_KV_HEADS: usize = 4;
pub const MINI_DFLASH2_BLOCK_SIZE: usize = 4;
pub const MINI_DFLASH2_MASK_TOK: usize = 31;
pub const MINI_DFLASH2_CONV_K: usize = 2;
pub const MINI_DFLASH2_CONV_G: usize = 16;
pub const MINI_DFLASH2_SEL_RANK: usize = 32;
pub const MINI_DFLASH2_SEL_TOPK: usize = 4;
pub const MINI_DFLASH2_TARGET_LAYERS: [u32; 2] = [1, 3];

pub fn build_synth_muse_gguf_bytes(seed: u64, trailing_unit_dims: bool) -> Vec<u8> {
    let mut rng = SimRng::new(seed ^ 0x4D55_5345_0001);
    let d = MINI_MUSE_D;
    let ff = MINI_MUSE_FF;
    let vocab = MINI_MUSE_VOCAB;
    let n_head = MINI_MUSE_HEADS;
    let n_kv = MINI_MUSE_KV_HEADS;
    let hd = MINI_MUSE_HD;
    let q_dim = n_head * hd;
    let kv_dim = n_kv * hd;
    let swa_pattern = vec![true, true, true, false];

    let mut b = SynthMuseGgufBuilder::new(trailing_unit_dims);
    b.add_str("general.architecture", "muse-glimmer");
    b.add_str("general.name", "MiniMuse-Glimmer-Synth");
    b.add_u32("general.alignment", 32);
    b.add_u32("muse-glimmer.block_count", MINI_MUSE_LAYERS as u32);
    b.add_u32("muse-glimmer.context_length", 64);
    b.add_u32("muse-glimmer.embedding_length", d as u32);
    b.add_u32("muse-glimmer.feed_forward_length", ff as u32);
    b.add_u32("muse-glimmer.attention.head_count", n_head as u32);
    b.add_u32("muse-glimmer.attention.head_count_kv", n_kv as u32);
    b.add_u32("muse-glimmer.attention.key_length", hd as u32);
    b.add_u32("muse-glimmer.attention.value_length", hd as u32);
    b.add_f32("muse-glimmer.rope.freq_base", MUSE_DEFAULT_ROPE_FREQ_BASE_F64 as f32);
    b.add_f32(
        "muse-glimmer.attention.layer_norm_rms_epsilon",
        MUSE_DEFAULT_RMS_EPS_F64 as f32,
    );
    b.add_u32("muse-glimmer.attention.sliding_window", MINI_MUSE_SWA as u32);
    b.add_bool_arr("muse-glimmer.attention.sliding_window_pattern", swa_pattern);
    b.add_f32("muse-glimmer.logit_scale", MUSE_DEFAULT_LOGIT_SCALE_F64 as f32);
    b.add_f32(
        "muse-glimmer.final_logit_softcapping",
        MUSE_DEFAULT_SOFTCAP_F64 as f32,
    );
    b.add_str("tokenizer.ggml.model", "gpt2");
    b.add_str("tokenizer.ggml.pre", if trailing_unit_dims { "llama4" } else { "inkling2" });
    b.add_u32("tokenizer.ggml.bos_token_id", 0);
    b.add_u32("tokenizer.ggml.eos_token_id", 1);
    b.add_u32("tokenizer.ggml.eot_token_id", 2);
    b.add_u32("tokenizer.ggml.padding_token_id", 3);
    let mut toks: Vec<String> = (0..vocab).map(|i| format!("tok_{i}")).collect();
    if vocab > 6 {
        toks[2] = "<|eot|>".to_string();
        toks[4] = "<|eom|>".to_string();
        toks[5] = "<|start|>".to_string();
        toks[6] = "<|message|>".to_string();
    }
    b.add_str_arr("tokenizer.ggml.tokens", toks);

    b.add_tensor(
        "token_embd.weight".to_string(),
        vec![d as u64, vocab as u64],
        GgmlType::Q4_K,
        make_synth_q4_k_matrix(&mut rng, vocab, d, 0.35),
    );
    b.add_tensor(
        "output_norm.weight".to_string(),
        vec![d as u64],
        GgmlType::F32,
        make_norm_f32(&mut rng, d, 1.0, 0.2),
    );
    b.add_tensor(
        "output.weight".to_string(),
        vec![d as u64, vocab as u64],
        GgmlType::Q4_K,
        make_synth_q4_k_matrix(&mut rng, vocab, d, 0.65),
    );

    for il in 0..MINI_MUSE_LAYERS {
        b.add_tensor(
            format!("blk.{il}.attn_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 1.0, 0.2),
        );
        b.add_tensor(
            format!("blk.{il}.post_attention_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 0.8, 0.15),
        );
        b.add_tensor(
            format!("blk.{il}.attn_q.weight"),
            vec![d as u64, q_dim as u64],
            GgmlType::Q4_K,
            make_synth_q4_k_matrix(&mut rng, q_dim, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.attn_k.weight"),
            vec![d as u64, kv_dim as u64],
            GgmlType::Q4_K,
            make_synth_q4_k_matrix(&mut rng, kv_dim, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.attn_v.weight"),
            vec![d as u64, kv_dim as u64],
            GgmlType::Q4_K,
            make_synth_q4_k_matrix(&mut rng, kv_dim, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.attn_gate.weight"),
            vec![d as u64, q_dim as u64],
            GgmlType::Q4_K,
            make_synth_q4_k_matrix(&mut rng, q_dim, d, 0.25),
        );
        b.add_tensor(
            format!("blk.{il}.attn_output.weight"),
            vec![q_dim as u64, d as u64],
            GgmlType::Q4_K,
            make_synth_q4_k_matrix(&mut rng, d, q_dim, 0.20),
        );
        b.add_tensor(
            format!("blk.{il}.attn_q_norm.weight"),
            vec![hd as u64],
            GgmlType::F32,
            make_f32_bytes(&vec![MUSE_DEFAULT_QK_SCALE_F64 as f32; hd]),
        );
        b.add_tensor(
            format!("blk.{il}.attn_k_norm.weight"),
            vec![hd as u64],
            GgmlType::F32,
            make_f32_bytes(&vec![1.0f32; hd]),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 1.0, 0.2),
        );
        b.add_tensor(
            format!("blk.{il}.post_ffw_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 0.8, 0.15),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_gate.weight"),
            vec![d as u64, ff as u64],
            GgmlType::Q4_K,
            make_synth_q4_k_matrix(&mut rng, ff, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_up.weight"),
            vec![d as u64, ff as u64],
            GgmlType::Q4_K,
            make_synth_q4_k_matrix(&mut rng, ff, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_down.weight"),
            vec![ff as u64, d as u64],
            GgmlType::Q4_K,
            make_synth_q4_k_matrix(&mut rng, d, ff, 0.20),
        );
    }

    b.finish()
}

pub fn build_synth_muse_gsq_rco_gguf_bytes(seed: u64, trailing_unit_dims: bool) -> Vec<u8> {
    let mut rng = SimRng::new(seed ^ 0x4D55_5345_4753_5131);
    let d = MINI_MUSE_D;
    let ff = MINI_MUSE_FF;
    let vocab = MINI_MUSE_VOCAB;
    let n_head = MINI_MUSE_HEADS;
    let n_kv = MINI_MUSE_KV_HEADS;
    let hd = MINI_MUSE_HD;
    let q_dim = n_head * hd;
    let kv_dim = n_kv * hd;
    let swa_pattern = vec![true, true, true, false];

    let mut b = SynthMuseGgufBuilder::new(trailing_unit_dims);
    b.add_str("general.architecture", "muse-glimmer");
    b.add_str("general.name", "MiniMuse-Glimmer-GSQ-RCO-Synth");
    b.add_u32("general.alignment", 32);
    b.add_u32("muse-glimmer.block_count", MINI_MUSE_LAYERS as u32);
    b.add_u32("muse-glimmer.context_length", 64);
    b.add_u32("muse-glimmer.embedding_length", d as u32);
    b.add_u32("muse-glimmer.feed_forward_length", ff as u32);
    b.add_u32("muse-glimmer.attention.head_count", n_head as u32);
    b.add_u32("muse-glimmer.attention.head_count_kv", n_kv as u32);
    b.add_u32("muse-glimmer.attention.key_length", hd as u32);
    b.add_u32("muse-glimmer.attention.value_length", hd as u32);
    b.add_f32("muse-glimmer.rope.freq_base", MUSE_DEFAULT_ROPE_FREQ_BASE_F64 as f32);
    b.add_f32(
        "muse-glimmer.attention.layer_norm_rms_epsilon",
        MUSE_DEFAULT_RMS_EPS_F64 as f32,
    );
    b.add_u32("muse-glimmer.attention.sliding_window", MINI_MUSE_SWA as u32);
    b.add_bool_arr("muse-glimmer.attention.sliding_window_pattern", swa_pattern);
    b.add_f32("muse-glimmer.logit_scale", MUSE_DEFAULT_LOGIT_SCALE_F64 as f32);
    b.add_f32(
        "muse-glimmer.final_logit_softcapping",
        MUSE_DEFAULT_SOFTCAP_F64 as f32,
    );
    b.add_str("tokenizer.ggml.model", "gpt2");
    b.add_str("tokenizer.ggml.pre", "inkling2");
    b.add_u32("tokenizer.ggml.bos_token_id", 0);
    b.add_u32("tokenizer.ggml.eos_token_id", 1);
    b.add_u32("tokenizer.ggml.eot_token_id", 2);
    b.add_u32("tokenizer.ggml.padding_token_id", 3);
    let mut toks: Vec<String> = (0..vocab).map(|i| format!("tok_{i}")).collect();
    if vocab > 6 {
        toks[2] = "<|eot|>".to_string();
        toks[4] = "<|eom|>".to_string();
        toks[5] = "<|start|>".to_string();
        toks[6] = "<|message|>".to_string();
    }
    b.add_str_arr("tokenizer.ggml.tokens", toks);

    b.add_tensor(
        "token_embd.weight".to_string(),
        vec![d as u64, vocab as u64],
        GgmlType::BF16,
        make_synth_bf16_matrix(&mut rng, vocab, d, 0.35),
    );
    b.add_tensor(
        "output_norm.weight".to_string(),
        vec![d as u64],
        GgmlType::F32,
        make_norm_f32(&mut rng, d, 1.0, 0.2),
    );
    b.add_tensor(
        "output.weight".to_string(),
        vec![d as u64, vocab as u64],
        GgmlType::IQ4_XS,
        make_synth_gsq_matrix(GgmlType::IQ4_XS, &mut rng, vocab, d, 0.55),
    );

    let layer_dtypes: [[GgmlType; 8]; MINI_MUSE_LAYERS] = [
        [
            GgmlType::IQ3_S,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            GgmlType::IQ3_XXS,
            GgmlType::Q3_K,
            GgmlType::IQ4_XS,
            GgmlType::Q2_K,
            GgmlType::IQ2_S,
        ],
        [
            GgmlType::IQ2_XS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ1_M,
            GgmlType::IQ1_S,
            GgmlType::Q2_0,
            GgmlType::IQ3_S,
            GgmlType::Q3_K,
            GgmlType::IQ3_XXS,
        ],
        [
            GgmlType::IQ4_XS,
            GgmlType::Q2_K,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ1_M,
            GgmlType::IQ1_S,
            GgmlType::Q2_0,
        ],
        [
            GgmlType::IQ3_S,
            GgmlType::Q3_K,
            GgmlType::IQ4_XS,
            GgmlType::IQ3_XXS,
            GgmlType::Q2_K,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XS,
            GgmlType::Q2_0,
        ],
    ];

    for (il, dts) in layer_dtypes.iter().enumerate() {
        b.add_tensor(
            format!("blk.{il}.attn_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 1.0, 0.2),
        );
        b.add_tensor(
            format!("blk.{il}.post_attention_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 0.8, 0.15),
        );
        b.add_tensor(
            format!("blk.{il}.attn_q.weight"),
            vec![d as u64, q_dim as u64],
            dts[0],
            make_synth_gsq_matrix(dts[0], &mut rng, q_dim, d, 0.20),
        );
        b.add_tensor(
            format!("blk.{il}.attn_k.weight"),
            vec![d as u64, kv_dim as u64],
            dts[1],
            make_synth_gsq_matrix(dts[1], &mut rng, kv_dim, d, 0.20),
        );
        b.add_tensor(
            format!("blk.{il}.attn_v.weight"),
            vec![d as u64, kv_dim as u64],
            dts[2],
            make_synth_gsq_matrix(dts[2], &mut rng, kv_dim, d, 0.20),
        );
        b.add_tensor(
            format!("blk.{il}.attn_gate.weight"),
            vec![d as u64, q_dim as u64],
            dts[3],
            make_synth_gsq_matrix(dts[3], &mut rng, q_dim, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.attn_output.weight"),
            vec![q_dim as u64, d as u64],
            dts[4],
            make_synth_gsq_matrix(dts[4], &mut rng, d, q_dim, 0.18),
        );
        b.add_tensor(
            format!("blk.{il}.attn_q_norm.weight"),
            vec![hd as u64],
            GgmlType::F32,
            make_f32_bytes(&vec![MUSE_DEFAULT_QK_SCALE_F64 as f32; hd]),
        );
        b.add_tensor(
            format!("blk.{il}.attn_k_norm.weight"),
            vec![hd as u64],
            GgmlType::F32,
            make_f32_bytes(&vec![1.0f32; hd]),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 1.0, 0.2),
        );
        b.add_tensor(
            format!("blk.{il}.post_ffw_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 0.8, 0.15),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_gate.weight"),
            vec![d as u64, ff as u64],
            dts[5],
            make_synth_gsq_matrix(dts[5], &mut rng, ff, d, 0.20),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_up.weight"),
            vec![d as u64, ff as u64],
            dts[6],
            make_synth_gsq_matrix(dts[6], &mut rng, ff, d, 0.20),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_down.weight"),
            vec![ff as u64, d as u64],
            dts[7],
            make_synth_gsq_matrix(dts[7], &mut rng, d, ff, 0.18),
        );
    }

    b.finish()
}

pub fn build_synth_dflash2_gguf_bytes(seed: u64, trailing_unit_dims: bool) -> Vec<u8> {
    let mut rng = SimRng::new(seed ^ 0x4446_4C32_0002);
    let d = MINI_MUSE_D;
    let ff = MINI_MUSE_FF;
    let vocab = MINI_MUSE_VOCAB;
    let n_head = MINI_MUSE_HEADS;
    let n_kv = MINI_DFLASH2_KV_HEADS;
    let hd = MINI_MUSE_HD;
    let q_dim = n_head * hd;
    let kv_dim = n_kv * hd;
    let conv_k = MINI_DFLASH2_CONV_K;
    let conv_g = MINI_DFLASH2_CONV_G;
    let n_groups = d / conv_g;
    let conv_proj_out = 2 * conv_k * n_groups;
    let rank = MINI_DFLASH2_SEL_RANK;
    let fc_in = MINI_DFLASH2_TARGET_LAYERS.len() * d;

    let mut b = SynthMuseGgufBuilder::new(trailing_unit_dims);
    b.add_str("general.architecture", "dflash");
    b.add_str("general.name", "MiniDFlash2-Muse-Synth");
    b.add_u32("general.alignment", 32);
    b.add_u32("dflash.block_count", MINI_DFLASH2_LAYERS as u32);
    b.add_u32("dflash.context_length", 64);
    b.add_u32("dflash.embedding_length", d as u32);
    b.add_u32("dflash.feed_forward_length", ff as u32);
    b.add_u32("dflash.attention.head_count", n_head as u32);
    b.add_u32("dflash.attention.head_count_kv", n_kv as u32);
    b.add_bool("dflash.attention.causal", false);
    b.add_u32("dflash.attention.key_length", hd as u32);
    b.add_u32("dflash.attention.value_length", hd as u32);
    b.add_f32("dflash.rope.freq_base", MUSE_DEFAULT_ROPE_FREQ_BASE_F64 as f32);
    b.add_f32(
        "dflash.attention.layer_norm_rms_epsilon",
        MUSE_DEFAULT_RMS_EPS_F64 as f32,
    );
    b.add_u32("dflash.attention.sliding_window", MINI_MUSE_SWA as u32);
    b.add_bool_arr(
        "dflash.attention.sliding_window_pattern",
        vec![true; MINI_DFLASH2_LAYERS],
    );
    b.add_u32("dflash.block_size", MINI_DFLASH2_BLOCK_SIZE as u32);
    b.add_u32("dflash.conv_kernel_size", conv_k as u32);
    b.add_u32("dflash.conv_group_size", conv_g as u32);
    b.add_u32("dflash.selector_rank", rank as u32);
    b.add_u32("dflash.selector_top_k", MINI_DFLASH2_SEL_TOPK as u32);
    b.add_u32_arr("dflash.target_layers", MINI_DFLASH2_TARGET_LAYERS.to_vec());
    b.add_str("tokenizer.ggml.pre", "llama4");
    b.add_u32("tokenizer.ggml.mask_token_id", MINI_DFLASH2_MASK_TOK as u32);
    b.add_u32("tokenizer.ggml.bos_token_id", 0);
    b.add_u32("tokenizer.ggml.eos_token_id", 1);
    b.add_u32("tokenizer.ggml.eot_token_id", 2);
    b.add_u32("tokenizer.ggml.padding_token_id", 3);

    b.add_tensor(
        "enc.output_norm.weight".to_string(),
        vec![d as u64],
        GgmlType::F32,
        make_norm_f32(&mut rng, d, 1.0, 0.2),
    );
    b.add_tensor(
        "output_norm.weight".to_string(),
        vec![d as u64],
        GgmlType::F32,
        make_norm_f32(&mut rng, d, 1.0, 0.2),
    );
    b.add_tensor(
        "fc.weight".to_string(),
        vec![fc_in as u64, d as u64],
        GgmlType::Q4_0,
        make_synth_q4_0_matrix(&mut rng, d, fc_in, 0.16),
    );
    b.add_tensor(
        "selector_hidden.weight".to_string(),
        vec![d as u64, rank as u64],
        GgmlType::Q4_0,
        make_synth_q4_0_matrix(&mut rng, rank, d, 0.25),
    );
    b.add_tensor(
        "selector_predecessor.weight".to_string(),
        vec![rank as u64, vocab as u64],
        GgmlType::Q4_0,
        make_synth_q4_0_matrix(&mut rng, vocab, rank, 0.40),
    );
    b.add_tensor(
        "selector_successor.weight".to_string(),
        vec![rank as u64, vocab as u64],
        GgmlType::Q4_0,
        make_synth_q4_0_matrix(&mut rng, vocab, rank, 0.40),
    );

    for il in 0..MINI_DFLASH2_LAYERS {
        let mut attn_cb = vec![0.0f32; d * conv_k * 2];
        let mut ffn_cb = vec![0.0f32; d * conv_k * 2];
        for side in 0..2 {
            for tap in 0..conv_k {
                let center = if tap == 0 { 0.85f32 } else { 0.12f32 };
                for c in 0..d {
                    let idx = side * (conv_k * d) + tap * d + c;
                    attn_cb[idx] = center + rng.signed_f32(0.08);
                    ffn_cb[idx] = center + rng.signed_f32(0.08);
                }
            }
        }
        b.add_tensor(
            format!("blk.{il}.attn_conv_base"),
            vec![d as u64, conv_k as u64, 2],
            GgmlType::F32,
            make_f32_bytes(&attn_cb),
        );
        b.add_tensor(
            format!("blk.{il}.attn_conv_proj.weight"),
            vec![d as u64, conv_proj_out as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, conv_proj_out, d, 0.12),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_conv_base"),
            vec![d as u64, conv_k as u64, 2],
            GgmlType::F32,
            make_f32_bytes(&ffn_cb),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_conv_proj.weight"),
            vec![d as u64, conv_proj_out as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, conv_proj_out, d, 0.12),
        );
        b.add_tensor(
            format!("blk.{il}.attn_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 1.0, 0.2),
        );
        b.add_tensor(
            format!("blk.{il}.attn_q.weight"),
            vec![d as u64, q_dim as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, q_dim, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.attn_k.weight"),
            vec![d as u64, kv_dim as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, kv_dim, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.attn_v.weight"),
            vec![d as u64, kv_dim as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, kv_dim, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.attn_output.weight"),
            vec![q_dim as u64, d as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, d, q_dim, 0.20),
        );
        b.add_tensor(
            format!("blk.{il}.attn_q_norm.weight"),
            vec![hd as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, hd, 1.0, 0.15),
        );
        b.add_tensor(
            format!("blk.{il}.attn_k_norm.weight"),
            vec![hd as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, hd, 1.0, 0.15),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d, 1.0, 0.2),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_gate.weight"),
            vec![d as u64, ff as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, ff, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_up.weight"),
            vec![d as u64, ff as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, ff, d, 0.22),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_down.weight"),
            vec![ff as u64, d as u64],
            GgmlType::Q4_0,
            make_synth_q4_0_matrix(&mut rng, d, ff, 0.20),
        );
    }

    b.finish()
}

pub fn oracle_muse_trajectory_well_conditioned(
    target: &OracleMuseModelF64,
    draft: &OracleDFlash2ModelF64,
    start_tok: usize,
) -> bool {
    let mut st = target.new_state();
    let mut d_st = draft.new_state();
    let mut cur_tok = start_tok;
    for pos in 0..7usize {
        let out = target.forward_token(&mut st, cur_tok);
        if out.top1_margin < 2e-3 {
            return false;
        }
        draft.inject_target_step(&mut d_st, pos, &out.layer_inputs);
        if pos == 2 || pos == 5 {
            let dr = draft.draft_block(target, &d_st, out.greedy_tok, pos + 1, MINI_DFLASH2_BLOCK_SIZE);
            if dr.min_selector_margin < 2e-3 {
                return false;
            }
        }
        cur_tok = out.greedy_tok;
    }
    true
}

pub fn oracle_check_error(
    scenario: &'static str,
    seed: u64,
    step: u64,
    op: &'static str,
    msg: String,
) -> SimFailure {
    SimFailure::new(SUITE, scenario, seed, step, op, msg)
}

fn check_vec_rel_l2(
    scenario: &'static str,
    seed: u64,
    step: u64,
    label: &str,
    got_f32: &[f32],
    expected_f64: &[f64],
    tol: f64,
) -> Result<(), SimFailure> {
    check_invariant(
        SUITE,
        scenario,
        seed,
        step,
        got_f32.len() == expected_f64.len() && got_f32.iter().all(|v| v.is_finite()),
        "vector length matches oracle and all elements are finite",
        || format!("{label}: len got={} exp={}", got_f32.len(), expected_f64.len()),
    )?;
    let got_f64: Vec<f64> = got_f32.iter().map(|&v| v as f64).collect();
    let err = rel_l2_f64(&got_f64, expected_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        step,
        err.is_finite() && err <= tol,
        "ti-muse vector matches pure-f64 oracle within rel_l2 tolerance",
        || format!("{label}: rel_l2={err:.3e} > tol={tol:.3e}"),
    )
}

fn run_quants_and_ops_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "muse_quants_and_ops_diff";
    let mut rng = SimRng::new(seed ^ 0x4D55_5345_0101);
    let mut checks = 0u64;

    let rows = 6usize;
    let cols = ORACLE_QK_K * 2;
    let x_f32: Vec<f32> = (0..cols).map(|_| rng.signed_f32(1.4)).collect();
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();

    let mut f32_mat = Vec::with_capacity(rows * cols * 4);
    let mut f16_mat = Vec::with_capacity(rows * cols * 2);
    let mut bf16_mat = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        let v = rng.signed_f32(1.2);
        f32_mat.extend_from_slice(&v.to_le_bytes());
        f16_mat.extend_from_slice(&oracle_f32_to_f16(v).to_le_bytes());
        let bf_bits = ((v.to_bits() >> 16) as u16).to_le_bytes();
        bf16_mat.extend_from_slice(&bf_bits);
    }
    let q4_0_mat = make_synth_q4_0_matrix(&mut rng, rows, cols, 0.8);
    let q8_0_mat = make_synth_q8_0_matrix(&mut rng, rows, cols, 0.8);
    let q4_k_mat = make_synth_q4_k_matrix(&mut rng, rows, cols, 0.8);
    let q5_k_mat = make_synth_q5_k_matrix(&mut rng, rows, cols, 0.8);
    let q6_k_mat = make_synth_q6_k_matrix(&mut rng, rows, cols, 0.8);
    let gsq_mats: Vec<(GgmlType, Vec<u8>)> = MUSE_GSQ_RCO_DTYPES
        .iter()
        .map(|&ty| (ty, make_synth_gsq_matrix(ty, &mut rng, rows, cols, 0.8)))
        .collect();

    let mut cases: Vec<(GgmlType, &[u8])> = vec![
        (GgmlType::F32, &f32_mat),
        (GgmlType::F16, &f16_mat),
        (GgmlType::BF16, &bf16_mat),
        (GgmlType::Q4_0, &q4_0_mat),
        (GgmlType::Q8_0, &q8_0_mat),
        (GgmlType::Q4_K, &q4_k_mat),
        (GgmlType::Q5_K, &q5_k_mat),
        (GgmlType::Q6_K, &q6_k_mat),
    ];
    for (ty, raw) in &gsq_mats {
        cases.push((*ty, raw.as_slice()));
    }

    for (ci, &(ty, raw)) in cases.iter().enumerate() {
        let row_bytes = raw.len() / rows;
        let oracle_mat = oracle_dequant_matrix_f64(ty, raw, rows, cols)
            .map_err(|e| oracle_check_error(scenario, seed, ci as u64, "oracle_dequant", e))?;
        let oracle_y = oracle_matvec_f64(&oracle_mat, rows, cols, &x_f64);

        let mut got_row0 = vec![0.0f32; cols];
        dequantize_row_any(ty, &raw[..row_bytes], &mut got_row0)
            .map_err(|e| oracle_check_error(scenario, seed, ci as u64, "dequant_row", e))?;
        check_vec_rel_l2(
            scenario,
            seed,
            10 + ci as u64,
            "dequant_row0",
            &got_row0,
            &oracle_mat[..cols],
            1e-6,
        )?;
        let mut max_elem_rel = 0.0f64;
        for (&g, &e) in got_row0.iter().zip(oracle_mat[..cols].iter()) {
            let r = ((g as f64) - e).abs() / e.abs().max(1.0);
            if r > max_elem_rel {
                max_elem_rel = r;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + ci as u64,
            max_elem_rel <= 1e-6,
            "dequantize_row_any per-element matches pure-f64 oracle within scale-invariant 1e-6",
            || format!("ty={ty:?} max_elem_rel={max_elem_rel:.3e}"),
        )?;

        let got_dot0 = dot_any_f32(ty, &raw[..row_bytes], &x_f32)
            .map_err(|e| oracle_check_error(scenario, seed, ci as u64, "dot_any", e))?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            20 + ci as u64,
            "dot_any_f32 vs pure-f64 oracle",
            got_dot0 as f64,
            oracle_y[0],
            1e-5,
            1e-5,
        )?;

        let mut got_y = vec![0.0f32; rows];
        gemv_any_f32(ty, raw, rows, cols, &x_f32, &mut got_y)
            .map_err(|e| oracle_check_error(scenario, seed, ci as u64, "gemv_any", e))?;
        check_vec_rel_l2(scenario, seed, 30 + ci as u64, "gemv_any", &got_y, &oracle_y, 1e-6)?;

        let short_raw = &raw[..row_bytes - 1];
        let mut bad_out = vec![0.0f32; cols - 1];
        let mut bad_y = vec![0.0f32; rows];
        let bad_dq_len = dequantize_row_any(ty, short_raw, &mut got_row0).is_err();
        let bad_dq_cols = dequantize_row_any(ty, &raw[..row_bytes], &mut bad_out).is_err();
        let bad_dot_len = dot_any_f32(ty, short_raw, &x_f32).is_err();
        let bad_dot_cols = dot_any_f32(ty, &raw[..row_bytes], &x_f32[..cols - 1]).is_err();
        let bad_gemv_len = gemv_any_f32(ty, &raw[..raw.len() - 1], rows, cols, &x_f32, &mut bad_y).is_err();
        check_invariant(
            SUITE,
            scenario,
            seed,
            140 + ci as u64,
            bad_dq_len && bad_dq_cols && bad_dot_len && bad_dot_cols && bad_gemv_len,
            "malformed row length or misaligned cols rejected explicitly across all Muse dtypes",
            || format!("ty={ty:?} flags=({bad_dq_len},{bad_dq_cols},{bad_dot_len},{bad_dot_cols},{bad_gemv_len})"),
        )?;
        checks += 5;
    }

    let mut q8_0_packed = vec![0u8; (cols / ORACLE_QK8_0) * ORACLE_Q8_0_BYTES];
    quantize_row_q8_0(&x_f32, &mut q8_0_packed)
        .map_err(|e| oracle_check_error(scenario, seed, 40, "quantize_q8_0", e))?;
    let dq_q8_0_oracle = oracle_dequant_q8_0_f64(&q8_0_packed, cols);
    let q8_0_err = rel_l2_f64(&dq_q8_0_oracle, &x_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        41,
        q8_0_err < 0.02,
        "quantize_row_q8_0 roundtrips within 2% rel_l2",
        || format!("rel_l2={q8_0_err:.4e}"),
    )?;

    let mut q4_0_packed = vec![0u8; (cols / ORACLE_QK4_0) * ORACLE_Q4_0_BYTES];
    quantize_row_q4_0(&x_f32, &mut q4_0_packed)
        .map_err(|e| oracle_check_error(scenario, seed, 42, "quantize_q4_0", e))?;
    let dq_q4_0_oracle = oracle_dequant_q4_0_f64(&q4_0_packed, cols);
    let q4_0_err = rel_l2_f64(&dq_q4_0_oracle, &x_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        43,
        q4_0_err < 0.20,
        "quantize_row_q4_0 roundtrips within 20% rel_l2",
        || format!("rel_l2={q4_0_err:.4e}"),
    )?;

    let mut q4_k_packed = vec![0u8; (cols / ORACLE_QK_K) * ORACLE_Q4_K_BYTES];
    quantize_row_q4_k(&x_f32, &mut q4_k_packed)
        .map_err(|e| oracle_check_error(scenario, seed, 44, "quantize_q4_k", e))?;
    let dq_q4_k_oracle = oracle_dequant_q4_k_f64(&q4_k_packed, cols);
    let q4_k_err = rel_l2_f64(&dq_q4_k_oracle, &x_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        45,
        q4_k_err < 0.12,
        "quantize_row_q4_k roundtrips within 12% rel_l2",
        || format!("rel_l2={q4_k_err:.4e}"),
    )?;

    let mut q8_1_blks = vec![BlockQ8_1::default(); cols / ORACLE_QK8_0];
    quantize_row_q8_1(&x_f32, &mut q8_1_blks)
        .map_err(|e| oracle_check_error(scenario, seed, 46, "quantize_q8_1", e))?;
    let mut dq_q8_1 = Vec::with_capacity(cols);
    for blk in &q8_1_blks {
        for &q in &blk.qs {
            dq_q8_1.push((blk.d as f64) * (q as f64));
        }
    }
    let q8_1_err = rel_l2_f64(&dq_q8_1, &x_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        47,
        q8_1_err < 0.02,
        "quantize_row_q8_1 roundtrips within 2% rel_l2",
        || format!("rel_l2={q8_1_err:.4e}"),
    )?;
    checks += 4;

    let w_f32: Vec<f32> = (0..64).map(|_| 0.9 + rng.signed_f32(0.3)).collect();
    let w_f64: Vec<f64> = w_f32.iter().map(|&v| v as f64).collect();
    let small_f32: Vec<f32> = (0..64).map(|_| rng.signed_f32(1e-3)).collect();
    let small_f64: Vec<f64> = small_f32.iter().map(|&v| v as f64).collect();

    let mut nw_out = vec![0.0f32; 64];
    rmsnorm_no_weight(&x_f32[..64], MUSE_DEFAULT_RMS_EPS_F64 as f32, &mut nw_out)
        .map_err(|e| oracle_check_error(scenario, seed, 50, "rmsnorm_no_weight", e))?;
    let nw_ref = oracle_rmsnorm_no_weight_f64(&x_f64[..64], MUSE_DEFAULT_RMS_EPS_F64);
    check_vec_rel_l2(scenario, seed, 51, "rmsnorm_no_weight", &nw_out, &nw_ref, 1e-6)?;

    let mut rn_1e5 = vec![0.0f32; 64];
    let mut rn_1e8 = vec![0.0f32; 64];
    rmsnorm(&small_f32, &w_f32, MUSE_DEFAULT_RMS_EPS_F64 as f32, &mut rn_1e5)
        .map_err(|e| oracle_check_error(scenario, seed, 52, "rmsnorm_1e5", e))?;
    rmsnorm(&small_f32, &w_f32, MUSE_POST_NORM_EPS_F64 as f32, &mut rn_1e8)
        .map_err(|e| oracle_check_error(scenario, seed, 53, "rmsnorm_1e8", e))?;
    let ref_1e5 = oracle_rmsnorm_f64(&small_f64, &w_f64, MUSE_DEFAULT_RMS_EPS_F64);
    let ref_1e8 = oracle_rmsnorm_f64(&small_f64, &w_f64, MUSE_POST_NORM_EPS_F64);
    check_vec_rel_l2(scenario, seed, 54, "rmsnorm_1e5", &rn_1e5, &ref_1e5, 1e-6)?;
    check_vec_rel_l2(scenario, seed, 55, "rmsnorm_1e8", &rn_1e8, &ref_1e8, 1e-6)?;
    let eps_sep = rel_l2_f64(
        &rn_1e5.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &ref_1e8,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        56,
        eps_sep > 0.25,
        "dual-eps (1e-5 vs 1e-8) produces distinct normalization on small-magnitude vectors",
        || format!("eps_sep={eps_sep:.4e}"),
    )?;
    checks += 4;

    let hd = 32usize;
    let pos = 17usize;
    let mut norm_got = x_f32[..hd].to_vec();
    let mut norm_ref = x_f64[..hd].to_vec();
    apply_rope_norm_inplace(&mut norm_got, pos, MUSE_DEFAULT_ROPE_FREQ_BASE_F64 as f32)
        .map_err(|e| oracle_check_error(scenario, seed, 60, "rope_norm", e))?;
    oracle_rope_norm_interleaved_f64(&mut norm_ref, hd, pos, MUSE_DEFAULT_ROPE_FREQ_BASE_F64);
    check_vec_rel_l2(scenario, seed, 61, "rope_norm", &norm_got, &norm_ref, 1e-6)?;

    let mut neox_got = x_f32[..hd].to_vec();
    let mut neox_ref = x_f64[..hd].to_vec();
    apply_rope_neox_inplace(&mut neox_got, pos, MUSE_DEFAULT_ROPE_FREQ_BASE_F64 as f32)
        .map_err(|e| oracle_check_error(scenario, seed, 62, "rope_neox", e))?;
    oracle_rope_neox_rotate_half_f64(&mut neox_ref, hd, pos, MUSE_DEFAULT_ROPE_FREQ_BASE_F64);
    check_vec_rel_l2(scenario, seed, 63, "rope_neox", &neox_got, &neox_ref, 1e-6)?;
    let rope_sep = rel_l2_f64(&norm_ref, &neox_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        64,
        rope_sep > 1e-3,
        "NORM interleaved RoPE differs from NEOX rotate_half RoPE",
        || format!("rope_sep={rope_sep:.4e}"),
    )?;
    checks += 3;

    let mut sm_got = x_f32[..16].to_vec();
    softmax_inplace(&mut sm_got);
    let max_x = x_f64[..16].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = x_f64[..16].iter().map(|&v| (v - max_x).exp()).collect();
    let sum_e: f64 = exps.iter().sum();
    let sm_ref: Vec<f64> = exps.into_iter().map(|e| e / sum_e).collect();
    check_vec_rel_l2(scenario, seed, 65, "softmax", &sm_got, &sm_ref, 1e-6)?;
    for (i, &xv) in x_f32[..8].iter().enumerate() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            70 + i as u64,
            "silu_f32 vs f64 oracle",
            silu_f32(xv) as f64,
            oracle_silu_f64(xv as f64),
            1e-6,
            1e-6,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            80 + i as u64,
            "sigmoid_f32 vs f64 oracle",
            sigmoid_f32(xv) as f64,
            oracle_sigmoid_f64(xv as f64),
            1e-6,
            1e-6,
        )?;
    }
    checks += 3;

    let conv_b = MINI_DFLASH2_BLOCK_SIZE;
    let conv_d = 64usize;
    let conv_k = MINI_DFLASH2_CONV_K;
    let conv_g = MINI_DFLASH2_CONV_G;
    let n_groups = conv_d / conv_g;
    let proj_dim = 2 * conv_k * n_groups;
    let hidden_f32: Vec<f32> = (0..(conv_b * conv_d)).map(|_| rng.signed_f32(1.1)).collect();
    let dyn_f32: Vec<f32> = (0..(conv_b * proj_dim)).map(|_| rng.signed_f32(0.4)).collect();
    let base_f32: Vec<f32> = (0..(2 * conv_k * conv_d)).map(|_| rng.signed_f32(0.9)).collect();
    let hidden_rows_f64: Vec<Vec<f64>> = (0..conv_b)
        .map(|p| hidden_f32[p * conv_d..(p + 1) * conv_d].iter().map(|&v| v as f64).collect())
        .collect();
    let dyn_rows_f64: Vec<Vec<f64>> = (0..conv_b)
        .map(|p| dyn_f32[p * proj_dim..(p + 1) * proj_dim].iter().map(|&v| v as f64).collect())
        .collect();
    let base_f64: Vec<f64> = base_f32.iter().map(|&v| v as f64).collect();

    for side in 0..2usize {
        let got_conv = dflash2_conv_cpu(
            &hidden_f32,
            &dyn_f32,
            &base_f32,
            conv_b,
            conv_d,
            conv_k,
            conv_g,
            side,
        )
        .map_err(|e| oracle_check_error(scenario, seed, 90 + side as u64, "dflash2_conv_cpu", e))?;
        let ref_rows = oracle_dflash2_conv_f64(
            &hidden_rows_f64,
            &dyn_rows_f64,
            &base_f64,
            conv_d,
            conv_k,
            conv_g,
            side,
        );
        let ref_flat: Vec<f64> = ref_rows.into_iter().flatten().collect();
        check_vec_rel_l2(
            scenario,
            seed,
            92 + side as u64,
            "dflash2_conv_cpu",
            &got_conv,
            &ref_flat,
            1e-6,
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn find_well_conditioned_synth_ggufs(
    seed: u64,
    trailing_unit_dims: bool,
    gsq_rco: bool,
) -> Result<(Vec<u8>, Vec<u8>, usize), SimFailure> {
    let scenario = "muse_synth_gguf_conditioning";
    let start_tok = (seed as usize) % (MINI_MUSE_VOCAB - 1);
    let build_target = |s: u64| {
        if gsq_rco {
            build_synth_muse_gsq_rco_gguf_bytes(s, trailing_unit_dims)
        } else {
            build_synth_muse_gguf_bytes(s, trailing_unit_dims)
        }
    };
    for attempt in 0..16u64 {
        let s = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let t_bytes = build_target(s);
        let d_bytes = build_synth_dflash2_gguf_bytes(s, trailing_unit_dims);
        let t_guard = TempFileGuard::new("muse_cond_t", s, "gguf");
        let d_guard = TempFileGuard::new("muse_cond_d", s, "gguf");
        std::fs::write(t_guard.path(), &t_bytes)
            .map_err(|e| oracle_check_error(scenario, seed, attempt, "write_t", e.to_string()))?;
        std::fs::write(d_guard.path(), &d_bytes)
            .map_err(|e| oracle_check_error(scenario, seed, attempt, "write_d", e.to_string()))?;
        let t_gguf = GgufModel::open(t_guard.path())
            .map_err(|e| oracle_check_error(scenario, seed, attempt, "open_t", e.to_string()))?;
        let d_gguf = GgufModel::open(d_guard.path())
            .map_err(|e| oracle_check_error(scenario, seed, attempt, "open_d", e.to_string()))?;
        let o_t = OracleMuseModelF64::from_gguf(&t_gguf)
            .map_err(|e| oracle_check_error(scenario, seed, attempt, "oracle_t", e))?;
        let o_d = OracleDFlash2ModelF64::from_gguf(&d_gguf)
            .map_err(|e| oracle_check_error(scenario, seed, attempt, "oracle_d", e))?;
        if oracle_muse_trajectory_well_conditioned(&o_t, &o_d, start_tok) {
            return Ok((t_bytes, d_bytes, start_tok));
        }
    }
    Ok((
        build_target(seed),
        build_synth_dflash2_gguf_bytes(seed, trailing_unit_dims),
        start_tok,
    ))
}

fn run_synth_muse_e2e_diff(
    seed: u64,
    trailing_unit_dims: bool,
    gsq_rco: bool,
) -> Result<u64, SimFailure> {
    let scenario = match (gsq_rco, trailing_unit_dims) {
        (true, _) => "muse_synth_gsq_rco_e2e_diff",
        (false, true) => "muse_synth_e2e_diff_nd4",
        (false, false) => "muse_synth_e2e_diff",
    };
    let mut checks = 0u64;

    let (t_bytes, d_bytes, start_tok) =
        find_well_conditioned_synth_ggufs(seed, trailing_unit_dims, gsq_rco)?;
    let t_guard = TempFileGuard::new(
        if gsq_rco {
            "muse_diff_t_gsq"
        } else if trailing_unit_dims {
            "muse_diff_t_nd4"
        } else {
            "muse_diff_t"
        },
        seed,
        "gguf",
    );
    let d_guard = TempFileGuard::new(
        if gsq_rco {
            "muse_diff_d_gsq"
        } else if trailing_unit_dims {
            "muse_diff_d_nd4"
        } else {
            "muse_diff_d"
        },
        seed,
        "gguf",
    );
    std::fs::write(t_guard.path(), &t_bytes)
        .map_err(|e| oracle_check_error(scenario, seed, 0, "write_t", e.to_string()))?;
    std::fs::write(d_guard.path(), &d_bytes)
        .map_err(|e| oracle_check_error(scenario, seed, 1, "write_d", e.to_string()))?;

    let t_gguf = GgufModel::open(t_guard.path())
        .map_err(|e| oracle_check_error(scenario, seed, 2, "open_t", e.to_string()))?;
    let d_gguf = GgufModel::open(d_guard.path())
        .map_err(|e| oracle_check_error(scenario, seed, 3, "open_d", e.to_string()))?;

    let oracle_t = OracleMuseModelF64::from_gguf(&t_gguf)
        .map_err(|e| oracle_check_error(scenario, seed, 4, "oracle_t", e))?;
    let oracle_d = OracleDFlash2ModelF64::from_gguf(&d_gguf)
        .map_err(|e| oracle_check_error(scenario, seed, 5, "oracle_d", e))?;

    let prod_t = MuseCpuModel::from_gguf(&t_gguf)
        .map_err(|e| oracle_check_error(scenario, seed, 6, "prod_t", e))?;
    let prod_d = DFlash2CpuModel::from_gguf(&d_gguf)
        .map_err(|e| oracle_check_error(scenario, seed, 7, "prod_d", e))?;

    if gsq_rco {
        let mut seen_dtypes: Vec<GgmlType> = Vec::new();
        seen_dtypes.push(prod_t.tensor_map.token_embd.ggml_type);
        seen_dtypes.push(prod_t.tensor_map.output.ggml_type);
        for l in &prod_t.tensor_map.layers {
            for ty in [
                l.attn_q.ggml_type,
                l.attn_k.ggml_type,
                l.attn_v.ggml_type,
                l.attn_gate.ggml_type,
                l.attn_output.ggml_type,
                l.ffn_gate.ggml_type,
                l.ffn_up.ggml_type,
                l.ffn_down.ggml_type,
            ] {
                seen_dtypes.push(ty);
            }
        }
        let all_11_present = MUSE_GSQ_RCO_DTYPES.iter().all(|ty| seen_dtypes.contains(ty));
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            all_11_present
                && prod_t.tensor_map.token_embd.ggml_type == GgmlType::BF16
                && prod_t.tensor_map.output.ggml_type == GgmlType::IQ4_XS
                && seen_dtypes.contains(&GgmlType::Q8_0),
            "synthetic Muse GSQ-RCO GGUF exercises BF16 embd, IQ4_XS lm_head, Q8_0 KV, and all 11 GSQ-RCO dtypes",
            || format!("seen_dtypes={seen_dtypes:?}"),
        )?;
        checks += 1;
    }

    let mut oracle_st = oracle_t.new_state();
    let mut oracle_d_st = oracle_d.new_state();
    let mut prod_kv = MuseKvCache::new(&prod_t.cfg, 96)
        .map_err(|e| oracle_check_error(scenario, seed, 8, "prod_kv", e))?;
    let mut prod_d_kv = DFlash2KvCache::new(&prod_d.cfg, 96)
        .map_err(|e| oracle_check_error(scenario, seed, 9, "prod_d_kv", e))?;

    let tap_layers = prod_d.cfg.target_layers.clone();
    let mut cur_tok = start_tok;
    let mut base_tokens = Vec::with_capacity(7);
    let mut pos2_anchor_tok = 0i32;

    for pos in 0..7usize {
        let o_out = oracle_t.forward_token(&mut oracle_st, cur_tok);
        let p_out = forward_token_cpu(&prod_t, &mut prod_kv, cur_tok as i32, pos, &tap_layers, true)
            .map_err(|e| oracle_check_error(scenario, seed, 10 + pos as u64, "forward_token_cpu", e))?;

        let ckpts: [(&str, &[f64]); 12] = [
            ("embd_norm", &o_out.embd_norm),
            ("attn_norm-0", &o_out.attn_norm_0),
            ("Qcur_normed-0", &o_out.q_normed_0),
            ("Qcur_rope-0", &o_out.q_rope_0),
            ("attn_gate_sig-0", &o_out.attn_gate_sig_0),
            ("attn_post_norm-0", &o_out.attn_post_norm_0),
            ("ffn_post_norm-0", &o_out.ffn_post_norm_0),
            ("l_out-0", &o_out.layer_outputs[0]),
            ("l_out-1", &o_out.layer_outputs[1]),
            ("l_out-2", &o_out.layer_outputs[2]),
            ("l_out-3", &o_out.layer_outputs[3]),
            ("result_norm", &o_out.result_norm),
        ];
        for (name, ref_vec) in ckpts {
            let got_vec = p_out.checkpoints.get(name).ok_or_else(|| {
                oracle_check_error(
                    scenario,
                    seed,
                    10 + pos as u64,
                    "missing_ckpt",
                    format!("missing checkpoint {name} at pos={pos}"),
                )
            })?;
            check_vec_rel_l2(scenario, seed, 10 + pos as u64, name, got_vec, ref_vec, 1e-4)?;
        }

        check_vec_rel_l2(
            scenario,
            seed,
            20 + pos as u64,
            "logits",
            &p_out.logits,
            &o_out.logits,
            1e-4,
        )?;
        let prod_greedy = argmax_logits(&p_out.logits)
            .map_err(|e| oracle_check_error(scenario, seed, 20 + pos as u64, "argmax", e))?
            as usize;
        if o_out.top1_margin >= 1e-3 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + pos as u64,
                prod_greedy == o_out.greedy_tok,
                "Muse greedy top-1 matches pure-f64 oracle bit-exact",
                || {
                    format!(
                        "pos={pos} prod={prod_greedy} oracle={} margin={:.4e}",
                        o_out.greedy_tok, o_out.top1_margin
                    )
                },
            )?;
        }

        for (ti, &tl) in tap_layers.iter().enumerate() {
            check_vec_rel_l2(
                scenario,
                seed,
                40 + pos as u64,
                "target_tap",
                &p_out.target_taps[ti],
                &o_out.layer_inputs[tl],
                1e-4,
            )?;
        }

        oracle_d.inject_target_step(&mut oracle_d_st, pos, &o_out.layer_inputs);
        let _ = dflash2_inject_cpu(&prod_d, &mut prod_d_kv, &p_out.target_taps, pos)
            .map_err(|e| oracle_check_error(scenario, seed, 50 + pos as u64, "dflash2_inject", e))?;

        if pos == 2 || pos == 5 {
            let o_dr = oracle_d.draft_block(
                &oracle_t,
                &oracle_d_st,
                o_out.greedy_tok,
                pos + 1,
                MINI_DFLASH2_BLOCK_SIZE,
            );
            let p_dr = dflash2_draft_block_cpu(
                &prod_t,
                &prod_d,
                &prod_d_kv,
                o_out.greedy_tok as i32,
                pos + 1,
                MINI_DFLASH2_BLOCK_SIZE - 1,
            )
            .map_err(|e| oracle_check_error(scenario, seed, 60 + pos as u64, "dflash2_draft", e))?;

            let o_flat_logits: Vec<f64> = o_dr.block_logits.iter().flatten().copied().collect();
            check_vec_rel_l2(
                scenario,
                seed,
                62 + pos as u64,
                "dflash2_block_logits",
                &p_dr.logits,
                &o_flat_logits,
                1e-4,
            )?;
            let p_draft_usize: Vec<usize> = p_dr.draft_tokens.iter().map(|&t| t as usize).collect();
            if o_dr.min_selector_margin >= 1e-3 {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    64 + pos as u64,
                    p_draft_usize == o_dr.draft_tokens,
                    "DFlash2 selector lattice greedy draft chain matches pure-f64 oracle exact",
                    || {
                        format!(
                            "pos={pos} prod={p_draft_usize:?} oracle={:?} margin={:.4e}",
                            o_dr.draft_tokens, o_dr.min_selector_margin
                        )
                    },
                )?;
            }
            checks += 2;
        }

        if pos == 2 {
            pos2_anchor_tok = prod_greedy as i32;
        }
        base_tokens.push(prod_greedy as i32);
        cur_tok = prod_greedy;
        checks += 3;
    }

    let mut base_kv = MuseKvCache::new(&prod_t.cfg, 96)
        .map_err(|e| oracle_check_error(scenario, seed, 100, "base_kv", e))?;
    let mut spec_kv = MuseKvCache::new(&prod_t.cfg, 96)
        .map_err(|e| oracle_check_error(scenario, seed, 101, "spec_kv", e))?;
    let mut spec_d_kv = DFlash2KvCache::new(&prod_d.cfg, 96)
        .map_err(|e| oracle_check_error(scenario, seed, 102, "spec_d_kv", e))?;

    let mut tok_iter = start_tok as i32;
    for pos in 0..3usize {
        let b_out = forward_token_cpu(&prod_t, &mut base_kv, tok_iter, pos, &tap_layers, false)
            .map_err(|e| oracle_check_error(scenario, seed, 103 + pos as u64, "base_prefill", e))?;
        let s_out = forward_token_cpu(&prod_t, &mut spec_kv, tok_iter, pos, &tap_layers, false)
            .map_err(|e| oracle_check_error(scenario, seed, 106 + pos as u64, "spec_prefill", e))?;
        let _ = dflash2_inject_cpu(&prod_d, &mut spec_d_kv, &s_out.target_taps, pos)
            .map_err(|e| oracle_check_error(scenario, seed, 109 + pos as u64, "spec_inject", e))?;
        tok_iter = argmax_logits(&b_out.logits)
            .map_err(|e| oracle_check_error(scenario, seed, 112 + pos as u64, "argmax_pf", e))?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        115,
        tok_iter == pos2_anchor_tok,
        "prefill anchor matches trajectory anchor",
        || format!("tok_iter={tok_iter} pos2={pos2_anchor_tok}"),
    )?;

    let mut base_gen = Vec::new();
    let mut b_tok = tok_iter;
    for step in 0..6usize {
        let out = forward_token_cpu(&prod_t, &mut base_kv, b_tok, 3 + step, &[], false)
            .map_err(|e| oracle_check_error(scenario, seed, 120 + step as u64, "base_gen", e))?;
        b_tok = argmax_logits(&out.logits)
            .map_err(|e| oracle_check_error(scenario, seed, 126 + step as u64, "base_argmax", e))?;
        base_gen.push(b_tok);
    }

    let mut spec_gen = Vec::new();
    let mut s_anchor = tok_iter;
    let mut s_pos = 3usize;
    let mut round = 0u64;
    while spec_gen.len() < base_gen.len() && round < 10 {
        let rem = base_gen.len() - spec_gen.len();
        let n_drafts = (MINI_DFLASH2_BLOCK_SIZE - 1).min(rem.max(1));
        let (vres, _drafted) = run_dflash2_greedy_step_cpu(
            &prod_t,
            &mut spec_kv,
            &prod_d,
            &mut spec_d_kv,
            s_anchor,
            s_pos,
            n_drafts,
        )
        .map_err(|e| oracle_check_error(scenario, seed, 140 + round, "dflash2_greedy_step", e))?;
        for &et in &vres.emitted_tokens {
            if spec_gen.len() < base_gen.len() {
                spec_gen.push(et);
            }
        }
        s_anchor = vres.next_anchor_token;
        s_pos = vres.target_committed_len;
        round += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        160,
        spec_gen == base_gen && spec_kv.seq_len == s_pos && spec_d_kv.seq_len == s_pos,
        "lossless DFlash2 greedy draft+verify+rollback matches step-by-step base decode exact",
        || format!("spec={spec_gen:?} base={base_gen:?} s_pos={s_pos}"),
    )?;
    checks += 2;

    let ckpt = base_kv.checkpoint();
    let ref_next = forward_token_cpu(&prod_t, &mut base_kv, b_tok, ckpt.seq_len, &[], false)
        .map_err(|e| oracle_check_error(scenario, seed, 170, "ckpt_ref", e))?;
    let _ = forward_token_cpu(&prod_t, &mut base_kv, (b_tok + 1) % (MINI_MUSE_VOCAB as i32), ckpt.seq_len + 1, &[], false)
        .map_err(|e| oracle_check_error(scenario, seed, 171, "ckpt_spec", e))?;
    base_kv.rollback_to_checkpoint(&ckpt);
    let replay_next = forward_token_cpu(&prod_t, &mut base_kv, b_tok, ckpt.seq_len, &[], false)
        .map_err(|e| oracle_check_error(scenario, seed, 172, "ckpt_replay", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        173,
        replay_next
            .logits
            .iter()
            .zip(ref_next.logits.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "MuseKvCache checkpoint/rollback restores bit-exact logits",
        || "rollback logits mismatch".to_string(),
    )?;
    checks += 1;

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |_idx, seed| {
        run_quants_and_ops_diff(seed)
    })?;
    for &c in &phase1 {
        report.seeds_run += 1;
        report.ticks_total += 8;
        report.checks_passed += c;
    }

    for &seed in cfg.heavy_seeds() {
        report.checks_passed += run_synth_muse_e2e_diff(seed, false, false)?;
        report.checks_passed += run_synth_muse_e2e_diff(seed ^ 0x55AA_55AA, true, false)?;
        report.checks_passed += run_synth_muse_e2e_diff(seed ^ 0xA5A5_5A5A, false, true)?;
        report.ticks_total += 24;
    }

    Ok(report)
}
