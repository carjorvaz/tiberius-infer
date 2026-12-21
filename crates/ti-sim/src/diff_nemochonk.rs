use std::collections::BTreeSet;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_moe::dax_throttle::{apply_cache_prior_rerank, DaxThrottleMode};
use ti_nemochonk::config::{
    q8_0_quantized_bytes, should_quantize_trunk_tensor_to_q8, ExpertGatingFunc, NemoChonkConfig,
    NemoChonkFfnKind, NemoChonkFfnTensors, NemoChonkMixerKind, NemoChonkMixerTensors,
    NemoChonkTensorMap, RouterBiasSpace, NEMOCHONK_CONV_KERNEL, NEMOCHONK_DEFAULT_L2_EPS,
    NEMOCHONK_DEFAULT_LN_EPS, NEMOCHONK_DEFAULT_RMS_EPS, NEMOCHONK_DEFAULT_ROPE_FREQ_BASE,
    NEMOCHONK_DEFAULT_ROUTED_SCALE, NEMOCHONK_FLASH_DECAY_MIN, NEMOCHONK_NUM_HOUSEHOLDER,
    NEMOCHONK_RELU2_TANH_CLAMP, NEMOCHONK_ROUTER_NORM_EPS, NEMOCHONK_WIDE_STREAMS,
};
use ti_nemochonk::cpu_moe::{
    accumulate_span_expert_groups_parallel, eval_cold_dax_expert_batch, eval_cold_dax_expert_m1,
    eval_expert_group_batched, eval_expert_group_batched_with_q8, eval_routed_expert_batch,
    eval_routed_expert_m1, eval_span_expert_groups_parallel, route_nemochonk_topk,
    AsyncCpuMoeRunner, BatchExpertRoute, CpuMoeBatchScratch, CpuMoePrecision, CpuMoeScratch,
    NemochonkCpuMoeDispatcher, NemochonkExpertProfiler, SpanExpertGroup,
};
use ti_nemochonk::forward_cpu::{
    forward_mtp_step_cpu, forward_mtp_step_cpu_with_opts, forward_token_cpu,
    forward_token_cpu_with_opts, gdp_step_cpu, record_forward_output_into_profiler,
    record_mtp_output_into_profiler, wide_residual_read, wide_residual_write, GdpCpuWeights,
    NemoChonkCpuModel, RawWeightMatrix,
};
use ti_nemochonk::quants::{
    convert_mxfp4_r4_to_q8_0_r16_strip, convert_mxfp4_r4_to_q8_0_r16_strip_scalar,
    dequantize_row_any, dequantize_row_bf16, dequantize_row_q4_k, dot_mxfp4_f32_scalar,
    dot_mxfp4_q8_0_scalar, dot_mxfp4_q8_1, dot_mxfp4_q8_1_scalar, dot_q4_k_f32,
    l2_norm_inplace_f32, layernorm_f32, matmul_mxfp4_r4_q8_1, matmul_mxfp4_r4_q8_1_r16,
    matmul_mxfp4_r4_q8_1_r16_scalar, matmul_mxfp4_r4_q8_1_scalar, matmul_mxfp4_raw_f32_exact,
    matmul_mxfp4_raw_q8_1, matmul_mxfp4_raw_q8_1_scalar, matvec_row_major_any, q8_0_r16_gemm_strip,
    q8_0_r16_gemm_strip_scalar, quantize_bf16_matrix_to_q8_0_parallel, quantize_bf16_to_q4_k_row,
    quantize_bf16_to_q8_0_parallel, quantize_bf16_to_q8_0_row, quantize_bf16_to_q8_0_row_scalar,
    quantize_matrix_to_q4_k_parallel, quantize_row_q4_k, quantize_row_q8_0, quantize_row_q8_1,
    quantize_row_q8_1_scalar, quantize_src_row_to_q4_k, relu2_tanh_clamp_f32,
    relu2_tanh_clamp_inplace, rmsnorm_f32, sigmoid_f32, silu_f32, softplus_f32, BlockQ8_0R16,
    BlockQ8_1, R16ActBlock, BLOCK_Q4_K_BYTES, QK8_1, QK_K, QK_MXFP4, R16_GROUP_ROWS,
};
use ti_nemochonk::repack_r4::{
    col_major_mxfp4_bytes, default_dax_throttle_config, r4_matrix_bytes,
    sparse_matmul_mxfp4_raw_wdown_batch, sparse_matmul_mxfp4_raw_wdown_into,
    sparse_matmul_mxfp4_raw_wdown_rows_batch, sparse_matmul_mxfp4_raw_wdown_rows_into,
    unrepack_col_major_mxfp4_wdown_into, unrepack_col_major_mxfp4_wdown_parallel,
    unrepack_mxfp4_from_r4_into, unrepack_mxfp4_from_r4_parallel, ColdDaxLayerInit,
    ColMajorMxfp4WDown, Mxfp4R4Matrix, NemochonkCpuArena, OptaneDaxDirectStore,
    OPTANE_DAX_MAX_READ_MB_PER_S,
};
use ti_nemochonk::state::{CheckpointPhase, GdpLayerState, NemoChonkState, StateSpecMode};

use crate::harness::{
    check_close_f64, check_invariant, run_seeds_parallel, sim_threads, with_pinned_pool,
    SimConfig, SimFailure, SimReport, SimRng, TempFileGuard,
};
use crate::oracle_quants::independent_dequant_q4_k_f64;

pub const SUITE: &str = "diff_nemochonk";

pub const ORACLE_MXFP4_BLOCK_ELEMS: usize = 32;
pub const ORACLE_MXFP4_BLOCK_BYTES: usize = 17;
pub const ORACLE_Q8_0_BLOCK_ELEMS: usize = 32;
pub const ORACLE_Q8_0_BLOCK_BYTES: usize = 34;

pub const ORACLE_E2M1_F64: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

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
pub fn oracle_e2m1_f64(nib: u8) -> f64 {
    ORACLE_E2M1_F64[(nib & 0x0F) as usize]
}

#[inline]
pub fn oracle_e8m0_scale_f64(e: u8) -> f64 {
    2.0f64.powi((e as i32) - 127)
}

pub fn oracle_dequant_mxfp4_block_f64(blk: &[u8]) -> [f64; ORACLE_MXFP4_BLOCK_ELEMS] {
    assert_eq!(blk.len(), ORACLE_MXFP4_BLOCK_BYTES);
    let scale = oracle_e8m0_scale_f64(blk[0]);
    let mut out = [0.0f64; ORACLE_MXFP4_BLOCK_ELEMS];
    for j in 0..16 {
        let byte = blk[1 + j];
        out[j] = scale * oracle_e2m1_f64(byte & 0x0F);
        out[16 + j] = scale * oracle_e2m1_f64(byte >> 4);
    }
    out
}

pub fn oracle_dequant_mxfp4_row_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(k_cols % ORACLE_MXFP4_BLOCK_ELEMS, 0);
    let nb = k_cols / ORACLE_MXFP4_BLOCK_ELEMS;
    assert_eq!(raw.len(), nb * ORACLE_MXFP4_BLOCK_BYTES);
    let mut out = vec![0.0f64; k_cols];
    for b in 0..nb {
        let blk = oracle_dequant_mxfp4_block_f64(
            &raw[b * ORACLE_MXFP4_BLOCK_BYTES..(b + 1) * ORACLE_MXFP4_BLOCK_BYTES],
        );
        out[b * ORACLE_MXFP4_BLOCK_ELEMS..(b + 1) * ORACLE_MXFP4_BLOCK_ELEMS]
            .copy_from_slice(&blk);
    }
    out
}

pub fn oracle_matvec_mxfp4_f64(
    raw: &[u8],
    n_rows: usize,
    k_cols: usize,
    x: &[f64],
) -> Vec<f64> {
    assert_eq!(x.len(), k_cols);
    assert_eq!(k_cols % ORACLE_MXFP4_BLOCK_ELEMS, 0);
    let nb = k_cols / ORACLE_MXFP4_BLOCK_ELEMS;
    let row_bytes = nb * ORACLE_MXFP4_BLOCK_BYTES;
    assert_eq!(raw.len(), n_rows * row_bytes);
    let mut y = vec![0.0f64; n_rows];
    for r in 0..n_rows {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f64;
        for b in 0..nb {
            let blk = oracle_dequant_mxfp4_block_f64(
                &row[b * ORACLE_MXFP4_BLOCK_BYTES..(b + 1) * ORACLE_MXFP4_BLOCK_BYTES],
            );
            let base = b * ORACLE_MXFP4_BLOCK_ELEMS;
            for j in 0..ORACLE_MXFP4_BLOCK_ELEMS {
                acc += blk[j] * x[base + j];
            }
        }
        y[r] = acc;
    }
    y
}

#[inline]
pub fn oracle_bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
}

#[inline]
pub fn oracle_f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x0000_7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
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

pub fn oracle_dequant_row_f64(ty: GgmlType, raw: &[u8], k_cols: usize) -> Vec<f64> {
    match ty {
        GgmlType::F32 => {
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
        GgmlType::BF16 => {
            assert_eq!(raw.len(), k_cols * 2);
            let mut out = Vec::with_capacity(k_cols);
            for i in 0..k_cols {
                out.push(oracle_bf16_to_f64(u16::from_le_bytes([
                    raw[i * 2],
                    raw[i * 2 + 1],
                ])));
            }
            out
        }
        GgmlType::F16 => {
            assert_eq!(raw.len(), k_cols * 2);
            let mut out = Vec::with_capacity(k_cols);
            for i in 0..k_cols {
                out.push(oracle_f16_to_f64(u16::from_le_bytes([
                    raw[i * 2],
                    raw[i * 2 + 1],
                ])));
            }
            out
        }
        GgmlType::Q8_0 => {
            assert_eq!(k_cols % ORACLE_Q8_0_BLOCK_ELEMS, 0);
            let nb = k_cols / ORACLE_Q8_0_BLOCK_ELEMS;
            assert_eq!(raw.len(), nb * ORACLE_Q8_0_BLOCK_BYTES);
            let mut out = vec![0.0f64; k_cols];
            for b in 0..nb {
                let blk = &raw[b * ORACLE_Q8_0_BLOCK_BYTES..(b + 1) * ORACLE_Q8_0_BLOCK_BYTES];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..ORACLE_Q8_0_BLOCK_ELEMS {
                    out[b * ORACLE_Q8_0_BLOCK_ELEMS + j] = d * (blk[2 + j] as i8 as f64);
                }
            }
            out
        }
        GgmlType::MXFP4 => oracle_dequant_mxfp4_row_f64(raw, k_cols),
        other => panic!("oracle_dequant_row_f64 unsupported ggml type {other:?}"),
    }
}

pub fn oracle_quantize_q8_0_row(vals: &[f64]) -> Vec<u8> {
    assert_eq!(vals.len() % ORACLE_Q8_0_BLOCK_ELEMS, 0);
    let nb = vals.len() / ORACLE_Q8_0_BLOCK_ELEMS;
    let mut out = Vec::with_capacity(nb * ORACLE_Q8_0_BLOCK_BYTES);
    for b in 0..nb {
        let slice = &vals[b * ORACLE_Q8_0_BLOCK_ELEMS..(b + 1) * ORACLE_Q8_0_BLOCK_ELEMS];
        let mut amax = 0.0f64;
        for &v in slice {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d_f16 = oracle_f32_to_f16((amax / 127.0) as f32);
        let d = oracle_f16_to_f64(d_f16);
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in slice {
            let q = if d == 0.0 {
                0i8
            } else {
                (v / d).round().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    out
}

pub fn oracle_quantize_mxfp4_row(vals: &[f64]) -> Vec<u8> {
    assert_eq!(vals.len() % ORACLE_MXFP4_BLOCK_ELEMS, 0);
    let nb = vals.len() / ORACLE_MXFP4_BLOCK_ELEMS;
    let mut out = Vec::with_capacity(nb * ORACLE_MXFP4_BLOCK_BYTES);
    for b in 0..nb {
        let slice = &vals[b * ORACLE_MXFP4_BLOCK_ELEMS..(b + 1) * ORACLE_MXFP4_BLOCK_ELEMS];
        let mut amax = 0.0f64;
        for &v in slice {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let e = if amax == 0.0 {
            127u8
        } else {
            let exp = (amax / 6.0).log2().ceil() as i32;
            (exp.clamp(-127, 127) + 127) as u8
        };
        let scale = oracle_e8m0_scale_f64(e);
        out.push(e);
        let mut nibs = [0u8; ORACLE_MXFP4_BLOCK_ELEMS];
        for (i, &v) in slice.iter().enumerate() {
            let mut best_n = 0u8;
            let mut best_err = f64::INFINITY;
            for (ni, &cand) in ORACLE_E2M1_F64.iter().enumerate() {
                let err = (scale * cand - v).abs();
                if err < best_err {
                    best_err = err;
                    best_n = ni as u8;
                }
            }
            nibs[i] = best_n;
        }
        for j in 0..16 {
            out.push((nibs[j] & 0x0F) | ((nibs[16 + j] & 0x0F) << 4));
        }
    }
    out
}

#[inline]
pub fn oracle_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
pub fn oracle_silu_f64(x: f64) -> f64 {
    x * oracle_sigmoid_f64(x)
}

#[inline]
pub fn oracle_softplus_f64(u: f64) -> f64 {
    if u > 20.0 {
        u
    } else {
        (1.0 + u.exp()).ln()
    }
}

#[inline]
pub fn oracle_relu2_tanh_clamp_f64(u: f64, clamp: f64) -> f64 {
    if u <= 0.0 {
        0.0
    } else {
        let t = (clamp * (u / clamp).tanh()).max(0.0);
        t * t
    }
}

pub fn oracle_rmsnorm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), w.len());
    let n = x.len() as f64;
    let sum_sq: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq / n + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&xv, &wv)| xv * inv * wv).collect()
}

pub fn oracle_layernorm_f64(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), w.len());
    assert_eq!(x.len(), b.len());
    let n = x.len() as f64;
    let mean = x.iter().copied().sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(w.iter().zip(b.iter()))
        .map(|(&xv, (&wv, &bv))| ((xv - mean) * inv) * wv + bv)
        .collect()
}

pub fn oracle_l2_norm_f64(x: &[f64], eps: f64) -> Vec<f64> {
    let sum_sq: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub fn oracle_matvec_f64(w: &[f64], n_rows: usize, k_cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len(), n_rows * k_cols);
    assert_eq!(x.len(), k_cols);
    let mut y = vec![0.0f64; n_rows];
    for r in 0..n_rows {
        let row = &w[r * k_cols..(r + 1) * k_cols];
        let mut acc = 0.0f64;
        for c in 0..k_cols {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
    y
}

pub fn oracle_wide_init(embd: &[f64], n_streams: usize) -> Vec<Vec<f64>> {
    (0..n_streams).map(|_| embd.to_vec()).collect()
}

pub fn oracle_wide_read(
    streams: &[Vec<f64>],
    read_w: &[f64],
    norm_w: &[f64],
    rms_eps: f64,
) -> Vec<f64> {
    let n_streams = streams.len();
    assert_eq!(read_w.len(), n_streams);
    let d = norm_w.len();
    let mut mixed = vec![0.0f64; d];
    for s in 0..n_streams {
        let rw = read_w[s];
        for i in 0..d {
            mixed[i] += rw * streams[s][i];
        }
    }
    oracle_rmsnorm_f64(&mixed, norm_w, rms_eps)
}

pub fn oracle_wide_write(streams: &mut [Vec<f64>], mix: &[f64], write_w: &[f64], u: &[f64]) {
    let n_streams = streams.len();
    assert_eq!(mix.len(), n_streams * n_streams);
    assert_eq!(write_w.len(), n_streams);
    let d = u.len();
    let mut next = vec![vec![0.0f64; d]; n_streams];
    for s in 0..n_streams {
        for i in 0..d {
            let mut acc = write_w[s] * u[i];
            for k in 0..n_streams {
                acc += mix[s * n_streams + k] * streams[k][i];
            }
            next[s][i] = acc;
        }
    }
    for s in 0..n_streams {
        streams[s].copy_from_slice(&next[s]);
    }
}

#[derive(Clone, Debug)]
pub struct OracleGdpWeightsF64 {
    pub d_model: usize,
    pub n_heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub r_householder: usize,
    pub d_conv: usize,
    pub attn_q: Vec<f64>,
    pub attn_k: Vec<f64>,
    pub attn_v: Vec<f64>,
    pub attn_gate: Vec<f64>,
    pub attn_output: Vec<f64>,
    pub ssm_conv1d: Vec<f64>,
    pub ssm_alpha: Vec<f64>,
    pub ssm_beta: Vec<f64>,
    pub ssm_a: Vec<f64>,
    pub ssm_dt_bias: Vec<f64>,
    pub ssm_norm: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OracleGdpStateF64 {
    pub conv_buf: Vec<Vec<f64>>,
    pub recurrent_s: Vec<Vec<f64>>,
    pub tokens_seen: usize,
}

impl OracleGdpStateF64 {
    pub fn new(n_heads: usize, dk: usize, dv: usize, r_householder: usize, d_conv: usize) -> Self {
        let ch = n_heads * (dk + r_householder * (dk + dv));
        Self {
            conv_buf: vec![vec![0.0f64; ch]; d_conv.saturating_sub(1)],
            recurrent_s: vec![vec![0.0f64; dv * dk]; n_heads],
            tokens_seen: 0,
        }
    }
}

pub fn oracle_gdp_step(
    w: &OracleGdpWeightsF64,
    st: &mut OracleGdpStateF64,
    x: &[f64],
    rms_eps: f64,
    l2_eps: f64,
    decay_min: f64,
) -> Vec<f64> {
    let h = w.n_heads;
    let dk = w.dk;
    let dv = w.dv;
    let r = w.r_householder;
    let d_conv = w.d_conv;
    let q_dim = h * dk;
    let k_dim = r * h * dk;
    let v_dim = r * h * dv;
    let ch = q_dim + k_dim + v_dim;

    let q_raw = oracle_matvec_f64(&w.attn_q, q_dim, w.d_model, x);
    let k_raw = oracle_matvec_f64(&w.attn_k, k_dim, w.d_model, x);
    let v_raw = oracle_matvec_f64(&w.attn_v, v_dim, w.d_model, x);

    let mut qkv = Vec::with_capacity(ch);
    qkv.extend_from_slice(&q_raw);
    qkv.extend_from_slice(&k_raw);
    qkv.extend_from_slice(&v_raw);

    let mut conv_out = vec![0.0f64; ch];
    let hist_len = d_conv - 1;
    for c in 0..ch {
        let mut acc = 0.0f64;
        for j in 0..hist_len {
            acc += w.ssm_conv1d[c * d_conv + j] * st.conv_buf[j][c];
        }
        acc += w.ssm_conv1d[c * d_conv + hist_len] * qkv[c];
        conv_out[c] = acc;
    }
    if hist_len > 0 {
        st.conv_buf.rotate_left(1);
        st.conv_buf[hist_len - 1].clone_from(&qkv);
    }

    let mixed: Vec<f64> = conv_out.into_iter().map(oracle_silu_f64).collect();

    let beta_raw = oracle_matvec_f64(&w.ssm_beta, r * h, w.d_model, x);
    let alpha_raw = oracle_matvec_f64(&w.ssm_alpha, h, w.d_model, x);

    let mut o_flat = vec![0.0f64; h * dv];
    let read_scale = 1.0 / (dk as f64).sqrt();

    for head in 0..h {
        let q_h = oracle_l2_norm_f64(&mixed[head * dk..(head + 1) * dk], l2_eps);
        let sp = oracle_softplus_f64(alpha_raw[head] + w.ssm_dt_bias[head]);
        let mut g = sp * w.ssm_a[head];
        if decay_min < 0.0 {
            g = g.clamp(decay_min, 0.0);
        }
        let decay = g.exp();
        let s_mat = &mut st.recurrent_s[head];
        for val in s_mat.iter_mut() {
            *val *= decay;
        }
        for p in 0..r {
            let k_off = q_dim + (p * h + head) * dk;
            let v_off = q_dim + k_dim + (p * h + head) * dv;
            let k_ph = oracle_l2_norm_f64(&mixed[k_off..k_off + dk], l2_eps);
            let v_ph = &mixed[v_off..v_off + dv];
            let beta_ph = oracle_sigmoid_f64(beta_raw[p * h + head]);
            for j in 0..dv {
                let row_off = j * dk;
                let mut v_hat = 0.0f64;
                for i in 0..dk {
                    v_hat += s_mat[row_off + i] * k_ph[i];
                }
                let delta = (v_ph[j] - v_hat) * beta_ph;
                for i in 0..dk {
                    s_mat[row_off + i] += delta * k_ph[i];
                }
            }
        }
        for j in 0..dv {
            let row_off = j * dk;
            let mut acc = 0.0f64;
            for i in 0..dk {
                acc += s_mat[row_off + i] * q_h[i];
            }
            o_flat[head * dv + j] = read_scale * acc;
        }
    }

    let gate_lin = oracle_matvec_f64(&w.attn_gate, h * dv, w.d_model, x);
    let mut u_gated = vec![0.0f64; h * dv];
    for t in 0..(h * dv) {
        u_gated[t] = o_flat[t] * oracle_silu_f64(gate_lin[t]);
    }

    let mut u_scaled = vec![0.0f64; h * dv];
    for head in 0..h {
        let base = head * dv;
        let sum_sq: f64 = u_gated[base..base + dv].iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sum_sq / (dv as f64) + rms_eps).sqrt();
        for j in 0..dv {
            u_scaled[base + j] = (u_gated[base + j] * inv) * w.ssm_norm[base + j];
        }
    }

    st.tokens_seen += 1;
    oracle_matvec_f64(&w.attn_output, w.d_model, h * dv, &u_scaled)
}

#[derive(Clone, Debug)]
pub struct OracleMqaDsaWeightsF64 {
    pub d_model: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub value_head_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub attn_q: Vec<f64>,
    pub attn_k: Vec<f64>,
    pub attn_v: Vec<f64>,
    pub attn_output: Vec<f64>,
    pub idx_q_norm_w: Vec<f64>,
    pub idx_q_norm_b: Vec<f64>,
    pub idx_k_norm_w: Vec<f64>,
    pub idx_k_norm_b: Vec<f64>,
    pub idx_attn_q_b: Vec<f64>,
    pub idx_attn_k: Vec<f64>,
    pub idx_proj: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OracleMqaDsaCacheF64 {
    pub k_cache: Vec<Vec<f64>>,
    pub v_cache: Vec<Vec<f64>>,
    pub k_idx_cache: Vec<Vec<f64>>,
}

impl Default for OracleMqaDsaCacheF64 {
    fn default() -> Self {
        Self::new()
    }
}

impl OracleMqaDsaCacheF64 {
    pub fn new() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_idx_cache: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.k_cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.k_cache.is_empty()
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.k_cache.truncate(new_len);
        self.v_cache.truncate(new_len);
        self.k_idx_cache.truncate(new_len);
    }
}

pub fn oracle_mqa_dsa_step_with_margin(
    w: &OracleMqaDsaWeightsF64,
    cache: &mut OracleMqaDsaCacheF64,
    x: &[f64],
    ln_eps: f64,
) -> (Vec<f64>, Vec<usize>, f64) {
    let q = oracle_matvec_f64(&w.attn_q, w.n_head * w.head_dim, w.d_model, x);
    let k = oracle_matvec_f64(&w.attn_k, w.head_dim, w.d_model, x);
    let v = oracle_matvec_f64(&w.attn_v, w.value_head_dim, w.d_model, x);

    let k_idx_raw = oracle_matvec_f64(&w.idx_attn_k, w.idx_dim, w.d_model, x);
    let k_idx = oracle_layernorm_f64(&k_idx_raw, &w.idx_k_norm_w, &w.idx_k_norm_b, ln_eps);

    cache.k_cache.push(k);
    cache.v_cache.push(v);
    cache.k_idx_cache.push(k_idx);
    let n_kv = cache.len();

    let (selected, idx_margin): (Vec<usize>, f64) = if n_kv <= w.idx_top_k {
        ((0..n_kv).collect(), f64::INFINITY)
    } else {
        let x_ln = oracle_layernorm_f64(x, &w.idx_q_norm_w, &w.idx_q_norm_b, ln_eps);
        let q_idx = oracle_matvec_f64(&w.idx_attn_q_b, w.idx_heads * w.idx_dim, w.d_model, &x_ln);
        let proj_scale = 1.0 / ((w.idx_dim * w.idx_heads) as f64).sqrt();
        let w_idx: Vec<f64> = oracle_matvec_f64(&w.idx_proj, w.idx_heads, w.d_model, x)
            .into_iter()
            .map(|val| val * proj_scale)
            .collect();
        let mut scores: Vec<(usize, f64)> = Vec::with_capacity(n_kv);
        for ik in 0..n_kv {
            let k_vec = &cache.k_idx_cache[ik];
            let mut total = 0.0f64;
            for ih in 0..w.idx_heads {
                let qh = &q_idx[ih * w.idx_dim..(ih + 1) * w.idx_dim];
                let mut dot = 0.0f64;
                for i in 0..w.idx_dim {
                    dot += qh[i] * k_vec[i];
                }
                total += dot.max(0.0) * w_idx[ih];
            }
            scores.push((ik, total));
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let margin = (scores[w.idx_top_k - 1].1 - scores[w.idx_top_k].1).abs();
        scores.truncate(w.idx_top_k);
        let mut idx: Vec<usize> = scores.into_iter().map(|(ik, _)| ik).collect();
        idx.sort_unstable();
        (idx, margin)
    };

    let attn_scale = 1.0 / (w.head_dim as f64).sqrt();
    let mut concat = vec![0.0f64; w.n_head * w.value_head_dim];
    for head in 0..w.n_head {
        let qh = &q[head * w.head_dim..(head + 1) * w.head_dim];
        let mut logits = Vec::with_capacity(selected.len());
        let mut max_l = f64::NEG_INFINITY;
        for &ik in &selected {
            let kv_k = &cache.k_cache[ik];
            let mut dot = 0.0f64;
            for i in 0..w.head_dim {
                dot += qh[i] * kv_k[i];
            }
            let sc = dot * attn_scale;
            if sc > max_l {
                max_l = sc;
            }
            logits.push(sc);
        }
        let mut exps = Vec::with_capacity(logits.len());
        let mut sum_e = 0.0f64;
        for l in logits {
            let e = (l - max_l).exp();
            sum_e += e;
            exps.push(e);
        }
        let inv_sum = 1.0 / sum_e;
        let out_base = head * w.value_head_dim;
        for (m, &ik) in selected.iter().enumerate() {
            let p = exps[m] * inv_sum;
            let kv_v = &cache.v_cache[ik];
            for j in 0..w.value_head_dim {
                concat[out_base + j] += p * kv_v[j];
            }
        }
    }

    (
        oracle_matvec_f64(&w.attn_output, w.d_model, w.n_head * w.value_head_dim, &concat),
        selected,
        idx_margin,
    )
}

pub fn oracle_mqa_dsa_step(
    w: &OracleMqaDsaWeightsF64,
    cache: &mut OracleMqaDsaCacheF64,
    x: &[f64],
    ln_eps: f64,
) -> (Vec<f64>, Vec<usize>) {
    let (out, sel, _) = oracle_mqa_dsa_step_with_margin(w, cache, x, ln_eps);
    (out, sel)
}

#[derive(Clone, Debug, PartialEq)]
pub struct OracleRouterDecision {
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
    pub raw_probs: Vec<f64>,
    pub sel_scores: Vec<f64>,
    pub boundary_margin: f64,
}

pub fn oracle_route_from_logits(
    logits: &[f64],
    router_b: &[f64],
    top_k: usize,
    bias_space: RouterBiasSpace,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
) -> OracleRouterDecision {
    let n_expert = logits.len();
    assert_eq!(router_b.len(), n_expert);
    assert!(top_k <= n_expert);

    let raw_probs: Vec<f64> = logits.iter().map(|&l| oracle_sigmoid_f64(l)).collect();
    let sel_scores: Vec<f64> = (0..n_expert)
        .map(|e| match bias_space {
            RouterBiasSpace::Score => raw_probs[e] + router_b[e],
            RouterBiasSpace::Logit => logits[e] + router_b[e],
        })
        .collect();

    let mut order: Vec<usize> = (0..n_expert).collect();
    order.sort_by(|&a, &b| sel_scores[b].total_cmp(&sel_scores[a]).then_with(|| a.cmp(&b)));
    let boundary_margin = if top_k < n_expert {
        (sel_scores[order[top_k - 1]] - sel_scores[order[top_k]]).abs()
    } else {
        f64::INFINITY
    };
    order.truncate(top_k);

    let mut weights: Vec<f64> = order.iter().map(|&e| raw_probs[e]).collect();
    if norm_topk_prob {
        let sum: f64 = weights.iter().copied().sum();
        let denom = sum.max(NEMOCHONK_ROUTER_NORM_EPS as f64);
        for w in &mut weights {
            *w = (*w / denom) * routed_scaling_factor;
        }
    } else {
        for w in &mut weights {
            *w *= routed_scaling_factor;
        }
    }

    OracleRouterDecision {
        indices: order,
        weights,
        raw_probs,
        sel_scores,
        boundary_margin,
    }
}

pub fn oracle_route_nemochonk(
    router_w: &[f64],
    router_b: &[f64],
    routed_x: &[f64],
    n_expert: usize,
    top_k: usize,
    bias_space: RouterBiasSpace,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
) -> OracleRouterDecision {
    let logits = oracle_matvec_f64(router_w, n_expert, routed_x.len(), routed_x);
    oracle_route_from_logits(
        &logits,
        router_b,
        top_k,
        bias_space,
        norm_topk_prob,
        routed_scaling_factor,
    )
}

#[derive(Clone, Debug)]
pub struct OracleDenseFfnWeightsF64 {
    pub d_model: usize,
    pub inter_dim: usize,
    pub ffn_up: Vec<f64>,
    pub ffn_down: Vec<f64>,
}

pub fn oracle_dense_ffn(w: &OracleDenseFfnWeightsF64, x: &[f64], clamp: f64) -> Vec<f64> {
    let h: Vec<f64> = oracle_matvec_f64(&w.ffn_up, w.inter_dim, w.d_model, x)
        .into_iter()
        .map(|u| oracle_relu2_tanh_clamp_f64(u, clamp))
        .collect();
    oracle_matvec_f64(&w.ffn_down, w.d_model, w.inter_dim, &h)
}

#[derive(Clone, Debug)]
pub struct OracleLatentMoeWeightsF64 {
    pub d_model: usize,
    pub d_lat: usize,
    pub expert_ff: usize,
    pub n_expert: usize,
    pub top_k: usize,
    pub bias_space: RouterBiasSpace,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    pub router_w: Vec<f64>,
    pub router_b: Vec<f64>,
    pub latent_down: Vec<f64>,
    pub latent_up: Vec<f64>,
    pub routed_norm: Vec<f64>,
    pub exp_up_mxfp4: Vec<Vec<u8>>,
    pub exp_down_mxfp4: Vec<Vec<u8>>,
    pub sh_up: Vec<f64>,
    pub sh_down: Vec<f64>,
}

pub fn oracle_latent_moe(
    w: &OracleLatentMoeWeightsF64,
    x_post_mixer: &[f64],
    routed_x: &[f64],
    rms_eps: f64,
    clamp: f64,
) -> (Vec<f64>, OracleRouterDecision) {
    let decision = oracle_route_nemochonk(
        &w.router_w,
        &w.router_b,
        routed_x,
        w.n_expert,
        w.top_k,
        w.bias_space,
        w.norm_topk_prob,
        w.routed_scaling_factor,
    );

    let z = oracle_matvec_f64(&w.latent_down, w.d_lat, w.d_model, routed_x);
    let mut y_lat = vec![0.0f64; w.d_lat];
    for (&eid, &wt) in decision.indices.iter().zip(decision.weights.iter()) {
        let up_pre = oracle_matvec_mxfp4_f64(&w.exp_up_mxfp4[eid], w.expert_ff, w.d_lat, &z);
        let up_act: Vec<f64> = up_pre
            .into_iter()
            .map(|u| oracle_relu2_tanh_clamp_f64(u, clamp))
            .collect();
        let down = oracle_matvec_mxfp4_f64(&w.exp_down_mxfp4[eid], w.d_lat, w.expert_ff, &up_act);
        for i in 0..w.d_lat {
            y_lat[i] += wt * down[i];
        }
    }
    let y_lat_norm = oracle_rmsnorm_f64(&y_lat, &w.routed_norm, rms_eps);
    let y_routed = oracle_matvec_f64(&w.latent_up, w.d_model, w.d_lat, &y_lat_norm);

    let sh_act: Vec<f64> = oracle_matvec_f64(&w.sh_up, w.expert_ff, w.d_model, x_post_mixer)
        .into_iter()
        .map(|u| oracle_relu2_tanh_clamp_f64(u, clamp))
        .collect();
    let y_sh = oracle_matvec_f64(&w.sh_down, w.d_model, w.expert_ff, &sh_act);

    let out: Vec<f64> = y_sh
        .iter()
        .zip(y_routed.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    (out, decision)
}

#[derive(Clone, Debug)]
pub enum OracleMixerF64 {
    Gdp {
        gdp_idx: usize,
        weights: OracleGdpWeightsF64,
    },
    MqaDsa {
        mqa_idx: usize,
        weights: OracleMqaDsaWeightsF64,
    },
}

#[derive(Clone, Debug)]
pub enum OracleFfnF64 {
    None,
    Dense {
        ffn_norm: Vec<f64>,
        hc_ffn_read: Vec<f64>,
        hc_ffn_write: Vec<f64>,
        hc_ffn_mix: Vec<f64>,
        weights: OracleDenseFfnWeightsF64,
    },
    LatentMoE {
        ffn_norm: Vec<f64>,
        ffn_pre_exp_norm: Vec<f64>,
        hc_ffn_read: Vec<f64>,
        hc_ffn_write: Vec<f64>,
        hc_ffn_mix: Vec<f64>,
        hc_moe_read: Vec<f64>,
        weights: OracleLatentMoeWeightsF64,
    },
}

#[derive(Clone, Debug)]
pub struct OracleTrunkBlockF64 {
    pub layer: usize,
    pub attn_norm: Vec<f64>,
    pub hc_attn_read: Vec<f64>,
    pub hc_attn_write: Vec<f64>,
    pub hc_attn_mix: Vec<f64>,
    pub mixer: OracleMixerF64,
    pub ffn: OracleFfnF64,
}

#[derive(Clone, Debug)]
pub struct OracleMtpBlockF64 {
    pub layer: usize,
    pub d_model: usize,
    pub eh_proj: Vec<f64>,
    pub enorm: Vec<f64>,
    pub hnorm: Vec<f64>,
    pub shared_head_norm: Vec<f64>,
    pub attn_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub ffn_pre_exp_norm: Option<Vec<f64>>,
    pub mixer: OracleMqaDsaWeightsF64,
    pub moe: OracleLatentMoeWeightsF64,
}

#[derive(Clone, Debug)]
pub struct OracleNemoChonkModelF64 {
    pub n_embd: usize,
    pub vocab_size: usize,
    pub wide_streams: usize,
    pub rms_eps: f64,
    pub ln_eps: f64,
    pub l2_eps: f64,
    pub decay_min: f64,
    pub relu2_clamp: f64,
    pub n_gdp: usize,
    pub n_mqa: usize,
    pub ssm_group_count: usize,
    pub ssm_state_size: usize,
    pub ssm_v_head_dim: usize,
    pub ssm_num_householder: usize,
    pub ssm_conv_kernel: usize,
    pub token_embd: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub output: Vec<f64>,
    pub hc_head_read: Vec<f64>,
    pub trunk: Vec<OracleTrunkBlockF64>,
    pub mtp: Option<OracleMtpBlockF64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OracleNemoChonkStateF64 {
    pub gdp_states: Vec<OracleGdpStateF64>,
    pub mqa_caches: Vec<OracleMqaDsaCacheF64>,
    pub mtp_cache: OracleMqaDsaCacheF64,
    pub trunk_pos: usize,
    pub mtp_pos: usize,
}

#[derive(Clone, Debug)]
pub struct OracleStepOutputF64 {
    pub h_final: Vec<f64>,
    pub logits: Vec<f64>,
    pub greedy_tok: usize,
    pub top1_margin: f64,
    pub min_idx_margin: f64,
    pub layer_routes: Vec<(usize, OracleRouterDecision)>,
    pub mqa_selected: Vec<(usize, Vec<usize>)>,
}

#[derive(Clone, Debug)]
pub struct OracleMtpStepOutputF64 {
    pub h_out: Vec<f64>,
    pub logits: Vec<f64>,
    pub greedy_tok: usize,
    pub top1_margin: f64,
    pub idx_margin: f64,
    pub route: OracleRouterDecision,
    pub selected: Vec<usize>,
}

fn top1_margin_f64(logits: &[f64]) -> f64 {
    if logits.len() < 2 {
        return f64::INFINITY;
    }
    let mut best = f64::NEG_INFINITY;
    let mut second = f64::NEG_INFINITY;
    for &v in logits {
        if v > best {
            second = best;
            best = v;
        } else if v > second {
            second = v;
        }
    }
    (best - second).abs()
}

impl OracleNemoChonkModelF64 {
    pub fn new_state(&self) -> OracleNemoChonkStateF64 {
        OracleNemoChonkStateF64 {
            gdp_states: (0..self.n_gdp)
                .map(|_| {
                    OracleGdpStateF64::new(
                        self.ssm_group_count,
                        self.ssm_state_size,
                        self.ssm_v_head_dim,
                        self.ssm_num_householder,
                        self.ssm_conv_kernel,
                    )
                })
                .collect(),
            mqa_caches: (0..self.n_mqa).map(|_| OracleMqaDsaCacheF64::new()).collect(),
            mtp_cache: OracleMqaDsaCacheF64::new(),
            trunk_pos: 0,
            mtp_pos: 0,
        }
    }

    pub fn forward_token(
        &self,
        st: &mut OracleNemoChonkStateF64,
        tok: usize,
    ) -> OracleStepOutputF64 {
        assert!(tok < self.vocab_size);
        let emb = &self.token_embd[tok * self.n_embd..(tok + 1) * self.n_embd];
        let mut streams = oracle_wide_init(emb, self.wide_streams);
        let mut layer_routes = Vec::new();
        let mut mqa_selected = Vec::new();
        let mut min_idx_margin = f64::INFINITY;

        for blk in &self.trunk {
            let cur = oracle_wide_read(&streams, &blk.hc_attn_read, &blk.attn_norm, self.rms_eps);
            let shortcut_opt = match &blk.ffn {
                OracleFfnF64::LatentMoE {
                    ffn_pre_exp_norm,
                    hc_moe_read,
                    ..
                } => Some(oracle_wide_read(
                    &streams,
                    hc_moe_read,
                    ffn_pre_exp_norm,
                    self.rms_eps,
                )),
                _ => None,
            };

            let mixer_out = match &blk.mixer {
                OracleMixerF64::Gdp { gdp_idx, weights } => oracle_gdp_step(
                    weights,
                    &mut st.gdp_states[*gdp_idx],
                    &cur,
                    self.rms_eps,
                    self.l2_eps,
                    self.decay_min,
                ),
                OracleMixerF64::MqaDsa { mqa_idx, weights } => {
                    let (out, sel, margin) = oracle_mqa_dsa_step_with_margin(
                        weights,
                        &mut st.mqa_caches[*mqa_idx],
                        &cur,
                        self.ln_eps,
                    );
                    if margin < min_idx_margin {
                        min_idx_margin = margin;
                    }
                    mqa_selected.push((blk.layer, sel));
                    out
                }
            };

            oracle_wide_write(
                &mut streams,
                &blk.hc_attn_mix,
                &blk.hc_attn_write,
                &mixer_out,
            );

            match &blk.ffn {
                OracleFfnF64::None => {}
                OracleFfnF64::Dense {
                    ffn_norm,
                    hc_ffn_read,
                    hc_ffn_write,
                    hc_ffn_mix,
                    weights,
                } => {
                    let cur_ffn = oracle_wide_read(&streams, hc_ffn_read, ffn_norm, self.rms_eps);
                    let ffn_out = oracle_dense_ffn(weights, &cur_ffn, self.relu2_clamp);
                    oracle_wide_write(&mut streams, hc_ffn_mix, hc_ffn_write, &ffn_out);
                }
                OracleFfnF64::LatentMoE {
                    ffn_norm,
                    hc_ffn_read,
                    hc_ffn_write,
                    hc_ffn_mix,
                    weights,
                    ..
                } => {
                    let cur_ffn = oracle_wide_read(&streams, hc_ffn_read, ffn_norm, self.rms_eps);
                    let routed_in = shortcut_opt.as_deref().unwrap_or(&cur_ffn);
                    let (ffn_out, dec) = oracle_latent_moe(
                        weights,
                        &cur_ffn,
                        routed_in,
                        self.rms_eps,
                        self.relu2_clamp,
                    );
                    layer_routes.push((blk.layer, dec));
                    oracle_wide_write(&mut streams, hc_ffn_mix, hc_ffn_write, &ffn_out);
                }
            }
        }

        let h_final = oracle_wide_read(&streams, &self.hc_head_read, &self.output_norm, self.rms_eps);
        let logits = oracle_matvec_f64(&self.output, self.vocab_size, self.n_embd, &h_final);
        let greedy_tok = argmax_f64(&logits);
        let top1_margin = top1_margin_f64(&logits);
        st.trunk_pos += 1;

        OracleStepOutputF64 {
            h_final,
            logits,
            greedy_tok,
            top1_margin,
            min_idx_margin,
            layer_routes,
            mqa_selected,
        }
    }

    pub fn forward_mtp_step(
        &self,
        st: &mut OracleNemoChonkStateF64,
        tok: usize,
        h_prev: &[f64],
    ) -> Result<OracleMtpStepOutputF64, String> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| "model has no MTP block".to_string())?;
        assert!(tok < self.vocab_size);
        assert_eq!(h_prev.len(), self.n_embd);

        let e_raw = &self.token_embd[tok * self.n_embd..(tok + 1) * self.n_embd];
        let e = oracle_rmsnorm_f64(e_raw, &mtp.enorm, self.rms_eps);
        let h = oracle_rmsnorm_f64(h_prev, &mtp.hnorm, self.rms_eps);

        let mut eh = Vec::with_capacity(2 * self.n_embd);
        eh.extend_from_slice(&e);
        eh.extend_from_slice(&h);
        let x = oracle_matvec_f64(&mtp.eh_proj, mtp.d_model, 2 * mtp.d_model, &eh);

        let cur_attn = oracle_rmsnorm_f64(&x, &mtp.attn_norm, self.rms_eps);
        let (attn_out, selected, idx_margin) =
            oracle_mqa_dsa_step_with_margin(&mtp.mixer, &mut st.mtp_cache, &cur_attn, self.ln_eps);
        let res: Vec<f64> = x
            .iter()
            .zip(attn_out.iter())
            .map(|(&a, &b)| a + b)
            .collect();

        let cur_ffn = oracle_rmsnorm_f64(&res, &mtp.ffn_norm, self.rms_eps);
        let routed = match &mtp.ffn_pre_exp_norm {
            Some(pre_norm) => oracle_rmsnorm_f64(&x, pre_norm, self.rms_eps),
            None => cur_ffn.clone(),
        };
        let (moe_out, route) = oracle_latent_moe(
            &mtp.moe,
            &cur_ffn,
            &routed,
            self.rms_eps,
            self.relu2_clamp,
        );
        let post: Vec<f64> = res
            .iter()
            .zip(moe_out.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let h_out = oracle_rmsnorm_f64(&post, &mtp.shared_head_norm, self.rms_eps);
        let logits = oracle_matvec_f64(&self.output, self.vocab_size, self.n_embd, &h_out);
        let greedy_tok = argmax_f64(&logits);
        let top1_margin = top1_margin_f64(&logits);
        st.mtp_pos += 1;

        Ok(OracleMtpStepOutputF64 {
            h_out,
            logits,
            greedy_tok,
            top1_margin,
            idx_margin,
            route,
            selected,
        })
    }

    pub fn draft_mtp_depth(
        &self,
        st: &mut OracleNemoChonkStateF64,
        tok0: usize,
        h_final: &[f64],
        depth: usize,
    ) -> Result<Vec<OracleMtpStepOutputF64>, String> {
        let mut out = Vec::with_capacity(depth);
        let mut cur_tok = tok0;
        let mut cur_h = h_final.to_vec();
        for _ in 0..depth {
            let step = self.forward_mtp_step(st, cur_tok, &cur_h)?;
            cur_tok = step.greedy_tok;
            cur_h = step.h_out.clone();
            out.push(step);
        }
        Ok(out)
    }

    pub fn from_gguf(gm: &GgufModel, cfg: &NemoChonkConfig) -> Result<Self, String> {
        let d = cfg.n_embd;
        let v = cfg.vocab_size;
        let s = cfg.wide_stream_count;
        let h = cfg.ssm_group_count;
        let dk = cfg.ssm_state_size;
        let dv = cfg.gdp_v_head_dim();
        let r = cfg.ssm_num_householder;
        let d_conv = cfg.ssm_conv_kernel;

        let token_embd = dequant_gguf_2d(gm, "token_embd.weight", v, d)?;
        let output_norm = dequant_gguf_1d(gm, "output_norm.weight", d)?;
        let output = dequant_gguf_2d(gm, "output.weight", v, d)?;
        let hc_head_read = dequant_gguf_1d(gm, "hc_head_read.weight", s)?;

        let mut trunk = Vec::with_capacity(cfg.n_layer);
        let mut gdp_count = 0usize;
        let mut mqa_count = 0usize;

        for il in 0..cfg.n_layer {
            let spec = cfg
                .block_spec(il)
                .ok_or_else(|| format!("missing block_spec {il}"))?;
            let attn_norm = dequant_gguf_1d(gm, &format!("blk.{il}.attn_norm.weight"), d)?;
            let hc_attn_read = dequant_gguf_1d(gm, &format!("blk.{il}.hc_attn_read.weight"), s)?;
            let hc_attn_write = dequant_gguf_1d(gm, &format!("blk.{il}.hc_attn_write.weight"), s)?;
            let hc_attn_mix = dequant_gguf_2d(gm, &format!("blk.{il}.hc_attn_mix.weight"), s, s)?;

            let mixer = match spec.mixer {
                NemoChonkMixerKind::GatedDeltaProduct => {
                    let gdp_idx = gdp_count;
                    gdp_count += 1;
                    let q_dim = h * dk;
                    let k_dim = r * h * dk;
                    let v_dim = r * h * dv;
                    let ch = q_dim + k_dim + v_dim;
                    let ssm_a_name = if gm
                        .tensor_info(&format!("blk.{il}.ssm_a.weight"))
                        .is_some()
                    {
                        format!("blk.{il}.ssm_a.weight")
                    } else {
                        format!("blk.{il}.ssm_a")
                    };
                    OracleMixerF64::Gdp {
                        gdp_idx,
                        weights: OracleGdpWeightsF64 {
                            d_model: d,
                            n_heads: h,
                            dk,
                            dv,
                            r_householder: r,
                            d_conv,
                            attn_q: dequant_gguf_2d(gm, &format!("blk.{il}.attn_q.weight"), q_dim, d)?,
                            attn_k: dequant_gguf_2d(gm, &format!("blk.{il}.attn_k.weight"), k_dim, d)?,
                            attn_v: dequant_gguf_2d(gm, &format!("blk.{il}.attn_v.weight"), v_dim, d)?,
                            attn_gate: dequant_gguf_2d(
                                gm,
                                &format!("blk.{il}.attn_gate.weight"),
                                h * dv,
                                d,
                            )?,
                            attn_output: dequant_gguf_2d(
                                gm,
                                &format!("blk.{il}.attn_output.weight"),
                                d,
                                h * dv,
                            )?,
                            ssm_conv1d: dequant_gguf_2d(
                                gm,
                                &format!("blk.{il}.ssm_conv1d.weight"),
                                ch,
                                d_conv,
                            )?,
                            ssm_alpha: dequant_gguf_2d(
                                gm,
                                &format!("blk.{il}.ssm_alpha.weight"),
                                h,
                                d,
                            )?,
                            ssm_beta: dequant_gguf_2d(
                                gm,
                                &format!("blk.{il}.ssm_beta.weight"),
                                r * h,
                                d,
                            )?,
                            ssm_a: dequant_gguf_1d(gm, &ssm_a_name, h)?,
                            ssm_dt_bias: dequant_gguf_1d(
                                gm,
                                &format!("blk.{il}.ssm_dt.bias"),
                                h,
                            )?,
                            ssm_norm: dequant_gguf_1d(
                                gm,
                                &format!("blk.{il}.ssm_norm.weight"),
                                h * dv,
                            )?,
                        },
                    }
                }
                NemoChonkMixerKind::SparseMqaDsa => {
                    let mqa_idx = mqa_count;
                    mqa_count += 1;
                    OracleMixerF64::MqaDsa {
                        mqa_idx,
                        weights: load_oracle_mqa_dsa(gm, cfg, il)?,
                    }
                }
            };

            let ffn = match spec.ffn {
                NemoChonkFfnKind::None => OracleFfnF64::None,
                NemoChonkFfnKind::Dense { intermediate } => OracleFfnF64::Dense {
                    ffn_norm: dequant_gguf_1d(gm, &format!("blk.{il}.ffn_norm.weight"), d)?,
                    hc_ffn_read: dequant_gguf_1d(gm, &format!("blk.{il}.hc_ffn_read.weight"), s)?,
                    hc_ffn_write: dequant_gguf_1d(gm, &format!("blk.{il}.hc_ffn_write.weight"), s)?,
                    hc_ffn_mix: dequant_gguf_2d(gm, &format!("blk.{il}.hc_ffn_mix.weight"), s, s)?,
                    weights: OracleDenseFfnWeightsF64 {
                        d_model: d,
                        inter_dim: intermediate,
                        ffn_up: dequant_gguf_2d(
                            gm,
                            &format!("blk.{il}.ffn_up.weight"),
                            intermediate,
                            d,
                        )?,
                        ffn_down: dequant_gguf_2d(
                            gm,
                            &format!("blk.{il}.ffn_down.weight"),
                            d,
                            intermediate,
                        )?,
                    },
                },
                NemoChonkFfnKind::LatentMoE { expert_ff, .. } => OracleFfnF64::LatentMoE {
                    ffn_norm: dequant_gguf_1d(gm, &format!("blk.{il}.ffn_norm.weight"), d)?,
                    ffn_pre_exp_norm: dequant_gguf_1d(
                        gm,
                        &format!("blk.{il}.ffn_pre_exp_norm.weight"),
                        d,
                    )?,
                    hc_ffn_read: dequant_gguf_1d(gm, &format!("blk.{il}.hc_ffn_read.weight"), s)?,
                    hc_ffn_write: dequant_gguf_1d(gm, &format!("blk.{il}.hc_ffn_write.weight"), s)?,
                    hc_ffn_mix: dequant_gguf_2d(gm, &format!("blk.{il}.hc_ffn_mix.weight"), s, s)?,
                    hc_moe_read: dequant_gguf_1d(gm, &format!("blk.{il}.hc_moe_read.weight"), s)?,
                    weights: load_oracle_latent_moe(gm, cfg, il, expert_ff)?,
                },
            };

            trunk.push(OracleTrunkBlockF64 {
                layer: il,
                attn_norm,
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                mixer,
                ffn,
            });
        }

        let mtp = if let Some(mtp_il) = cfg.mtp_layer_idx() {
            let exp_ff = cfg.expert_feed_forward_length[mtp_il];
            let pre_exp_name = format!("blk.{mtp_il}.ffn_pre_exp_norm.weight");
            let ffn_pre_exp_norm = if gm.tensor_info(&pre_exp_name).is_some() {
                Some(dequant_gguf_1d(gm, &pre_exp_name, d)?)
            } else {
                None
            };
            Some(OracleMtpBlockF64 {
                layer: mtp_il,
                d_model: d,
                eh_proj: dequant_gguf_2d(
                    gm,
                    &format!("blk.{mtp_il}.nextn.eh_proj.weight"),
                    d,
                    2 * d,
                )?,
                enorm: dequant_gguf_1d(gm, &format!("blk.{mtp_il}.nextn.enorm.weight"), d)?,
                hnorm: dequant_gguf_1d(gm, &format!("blk.{mtp_il}.nextn.hnorm.weight"), d)?,
                shared_head_norm: dequant_gguf_1d(
                    gm,
                    &format!("blk.{mtp_il}.nextn.shared_head_norm.weight"),
                    d,
                )?,
                attn_norm: dequant_gguf_1d(gm, &format!("blk.{mtp_il}.attn_norm.weight"), d)?,
                ffn_norm: dequant_gguf_1d(gm, &format!("blk.{mtp_il}.ffn_norm.weight"), d)?,
                ffn_pre_exp_norm,
                mixer: load_oracle_mqa_dsa(gm, cfg, mtp_il)?,
                moe: load_oracle_latent_moe(gm, cfg, mtp_il, exp_ff)?,
            })
        } else {
            None
        };

        Ok(Self {
            n_embd: d,
            vocab_size: v,
            wide_streams: s,
            rms_eps: cfg.rms_eps as f64,
            ln_eps: cfg.ln_eps as f64,
            l2_eps: NEMOCHONK_DEFAULT_L2_EPS as f64,
            decay_min: cfg.ssm_decay_min as f64,
            relu2_clamp: cfg.relu2_tanh_clamp as f64,
            n_gdp: gdp_count,
            n_mqa: mqa_count,
            ssm_group_count: h,
            ssm_state_size: dk,
            ssm_v_head_dim: dv,
            ssm_num_householder: r,
            ssm_conv_kernel: d_conv,
            token_embd,
            output_norm,
            output,
            hc_head_read,
            trunk,
            mtp,
        })
    }
}

fn dequant_gguf_2d(
    gm: &GgufModel,
    name: &str,
    n_rows: usize,
    k_cols: usize,
) -> Result<Vec<f64>, String> {
    let info = gm
        .tensor_info(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let raw = gm
        .tensor_bytes(name)
        .ok_or_else(|| format!("missing tensor bytes {name}"))?;
    let rb = info.ggml_type.nbytes(k_cols).map_err(|e| e.to_string())?;
    if raw.len() != n_rows * rb {
        return Err(format!(
            "tensor {name} byte len {} != {} * {rb}",
            raw.len(),
            n_rows
        ));
    }
    let mut out = Vec::with_capacity(n_rows * k_cols);
    for r in 0..n_rows {
        out.extend_from_slice(&oracle_dequant_row_f64(
            info.ggml_type,
            &raw[r * rb..(r + 1) * rb],
            k_cols,
        ));
    }
    Ok(out)
}

fn dequant_gguf_1d(gm: &GgufModel, name: &str, len: usize) -> Result<Vec<f64>, String> {
    dequant_gguf_2d(gm, name, 1, len)
}

fn load_gguf_3d_mxfp4(
    gm: &GgufModel,
    name: &str,
    n_expert: usize,
    n_rows: usize,
    k_cols: usize,
) -> Result<Vec<Vec<u8>>, String> {
    let info = gm
        .tensor_info(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    if info.ggml_type != GgmlType::MXFP4 {
        return Err(format!("expected MXFP4 for {name}, got {:?}", info.ggml_type));
    }
    let raw = gm
        .tensor_bytes(name)
        .ok_or_else(|| format!("missing tensor bytes {name}"))?;
    let rb = GgmlType::MXFP4
        .nbytes(k_cols)
        .map_err(|e| e.to_string())?;
    let exp_bytes = n_rows * rb;
    if raw.len() != n_expert * exp_bytes {
        return Err(format!(
            "MXFP4 tensor {name} len {} != {} * {exp_bytes}",
            raw.len(),
            n_expert
        ));
    }
    let mut exps = Vec::with_capacity(n_expert);
    for e in 0..n_expert {
        exps.push(raw[e * exp_bytes..(e + 1) * exp_bytes].to_vec());
    }
    Ok(exps)
}

fn load_oracle_mqa_dsa(
    gm: &GgufModel,
    cfg: &NemoChonkConfig,
    il: usize,
) -> Result<OracleMqaDsaWeightsF64, String> {
    let d = cfg.n_embd;
    let nh = cfg.n_head;
    let hd = cfg.head_dim;
    let vhd = cfg.value_head_dim;
    let ih = cfg.indexer_n_head;
    let id = cfg.indexer_head_dim;
    Ok(OracleMqaDsaWeightsF64 {
        d_model: d,
        n_head: nh,
        head_dim: hd,
        value_head_dim: vhd,
        idx_heads: ih,
        idx_dim: id,
        idx_top_k: cfg.indexer_top_k,
        attn_q: dequant_gguf_2d(gm, &format!("blk.{il}.attn_q.weight"), nh * hd, d)?,
        attn_k: dequant_gguf_2d(gm, &format!("blk.{il}.attn_k.weight"), hd, d)?,
        attn_v: dequant_gguf_2d(gm, &format!("blk.{il}.attn_v.weight"), vhd, d)?,
        attn_output: dequant_gguf_2d(gm, &format!("blk.{il}.attn_output.weight"), d, nh * vhd)?,
        idx_q_norm_w: dequant_gguf_1d(gm, &format!("blk.{il}.indexer.q_norm.weight"), d)?,
        idx_q_norm_b: dequant_gguf_1d(gm, &format!("blk.{il}.indexer.q_norm.bias"), d)?,
        idx_k_norm_w: dequant_gguf_1d(gm, &format!("blk.{il}.indexer.k_norm.weight"), id)?,
        idx_k_norm_b: dequant_gguf_1d(gm, &format!("blk.{il}.indexer.k_norm.bias"), id)?,
        idx_attn_q_b: dequant_gguf_2d(gm, &format!("blk.{il}.indexer.attn_q_b.weight"), ih * id, d)?,
        idx_attn_k: dequant_gguf_2d(gm, &format!("blk.{il}.indexer.attn_k.weight"), id, d)?,
        idx_proj: dequant_gguf_2d(gm, &format!("blk.{il}.indexer.proj.weight"), ih, d)?,
    })
}

fn load_oracle_latent_moe(
    gm: &GgufModel,
    cfg: &NemoChonkConfig,
    il: usize,
    expert_ff: usize,
) -> Result<OracleLatentMoeWeightsF64, String> {
    let d = cfg.n_embd;
    let dl = cfg.moe_latent_size;
    let n_exp = cfg.n_expert;
    let bias_name = if gm
        .tensor_info(&format!("blk.{il}.exp_probs_b.bias"))
        .is_some()
    {
        format!("blk.{il}.exp_probs_b.bias")
    } else {
        format!("blk.{il}.ffn_exp_probs_b.bias")
    };
    Ok(OracleLatentMoeWeightsF64 {
        d_model: d,
        d_lat: dl,
        expert_ff,
        n_expert: n_exp,
        top_k: cfg.n_expert_used,
        bias_space: cfg.router_bias_space,
        norm_topk_prob: cfg.norm_topk_prob,
        routed_scaling_factor: cfg.routed_scaling_factor as f64,
        router_w: dequant_gguf_2d(gm, &format!("blk.{il}.ffn_gate_inp.weight"), n_exp, d)?,
        router_b: dequant_gguf_1d(gm, &bias_name, n_exp)?,
        latent_down: dequant_gguf_2d(gm, &format!("blk.{il}.ffn_latent_down.weight"), dl, d)?,
        latent_up: dequant_gguf_2d(gm, &format!("blk.{il}.ffn_latent_up.weight"), d, dl)?,
        routed_norm: dequant_gguf_1d(gm, &format!("blk.{il}.ffn_routed_norm.weight"), dl)?,
        exp_up_mxfp4: load_gguf_3d_mxfp4(
            gm,
            &format!("blk.{il}.ffn_up_exps.weight"),
            n_exp,
            expert_ff,
            dl,
        )?,
        exp_down_mxfp4: load_gguf_3d_mxfp4(
            gm,
            &format!("blk.{il}.ffn_down_exps.weight"),
            n_exp,
            dl,
            expert_ff,
        )?,
        sh_up: dequant_gguf_2d(gm, &format!("blk.{il}.ffn_up_shexp.weight"), expert_ff, d)?,
        sh_down: dequant_gguf_2d(gm, &format!("blk.{il}.ffn_down_shexp.weight"), d, expert_ff)?,
    })
}

struct SynthGgufBuilder {
    kv_buf: Vec<u8>,
    kv_count: u64,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl SynthGgufBuilder {
    fn new() -> Self {
        Self {
            kv_buf: Vec::new(),
            kv_count: 0,
            tensors: Vec::new(),
        }
    }

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(&mut self, k: &str, v: &str) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&8u32.to_le_bytes());
        Self::write_str(&mut self.kv_buf, v);
        self.kv_count += 1;
    }

    fn kv_u32(&mut self, k: &str, v: u32) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&4u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&v.to_le_bytes());
        self.kv_count += 1;
    }

    fn kv_f32(&mut self, k: &str, v: f32) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&6u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&v.to_le_bytes());
        self.kv_count += 1;
    }

    fn kv_bool(&mut self, k: &str, v: bool) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&7u32.to_le_bytes());
        self.kv_buf.push(u8::from(v));
        self.kv_count += 1;
    }

    fn kv_u32_arr(&mut self, k: &str, vals: &[u32]) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&9u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&4u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.kv_buf.extend_from_slice(&v.to_le_bytes());
        }
        self.kv_count += 1;
    }

    fn add_tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, ty: GgmlType, data: Vec<u8>) {
        self.tensors.push((name.into(), dims, ty, data));
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.kv_count.to_le_bytes());
        out.extend_from_slice(&self.kv_buf);

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cur_off = 0usize;
        for (name, dims, ty, data) in &self.tensors {
            offsets.push(cur_off);
            Self::write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&(cur_off as u64).to_le_bytes());
            cur_off = (cur_off + data.len() + 31) & !31;
        }

        let hdr_pad = (32 - (out.len() % 32)) % 32;
        out.resize(out.len() + hdr_pad, 0u8);
        let data_start = out.len();
        out.resize(data_start + cur_off, 0u8);
        for (idx, (_, _, _, data)) in self.tensors.iter().enumerate() {
            let s = data_start + offsets[idx];
            out[s..s + data.len()].copy_from_slice(data);
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthNemoChonkVariant {
    MiniNano,
    MiniFlash,
}

impl SynthNemoChonkVariant {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::MiniNano => "nemochonk_mini_nano",
            Self::MiniFlash => "nemochonk_mini_flash",
        }
    }

    pub const fn trunk_quant(self) -> GgmlType {
        match self {
            Self::MiniNano => GgmlType::BF16,
            Self::MiniFlash => GgmlType::Q8_0,
        }
    }

    pub const fn router_bias_space(self) -> RouterBiasSpace {
        match self {
            Self::MiniNano => RouterBiasSpace::Score,
            Self::MiniFlash => RouterBiasSpace::Logit,
        }
    }

    pub const fn decay_min(self) -> f32 {
        match self {
            Self::MiniNano => 0.0,
            Self::MiniFlash => NEMOCHONK_FLASH_DECAY_MIN,
        }
    }

    pub const fn mtp_has_shortcut(self) -> bool {
        matches!(self, Self::MiniNano)
    }

    pub const fn expected_tensor_count(self) -> usize {
        match self {
            Self::MiniNano => 127,
            Self::MiniFlash => 126,
        }
    }
}

fn make_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_norm_f32(rng: &mut SimRng, n: usize) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| 0.8 + 0.4 * rng.next_f32()).collect();
    make_f32_bytes(&vals)
}

fn make_signed_f32(rng: &mut SimRng, n: usize, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| rng.signed_f32(scale)).collect();
    make_f32_bytes(&vals)
}

fn make_hc_read_f32(rng: &mut SimRng, n: usize) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| 0.25 + 0.5 * rng.next_f32()).collect();
    make_f32_bytes(&vals)
}

fn make_hc_write_f32(rng: &mut SimRng, n: usize) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| 0.4 + 0.9 * rng.next_f32()).collect();
    make_f32_bytes(&vals)
}

fn make_hc_mix_f32(rng: &mut SimRng, n: usize) -> Vec<u8> {
    let mut vals = vec![0.0f32; n * n];
    for s in 0..n {
        vals[s * n + s] = 0.92 + 0.075 * rng.next_f32();
    }
    make_f32_bytes(&vals)
}

fn make_trunk_matrix(
    rng: &mut SimRng,
    ty: GgmlType,
    n_rows: usize,
    k_cols: usize,
    scale: f32,
) -> Vec<u8> {
    match ty {
        GgmlType::BF16 => {
            let mut out = Vec::with_capacity(n_rows * k_cols * 2);
            for _ in 0..(n_rows * k_cols) {
                let b = oracle_f32_to_bf16(rng.signed_f32(scale));
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        }
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity(
                n_rows * (k_cols / ORACLE_Q8_0_BLOCK_ELEMS) * ORACLE_Q8_0_BLOCK_BYTES,
            );
            for _ in 0..n_rows {
                let row: Vec<f64> = (0..k_cols).map(|_| rng.signed_f32(scale) as f64).collect();
                out.extend_from_slice(&oracle_quantize_q8_0_row(&row));
            }
            out
        }
        GgmlType::F32 => make_signed_f32(rng, n_rows * k_cols, scale),
        other => panic!("unexpected trunk quant type {other:?}"),
    }
}

fn make_mxfp4_exps(
    rng: &mut SimRng,
    n_expert: usize,
    n_rows: usize,
    k_cols: usize,
    exp_lo: u8,
    exp_span: u32,
) -> Vec<u8> {
    assert_eq!(k_cols % ORACLE_MXFP4_BLOCK_ELEMS, 0);
    let nb = k_cols / ORACLE_MXFP4_BLOCK_ELEMS;
    let total_blks = n_expert * n_rows * nb;
    let mut out = vec![0u8; total_blks * ORACLE_MXFP4_BLOCK_BYTES];
    for b in 0..total_blks {
        let off = b * ORACLE_MXFP4_BLOCK_BYTES;
        out[off] = exp_lo.wrapping_add((rng.next_u32() % exp_span) as u8);
        rng.fill_bytes(&mut out[off + 1..off + ORACLE_MXFP4_BLOCK_BYTES]);
    }
    out
}

pub fn build_synth_nemochonk_gguf_bytes(seed: u64, variant: SynthNemoChonkVariant) -> Vec<u8> {
    let salt = match variant {
        SynthNemoChonkVariant::MiniNano => 0x4E43_0001_51A0u64,
        SynthNemoChonkVariant::MiniFlash => 0x4E43_0002_51A0u64,
    };
    let mut rng = SimRng::new(seed ^ salt);

    let d = 64usize;
    let vocab = 32usize;
    let ctx = 128usize;
    let s_wide = NEMOCHONK_WIDE_STREAMS;
    let n_head = 4usize;
    let hd = 32usize;
    let vhd = 32usize;
    let idx_h = 4usize;
    let idx_dim = 32usize;
    let idx_top_k = 2usize;
    let h_gdp = 2usize;
    let dk = 32usize;
    let dv = 16usize;
    let r_hh = NEMOCHONK_NUM_HOUSEHOLDER;
    let d_conv = NEMOCHONK_CONV_KERNEL;
    let dense_ff = 128usize;
    let dl = 32usize;
    let exp_ff = 96usize;
    let n_expert = 16usize;
    let n_expert_used = 10usize;
    let trunk_ty = variant.trunk_quant();

    let kv_arr = [0u32, 0, 1, 0, 1];
    let ff_arr = [dense_ff as u32, 0, 0, 0, 0];
    let exp_ff_arr = [0u32, 0, exp_ff as u32, exp_ff as u32, exp_ff as u32];

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "nemochonk");
    b.kv_u32("general.file_type", 32);
    b.kv_u32("general.quantization_version", 2);
    b.kv_u32("nemochonk.block_count", 5);
    b.kv_u32("nemochonk.nextn_predict_layers", 1);
    b.kv_u32("nemochonk.context_length", ctx as u32);
    b.kv_u32("nemochonk.embedding_length", d as u32);
    b.kv_u32("nemochonk.vocab_size", vocab as u32);
    b.kv_u32_arr("nemochonk.feed_forward_length", &ff_arr);
    b.kv_u32_arr("nemochonk.expert_feed_forward_length", &exp_ff_arr);
    b.kv_u32("nemochonk.attention.head_count", n_head as u32);
    b.kv_u32_arr("nemochonk.attention.head_count_kv", &kv_arr);
    b.kv_u32("nemochonk.attention.key_length", hd as u32);
    b.kv_u32("nemochonk.attention.value_length", vhd as u32);
    b.kv_f32("nemochonk.rope.freq_base", NEMOCHONK_DEFAULT_ROPE_FREQ_BASE);
    b.kv_f32(
        "nemochonk.attention.layer_norm_rms_epsilon",
        NEMOCHONK_DEFAULT_RMS_EPS,
    );
    b.kv_f32(
        "nemochonk.attention.layer_norm_epsilon",
        NEMOCHONK_DEFAULT_LN_EPS,
    );
    b.kv_u32("nemochonk.attention.indexer.head_count", idx_h as u32);
    b.kv_u32("nemochonk.attention.indexer.key_length", idx_dim as u32);
    b.kv_u32("nemochonk.attention.indexer.top_k", idx_top_k as u32);
    b.kv_u32("nemochonk.ssm.conv_kernel", d_conv as u32);
    b.kv_u32("nemochonk.ssm.group_count", h_gdp as u32);
    b.kv_u32("nemochonk.ssm.state_size", dk as u32);
    b.kv_u32("nemochonk.ssm.time_step_rank", h_gdp as u32);
    b.kv_u32("nemochonk.ssm.inner_size", (h_gdp * dv) as u32);
    if variant.decay_min() < 0.0 {
        b.kv_f32("nemochonk.ssm.decay_min", variant.decay_min());
    }
    b.kv_u32("nemochonk.hyper_connection.count", s_wide as u32);
    b.kv_u32("nemochonk.expert_count", n_expert as u32);
    b.kv_u32("nemochonk.expert_used_count", n_expert_used as u32);
    b.kv_u32("nemochonk.expert_shared_count", 1);
    b.kv_u32("nemochonk.moe_latent_size", dl as u32);
    b.kv_f32(
        "nemochonk.expert_weights_scale",
        NEMOCHONK_DEFAULT_ROUTED_SCALE,
    );
    b.kv_bool("nemochonk.expert_weights_norm", true);
    b.kv_u32("nemochonk.expert_gating_func", 2);
    b.kv_str(
        "nemochonk.router_bias_space",
        variant.router_bias_space().as_str(),
    );
    b.kv_str("tokenizer.ggml.model", "gpt2");
    b.kv_str("tokenizer.ggml.pre", "tekken-num3");
    b.kv_u32("tokenizer.ggml.bos_token_id", 1);
    b.kv_u32("tokenizer.ggml.eos_token_id", 2);
    b.kv_u32("tokenizer.ggml.unknown_token_id", 0);
    b.kv_u32("tokenizer.ggml.padding_token_id", 11);

    b.add_tensor(
        "token_embd.weight",
        vec![d as u64, vocab as u64],
        trunk_ty,
        make_trunk_matrix(&mut rng, trunk_ty, vocab, d, 0.35),
    );
    b.add_tensor(
        "output.weight",
        vec![d as u64, vocab as u64],
        trunk_ty,
        make_trunk_matrix(&mut rng, trunk_ty, vocab, d, 0.25),
    );
    b.add_tensor(
        "output_norm.weight",
        vec![d as u64],
        GgmlType::F32,
        make_norm_f32(&mut rng, d),
    );
    b.add_tensor(
        "hc_head_read.weight",
        vec![s_wide as u64],
        GgmlType::F32,
        make_hc_read_f32(&mut rng, s_wide),
    );

    let q_dim_gdp = h_gdp * dk;
    let k_dim_gdp = r_hh * h_gdp * dk;
    let v_dim_gdp = r_hh * h_gdp * dv;
    let ch_gdp = q_dim_gdp + k_dim_gdp + v_dim_gdp;

    for il in 0..5usize {
        let is_mtp = il == 4;
        let is_gdp = kv_arr[il] == 0;
        let has_dense = ff_arr[il] > 0;
        let has_moe = exp_ff_arr[il] > 0;

        b.add_tensor(
            format!("blk.{il}.attn_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(&mut rng, d),
        );

        if is_mtp {
            b.add_tensor(
                format!("blk.{il}.nextn.eh_proj.weight"),
                vec![(2 * d) as u64, d as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, d, 2 * d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.nextn.enorm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, d),
            );
            b.add_tensor(
                format!("blk.{il}.nextn.hnorm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, d),
            );
            b.add_tensor(
                format!("blk.{il}.nextn.shared_head_norm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, d),
            );
        } else {
            b.add_tensor(
                format!("blk.{il}.hc_attn_read.weight"),
                vec![s_wide as u64],
                GgmlType::F32,
                make_hc_read_f32(&mut rng, s_wide),
            );
            b.add_tensor(
                format!("blk.{il}.hc_attn_write.weight"),
                vec![s_wide as u64],
                GgmlType::F32,
                make_hc_write_f32(&mut rng, s_wide),
            );
            b.add_tensor(
                format!("blk.{il}.hc_attn_mix.weight"),
                vec![s_wide as u64, s_wide as u64],
                GgmlType::F32,
                make_hc_mix_f32(&mut rng, s_wide),
            );
            if has_dense || has_moe {
                b.add_tensor(
                    format!("blk.{il}.hc_ffn_read.weight"),
                    vec![s_wide as u64],
                    GgmlType::F32,
                    make_hc_read_f32(&mut rng, s_wide),
                );
                b.add_tensor(
                    format!("blk.{il}.hc_ffn_write.weight"),
                    vec![s_wide as u64],
                    GgmlType::F32,
                    make_hc_write_f32(&mut rng, s_wide),
                );
                b.add_tensor(
                    format!("blk.{il}.hc_ffn_mix.weight"),
                    vec![s_wide as u64, s_wide as u64],
                    GgmlType::F32,
                    make_hc_mix_f32(&mut rng, s_wide),
                );
            }
            if has_moe {
                b.add_tensor(
                    format!("blk.{il}.hc_moe_read.weight"),
                    vec![s_wide as u64],
                    GgmlType::F32,
                    make_hc_read_f32(&mut rng, s_wide),
                );
            }
        }

        if is_gdp {
            b.add_tensor(
                format!("blk.{il}.attn_q.weight"),
                vec![d as u64, q_dim_gdp as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, q_dim_gdp, d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.attn_k.weight"),
                vec![d as u64, k_dim_gdp as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, k_dim_gdp, d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.attn_v.weight"),
                vec![d as u64, v_dim_gdp as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, v_dim_gdp, d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.attn_gate.weight"),
                vec![d as u64, (h_gdp * dv) as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, h_gdp * dv, d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.attn_output.weight"),
                vec![(h_gdp * dv) as u64, d as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, d, h_gdp * dv, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_conv1d.weight"),
                vec![d_conv as u64, ch_gdp as u64],
                GgmlType::F32,
                make_signed_f32(&mut rng, ch_gdp * d_conv, 0.2),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_alpha.weight"),
                vec![d as u64, h_gdp as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, h_gdp, d, 0.18),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_beta.weight"),
                vec![d as u64, (r_hh * h_gdp) as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, r_hh * h_gdp, d, 0.18),
            );
            let mut ssm_a_vals: Vec<f32> =
                (0..h_gdp).map(|_| -(0.4 + 0.8 * rng.next_f32())).collect();
            let mut dt_bias_vals: Vec<f32> = (0..h_gdp).map(|_| rng.signed_f32(0.5)).collect();
            if variant == SynthNemoChonkVariant::MiniFlash && il == 0 {
                ssm_a_vals[0] = -18.0;
                dt_bias_vals[0] = 4.0;
            }
            b.add_tensor(
                format!("blk.{il}.ssm_a.weight"),
                vec![h_gdp as u64],
                GgmlType::F32,
                make_f32_bytes(&ssm_a_vals),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_dt.bias"),
                vec![h_gdp as u64],
                GgmlType::F32,
                make_f32_bytes(&dt_bias_vals),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_norm.weight"),
                vec![(h_gdp * dv) as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, h_gdp * dv),
            );
        } else {
            b.add_tensor(
                format!("blk.{il}.attn_q.weight"),
                vec![d as u64, (n_head * hd) as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, n_head * hd, d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.attn_k.weight"),
                vec![d as u64, hd as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, hd, d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.attn_v.weight"),
                vec![d as u64, vhd as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, vhd, d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.attn_output.weight"),
                vec![(n_head * vhd) as u64, d as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, d, n_head * vhd, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.indexer.q_norm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, d),
            );
            b.add_tensor(
                format!("blk.{il}.indexer.q_norm.bias"),
                vec![d as u64],
                GgmlType::F32,
                make_signed_f32(&mut rng, d, 0.15),
            );
            b.add_tensor(
                format!("blk.{il}.indexer.k_norm.weight"),
                vec![idx_dim as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, idx_dim),
            );
            b.add_tensor(
                format!("blk.{il}.indexer.k_norm.bias"),
                vec![idx_dim as u64],
                GgmlType::F32,
                make_signed_f32(&mut rng, idx_dim, 0.15),
            );
            b.add_tensor(
                format!("blk.{il}.indexer.attn_q_b.weight"),
                vec![d as u64, (idx_h * idx_dim) as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, idx_h * idx_dim, d, 0.18),
            );
            b.add_tensor(
                format!("blk.{il}.indexer.attn_k.weight"),
                vec![d as u64, idx_dim as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, idx_dim, d, 0.18),
            );
            b.add_tensor(
                format!("blk.{il}.indexer.proj.weight"),
                vec![d as u64, idx_h as u64],
                GgmlType::F32,
                make_signed_f32(&mut rng, idx_h * d, 0.35),
            );
        }

        if has_dense {
            b.add_tensor(
                format!("blk.{il}.ffn_norm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, d),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_up.weight"),
                vec![d as u64, dense_ff as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, dense_ff, d, 0.16),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_down.weight"),
                vec![dense_ff as u64, d as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, d, dense_ff, 0.12),
            );
        } else if has_moe {
            b.add_tensor(
                format!("blk.{il}.ffn_norm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, d),
            );
            if !is_mtp || variant.mtp_has_shortcut() {
                b.add_tensor(
                    format!("blk.{il}.ffn_pre_exp_norm.weight"),
                    vec![d as u64],
                    GgmlType::F32,
                    make_norm_f32(&mut rng, d),
                );
            }
            b.add_tensor(
                format!("blk.{il}.ffn_gate_inp.weight"),
                vec![d as u64, n_expert as u64],
                GgmlType::F32,
                make_signed_f32(&mut rng, n_expert * d, 0.45),
            );
            b.add_tensor(
                format!("blk.{il}.exp_probs_b.bias"),
                vec![n_expert as u64],
                GgmlType::F32,
                make_signed_f32(&mut rng, n_expert, 0.25),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_latent_down.weight"),
                vec![d as u64, dl as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, dl, d, 0.16),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_latent_up.weight"),
                vec![dl as u64, d as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, d, dl, 0.16),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_routed_norm.weight"),
                vec![dl as u64],
                GgmlType::F32,
                make_norm_f32(&mut rng, dl),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_up_exps.weight"),
                vec![dl as u64, exp_ff as u64, n_expert as u64],
                GgmlType::MXFP4,
                make_mxfp4_exps(&mut rng, n_expert, exp_ff, dl, 121, 4),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_down_exps.weight"),
                vec![exp_ff as u64, dl as u64, n_expert as u64],
                GgmlType::MXFP4,
                make_mxfp4_exps(&mut rng, n_expert, dl, exp_ff, 120, 4),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_up_shexp.weight"),
                vec![d as u64, exp_ff as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, exp_ff, d, 0.14),
            );
            b.add_tensor(
                format!("blk.{il}.ffn_down_shexp.weight"),
                vec![exp_ff as u64, d as u64],
                trunk_ty,
                make_trunk_matrix(&mut rng, trunk_ty, d, exp_ff, 0.12),
            );
        }
    }

    b.finish()
}

fn oracle_dot_mxfp4_q8_1_f64(raw_row: &[u8], y: &[BlockQ8_1], k_cols: usize) -> (f64, f64) {
    let w = oracle_dequant_mxfp4_row_f64(raw_row, k_cols);
    let mut sum = 0.0f64;
    let mut l1 = 0.0f64;
    for (bi, yb) in y.iter().enumerate() {
        let base = bi * QK8_1;
        let d = yb.d as f64;
        let mut s = 0.0f64;
        let mut sa = 0.0f64;
        for j in 0..QK8_1 {
            let p = w[base + j] * (yb.qs[j] as f64);
            s += p;
            sa += p.abs();
        }
        sum += s * d;
        l1 += sa * d.abs();
    }
    (sum, l1)
}

fn run_quants_r4_and_col_wdown_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "nemochonk_quants_r4_col_wdown_diff";
    let mut rng = SimRng::new(seed ^ 0x4E43_AA01);
    let mut checks = 0u64;

    for (ei, &exp_byte) in [0u8, 1, 2, 120, 127, 134, 252, 254].iter().enumerate() {
        let mut blk = [0u8; ORACLE_MXFP4_BLOCK_BYTES];
        blk[0] = exp_byte;
        for j in 0..16 {
            blk[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let exp = oracle_dequant_mxfp4_block_f64(&blk);
        let mut got = [0.0f32; ORACLE_MXFP4_BLOCK_ELEMS];
        dequantize_row_any(GgmlType::MXFP4, &blk, &mut got)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ei as u64, "dequant MXFP4", e))?;
        for j in 0..ORACLE_MXFP4_BLOCK_ELEMS {
            let exp_f32 = exp[j] as f32;
            if exp_f32.is_infinite() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((ei << 5) | j) as u64,
                    got[j].is_infinite() && got[j].is_sign_positive() == exp_f32.is_sign_positive(),
                    "dequantize_row_any(MXFP4) exact IEEE-754 f32 overflow sign for |val| >= 2^128",
                    || format!("exp_byte={exp_byte} j={j} got={} exp={}", got[j], exp[j]),
                )?;
            } else {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ei << 5) | j) as u64,
                    "dequantize_row_any(MXFP4) edge exponent",
                    got[j] as f64,
                    exp[j],
                    1e-35,
                    1e-6,
                )?;
            }
        }
        checks += 1;
    }

    let k_cols = 96usize;
    let x_f32: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.4)).collect();
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
    let mut q8_0_x = vec![0u8; (k_cols / ORACLE_Q8_0_BLOCK_ELEMS) * ORACLE_Q8_0_BLOCK_BYTES];
    quantize_row_q8_0(&x_f32, &mut q8_0_x)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "quantize_row_q8_0", e))?;
    let x_q8_0_dec = oracle_dequant_row_f64(GgmlType::Q8_0, &q8_0_x, k_cols);

    let nb = k_cols / QK8_1;
    let mut q8_1_x = vec![BlockQ8_1::default(); nb];
    let mut q8_1_sc = vec![BlockQ8_1::default(); nb];
    quantize_row_q8_1(&x_f32, &mut q8_1_x)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "quantize_row_q8_1", e))?;
    quantize_row_q8_1_scalar(&x_f32, &mut q8_1_sc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "quantize_row_q8_1_scalar", e))?;
    for b in 0..nb {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            20 + b as u64,
            "quantize_row_q8_1 d matches scalar",
            q8_1_x[b].d as f64,
            q8_1_sc[b].d as f64,
            1e-6,
            1e-6,
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + b as u64,
            q8_1_x[b].qs == q8_1_sc[b].qs && q8_1_x[b].sum_q == q8_1_sc[b].sum_q,
            "quantize_row_q8_1 matches scalar qs and sum_q bit-exact",
            || format!("b={b}"),
        )?;
    }
    checks += 1;

    for (ti, &ty) in [
        GgmlType::F32,
        GgmlType::BF16,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::MXFP4,
    ]
    .iter()
    .enumerate()
    {
        let n_rows = 6usize;
        let raw = match ty {
            GgmlType::F32 | GgmlType::BF16 | GgmlType::Q8_0 => {
                make_trunk_matrix(&mut rng, ty, n_rows, k_cols, 0.5)
            }
            GgmlType::F16 => {
                let mut buf = Vec::with_capacity(n_rows * k_cols * 2);
                for _ in 0..(n_rows * k_cols) {
                    buf.extend_from_slice(&oracle_f32_to_f16(rng.signed_f32(0.5)).to_le_bytes());
                }
                buf
            }
            GgmlType::MXFP4 => make_mxfp4_exps(&mut rng, 1, n_rows, k_cols, 121, 5),
            _ => unreachable!(),
        };
        let rb = ty.nbytes(k_cols).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 30 + ti as u64, "nbytes", e.to_string())
        })?;
        let mut oracle_w = Vec::with_capacity(n_rows * k_cols);
        for r in 0..n_rows {
            let row_slice = &raw[r * rb..(r + 1) * rb];
            let exp_row = oracle_dequant_row_f64(ty, row_slice, k_cols);
            let mut got_row = vec![0.0f32; k_cols];
            dequantize_row_any(ty, row_slice, &mut got_row).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 30 + ti as u64, "dequantize_row_any", e)
            })?;
            let got64: Vec<f64> = got_row.iter().map(|&v| v as f64).collect();
            let err = rel_l2_f64(&got64, &exp_row);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (40 + ti * 8 + r) as u64,
                err <= 1e-6,
                "dequantize_row_any matches independent pure-f64 decoder",
                || format!("ty={ty:?} row={r} rel_l2={err:.3e}"),
            )?;
            oracle_w.extend_from_slice(&exp_row);
        }
        let exp_y = oracle_matvec_f64(&oracle_w, n_rows, k_cols, &x_f64);
        let mut got_y = vec![0.0f32; n_rows];
        matvec_row_major_any(ty, &raw, n_rows, k_cols, &x_f32, &mut got_y).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80 + ti as u64, "matvec_row_major_any", e)
        })?;
        let got_y64: Vec<f64> = got_y.iter().map(|&v| v as f64).collect();
        let err_mv = rel_l2_f64(&got_y64, &exp_y);
        check_invariant(
            SUITE,
            scenario,
            seed,
            80 + ti as u64,
            err_mv <= 1e-5,
            "matvec_row_major_any matches pure-f64 oracle",
            || format!("ty={ty:?} rel_l2={err_mv:.3e}"),
        )?;
        checks += 2;
    }

    let bf16_rows = 35usize;
    let bf16_cols = k_cols;
    let bf16_nb = bf16_cols / ORACLE_Q8_0_BLOCK_ELEMS;
    let mut raw_bf16_mat = make_trunk_matrix(&mut rng, GgmlType::BF16, bf16_rows, bf16_cols, 1.5);
    let edge_row_off = (bf16_rows - 1) * bf16_cols * 2;
    raw_bf16_mat[edge_row_off..edge_row_off + 64].fill(0);
    raw_bf16_mat[edge_row_off + 64..edge_row_off + 128].fill(0);
    raw_bf16_mat[edge_row_off + 64 + 14..edge_row_off + 64 + 16]
        .copy_from_slice(&oracle_f32_to_bf16(-3.25).to_le_bytes());
    raw_bf16_mat[edge_row_off + 128..edge_row_off + 192].fill(0);
    raw_bf16_mat[edge_row_off + 128..edge_row_off + 130].copy_from_slice(&0x7f80u16.to_le_bytes());
    raw_bf16_mat[edge_row_off + 160..edge_row_off + 162].copy_from_slice(&0xff80u16.to_le_bytes());

    let q8_0_mat_bytes = bf16_rows * bf16_nb * ORACLE_Q8_0_BLOCK_BYTES;
    let mut bf16_ref_f32 = vec![0.0f32; bf16_rows * bf16_cols];
    dequantize_row_bf16(&raw_bf16_mat, &mut bf16_ref_f32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 90, "dequantize_row_bf16", e))?;
    let mut q8_ref = vec![0u8; q8_0_mat_bytes];
    quantize_row_q8_0(&bf16_ref_f32, &mut q8_ref)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 91, "quantize_row_q8_0 bf16 ref", e))?;
    let mut q8_bf16_sc = vec![0u8; q8_0_mat_bytes];
    let mut q8_bf16_simd = vec![0u8; q8_0_mat_bytes];
    let mut q8_bf16_par0 = vec![0u8; q8_0_mat_bytes];
    quantize_bf16_to_q8_0_row_scalar(&raw_bf16_mat, &mut q8_bf16_sc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 92, "quantize_bf16_to_q8_0_row_scalar", e))?;
    quantize_bf16_to_q8_0_row(&raw_bf16_mat, &mut q8_bf16_simd)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 93, "quantize_bf16_to_q8_0_row", e))?;
    quantize_bf16_to_q8_0_parallel(&raw_bf16_mat, bf16_rows, bf16_cols, &mut q8_bf16_par0, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 94, "quantize_bf16_to_q8_0_parallel", e))?;
    let q8_bf16_mat = quantize_bf16_matrix_to_q8_0_parallel(&raw_bf16_mat, bf16_rows, bf16_cols, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 95, "quantize_bf16_matrix_to_q8_0_parallel", e))?;

    let mut nan_bf16 = vec![0u8; 64];
    for j in 0..32usize {
        nan_bf16[2 * j..2 * j + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    }
    let mut nan_q8_sc = vec![0xffu8; ORACLE_Q8_0_BLOCK_BYTES];
    let mut nan_q8_simd = vec![0xffu8; ORACLE_Q8_0_BLOCK_BYTES];
    quantize_bf16_to_q8_0_row_scalar(&nan_bf16, &mut nan_q8_sc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 96, "nan bf16 scalar", e))?;
    quantize_bf16_to_q8_0_row(&nan_bf16, &mut nan_q8_simd)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 97, "nan bf16 simd", e))?;

    let fin_elems = (bf16_rows - 1) * bf16_cols;
    let bf16_oracle_f64 = oracle_dequant_row_f64(
        GgmlType::BF16,
        &raw_bf16_mat[..fin_elems * 2],
        fin_elems,
    );
    let q8_oracle_f64 = oracle_dequant_row_f64(
        GgmlType::Q8_0,
        &q8_bf16_simd[..(bf16_rows - 1) * bf16_nb * ORACLE_Q8_0_BLOCK_BYTES],
        fin_elems,
    );
    let bf16_q8_rel_l2 = rel_l2_f64(&q8_oracle_f64, &bf16_oracle_f64);
    let edge_q8_off = (bf16_rows - 1) * bf16_nb * ORACLE_Q8_0_BLOCK_BYTES;
    let edge_dec_f64 = oracle_dequant_row_f64(
        GgmlType::Q8_0,
        &q8_bf16_simd[edge_q8_off..edge_q8_off + bf16_nb * ORACLE_Q8_0_BLOCK_BYTES],
        bf16_cols,
    );
    let edge_ok = edge_dec_f64[0..32].iter().all(|&v| v == 0.0)
        && (edge_dec_f64[32 + 7] + 3.25).abs() <= 0.03
        && edge_dec_f64[64..96].iter().all(|&v| v == 0.0)
        && nan_q8_sc.iter().all(|&b| b == 0)
        && nan_q8_simd.iter().all(|&b| b == 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        98,
        q8_bf16_sc == q8_ref
            && q8_bf16_simd == q8_ref
            && q8_bf16_par0 == q8_ref
            && q8_bf16_mat == q8_ref
            && bf16_q8_rel_l2 <= 1.5e-2
            && edge_ok,
        "quantize_bf16_to_q8_0_* matches scalar quantize_row_q8_0 byte-exact and stays within pure-f64 Q8_0 tolerance across finite & edge blocks",
        || format!("rel_l2={bf16_q8_rel_l2:.3e} edge_ok={edge_ok}"),
    )?;
    checks += 1;

    for &n_rows in &[5usize, 8usize] {
        let raw_mxfp4 = make_mxfp4_exps(&mut rng, 1, n_rows, k_cols, 121, 5);
        let rb = (k_cols / QK_MXFP4) * ORACLE_MXFP4_BLOCK_BYTES;

        let r4 = Mxfp4R4Matrix::from_row_major(&raw_mxfp4, n_rows, k_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "Mxfp4R4Matrix", e))?;
        let rt = r4
            .unrepack_to_row_major()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "unrepack R4", e))?;
        let mut rt_par0 = vec![0u8; raw_mxfp4.len()];
        unrepack_mxfp4_from_r4_parallel(&r4.blocks, n_rows, k_cols, &mut rt_par0, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "unrepack R4 par0", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            102,
            rt == raw_mxfp4 && rt_par0 == raw_mxfp4,
            "Mxfp4R4Matrix repack/unrepack roundtrip (sequential & parallel API) is bit-exact for aligned & unaligned rows",
            || format!("n_rows={n_rows}"),
        )?;

        let mut y_exact = vec![0.0f32; n_rows];
        r4.matvec_f32_exact(&x_f32, &mut y_exact)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 103, "matvec_f32_exact", e))?;
        let mut y_raw_exact = vec![0.0f32; n_rows];
        matmul_mxfp4_raw_f32_exact(&raw_mxfp4, n_rows, nb, 0, n_rows, &x_f32, &mut y_raw_exact)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 103, "matmul_mxfp4_raw_f32_exact", e))?;
        let exp_dense = oracle_matvec_mxfp4_f64(&raw_mxfp4, n_rows, k_cols, &x_f64);
        let y_exact64: Vec<f64> = y_exact.iter().map(|&v| v as f64).collect();
        let err_ex = rel_l2_f64(&y_exact64, &exp_dense);
        let raw_ex_eq = y_raw_exact
            .iter()
            .zip(y_exact.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            104,
            err_ex <= 1e-5 && raw_ex_eq,
            "Mxfp4R4Matrix::matvec_f32_exact & matmul_mxfp4_raw_f32_exact match bit-exact and dense MXFP4 pure-f64 oracle",
            || format!("n_rows={n_rows} rel_l2={err_ex:.3e} raw_ex_eq={raw_ex_eq}"),
        )?;

        let mut y_q8 = vec![0.0f32; n_rows];
        let mut y_q8_sc = vec![0.0f32; n_rows];
        let mut y_raw_q8 = vec![0.0f32; n_rows];
        let mut y_raw_q8_sc = vec![0.0f32; n_rows];
        r4.matvec_q8_1(&q8_1_x, &mut y_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 105, "matvec_q8_1", e))?;
        r4.matvec_q8_1_scalar(&q8_1_x, &mut y_q8_sc)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 106, "matvec_q8_1_scalar", e))?;
        matmul_mxfp4_raw_q8_1(&raw_mxfp4, n_rows, nb, 0, n_rows, &q8_1_x, 1, &mut y_raw_q8, n_rows)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 106, "matmul_mxfp4_raw_q8_1", e))?;
        matmul_mxfp4_raw_q8_1_scalar(
            &raw_mxfp4,
            n_rows,
            nb,
            0,
            n_rows,
            &q8_1_x,
            1,
            &mut y_raw_q8_sc,
            n_rows,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 106, "matmul_mxfp4_raw_q8_1_scalar", e))?;
        let raw_q8_bit_exact = y_raw_q8
            .iter()
            .zip(y_q8.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && y_raw_q8_sc
                .iter()
                .zip(y_q8_sc.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            107,
            raw_q8_bit_exact,
            "matmul_mxfp4_raw_q8_1 matches matmul_mxfp4_r4_q8_1 bit-exact for M=1 (AVX-512 and scalar)",
            || format!("n_rows={n_rows} raw={y_raw_q8:?} r4={y_q8:?}"),
        )?;

        for r in 0..n_rows {
            let row = &raw_mxfp4[r * rb..(r + 1) * rb];
            let d_f32 = dot_mxfp4_f32_scalar(row, &x_f32);
            let d_q8_0 = dot_mxfp4_q8_0_scalar(row, &q8_0_x);
            let d_q8_1 = dot_mxfp4_q8_1(row, &q8_1_x);
            let d_q8_1_sc = dot_mxfp4_q8_1_scalar(row, &q8_1_x);
            let exp_q8_0 = oracle_matvec_mxfp4_f64(row, 1, k_cols, &x_q8_0_dec)[0];
            let (exp_q8_1, l1) = oracle_dot_mxfp4_q8_1_f64(row, &q8_1_x, k_cols);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (110 + r) as u64,
                "dot_mxfp4_f32_scalar vs pure-f64",
                d_f32 as f64,
                exp_dense[r],
                1e-5,
                1e-5,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (120 + r) as u64,
                "dot_mxfp4_q8_0_scalar vs pure-f64",
                d_q8_0 as f64,
                exp_q8_0,
                1e-4,
                1e-4,
            )?;
            let tol = 1e-4 * (l1 + 1.0);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (130 + r) as u64,
                ((d_q8_1 as f64) - exp_q8_1).abs() <= tol
                    && ((d_q8_1_sc as f64) - exp_q8_1).abs() <= tol
                    && ((y_q8[r] as f64) - exp_q8_1).abs() <= tol
                    && ((y_q8_sc[r] as f64) - exp_q8_1).abs() <= tol
                    && ((y_q8[r] as f64) - (y_q8_sc[r] as f64)).abs() <= tol,
                "MXFP4 AVX-512/VNNI _R4 and raw Q8_1 dots match scalar and pure-f64 oracle",
                || {
                    format!(
                        "r={r} r4={} r4_sc={} dot={} dot_sc={} exp={exp_q8_1} tol={tol:.3e}",
                        y_q8[r], y_q8_sc[r], d_q8_1, d_q8_1_sc
                    )
                },
            )?;
        }

        let m_batch = 4usize;
        let mut y_q8_batch = vec![BlockQ8_1::default(); m_batch * nb];
        for t in 0..m_batch {
            let xt: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.2)).collect();
            quantize_row_q8_1(&xt, &mut y_q8_batch[t * nb..(t + 1) * nb])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 140, "batch q8_1", e))?;
        }
        let mut out_batch = vec![0.0f32; m_batch * n_rows];
        r4.matmul_q8_1(&y_q8_batch, m_batch, &mut out_batch, n_rows)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 141, "matmul_q8_1", e))?;
        let mut out_raw_batch = vec![0.0f32; m_batch * n_rows];
        matmul_mxfp4_raw_q8_1(
            &raw_mxfp4,
            n_rows,
            nb,
            0,
            n_rows,
            &y_q8_batch,
            m_batch,
            &mut out_raw_batch,
            n_rows,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 141, "matmul_mxfp4_raw_q8_1 batch", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            143,
            out_raw_batch
                .iter()
                .zip(out_batch.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "matmul_mxfp4_raw_q8_1 M=4 batch matches Mxfp4R4Matrix::matmul_q8_1 bit-exact",
            || format!("n_rows={n_rows}"),
        )?;
        for t in 0..m_batch {
            let mut out_m1 = vec![0.0f32; n_rows];
            let yt = &y_q8_batch[t * nb..(t + 1) * nb];
            r4.matvec_q8_1(yt, &mut out_m1)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 142, "m1 ref", e))?;
            for r in 0..n_rows {
                let row = &raw_mxfp4[r * rb..(r + 1) * rb];
                let (exp_b, l1_b) = oracle_dot_mxfp4_q8_1_f64(row, yt, k_cols);
                let tol_b = 1e-4 * (l1_b + 1.0);
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    (150 + t * n_rows + r) as u64,
                    "Mxfp4R4Matrix M=4 batch matches M=1",
                    out_batch[t * n_rows + r] as f64,
                    out_m1[r] as f64,
                    1e-5,
                    1e-5,
                )?;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (180 + t * n_rows + r) as u64,
                    ((out_batch[t * n_rows + r] as f64) - exp_b).abs() <= tol_b,
                    "Mxfp4R4Matrix M=4 batch matches independent pure-f64 Q8_1 oracle",
                    || {
                        format!(
                            "t={t} r={r} got={} exp={exp_b} tol={tol_b:.3e}",
                            out_batch[t * n_rows + r]
                        )
                    },
                )?;
            }
        }
        checks += 5;
    }

    let tile_rows = 260usize;
    let tile_k = 64usize;
    let tile_nb = tile_k / QK8_1;
    let tile_m = 10usize;
    let tile_raw = make_mxfp4_exps(&mut rng, 1, tile_rows, tile_k, 121, 4);
    let tile_r4 = Mxfp4R4Matrix::from_row_major(&tile_raw, tile_rows, tile_k)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 190, "tile Mxfp4R4Matrix", e))?;
    let mut tile_q8 = vec![BlockQ8_1::default(); tile_m * tile_nb];
    for t in 0..tile_m {
        let xt: Vec<f32> = (0..tile_k).map(|_| rng.signed_f32(1.1)).collect();
        quantize_row_q8_1(&xt, &mut tile_q8[t * tile_nb..(t + 1) * tile_nb])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 191, "tile q8_1", e))?;
    }
    let tile_stride = tile_rows + 5;
    let mut tile_out = vec![0.0f32; tile_m * tile_stride];
    let mut tile_raw_out = vec![0.0f32; tile_m * tile_stride];
    tile_r4
        .matmul_q8_1(&tile_q8, tile_m, &mut tile_out, tile_stride)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 192, "tile matmul_q8_1", e))?;
    matmul_mxfp4_raw_q8_1(
        &tile_raw,
        tile_rows,
        tile_nb,
        0,
        tile_rows,
        &tile_q8,
        tile_m,
        &mut tile_raw_out,
        tile_stride,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 192, "tile matmul_mxfp4_raw_q8_1", e))?;
    for t in 0..tile_m {
        let mut m1_ref = vec![0.0f32; tile_rows];
        tile_r4
            .matvec_q8_1(&tile_q8[t * tile_nb..(t + 1) * tile_nb], &mut m1_ref)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 193, "tile m1 ref", e))?;
        let exact = tile_out[t * tile_stride..t * tile_stride + tile_rows]
            .iter()
            .zip(m1_ref.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let raw_exact = tile_raw_out[t * tile_stride..t * tile_stride + tile_rows]
            .iter()
            .zip(m1_ref.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            (194 + t) as u64,
            exact && raw_exact,
            "L2-tiled M=10 ROW_TILE=256 matmul_q8_1 & matmul_mxfp4_raw_q8_1 match M=1 matvec_q8_1 bit-exact across 260 rows",
            || format!("t={t} r4_exact={exact} raw_exact={raw_exact}"),
        )?;
    }
    checks += 1;

    for &out_dim in &[37usize, 64usize] {
        let inter_dim = 96usize;
        let raw_wdown = make_mxfp4_exps(&mut rng, 1, out_dim, inter_dim, 120, 5);
        let cm = ColMajorMxfp4WDown::from_row_major(&raw_wdown, out_dim, inter_dim)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 200, "ColMajorMxfp4WDown", e))?;
        let rt = cm
            .unrepack_to_row_major()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 201, "unrepack ColMajor", e))?;
        let mut rt_cm_par0 = vec![0u8; raw_wdown.len()];
        unrepack_col_major_mxfp4_wdown_parallel(&cm.data, out_dim, inter_dim, &mut rt_cm_par0, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 201, "unrepack ColMajor par0", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            202,
            rt == raw_wdown && rt_cm_par0 == raw_wdown,
            "ColMajorMxfp4WDown lossless roundtrip (sequential & parallel API) is bit-exact for aligned & unaligned out_dim",
            || format!("out_dim={out_dim}"),
        )?;

        for (si, &sparsity_pct) in [0usize, 50, 80, 100].iter().enumerate() {
            let mut h_pre: Vec<f32> = (0..inter_dim)
                .map(|c| {
                    if ((c * 100) / inter_dim) < sparsity_pct {
                        -0.2 - rng.next_f32()
                    } else {
                        0.2 + rng.next_f32() * 4.0
                    }
                })
                .collect();
            rng.shuffle(&mut h_pre);
            let h_exp: Vec<f64> = h_pre
                .iter()
                .map(|&v| oracle_relu2_tanh_clamp_f64(v as f64, NEMOCHONK_RELU2_TANH_CLAMP as f64))
                .collect();
            let mut h_act = h_pre.clone();
            let active_cnt = relu2_tanh_clamp_inplace(&mut h_act, NEMOCHONK_RELU2_TANH_CLAMP);

            let exp_y = oracle_matvec_mxfp4_f64(&raw_wdown, out_dim, inter_dim, &h_exp);
            let mut got_y = vec![0.0f32; out_dim];
            let st = cm
                .sparse_matvec_into(&h_act, &mut got_y)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 210, "sparse_matvec_into", e))?;
            let mut got_raw_y = vec![0.0f32; out_dim];
            let (st_raw, raw_bytes_read) = sparse_matmul_mxfp4_raw_wdown_into(
                &raw_wdown,
                out_dim,
                inter_dim,
                &h_act,
                &mut got_raw_y,
            )
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 210, "sparse_matmul_mxfp4_raw_wdown_into", e)
            })?;
            let active_bgs = (0..(inter_dim / QK_MXFP4))
                .filter(|&bg| h_act[bg * QK_MXFP4..(bg + 1) * QK_MXFP4].iter().any(|&v| v != 0.0))
                .count();
            let exp_raw_bytes = active_bgs * out_dim * ORACLE_MXFP4_BLOCK_BYTES;
            let raw_eq = got_raw_y
                .iter()
                .zip(got_y.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let got64: Vec<f64> = got_y.iter().map(|&v| v as f64).collect();
            let err = rel_l2_f64(&got64, &exp_y);
            let saved_ok = sparsity_pct < 80 || st.bytes_read < st.dense_bytes;
            check_invariant(
                SUITE,
                scenario,
                seed,
                (210 + si) as u64,
                err <= 1e-5
                    && raw_eq
                    && st_raw == st
                    && raw_bytes_read == exp_raw_bytes
                    && st.active_cols == active_cnt
                    && st.skipped_cols == inter_dim - active_cnt
                    && saved_ok,
                "ColMajorMxfp4WDown & raw cold sparse_matmul_mxfp4_raw_wdown_into match bit-exact and dense MXFP4 pure-f64 across 0%..100% sparsity",
                || {
                    format!(
                        "out_dim={out_dim} sp={sparsity_pct}% rel_l2={err:.3e} raw_eq={raw_eq} raw_b={raw_bytes_read}/{exp_raw_bytes} act={}/{active_cnt}",
                        st.active_cols
                    )
                },
            )?;
            checks += 1;
        }

        let bm_raw = 6usize;
        let mut h_bm = vec![0.0f32; bm_raw * inter_dim];
        for t in 0..bm_raw {
            for c in 0..inter_dim {
                h_bm[t * inter_dim + c] = if (c + t * 3) % 5 == 0 {
                    0.3 + rng.next_f32() * 3.0
                } else {
                    -0.4
                };
            }
        }
        let _ = relu2_tanh_clamp_inplace(&mut h_bm, NEMOCHONK_RELU2_TANH_CLAMP);
        let b_stride = out_dim + 3;
        let mut y_cm_b = vec![0.0f32; bm_raw * b_stride];
        let mut y_raw_b = vec![0.0f32; bm_raw * b_stride];
        let st_cm_b = cm
            .as_view()
            .sparse_matmul_into_batch(&h_bm, bm_raw, &mut y_cm_b, b_stride)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 220, "cm sparse batch", e))?;
        let (st_raw_b, raw_b_read) = sparse_matmul_mxfp4_raw_wdown_batch(
            &raw_wdown,
            out_dim,
            inter_dim,
            &h_bm,
            bm_raw,
            &mut y_raw_b,
            b_stride,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 221, "raw sparse batch", e))?;
        let batch_raw_eq = (0..bm_raw).all(|t| {
            y_raw_b[t * b_stride..t * b_stride + out_dim]
                .iter()
                .zip(y_cm_b[t * b_stride..t * b_stride + out_dim].iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        check_invariant(
            SUITE,
            scenario,
            seed,
            222,
            batch_raw_eq && st_raw_b == st_cm_b && raw_b_read > 0,
            "sparse_matmul_mxfp4_raw_wdown_batch (strided M=6) matches ColMajorMxfp4View::sparse_matmul_into_batch bit-exact",
            || format!("out_dim={out_dim} eq={batch_raw_eq} raw_b={raw_b_read}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn run_ops_wide_res_and_router_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "nemochonk_ops_wide_res_router_diff";
    let mut rng = SimRng::new(seed ^ 0x4E43_BB02);
    let mut checks = 0u64;

    let d = 64usize;
    let x_f32: Vec<f32> = (0..d).map(|_| rng.signed_f32(2.5)).collect();
    let w_f32: Vec<f32> = (0..d).map(|_| 0.6 + 0.8 * rng.next_f32()).collect();
    let b_f32: Vec<f32> = (0..d).map(|_| rng.signed_f32(0.5)).collect();
    let x64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
    let w64: Vec<f64> = w_f32.iter().map(|&v| v as f64).collect();
    let b64: Vec<f64> = b_f32.iter().map(|&v| v as f64).collect();

    let mut rms_got = vec![0.0f32; d];
    rmsnorm_f32(&x_f32, &w_f32, NEMOCHONK_DEFAULT_RMS_EPS, &mut rms_got)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "rmsnorm_f32", e))?;
    let rms_exp = oracle_rmsnorm_f64(&x64, &w64, NEMOCHONK_DEFAULT_RMS_EPS as f64);
    let rms_err = rel_l2_f64(
        &rms_got.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &rms_exp,
    );

    let mut ln_got = vec![0.0f32; d];
    layernorm_f32(&x_f32, &w_f32, &b_f32, NEMOCHONK_DEFAULT_LN_EPS, &mut ln_got)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "layernorm_f32", e))?;
    let ln_exp = oracle_layernorm_f64(&x64, &w64, &b64, NEMOCHONK_DEFAULT_LN_EPS as f64);
    let ln_err = rel_l2_f64(
        &ln_got.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &ln_exp,
    );

    let mut l2_got = x_f32.clone();
    l2_norm_inplace_f32(&mut l2_got, NEMOCHONK_DEFAULT_L2_EPS);
    let l2_exp = oracle_l2_norm_f64(&x64, NEMOCHONK_DEFAULT_L2_EPS as f64);
    let l2_err = rel_l2_f64(
        &l2_got.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &l2_exp,
    );

    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        rms_err <= 1e-6 && ln_err <= 1e-6 && l2_err <= 1e-6,
        "RMSNorm, LayerNorm (1e-6), and L2Norm match independent pure-f64 oracle",
        || format!("rms={rms_err:.3e} ln={ln_err:.3e} l2={l2_err:.3e}"),
    )?;
    checks += 1;

    for (ui, &u) in [-25.0f32, -16.0, -0.5, 0.0, 0.5, 16.0, 25.0, 100.0]
        .iter()
        .enumerate()
    {
        let u64v = u as f64;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            10 + ui as u64,
            "sigmoid_f32",
            sigmoid_f32(u) as f64,
            oracle_sigmoid_f64(u64v),
            1e-6,
            1e-6,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            20 + ui as u64,
            "silu_f32",
            silu_f32(u) as f64,
            oracle_silu_f64(u64v),
            1e-5,
            1e-5,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            30 + ui as u64,
            "softplus_f32",
            softplus_f32(u) as f64,
            oracle_softplus_f64(u64v),
            1e-5,
            1e-5,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            40 + ui as u64,
            "relu2_tanh_clamp_f32",
            relu2_tanh_clamp_f32(u, NEMOCHONK_RELU2_TANH_CLAMP) as f64,
            oracle_relu2_tanh_clamp_f64(u64v, NEMOCHONK_RELU2_TANH_CLAMP as f64),
            1e-5,
            1e-5,
        )?;
    }
    checks += 1;

    let s_cnt = NEMOCHONK_WIDE_STREAMS;
    let mut streams_f32: Vec<f32> = (0..s_cnt * d).map(|_| rng.signed_f32(1.5)).collect();
    let mut streams_f64: Vec<Vec<f64>> = (0..s_cnt)
        .map(|s| {
            streams_f32[s * d..(s + 1) * d]
                .iter()
                .map(|&v| v as f64)
                .collect()
        })
        .collect();
    let read_w32: Vec<f32> = (0..s_cnt).map(|_| 0.2 + 0.6 * rng.next_f32()).collect();
    let write_w32: Vec<f32> = (0..s_cnt).map(|_| 0.3 + 1.0 * rng.next_f32()).collect();
    let mix_asym32: Vec<f32> = (0..s_cnt * s_cnt).map(|_| rng.signed_f32(0.8)).collect();
    let u32_vec: Vec<f32> = (0..d).map(|_| rng.signed_f32(1.2)).collect();

    let mut tmp = vec![0.0f32; d];
    let mut read_got = vec![0.0f32; d];
    wide_residual_read(
        &streams_f32,
        s_cnt,
        d,
        &read_w32,
        &w_f32,
        NEMOCHONK_DEFAULT_RMS_EPS,
        &mut tmp,
        &mut read_got,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "wide_residual_read", e))?;
    let read_exp = oracle_wide_read(
        &streams_f64,
        &read_w32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &w64,
        NEMOCHONK_DEFAULT_RMS_EPS as f64,
    );
    let read_err = rel_l2_f64(
        &read_got.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &read_exp,
    );

    let mut scratch = vec![0.0f32; s_cnt * d];
    wide_residual_write(
        &mut streams_f32,
        &mut scratch,
        s_cnt,
        d,
        &mix_asym32,
        &write_w32,
        &u32_vec,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 51, "wide_residual_write", e))?;
    oracle_wide_write(
        &mut streams_f64,
        &mix_asym32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &write_w32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &u32_vec.iter().map(|&v| v as f64).collect::<Vec<_>>(),
    );
    let flat_exp: Vec<f64> = streams_f64.iter().flatten().copied().collect();
    let write_err = rel_l2_f64(
        &streams_f32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &flat_exp,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        52,
        read_err <= 1e-5 && write_err <= 1e-5,
        "3-stream wide_residual_read and asymmetric 3x3 wide_residual_write match pure-f64 oracle",
        || format!("read_err={read_err:.3e} write_err={write_err:.3e}"),
    )?;
    checks += 1;

    let n_exp = 32usize;
    let top_k = 10usize;
    let logits32: Vec<f32> = (0..n_exp).map(|_| rng.signed_f32(3.5)).collect();
    let bias32: Vec<f32> = (0..n_exp).map(|_| rng.signed_f32(0.8)).collect();
    let logits64: Vec<f64> = logits32.iter().map(|&v| v as f64).collect();
    let bias64: Vec<f64> = bias32.iter().map(|&v| v as f64).collect();
    for &space in &[RouterBiasSpace::Score, RouterBiasSpace::Logit] {
        for &norm in &[true, false] {
            let mut got = vec![(0usize, 0.0f32); top_k];
            route_nemochonk_topk(
                &logits32,
                &bias32,
                space,
                top_k,
                norm,
                NEMOCHONK_DEFAULT_ROUTED_SCALE,
                &mut got,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "route_nemochonk_topk", e))?;
            let exp = oracle_route_from_logits(
                &logits64,
                &bias64,
                top_k,
                space,
                norm,
                NEMOCHONK_DEFAULT_ROUTED_SCALE as f64,
            );
            let got_ids: Vec<usize> = got.iter().map(|&(id, _)| id).collect();
            let got_w: Vec<f64> = got.iter().map(|&(_, w)| w as f64).collect();
            let w_err = rel_l2_f64(&got_w, &exp.weights);
            check_invariant(
                SUITE,
                scenario,
                seed,
                61,
                got_ids == exp.indices && w_err <= 1e-5,
                "route_nemochonk_topk matches pure-f64 oracle with exact top-10 expert IDs and weights",
                || format!("space={space:?} norm={norm} got={got_ids:?} exp={:?} w_err={w_err:.3e}", exp.indices),
            )?;
            checks += 1;
        }
    }

    let extreme32 = [-100.0f32; 16];
    let zbias32 = [0.0f32; 16];
    let mut got_floor = vec![(0usize, 0.0f32); 10];
    route_nemochonk_topk(
        &extreme32,
        &zbias32,
        RouterBiasSpace::Score,
        10,
        true,
        NEMOCHONK_DEFAULT_ROUTED_SCALE,
        &mut got_floor,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 62, "route floor", e))?;
    let exp_floor = oracle_route_from_logits(
        &[-100.0f64; 16],
        &[0.0f64; 16],
        10,
        RouterBiasSpace::Score,
        true,
        NEMOCHONK_DEFAULT_ROUTED_SCALE as f64,
    );
    let floor_ids: Vec<usize> = got_floor.iter().map(|&(id, _)| id).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        63,
        floor_ids == exp_floor.indices
            && got_floor.iter().all(|&(_, w)| w.is_finite() && w >= 0.0),
        "route_nemochonk_topk upholds 2^-14 denominator floor and deterministic tie-breaking",
        || format!("got={got_floor:?}"),
    )?;
    checks += 1;

    let gd = 16usize;
    let gh = 2usize;
    let gdk = 8usize;
    let gdv = 4usize;
    let gr = NEMOCHONK_NUM_HOUSEHOLDER;
    let gconv = NEMOCHONK_CONV_KERNEL;
    let gq = gh * gdk;
    let gk = gr * gh * gdk;
    let gv = gr * gh * gdv;
    let gch = gq + gk + gv;
    let make_f32_mat = |rng: &mut SimRng, rows: usize, cols: usize, sc: f32| -> (RawWeightMatrix, Vec<f64>) {
        let vals: Vec<f32> = (0..rows * cols).map(|_| rng.signed_f32(sc)).collect();
        let f64v: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
        let raw = make_f32_bytes(&vals);
        (
            RawWeightMatrix::from_bytes(GgmlType::F32, rows, cols, raw).expect("valid F32 matrix"),
            f64v,
        )
    };
    let (aq_m, aq_o) = make_f32_mat(&mut rng, gq, gd, 0.25);
    let (ak_m, ak_o) = make_f32_mat(&mut rng, gk, gd, 0.25);
    let (av_m, av_o) = make_f32_mat(&mut rng, gv, gd, 0.25);
    let (ag_m, ag_o) = make_f32_mat(&mut rng, gh * gdv, gd, 0.25);
    let (ao_m, ao_o) = make_f32_mat(&mut rng, gd, gh * gdv, 0.25);
    let (sa_m, sa_o) = make_f32_mat(&mut rng, gh, gd, 0.25);
    let (sb_m, sb_o) = make_f32_mat(&mut rng, gr * gh, gd, 0.25);
    let conv_f32: Vec<f32> = (0..gch * gconv).map(|_| rng.signed_f32(0.25)).collect();
    let ssm_a_f32 = vec![-12.0f32, -0.8f32];
    let dt_bias_f32 = vec![3.5f32, 0.2f32];
    let ssm_norm_f32: Vec<f32> = (0..gh * gdv).map(|_| 0.8 + 0.4 * rng.next_f32()).collect();

    let prod_gdp_w = GdpCpuWeights {
        attn_q: aq_m,
        attn_k: ak_m,
        attn_v: av_m,
        attn_output: ao_m,
        attn_gate: ag_m,
        ssm_conv1d: conv_f32.clone(),
        ssm_alpha: sa_m,
        ssm_beta: sb_m,
        ssm_a: ssm_a_f32.clone(),
        ssm_dt_bias: dt_bias_f32.clone(),
        ssm_norm: ssm_norm_f32.clone(),
    };
    let ref_gdp_w = OracleGdpWeightsF64 {
        d_model: gd,
        n_heads: gh,
        dk: gdk,
        dv: gdv,
        r_householder: gr,
        d_conv: gconv,
        attn_q: aq_o,
        attn_k: ak_o,
        attn_v: av_o,
        attn_gate: ag_o,
        attn_output: ao_o,
        ssm_conv1d: conv_f32.iter().map(|&v| v as f64).collect(),
        ssm_alpha: sa_o,
        ssm_beta: sb_o,
        ssm_a: ssm_a_f32.iter().map(|&v| v as f64).collect(),
        ssm_dt_bias: dt_bias_f32.iter().map(|&v| v as f64).collect(),
        ssm_norm: ssm_norm_f32.iter().map(|&v| v as f64).collect(),
    };
    let xs_seq: Vec<Vec<f32>> = (0..5usize)
        .map(|_| (0..gd).map(|_| rng.signed_f32(1.0)).collect())
        .collect();
    let mut gdp_outs_by_clamp: Vec<Vec<f32>> = Vec::new();
    for (ci, &decay_min) in [0.0f32, NEMOCHONK_FLASH_DECAY_MIN, -2.0f32]
        .iter()
        .enumerate()
    {
        let gcfg = NemoChonkConfig {
            n_layer: 1,
            n_layer_nextn: 0,
            n_embd: gd,
            vocab_size: 4,
            context_length: 16,
            n_head: 2,
            n_head_kv_per_layer: vec![0],
            head_dim: 4,
            value_head_dim: 4,
            rope_freq_base: NEMOCHONK_DEFAULT_ROPE_FREQ_BASE,
            rms_eps: NEMOCHONK_DEFAULT_RMS_EPS,
            ln_eps: NEMOCHONK_DEFAULT_LN_EPS,
            indexer_n_head: 1,
            indexer_head_dim: 4,
            indexer_top_k: 2,
            ssm_conv_kernel: gconv,
            ssm_group_count: gh,
            ssm_state_size: gdk,
            ssm_time_step_rank: gh,
            ssm_inner_size: gh * gdv,
            ssm_num_householder: gr,
            ssm_decay_min: decay_min,
            wide_stream_count: NEMOCHONK_WIDE_STREAMS,
            feed_forward_length: vec![0],
            expert_feed_forward_length: vec![0],
            n_expert: 0,
            n_expert_used: 0,
            n_expert_shared: 1,
            moe_latent_size: 0,
            routed_scaling_factor: NEMOCHONK_DEFAULT_ROUTED_SCALE,
            norm_topk_prob: true,
            expert_gating_func: ExpertGatingFunc::Sigmoid,
            router_bias_space: RouterBiasSpace::Score,
            mtp_has_shortcut: false,
            relu2_tanh_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
            tokenizer_pre: "tekken-num3".to_string(),
            bos_token_id: 1,
            eos_token_id: 2,
            unk_token_id: 0,
            pad_token_id: 11,
        };
        let mut prod_gst = GdpLayerState::new(gh, gdk, gdv, gconv, gch)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70, "GdpLayerState::new", e))?;
        let mut ref_gst = OracleGdpStateF64::new(gh, gdk, gdv, gr, gconv);
        let mut last_out = vec![0.0f32; gd];
        for (t, xt) in xs_seq.iter().enumerate() {
            gdp_step_cpu(&gcfg, &prod_gdp_w, &mut prod_gst, xt, &mut last_out)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 71 + t as u64, "gdp_step_cpu", e))?;
            let xt64: Vec<f64> = xt.iter().map(|&v| v as f64).collect();
            let ref_out = oracle_gdp_step(
                &ref_gdp_w,
                &mut ref_gst,
                &xt64,
                NEMOCHONK_DEFAULT_RMS_EPS as f64,
                NEMOCHONK_DEFAULT_L2_EPS as f64,
                decay_min as f64,
            );
            let got64: Vec<f64> = last_out.iter().map(|&v| v as f64).collect();
            let err = rel_l2_f64(&got64, &ref_out);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (80 + ci * 8 + t) as u64,
                err <= 1e-5,
                "gdp_step_cpu matches independent pure-f64 GDP oracle across 5-step conv1d+Householder sequence",
                || format!("decay_min={decay_min} t={t} rel_l2={err:.3e}"),
            )?;
        }
        gdp_outs_by_clamp.push(last_out);
        checks += 1;
    }
    let clamp_delta = rel_l2_f64(
        &gdp_outs_by_clamp[0].iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &gdp_outs_by_clamp[2].iter().map(|&v| v as f64).collect::<Vec<_>>(),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        99,
        clamp_delta > 1e-3,
        "gdp_step_cpu decay_min clamp actively alters recurrent output on extreme negative decay head",
        || format!("clamp_delta={clamp_delta:.3e}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_cpu_moe_arena_and_batch_diff(seed: u64, pool: &PinnedWorkerPool) -> Result<u64, SimFailure> {
    let scenario = "nemochonk_cpu_moe_arena_batch_diff";
    let mut rng = SimRng::new(seed ^ 0x4E43_CC03);
    let dl = 32usize;
    let fe = 96usize;
    let n_exp = 16usize;
    let top_k = 10usize;

    let up_bytes = r4_matrix_bytes(fe, dl)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "r4_matrix_bytes", e))?;
    let dn_bytes = col_major_mxfp4_bytes(dl, fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "col_major_mxfp4_bytes", e))?;
    let cap = n_exp * (up_bytes + dn_bytes + 256) + 4096;
    let mut arena = NemochonkCpuArena::new_indexed(cap, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "NemochonkCpuArena::new_indexed", e))?;

    let mut raw_ups = Vec::with_capacity(n_exp);
    let mut raw_dns = Vec::with_capacity(n_exp);
    let mut all_up_raw = Vec::new();
    let mut all_down_raw = Vec::new();
    for eid in 0..n_exp {
        let up = make_mxfp4_exps(&mut rng, 1, fe, dl, 121, 4);
        let dn = make_mxfp4_exps(&mut rng, 1, dl, fe, 120, 4);
        arena
            .insert_expert_mxfp4(0, eid, dl, fe, &up, &dn)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "insert_expert_mxfp4", e))?;
        all_up_raw.extend_from_slice(&up);
        all_down_raw.extend_from_slice(&dn);
        raw_ups.push(up);
        raw_dns.push(dn);
    }

    let mut arena_par_slices = NemochonkCpuArena::new_indexed(cap, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "arena_par_slices", e))?;
    let all_eids: Vec<usize> = (0..n_exp).collect();
    arena_par_slices
        .insert_layer_mxfp4_from_slices_parallel(
            0,
            dl,
            fe,
            &all_eids,
            &all_up_raw,
            &all_down_raw,
            Some(pool),
        )
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 5, "insert_layer_mxfp4_from_slices_parallel", e)
        })?;

    let mut arena_par_exps = NemochonkCpuArena::new_indexed(cap, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "arena_par_exps", e))?;
    let exp_tuples: Vec<(usize, &[u8], &[u8])> = (0..n_exp)
        .map(|eid| (eid, raw_ups[eid].as_slice(), raw_dns[eid].as_slice()))
        .collect();
    arena_par_exps
        .insert_experts_mxfp4_parallel(0, dl, fe, &exp_tuples, Some(pool))
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "insert_experts_mxfp4_parallel", e)
        })?;

    let mut repack_bit_exact = arena.used_bytes() == arena_par_slices.used_bytes()
        && arena.used_bytes() == arena_par_exps.used_bytes()
        && arena_par_slices.zone_b_spill_bytes() == 0
        && arena_par_exps.zone_b_spill_bytes() == 0;
    for eid in 0..n_exp {
        let a0 = arena.get_expert(0, eid);
        let a1 = arena_par_slices.get_expert(0, eid);
        let a2 = arena_par_exps.get_expert(0, eid);
        match (a0, a1, a2) {
            (Some(v0), Some(v1), Some(v2)) => {
                if v0.w_up_r4 != v1.w_up_r4
                    || v0.w_up_r4 != v2.w_up_r4
                    || v0.w_down_col.data != v1.w_down_col.data
                    || v0.w_down_col.data != v2.w_down_col.data
                {
                    repack_bit_exact = false;
                }
            }
            _ => repack_bit_exact = false,
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        repack_bit_exact,
        "parallel multi-threaded _R4 + col-major W_down arena repack is 100% bit-exact vs sequential insert_expert_mxfp4 with 0 Zone-B spill",
        || format!("used seq={} slices={} exps={}", arena.used_bytes(), arena_par_slices.used_bytes(), arena_par_exps.used_bytes()),
    )?;

    let mut checks = 1u64;
    let mut scratch = CpuMoeScratch::new(dl, fe, top_k)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "CpuMoeScratch::new", e))?;
    let mut batch_scratch = CpuMoeBatchScratch::new(dl, fe, 16, 16 * top_k)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "CpuMoeBatchScratch::new", e))?;
    let mut async_runner = AsyncCpuMoeRunner::new(dl, fe, top_k, 16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "AsyncCpuMoeRunner::new", e))?;

    for &m_batch in &[2usize, 4, 8, 12, 16] {
        let mut z_batch = Vec::with_capacity(m_batch * dl);
        let mut sel_vecs: Vec<Vec<(usize, f32)>> = Vec::with_capacity(m_batch);
        let mut flat_routes: Vec<BatchExpertRoute> = Vec::with_capacity(m_batch * top_k);
        let mut unique_eids: BTreeSet<usize> = BTreeSet::new();
        for tok_idx in 0..m_batch {
            for _ in 0..dl {
                z_batch.push(rng.signed_f32(1.2));
            }
            let mut perm: Vec<usize> = (0..n_exp).collect();
            rng.shuffle(&mut perm);
            let sel: Vec<(usize, f32)> = perm[..top_k]
                .iter()
                .map(|&e| (e, 0.1 + 0.4 * rng.next_f32()))
                .collect();
            for (slot_idx, &(eid, wt)) in sel.iter().enumerate() {
                unique_eids.insert(eid);
                flat_routes.push(BatchExpertRoute {
                    token_idx: tok_idx,
                    slot_idx,
                    expert_id: eid,
                    weight: wt,
                });
            }
            sel_vecs.push(sel);
        }
        let sel_slices: Vec<&[(usize, f32)]> = sel_vecs.iter().map(Vec::as_slice).collect();

        let mut exp_exact_batch = vec![0.0f64; m_batch * dl];
        let mut exp_q8_batch = vec![0.0f64; m_batch * dl];
        for t in 0..m_batch {
            let zt = &z_batch[t * dl..(t + 1) * dl];
            let zt_f64: Vec<f64> = zt.iter().map(|&v| v as f64).collect();
            let mut q8_buf = vec![BlockQ8_1::default(); dl / QK8_1];
            quantize_row_q8_1(zt, &mut q8_buf)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "quantize z", e))?;
            let mut zt_q8_f64 = vec![0.0f64; dl];
            for (bi, blk) in q8_buf.iter().enumerate() {
                for j in 0..QK8_1 {
                    zt_q8_f64[bi * QK8_1 + j] = (blk.d as f64) * (blk.qs[j] as f64);
                }
            }
            for &(eid, wt) in &sel_vecs[t] {
                let up_ex = oracle_matvec_mxfp4_f64(&raw_ups[eid], fe, dl, &zt_f64);
                let act_ex: Vec<f64> = up_ex
                    .into_iter()
                    .map(|u| oracle_relu2_tanh_clamp_f64(u, NEMOCHONK_RELU2_TANH_CLAMP as f64))
                    .collect();
                let dn_ex = oracle_matvec_mxfp4_f64(&raw_dns[eid], dl, fe, &act_ex);

                let up_q8 = oracle_matvec_mxfp4_f64(&raw_ups[eid], fe, dl, &zt_q8_f64);
                let act_q8: Vec<f64> = up_q8
                    .into_iter()
                    .map(|u| oracle_relu2_tanh_clamp_f64(u, NEMOCHONK_RELU2_TANH_CLAMP as f64))
                    .collect();
                let dn_q8 = oracle_matvec_mxfp4_f64(&raw_dns[eid], dl, fe, &act_q8);

                for i in 0..dl {
                    exp_exact_batch[t * dl + i] += (wt as f64) * dn_ex[i];
                    exp_q8_batch[t * dl + i] += (wt as f64) * dn_q8[i];
                }
            }
        }

        for (pi, (prec, exp_ref)) in [
            (CpuMoePrecision::ExactF32, &exp_exact_batch),
            (CpuMoePrecision::FastQ8_1, &exp_q8_batch),
        ]
        .iter()
        .enumerate()
        {
            let disp = NemochonkCpuMoeDispatcher::new(*prec, NEMOCHONK_RELU2_TANH_CLAMP);
            let mut seq_m1_all = vec![0.0f32; m_batch * dl];
            for t in 0..m_batch {
                let _ = disp
                    .dispatch_m1(
                        &arena,
                        0,
                        &z_batch[t * dl..(t + 1) * dl],
                        &sel_vecs[t],
                        &mut seq_m1_all[t * dl..(t + 1) * dl],
                        false,
                        &mut scratch,
                        None,
                    )
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, (20 + m_batch) as u64, "seq m1", e)
                    })?;
            }

            let mut out_grp_ser = vec![0.0f32; m_batch * dl];
            let mut out_grp_par = vec![0.0f32; m_batch * dl];
            let mut out_pt_par = vec![0.0f32; m_batch * dl];
            let st_ser = disp
                .dispatch_batch_grouped(
                    &arena,
                    0,
                    &z_batch,
                    m_batch,
                    &flat_routes,
                    &mut out_grp_ser,
                    false,
                    &mut batch_scratch,
                    None,
                )
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, (40 + m_batch) as u64, "grouped ser", e)
                })?;
            let unique_seen = batch_scratch.last_unique_experts();
            let st_par = disp
                .dispatch_batch_grouped(
                    &arena_par_slices,
                    0,
                    &z_batch,
                    m_batch,
                    &flat_routes,
                    &mut out_grp_par,
                    false,
                    &mut batch_scratch,
                    Some(pool),
                )
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, (60 + m_batch) as u64, "grouped par", e)
                })?;
            let _ = disp
                .dispatch_batch_per_token_grouped(
                    &arena_par_exps,
                    0,
                    &z_batch,
                    m_batch,
                    &sel_slices,
                    &mut out_pt_par,
                    false,
                    &mut batch_scratch,
                    Some(pool),
                )
                .map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        (80 + m_batch) as u64,
                        "per_token_grouped par",
                        e,
                    )
                })?;

            let gser64: Vec<f64> = out_grp_ser.iter().map(|&v| v as f64).collect();
            let err_oracle = rel_l2_f64(&gser64, exp_ref);
            let ser_vs_m1_exact = out_grp_ser
                .iter()
                .zip(seq_m1_all.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let par_vs_ser_exact = out_grp_par
                .iter()
                .zip(out_grp_ser.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let pt_vs_ser_exact = out_pt_par
                .iter()
                .zip(out_grp_ser.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            check_invariant(
                SUITE,
                scenario,
                seed,
                (100 + m_batch * 4 + pi) as u64,
                err_oracle <= 1e-4
                    && ser_vs_m1_exact
                    && par_vs_ser_exact
                    && pt_vs_ser_exact
                    && unique_seen == unique_eids.len()
                    && st_ser.experts_evaluated == m_batch * top_k
                    && st_par.wdown_stats.skipped_cols > 0
                    && st_par.wdown_stats.bytes_read < st_par.wdown_stats.dense_bytes,
                "grouped batched CPU MoE (M=2..16) matches pure-f64 oracle (rel_l2 <= 1e-4), is bit-exact vs sequential M=1 & parallel, and skips zero W_down columns",
                || {
                    format!(
                        "m={m_batch} prec={prec:?} err={err_oracle:.3e} m1_eq={ser_vs_m1_exact} par_eq={par_vs_ser_exact} pt_eq={pt_vs_ser_exact} uniq={unique_seen}/{} skip={}",
                        unique_eids.len(),
                        st_par.wdown_stats.skipped_cols
                    )
                },
            )?;

            let guard_m1 = disp
                .spawn_async_m1(&mut async_runner, &arena, Some(pool), 0, &z_batch[0..dl], &sel_vecs[0])
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, (200 + m_batch) as u64, "spawn_async_m1", e)
                })?;
            let mut fg_accum = 0.0f32;
            for &v in &z_batch {
                fg_accum += v * 0.25;
            }
            let mut out_async_m1 = vec![0.0f32; dl];
            let st_am1 = disp
                .join_async_m1(guard_m1, &mut out_async_m1, false)
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, (220 + m_batch) as u64, "join_async_m1", e)
                })?;
            let am1_bit_exact = out_async_m1
                .iter()
                .zip(seq_m1_all[0..dl].iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());

            let guard_bg = disp
                .spawn_async_batch_grouped(
                    &mut async_runner,
                    &arena_par_slices,
                    Some(pool),
                    0,
                    &z_batch,
                    m_batch,
                    &flat_routes,
                )
                .map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        (240 + m_batch) as u64,
                        "spawn_async_batch_grouped",
                        e,
                    )
                })?;
            let mut out_async_bg = vec![0.0f32; m_batch * dl];
            let st_abg = disp
                .join_async_batch_grouped(guard_bg, &mut out_async_bg, false)
                .map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        (260 + m_batch) as u64,
                        "join_async_batch_grouped",
                        e,
                    )
                })?;
            let abg_bit_exact = out_async_bg
                .iter()
                .zip(out_grp_ser.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());

            let mut out_async_acc = vec![0.5f32; dl];
            let guard_acc = disp
                .spawn_async_m1(&mut async_runner, &arena, Some(pool), 0, &z_batch[0..dl], &sel_vecs[0])
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, (280 + m_batch) as u64, "spawn_async_m1 acc", e)
                })?;
            let _ = disp
                .join_async_m1(guard_acc, &mut out_async_acc, true)
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, (290 + m_batch) as u64, "join_async_m1 acc", e)
                })?;
            let acc_ok = out_async_acc
                .iter()
                .zip(seq_m1_all[0..dl].iter())
                .all(|(&a, &b)| (a - (b + 0.5)).abs() <= 1e-6 * (1.0 + b.abs()));

            check_invariant(
                SUITE,
                scenario,
                seed,
                (300 + m_batch * 4 + pi) as u64,
                am1_bit_exact
                    && abg_bit_exact
                    && acc_ok
                    && fg_accum.is_finite()
                    && !async_runner.is_in_flight()
                    && st_am1.experts_evaluated == top_k
                    && st_abg.experts_evaluated == m_batch * top_k,
                "async Shortcut Latent MoE overlap (M=1 & grouped batch M=2..16) is 100% bit-exact vs synchronous execution",
                || {
                    format!(
                        "m={m_batch} prec={prec:?} am1={am1_bit_exact} abg={abg_bit_exact} acc={acc_ok}"
                    )
                },
            )?;
            checks += 2;
        }
    }

    let cm_view = arena
        .get_expert(0, 0)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 400, "get_expert(0,0)", "missing"))?
        .w_down_col;
    let bm = 12usize;
    let mut h_rows = vec![0.0f32; bm * fe];
    let mut h_rows_f64 = vec![0.0f64; bm * fe];
    for t in 0..bm {
        for c in 0..fe {
            let v = if (c + t) % 5 == 0 {
                0.2 + rng.next_f32() * 3.0
            } else {
                -0.4
            };
            h_rows[t * fe + c] = v;
            h_rows_f64[t * fe + c] =
                oracle_relu2_tanh_clamp_f64(v as f64, NEMOCHONK_RELU2_TANH_CLAMP as f64);
        }
    }
    let _ = relu2_tanh_clamp_inplace(&mut h_rows, NEMOCHONK_RELU2_TANH_CLAMP);
    let stride = dl + 4;
    let mut bm_out = vec![0.0f32; bm * stride];
    let bm_st = cm_view
        .sparse_matmul_into_batch(&h_rows, bm, &mut bm_out, stride)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 401, "sparse_matmul_into_batch", e))?;
    let mut max_bm_err = 0.0f64;
    for t in 0..bm {
        let exp_y = oracle_matvec_mxfp4_f64(&raw_dns[0], dl, fe, &h_rows_f64[t * fe..(t + 1) * fe]);
        let got_y: Vec<f64> = bm_out[t * stride..t * stride + dl]
            .iter()
            .map(|&v| v as f64)
            .collect();
        let err = rel_l2_f64(&got_y, &exp_y);
        if err > max_bm_err {
            max_bm_err = err;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        402,
        max_bm_err <= 1e-5 && bm_st.skipped_cols > 0 && bm_st.bytes_read < bm_st.dense_bytes,
        "ColMajorMxfp4View::sparse_matmul_into_batch (M=12 strided) matches dense pure-f64 oracle with active zero-skip",
        || format!("max_err={max_bm_err:.3e} st={bm_st:?}"),
    )?;
    checks += 1;

    let par_bf16_rows = 77usize;
    let par_bf16_cols = 96usize;
    let par_bf16_raw = make_trunk_matrix(&mut rng, GgmlType::BF16, par_bf16_rows, par_bf16_cols, 1.4);
    let mut par_bf16_f32 = vec![0.0f32; par_bf16_rows * par_bf16_cols];
    dequantize_row_bf16(&par_bf16_raw, &mut par_bf16_f32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 410, "par bf16 dequant", e))?;
    let mut par_q8_ref = vec![0u8; par_bf16_rows * (par_bf16_cols / ORACLE_Q8_0_BLOCK_ELEMS) * ORACLE_Q8_0_BLOCK_BYTES];
    quantize_row_q8_0(&par_bf16_f32, &mut par_q8_ref)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 411, "par bf16 ref", e))?;
    let mut par_q8_sc = vec![0u8; par_q8_ref.len()];
    quantize_bf16_to_q8_0_row_scalar(&par_bf16_raw, &mut par_q8_sc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 412, "par bf16 scalar", e))?;
    let mut par_q8_out = vec![0u8; par_q8_ref.len()];
    quantize_bf16_to_q8_0_parallel(&par_bf16_raw, par_bf16_rows, par_bf16_cols, &mut par_q8_out, Some(pool))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 413, "quantize_bf16_to_q8_0_parallel", e))?;
    let par_q8_vec =
        quantize_bf16_matrix_to_q8_0_parallel(&par_bf16_raw, par_bf16_rows, par_bf16_cols, Some(pool))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 414, "quantize_bf16_matrix_to_q8_0_parallel", e))?;
    let par_bf16_f64 = oracle_dequant_row_f64(GgmlType::BF16, &par_bf16_raw, par_bf16_rows * par_bf16_cols);
    let par_q8_f64 = oracle_dequant_row_f64(GgmlType::Q8_0, &par_q8_out, par_bf16_rows * par_bf16_cols);
    let par_q8_err = rel_l2_f64(&par_q8_f64, &par_bf16_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        415,
        par_q8_out == par_q8_ref
            && par_q8_vec == par_q8_ref
            && par_q8_out == par_q8_sc
            && par_q8_err <= 1.5e-2,
        "quantize_bf16_to_q8_0_parallel (rows=77 across PinnedWorkerPool) is byte-exact vs scalar quantize_row_q8_0 and within pure-f64 tolerance",
        || format!("rel_l2={par_q8_err:.3e}"),
    )?;

    let ur_rows = 77usize;
    let ur_cols = 96usize;
    let ur_raw = make_mxfp4_exps(&mut rng, 1, ur_rows, ur_cols, 121, 5);
    let ur_r4 = Mxfp4R4Matrix::from_row_major(&ur_raw, ur_rows, ur_cols)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 416, "ur_r4", e))?;
    let mut ur_seq = vec![0u8; ur_raw.len()];
    let mut ur_par = vec![0u8; ur_raw.len()];
    unrepack_mxfp4_from_r4_into(&ur_r4.blocks, ur_rows, ur_cols, &mut ur_seq)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 417, "unrepack_mxfp4_from_r4_into", e))?;
    unrepack_mxfp4_from_r4_parallel(&ur_r4.blocks, ur_rows, ur_cols, &mut ur_par, Some(pool))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 418, "unrepack_mxfp4_from_r4_parallel", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        419,
        ur_seq == ur_raw && ur_par == ur_seq,
        "unrepack_mxfp4_from_r4_parallel (rows=77, n_groups=20 >= RG_CHUNK) is byte-exact vs sequential and original MXFP4",
        || format!("rows={ur_rows} cols={ur_cols}"),
    )?;

    for (ui, &wd_out) in [77usize, 96usize].iter().enumerate() {
        let wd_inter = 96usize;
        let wd_raw = make_mxfp4_exps(&mut rng, 1, wd_out, wd_inter, 120, 5);
        let wd_cm = ColMajorMxfp4WDown::from_row_major(&wd_raw, wd_out, wd_inter)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 420 + ui as u64, "wd_cm", e))?;
        let mut wd_seq = vec![0u8; wd_raw.len()];
        let mut wd_par = vec![0u8; wd_raw.len()];
        unrepack_col_major_mxfp4_wdown_into(&wd_cm.data, wd_out, wd_inter, &mut wd_seq)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 422 + ui as u64, "wd unrepack seq", e))?;
        unrepack_col_major_mxfp4_wdown_parallel(
            &wd_cm.data,
            wd_out,
            wd_inter,
            &mut wd_par,
            Some(pool),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 424 + ui as u64, "wd unrepack par", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            426 + ui as u64,
            wd_seq == wd_raw && wd_par == wd_seq,
            "unrepack_col_major_mxfp4_wdown_parallel (out_dim=77/96 across PinnedWorkerPool) is byte-exact vs sequential and original MXFP4",
            || format!("out_dim={wd_out} inter_dim={wd_inter}"),
        )?;
    }
    checks += 3;

    let mut half_arena = NemochonkCpuArena::new_indexed(cap, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 430, "half_arena", e))?;
    for eid in (0..n_exp).step_by(2) {
        half_arena
            .insert_expert_mxfp4(0, eid, dl, fe, &raw_ups[eid], &raw_dns[eid])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 431, "half_arena insert", e))?;
    }
    let mut dax_store = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 0,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: all_up_raw.clone(),
            all_down_raw: all_down_raw.clone(),
        }],
        default_dax_throttle_config(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 432, "OptaneDaxDirectStore::from_raw_layers", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        433,
        dax_store.expert_count() == n_exp
            && dax_store.zone_b_spill_bytes() == 0
            && dax_store.dax_throttle().config().max_read_mb_per_s == OPTANE_DAX_MAX_READ_MB_PER_S
            && !dax_store.is_thermal_halted(),
        "OptaneDaxDirectStore enforces 11.0 GB/s default cap, 0 Zone-B spill, and exact expert count",
        || format!("experts={} cap={}", dax_store.expert_count(), dax_store.dax_throttle().config().max_read_mb_per_s),
    )?;

    let z_cold: Vec<f32> = (0..dl).map(|_| rng.signed_f32(1.2)).collect();
    let mut z_cold_q8 = vec![BlockQ8_1::default(); dl / QK8_1];
    quantize_row_q8_1(&z_cold, &mut z_cold_q8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 434, "z_cold_q8", e))?;
    let arena_e1 = arena
        .get_expert(0, 1)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 435, "arena_e1", "missing"))?;
    let cold_e1 = dax_store
        .get_expert(0, 1)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 436, "cold_e1", "missing"))?;
    for (pi, &prec) in [
        CpuMoePrecision::ExactF32,
        CpuMoePrecision::FastQ8_1,
        CpuMoePrecision::FastQ8_1Mid,
    ]
    .iter()
    .enumerate()
    {
        let mut inter_a = vec![0.0f32; fe];
        let mut out_a = vec![0.0f32; dl];
        let mut inter_c = vec![0.0f32; fe];
        let mut out_c = vec![0.0f32; dl];
        let st_a = eval_routed_expert_m1(
            arena_e1,
            &z_cold,
            &z_cold_q8,
            prec,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut inter_a,
            &mut out_a,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 440 + pi as u64, "eval_routed_expert_m1", e))?;
        let (st_c, raw_dn_b) = eval_cold_dax_expert_m1(
            cold_e1,
            &z_cold,
            &z_cold_q8,
            prec,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut inter_c,
            &mut out_c,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 445 + pi as u64, "eval_cold_dax_expert_m1", e))?;

        let m_c = 5usize;
        let z_cb: Vec<f32> = (0..m_c * dl).map(|_| rng.signed_f32(1.1)).collect();
        let mut z_cb_q8 = vec![BlockQ8_1::default(); m_c * (dl / QK8_1)];
        for t in 0..m_c {
            quantize_row_q8_1(
                &z_cb[t * dl..(t + 1) * dl],
                &mut z_cb_q8[t * (dl / QK8_1)..(t + 1) * (dl / QK8_1)],
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 449, "z_cb_q8", e))?;
        }
        let mut ib_a = vec![0.0f32; m_c * fe];
        let mut ob_a = vec![0.0f32; m_c * dl];
        let mut ib_c = vec![0.0f32; m_c * fe];
        let mut ob_c = vec![0.0f32; m_c * dl];
        let stb_a = eval_routed_expert_batch(
            arena_e1,
            &z_cb,
            &z_cb_q8,
            m_c,
            prec,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut ib_a,
            &mut ob_a,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 450 + pi as u64, "eval_routed_expert_batch", e))?;
        let (stb_c, raw_dnb_b) = eval_cold_dax_expert_batch(
            cold_e1,
            &z_cb,
            &z_cb_q8,
            m_c,
            prec,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut ib_c,
            &mut ob_c,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 455 + pi as u64, "eval_cold_dax_expert_batch", e))?;

        let m1_eq = out_c.iter().zip(out_a.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
        let mb_eq = ob_c.iter().zip(ob_a.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            460 + pi as u64,
            m1_eq && mb_eq && st_c == st_a && stb_c == stb_a && (raw_dn_b > 0 || st_c.active_cols == 0) && (raw_dnb_b > 0 || stb_c.active_cols == 0),
            "eval_cold_dax_expert_m1 & eval_cold_dax_expert_batch match ZoneAR4 bit-exact across ExactF32/FastQ8_1/FastQ8_1Mid",
            || format!("prec={prec:?} m1_eq={m1_eq} mb_eq={mb_eq}"),
        )?;
    }
    checks += 2;

    let m_strag = 72usize;
    let mut z_strag = Vec::with_capacity(m_strag * dl);
    let mut strag_routes = Vec::with_capacity(m_strag * 4);
    let mut strag_per_tok: Vec<Vec<(usize, f32)>> = Vec::with_capacity(m_strag);
    let mut unique_strag: BTreeSet<usize> = BTreeSet::new();
    let mut exp_even_routes = 0usize;
    let mut exp_odd_routes = 0usize;
    for t in 0..m_strag {
        for _ in 0..dl {
            z_strag.push(rng.signed_f32(1.1));
        }
        let eids = [0usize, 1 + (t % 5), 6 + (t % 3), 15];
        let mut tok_sel = Vec::with_capacity(4);
        for (slot_idx, &eid) in eids.iter().enumerate() {
            let wt = 0.15 + 0.3 * rng.next_f32();
            unique_strag.insert(eid);
            if eid % 2 == 0 {
                exp_even_routes += 1;
            } else {
                exp_odd_routes += 1;
            }
            tok_sel.push((eid, wt));
            strag_routes.push(BatchExpertRoute {
                token_idx: t,
                slot_idx,
                expert_id: eid,
                weight: wt,
            });
        }
        strag_per_tok.push(tok_sel);
    }

    let mut strag_oracle_ex = vec![0.0f64; m_strag * dl];
    for t in 0..m_strag {
        let zt_f64: Vec<f64> = z_strag[t * dl..(t + 1) * dl].iter().map(|&v| v as f64).collect();
        for &(eid, wt) in &strag_per_tok[t] {
            let up = oracle_matvec_mxfp4_f64(&raw_ups[eid], fe, dl, &zt_f64);
            let act: Vec<f64> = up
                .into_iter()
                .map(|u| oracle_relu2_tanh_clamp_f64(u, NEMOCHONK_RELU2_TANH_CLAMP as f64))
                .collect();
            let dn = oracle_matvec_mxfp4_f64(&raw_dns[eid], dl, fe, &act);
            for i in 0..dl {
                strag_oracle_ex[t * dl + i] += (wt as f64) * dn[i];
            }
        }
    }

    for (pi, &prec) in [CpuMoePrecision::ExactF32, CpuMoePrecision::FastQ8_1]
        .iter()
        .enumerate()
    {
        let disp = NemochonkCpuMoeDispatcher::new(prec, NEMOCHONK_RELU2_TANH_CLAMP);
        let mut y_strag_seq_m1 = vec![0.0f32; m_strag * dl];
        for t in 0..m_strag {
            let _ = disp
                .dispatch_m1(
                    &arena,
                    0,
                    &z_strag[t * dl..(t + 1) * dl],
                    &strag_per_tok[t],
                    &mut y_strag_seq_m1[t * dl..(t + 1) * dl],
                    false,
                    &mut scratch,
                    None,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 470, "strag seq m1", e))?;
        }
        let mut y_strag_ser = vec![0.0f32; m_strag * dl];
        let mut y_strag_par = vec![0.0f32; m_strag * dl];
        let st_strag_ser = disp
            .dispatch_batch_grouped(
                &arena,
                0,
                &z_strag,
                m_strag,
                &strag_routes,
                &mut y_strag_ser,
                false,
                &mut batch_scratch,
                None,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 471, "strag ser", e))?;
        let st_strag_par = disp
            .dispatch_batch_grouped(
                &arena,
                0,
                &z_strag,
                m_strag,
                &strag_routes,
                &mut y_strag_par,
                false,
                &mut batch_scratch,
                Some(pool),
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 472, "strag par", e))?;
        let uniq_after_split = batch_scratch.last_unique_experts();

        let hits_before = dax_store.total_optane_hits();
        let bytes_before = dax_store.total_optane_bytes_read();
        let mut y_strag_tiered = vec![0.0f32; m_strag * dl];
        let st_strag_tiered = disp
            .dispatch_batch_grouped_tiered(
                Some(&half_arena),
                Some(&dax_store),
                0,
                &z_strag,
                m_strag,
                &strag_routes,
                &mut y_strag_tiered,
                false,
                &mut batch_scratch,
                Some(pool),
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 473, "strag tiered", e))?;

        let g_tiered_bg = disp
            .spawn_async_batch_grouped_tiered(
                &mut async_runner,
                Some(&half_arena),
                Some(&dax_store),
                Some(pool),
                0,
                &z_strag,
                m_strag,
                &strag_routes,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 474, "async tiered bg", e))?;
        let mut y_strag_async_tiered = vec![0.0f32; m_strag * dl];
        let st_async_tiered = disp
            .join_async_batch_grouped(g_tiered_bg, &mut y_strag_async_tiered, false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 475, "join async tiered bg", e))?;

        let mut y_m1_tiered = vec![0.0f32; dl];
        let st_m1_tiered = disp
            .dispatch_m1_tiered(
                Some(&half_arena),
                Some(&dax_store),
                0,
                &z_strag[0..dl],
                &strag_per_tok[0],
                &mut y_m1_tiered,
                false,
                &mut scratch,
                Some(pool),
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 476, "dispatch_m1_tiered", e))?;

        let mut y_m1_cold_only = vec![0.0f32; dl];
        let st_m1_cold_only = disp
            .dispatch_m1_tiered(
                None,
                Some(&dax_store),
                0,
                &z_strag[0..dl],
                &strag_per_tok[0],
                &mut y_m1_cold_only,
                false,
                &mut scratch,
                Some(pool),
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 477, "dispatch_m1_tiered cold only", e))?;

        let g_m1_tiered = disp
            .spawn_async_m1_tiered(
                &mut async_runner,
                Some(&half_arena),
                Some(&dax_store),
                Some(pool),
                0,
                &z_strag[0..dl],
                &strag_per_tok[0],
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 478, "spawn_async_m1_tiered", e))?;
        let mut y_m1_async_tiered = vec![0.0f32; dl];
        let _ = disp
            .join_async_m1(g_m1_tiered, &mut y_m1_async_tiered, false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 479, "join_async_m1 tiered", e))?;

        let hits_delta = dax_store.total_optane_hits() - hits_before;
        let bytes_delta = dax_store.total_optane_bytes_read() - bytes_before;
        let oracle_ok = if prec == CpuMoePrecision::ExactF32 {
            let tiered64: Vec<f64> = y_strag_tiered.iter().map(|&v| v as f64).collect();
            rel_l2_f64(&tiered64, &strag_oracle_ex) <= 1e-4
        } else {
            true
        };
        let all_exact = y_strag_par
            .iter()
            .zip(y_strag_ser.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && y_strag_ser
                .iter()
                .zip(y_strag_seq_m1.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && y_strag_tiered
                .iter()
                .zip(y_strag_ser.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && y_strag_async_tiered
                .iter()
                .zip(y_strag_ser.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && y_m1_tiered
                .iter()
                .zip(y_strag_seq_m1[0..dl].iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && y_m1_cold_only
                .iter()
                .zip(y_strag_seq_m1[0..dl].iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && y_m1_async_tiered
                .iter()
                .zip(y_strag_seq_m1[0..dl].iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        let telemetry_ok = st_strag_ser.zone_a_experts == strag_routes.len()
            && st_strag_par.zone_a_experts == strag_routes.len()
            && st_strag_par.optane_hits == 0
            && st_strag_par.optane_bytes_read == 0
            && st_strag_par.wup_bytes_read > 0
            && st_strag_par.zone_a_bytes_read == st_strag_par.wup_bytes_read + st_strag_par.wdown_stats.bytes_read
            && st_strag_par.total_weight_bytes_read() == st_strag_par.zone_a_bytes_read
            && st_strag_tiered.zone_a_experts == exp_even_routes
            && st_strag_tiered.optane_hits == exp_odd_routes
            && st_strag_tiered.zone_a_bytes_read > 0
            && st_strag_tiered.optane_bytes_read > 0
            && st_strag_tiered.total_weight_bytes_read()
                == st_strag_tiered.zone_a_bytes_read + st_strag_tiered.optane_bytes_read
            && st_async_tiered.optane_hits == exp_odd_routes
            && st_m1_tiered.zone_a_experts == 2
            && st_m1_tiered.optane_hits == 2
            && st_m1_cold_only.zone_a_experts == 0
            && st_m1_cold_only.optane_hits == 4
            && hits_delta
                == (st_strag_tiered.optane_hits
                    + st_async_tiered.optane_hits
                    + st_m1_tiered.optane_hits
                    + st_m1_cold_only.optane_hits
                    + 2) as u64
            && bytes_delta > 0;
        check_invariant(
            SUITE,
            scenario,
            seed,
            480 + pi as u64,
            all_exact
                && oracle_ok
                && uniq_after_split == unique_strag.len()
                && telemetry_ok,
            "M=72 straggler-split grouped MoE & mixed 3-tier Zone-A/Optane-DAX (sync + async) match ZoneAR4 bit-exact with honest byte telemetry",
            || {
                format!(
                    "prec={prec:?} exact={all_exact} oracle={oracle_ok} uniq={uniq_after_split}/{} telem={telemetry_ok}",
                    unique_strag.len()
                )
            },
        )?;
        checks += 2;
    }

    let halt_dec = dax_store.observe_epoch(50_000_000, 25, 77, true);
    let disp_ex = NemochonkCpuMoeDispatcher::new(CpuMoePrecision::ExactF32, NEMOCHONK_RELU2_TANH_CLAMP);
    let mut y_halt_cold = vec![0.0f32; dl];
    let cold_refused_m1 = disp_ex
        .dispatch_m1_tiered(
            Some(&half_arena),
            Some(&dax_store),
            0,
            &z_strag[0..dl],
            &[(0, 0.5), (1, 0.5)],
            &mut y_halt_cold,
            false,
            &mut scratch,
            Some(pool),
        )
        .is_err();
    let mut y_halt_za = vec![0.0f32; dl];
    let za_only_st = disp_ex
        .dispatch_m1_tiered(
            Some(&half_arena),
            Some(&dax_store),
            0,
            &z_strag[0..dl],
            &[(0, 0.6), (2, 0.4)],
            &mut y_halt_za,
            false,
            &mut scratch,
            Some(pool),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 490, "za_only under ThermalHalt", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        491,
        halt_dec.mode == DaxThrottleMode::ThermalHalt
            && dax_store.is_thermal_halted()
            && dax_store.get_expert_checked(0, 1).is_err()
            && cold_refused_m1
            && za_only_st.zone_a_experts == 2
            && za_only_st.optane_hits == 0,
        "OptaneDaxDirectStore ThermalHalt (>= 77 C) refuses cold reads while Zone-A experts continue serving cleanly",
        || format!("dec={halt_dec:?} refused={cold_refused_m1} za_st={za_only_st:?}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn oracle_trajectory_is_well_conditioned(
    oracle: &OracleNemoChonkModelF64,
    start_tok: usize,
) -> bool {
    let mut st = oracle.new_state();
    let mut cur_tok = start_tok;
    let mut last_h = Vec::new();
    for _ in 0..7usize {
        let out = oracle.forward_token(&mut st, cur_tok);
        if out.top1_margin < 2e-3 || out.min_idx_margin < 2e-3 {
            return false;
        }
        if out
            .layer_routes
            .iter()
            .any(|(_, d)| d.boundary_margin < 2e-3)
        {
            return false;
        }
        cur_tok = out.greedy_tok;
        last_h = out.h_final;
    }
    let Ok(drafts) = oracle.draft_mtp_depth(&mut st, cur_tok, &last_h, 3) else {
        return false;
    };
    for d in &drafts {
        if d.top1_margin < 2e-3 || d.idx_margin < 2e-3 || d.route.boundary_margin < 2e-3 {
            return false;
        }
    }
    true
}

fn run_synth_gguf_e2e_diff(
    seed: u64,
    variant: SynthNemoChonkVariant,
    pool: &PinnedWorkerPool,
) -> Result<u64, SimFailure> {
    let scenario = match variant {
        SynthNemoChonkVariant::MiniNano => "nemochonk_synth_mini_nano_e2e_diff",
        SynthNemoChonkVariant::MiniFlash => "nemochonk_synth_mini_flash_e2e_diff",
    };

    let tmp = TempFileGuard::new(variant.tag(), seed, "gguf");
    let mut chosen: Option<(GgufModel, NemoChonkConfig, NemoChonkTensorMap, OracleNemoChonkModelF64)> =
        None;
    let start_tok = (seed as usize) % 32;

    for attempt in 0..16u64 {
        let sub_seed = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let gguf_bytes = build_synth_nemochonk_gguf_bytes(sub_seed, variant);
        std::fs::write(tmp.path(), &gguf_bytes).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 0, "write synth GGUF", e.to_string())
        })?;
        let gm = GgufModel::open(tmp.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 1, "GgufModel::open", e.to_string())
        })?;
        let cfg = NemoChonkConfig::from_gguf(&gm).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                2,
                "NemoChonkConfig::from_gguf",
                e.to_string(),
            )
        })?;
        let tmap = NemoChonkTensorMap::from_gguf(&gm, &cfg).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                3,
                "NemoChonkTensorMap::from_gguf",
                e.to_string(),
            )
        })?;
        let oracle = OracleNemoChonkModelF64::from_gguf(&gm, &cfg).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                4,
                "OracleNemoChonkModelF64::from_gguf",
                e,
            )
        })?;
        if oracle_trajectory_is_well_conditioned(&oracle, start_tok) || attempt == 15 {
            chosen = Some((gm, cfg, tmap, oracle));
            break;
        }
    }

    let (gm, cfg, tmap, oracle) = chosen.ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 5, "synth fixture selection", "missing fixture")
    })?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        cfg.block_count() == 5
            && cfg.n_layer == 4
            && cfg.n_layer_nextn == 1
            && cfg.n_gdp_layers() == 3
            && cfg.n_mqa_dsa_layers() == 1
            && cfg.n_dense_layers() == 1
            && cfg.n_ffn_none_layers() == 1
            && cfg.n_trunk_moe_layers() == 2
            && cfg.n_total_moe_layers() == 3
            && cfg.router_bias_space == variant.router_bias_space()
            && cfg.ssm_decay_min == variant.decay_min()
            && cfg.mtp_has_shortcut == variant.mtp_has_shortcut()
            && tmap.total_tensor_count == variant.expected_tensor_count(),
        "synthetic GGUF matches exact #9 schema, block types, bias space, decay_min, and tensor count",
        || format!("cfg={cfg:?} total_tensors={}", tmap.total_tensor_count),
    )?;

    let cpu_model = NemoChonkCpuModel::from_gguf(&gm, &cfg, &tmap).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 7, "NemoChonkCpuModel::from_gguf", e)
    })?;
    let cpu_model_par = NemoChonkCpuModel::from_gguf_with_pool(&gm, &cfg, &tmap, false, Some(pool))
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "NemoChonkCpuModel::from_gguf_with_pool", e)
        })?;
    let arenas_bit_exact = match (&cpu_model.arena, &cpu_model_par.arena) {
        (Some(a0), Some(a1)) => {
            let mut ok = a0.used_bytes() == a1.used_bytes() && a0.expert_count() == a1.expert_count();
            for il in 0..cfg.block_count() {
                if cfg.is_moe_layer(il) {
                    for eid in 0..cfg.n_expert {
                        match (a0.get_expert(il, eid), a1.get_expert(il, eid)) {
                            (Some(v0), Some(v1)) => {
                                if v0.w_up_r4 != v1.w_up_r4 || v0.w_down_col.data != v1.w_down_col.data {
                                    ok = false;
                                }
                            }
                            _ => ok = false,
                        }
                    }
                }
            }
            ok
        }
        _ => false,
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        arenas_bit_exact,
        "NemoChonkCpuModel::from_gguf_with_pool parallel GGUF repack matches sequential from_gguf bit-exact",
        || "parallel GGUF arena diverged from sequential".to_string(),
    )?;
    let mut profiler = NemochonkExpertProfiler::new(&cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "NemochonkExpertProfiler::new", e))?;

    let mut prod_st = NemoChonkState::new(&cfg, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "NemoChonkState::new", e))?;
    let mut par_st = NemoChonkState::new(&cfg, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "NemoChonkState::new par", e))?;
    let mut q8_st = NemoChonkState::new(&cfg, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "NemoChonkState::new q8", e))?;
    let mut ref_st = oracle.new_state();

    let mut cur_tok = start_tok;
    let mut checks = 1u64;
    let mut pos0_logits = Vec::new();
    let mut last_prod_h = Vec::new();
    let mut last_ref_h = Vec::new();

    for pos in 0..7usize {
        if pos == 3 {
            let pre_snap = prod_st.clone();
            let mut spec_cp = prod_st.begin_speculation().map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 100, "begin_speculation", e)
            })?;
            let spec0 = forward_token_cpu(&cpu_model, &mut prod_st, cur_tok as u32)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "spec tok0", e))?;
            let _ = forward_token_cpu(&cpu_model, &mut prod_st, ((cur_tok + 1) % 32) as u32)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 102, "spec tok1", e))?;
            let _ = forward_mtp_step_cpu(&cpu_model, &mut prod_st, cur_tok as u32, &spec0.h_final)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 103, "spec mtp0", e))?;
            prod_st.rollback_speculation(&mut spec_cp).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 104, "rollback_speculation", e)
            })?;
            let caches_exact = prod_st
                .mqa_caches
                .iter()
                .zip(pre_snap.mqa_caches.iter())
                .all(|(a, b)| {
                    let ks = a.k_stride();
                    let vs = a.v_stride();
                    let id = a.indexer_head_dim;
                    a.seq_len == b.seq_len
                        && a.k_cache[..a.seq_len * ks] == b.k_cache[..b.seq_len * ks]
                        && a.v_cache[..a.seq_len * vs] == b.v_cache[..b.seq_len * vs]
                        && a.idx_k_cache[..a.seq_len * id] == b.idx_k_cache[..b.seq_len * id]
                });
            let mtp_cache_exact = match (&prod_st.mtp_cache, &pre_snap.mtp_cache) {
                (Some(a), Some(b)) => {
                    let ks = a.k_stride();
                    let vs = a.v_stride();
                    let id = a.indexer_head_dim;
                    a.seq_len == b.seq_len
                        && a.k_cache[..a.seq_len * ks] == b.k_cache[..b.seq_len * ks]
                        && a.v_cache[..a.seq_len * vs] == b.v_cache[..b.seq_len * vs]
                        && a.idx_k_cache[..a.seq_len * id] == b.idx_k_cache[..b.seq_len * id]
                }
                (None, None) => true,
                _ => false,
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                105,
                spec_cp.phase == CheckpointPhase::RolledBack
                    && prod_st.spec_mode == StateSpecMode::Normal
                    && prod_st.seq_len == pre_snap.seq_len
                    && prod_st.mtp_seq_len == pre_snap.mtp_seq_len
                    && prod_st.gdp_states == pre_snap.gdp_states
                    && caches_exact
                    && mtp_cache_exact,
                "rollback_speculation restores GDP recurrent/conv1d state and trunk/MTP KV+idxK prefixes bit-exact",
                || format!("seq={}/{} mtp={}/{} caches={caches_exact} mtp_c={mtp_cache_exact}", prod_st.seq_len, pre_snap.seq_len, prod_st.mtp_seq_len, pre_snap.mtp_seq_len),
            )?;
            let replay0 = forward_token_cpu(&cpu_model, &mut prod_st, cur_tok as u32)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 106, "replay after rollback", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                107,
                replay0
                    .logits
                    .iter()
                    .zip(spec0.logits.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                    && replay0
                        .h_final
                        .iter()
                        .zip(spec0.h_final.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "GDP + MQA/DSA + MTP rollback and replay produces bit-exact logits and h_final",
                || "rollback replay diverged from pre-rollback step-3 forward".to_string(),
            )?;
            let par_out = forward_token_cpu_with_opts(
                &cpu_model,
                &mut par_st,
                cur_tok as u32,
                CpuMoePrecision::ExactF32,
                Some(pool),
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 108, "par pos3", e))?;
            let ref_out = oracle.forward_token(&mut ref_st, cur_tok);
            verify_step_parity(
                scenario,
                seed,
                pos,
                &replay0.logits,
                &replay0.h_final,
                &par_out.logits,
                &replay0.moe_traces,
                &replay0.total_wdown_stats,
                &ref_out,
                cfg.indexer_top_k,
            )?;
            last_prod_h = replay0.h_final;
            last_ref_h = ref_out.h_final;
            cur_tok = ref_out.greedy_tok;
            checks += 3;
            continue;
        }

        let prod_out = forward_token_cpu(&cpu_model, &mut prod_st, cur_tok as u32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + pos as u64, "forward_token_cpu", e))?;
        record_forward_output_into_profiler(&prod_out, &mut profiler).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 15 + pos as u64, "record_forward_output_into_profiler", e)
        })?;
        let par_out = forward_token_cpu_with_opts(
            &cpu_model_par,
            &mut par_st,
            cur_tok as u32,
            CpuMoePrecision::ExactF32,
            Some(pool),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + pos as u64, "forward_token_cpu par", e))?;
        let ref_out = oracle.forward_token(&mut ref_st, cur_tok);

        if pos == 0 {
            pos0_logits = prod_out.logits.clone();
            let q8_out = forward_token_cpu_with_opts(
                &cpu_model,
                &mut q8_st,
                cur_tok as u32,
                CpuMoePrecision::FastQ8_1,
                Some(pool),
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 29, "forward_token_cpu FastQ8_1", e))?;
            let q8_logits64: Vec<f64> = q8_out.logits.iter().map(|&v| v as f64).collect();
            let q8_err = rel_l2_f64(&q8_logits64, &ref_out.logits);
            let q8_ids0: Vec<usize> = q8_out.moe_traces[0].topk.iter().map(|&(id, _)| id).collect();
            check_invariant(
                SUITE,
                scenario,
                seed,
                29,
                q8_out.logits.iter().all(|v| v.is_finite())
                    && q8_err <= 1e-1
                    && q8_ids0 == ref_out.layer_routes[0].1.indices,
                "FastQ8_1 E2E step-0 matches exact top-10 routing and stays within Q8 activation budget",
                || format!("q8_err={q8_err:.3e} ids={q8_ids0:?}"),
            )?;
            checks += 1;
        }

        verify_step_parity(
            scenario,
            seed,
            pos,
            &prod_out.logits,
            &prod_out.h_final,
            &par_out.logits,
            &prod_out.moe_traces,
            &prod_out.total_wdown_stats,
            &ref_out,
            cfg.indexer_top_k,
        )?;
        last_prod_h = prod_out.h_final;
        last_ref_h = ref_out.h_final;
        cur_tok = ref_out.greedy_tok;
        checks += 1;
    }

    let oracle_drafts = oracle
        .draft_mtp_depth(&mut ref_st, cur_tok, &last_ref_h, 3)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 200, "oracle draft_mtp_depth", e))?;
    let mut prod_mtp_tok = cur_tok as u32;
    let mut prod_mtp_h = last_prod_h.clone();
    let mut mtp_logits_orig = Vec::with_capacity(3);

    for k in 0..3usize {
        let mtp_out = forward_mtp_step_cpu(&cpu_model, &mut prod_st, prod_mtp_tok, &prod_mtp_h)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 210 + k as u64, "forward_mtp_step_cpu", e))?;
        record_mtp_output_into_profiler(&mtp_out, &mut profiler).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 215 + k as u64, "record_mtp_output_into_profiler", e)
        })?;
        let mtp_par = forward_mtp_step_cpu_with_opts(
            &cpu_model_par,
            &mut par_st,
            prod_mtp_tok,
            &prod_mtp_h,
            CpuMoePrecision::ExactF32,
            Some(pool),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 220 + k as u64, "forward_mtp_step_cpu par", e))?;

        let got_l64: Vec<f64> = mtp_out.logits.iter().map(|&v| v as f64).collect();
        let par_l64: Vec<f64> = mtp_par.logits.iter().map(|&v| v as f64).collect();
        let got_h64: Vec<f64> = mtp_out.h_out.iter().map(|&v| v as f64).collect();
        let l_err = rel_l2_f64(&got_l64, &oracle_drafts[k].logits);
        let h_err = rel_l2_f64(&got_h64, &oracle_drafts[k].h_out);
        let par_err = rel_l2_f64(&par_l64, &got_l64);
        let got_top1 = argmax_f32(&mtp_out.logits);
        let got_ids: Vec<usize> = mtp_out.moe_trace.topk.iter().map(|&(id, _)| id).collect();
        let got_w: Vec<f64> = mtp_out.moe_trace.topk.iter().map(|&(_, w)| w as f64).collect();
        let w_err = rel_l2_f64(&got_w, &oracle_drafts[k].route.weights);

        check_invariant(
            SUITE,
            scenario,
            seed,
            230 + k as u64,
            l_err <= 1e-4
                && h_err <= 1e-4
                && par_err <= 1e-6
                && got_top1 == oracle_drafts[k].greedy_tok
                && got_ids == oracle_drafts[k].route.indices
                && w_err <= 1e-4
                && prod_st.mtp_seq_len == k + 1,
            "MTP depth-3 step matches independent pure-f64 oracle (rel_l2 <= 1e-4, exact top-1, exact top-10 routing)",
            || {
                format!(
                    "k={k} l_err={l_err:.3e} h_err={h_err:.3e} par_err={par_err:.3e} top1={got_top1}/{} ids={got_ids:?}/{:?} w_err={w_err:.3e}",
                    oracle_drafts[k].greedy_tok, oracle_drafts[k].route.indices
                )
            },
        )?;

        mtp_logits_orig.push(mtp_out.logits);
        prod_mtp_tok = got_top1 as u32;
        prod_mtp_h = mtp_out.h_out;
        checks += 1;
    }

    prod_st
        .rollback_mtp_only(0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 240, "rollback_mtp_only", e))?;
    let mut replay_tok = cur_tok as u32;
    let mut replay_h = last_prod_h;
    for k in 0..3usize {
        let rep = forward_mtp_step_cpu(&cpu_model, &mut prod_st, replay_tok, &replay_h)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 241 + k as u64, "mtp replay", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            245 + k as u64,
            rep.logits
                .iter()
                .zip(mtp_logits_orig[k].iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "rollback_mtp_only(0) + depth-3 replay produces bit-exact MTP logits",
            || format!("k={k} MTP replay diverged"),
        )?;
        replay_tok = argmax_f32(&rep.logits) as u32;
        replay_h = rep.h_out;
    }
    checks += 1;

    prod_st.reset();
    let reset0 = forward_token_cpu(&cpu_model, &mut prod_st, start_tok as u32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 250, "reset pos0", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        251,
        reset0
            .logits
            .iter()
            .zip(pos0_logits.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "NemoChonkState::reset + pos-0 replay produces bit-exact logits",
        || "reset pos-0 logits diverged".to_string(),
    )?;
    checks += 1;

    let prof_tmp = TempFileGuard::new(variant.tag(), seed ^ 0x5052_4F46, "bin");
    profiler
        .save(prof_tmp.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 253, "profiler.save", e))?;
    let prof_rt = NemochonkExpertProfiler::load(prof_tmp.path(), &cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 254, "profiler.load", e))?;
    let est_hit = prof_rt.estimated_vcache_hit_rate(4);
    check_invariant(
        SUITE,
        scenario,
        seed,
        255,
        prof_rt == profiler
            && prof_rt.total_evals() == (6 * 2 + 3) * (cfg.n_expert_used as u64)
            && est_hit > 0.0
            && est_hit <= 1.0,
        "NemochonkExpertProfiler TIEXPROF save/load roundtrips bit-exact with exact routing eval count",
        || format!("total_evals={} est_hit={est_hit:.4}", prof_rt.total_evals()),
    )?;
    checks += 1;

    if variant == SynthNemoChonkVariant::MiniNano {
        let base_vram = tmap.effective_vram_dense_bytes(false);
        let q8_vram = tmap.effective_vram_dense_bytes(true);
        let mut router_and_ctrl_excluded = true;
        for lt in &tmap.layers {
            match &lt.mixer {
                NemoChonkMixerTensors::Gdp {
                    ssm_alpha,
                    ssm_beta,
                    ..
                } => {
                    if should_quantize_trunk_tensor_to_q8(ssm_alpha)
                        || should_quantize_trunk_tensor_to_q8(ssm_beta)
                    {
                        router_and_ctrl_excluded = false;
                    }
                }
                NemoChonkMixerTensors::MqaDsa { idx_proj, .. } => {
                    if should_quantize_trunk_tensor_to_q8(idx_proj) {
                        router_and_ctrl_excluded = false;
                    }
                }
            }
            if let NemoChonkFfnTensors::LatentMoE { ffn_gate_inp, .. } = &lt.ffn {
                if should_quantize_trunk_tensor_to_q8(ffn_gate_inp) {
                    router_and_ctrl_excluded = false;
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            256,
            base_vram == tmap.total_vram_dense_bytes
                && q8_vram < base_vram
                && should_quantize_trunk_tensor_to_q8(&tmap.output)
                && q8_0_quantized_bytes(&tmap.output) < tmap.output.nbytes
                && router_and_ctrl_excluded,
            "trunk_q8 effective_vram_dense_bytes strictly reduces BF16 trunk VRAM while preserving FP routers, ssm_alpha/beta, and indexer.proj",
            || format!("base={base_vram} q8={q8_vram} excl={router_and_ctrl_excluded}"),
        )?;
        checks += 1;
    }

    if variant == SynthNemoChonkVariant::MiniFlash {
        let mut unclamped = oracle.clone();
        unclamped.decay_min = 0.0;
        let mut st_c = oracle.new_state();
        let mut st_u = unclamped.new_state();
        let t1 = (start_tok + 1) % oracle.vocab_size;
        let _ = oracle.forward_token(&mut st_c, start_tok);
        let _ = unclamped.forward_token(&mut st_u, start_tok);
        let out_c = oracle.forward_token(&mut st_c, t1);
        let out_u = unclamped.forward_token(&mut st_u, t1);
        let diff = rel_l2_f64(&out_c.h_final, &out_u.h_final);
        check_invariant(
            SUITE,
            scenario,
            seed,
            252,
            diff > 1e-12,
            "MiniFlash actively triggers ssm_decay_min=-20.0 clamp vs unclamped decay_min=0.0",
            || format!("decay_clamp_rel_l2={diff:.3e}"),
        )?;
        checks += 1;

        let mut flash_dax = OptaneDaxDirectStore::from_gguf(
            &gm,
            &cfg,
            &tmap,
            default_dax_throttle_config(),
        )
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 260, "OptaneDaxDirectStore::from_gguf", e)
        })?;
        let dl = cfg.moe_latent_size;
        let n_exp = cfg.n_expert;
        let moe_layers: Vec<usize> = (0..cfg.block_count())
            .filter(|&il| cfg.is_moe_layer(il))
            .collect();
        let mut partial_cap = 4096usize;
        for &il in &moe_layers {
            let fe = cfg.expert_feed_forward_length[il];
            let up_b = r4_matrix_bytes(fe, dl)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 261, "flash up_b", e))?;
            let dn_b = col_major_mxfp4_bytes(dl, fe)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 262, "flash dn_b", e))?;
            partial_cap += ((n_exp + 1) / 2) * (up_b + dn_b + 256);
        }
        let mut partial_arena =
            NemochonkCpuArena::new_indexed(partial_cap, cfg.block_count(), n_exp, false)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 263, "flash partial_arena", e))?;
        for &il in &moe_layers {
            let fe = cfg.expert_feed_forward_length[il];
            let up_raw = gm
                .tensor_bytes(&format!("blk.{il}.ffn_up_exps.weight"))
                .ok_or_else(|| {
                    SimFailure::new(SUITE, scenario, seed, 264, "flash up tensor", "missing")
                })?;
            let dn_raw = gm
                .tensor_bytes(&format!("blk.{il}.ffn_down_exps.weight"))
                .ok_or_else(|| {
                    SimFailure::new(SUITE, scenario, seed, 265, "flash dn tensor", "missing")
                })?;
            let even_eids: Vec<usize> = (0..n_exp).step_by(2).collect();
            partial_arena
                .insert_layer_mxfp4_from_slices_parallel(
                    il,
                    dl,
                    fe,
                    &even_eids,
                    up_raw,
                    dn_raw,
                    Some(pool),
                )
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 266, "flash partial insert", e)
                })?;
        }

        let full_arena = cpu_model.arena.as_ref().ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 267, "flash full_arena", "missing")
        })?;
        let mut dax_rng = SimRng::new(seed ^ 0x464C_4153);
        let mut total_cold_hits = 0usize;
        let mut total_za_hits = 0usize;
        for (mi, &il) in moe_layers.iter().enumerate() {
            let fe = cfg.expert_feed_forward_length[il];
            let up_raw = gm
                .tensor_bytes(&format!("blk.{il}.ffn_up_exps.weight"))
                .ok_or_else(|| {
                    SimFailure::new(SUITE, scenario, seed, 268, "flash up oracle", "missing")
                })?;
            let dn_raw = gm
                .tensor_bytes(&format!("blk.{il}.ffn_down_exps.weight"))
                .ok_or_else(|| {
                    SimFailure::new(SUITE, scenario, seed, 269, "flash dn oracle", "missing")
                })?;
            let up_exp_bytes = fe * (dl / QK_MXFP4) * ORACLE_MXFP4_BLOCK_BYTES;
            let dn_exp_bytes = dl * (fe / QK_MXFP4) * ORACLE_MXFP4_BLOCK_BYTES;

            let m_fl = 4usize;
            let z_fl: Vec<f32> = (0..m_fl * dl).map(|_| dax_rng.signed_f32(1.1)).collect();
            let mut routes_fl = Vec::with_capacity(m_fl * cfg.n_expert_used);
            let mut tok0_sel = Vec::with_capacity(cfg.n_expert_used);
            let mut oracle_fl = vec![0.0f64; m_fl * dl];
            for t in 0..m_fl {
                let logits: Vec<f32> = (0..n_exp).map(|_| dax_rng.signed_f32(2.5)).collect();
                let bias: Vec<f32> = (0..n_exp).map(|_| dax_rng.signed_f32(0.5)).collect();
                let mut sel = vec![(0usize, 0.0f32); cfg.n_expert_used];
                route_nemochonk_topk(
                    &logits,
                    &bias,
                    RouterBiasSpace::Logit,
                    cfg.n_expert_used,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                    &mut sel,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 270, "flash logit route", e))?;
                if t == 0 {
                    tok0_sel = sel.clone();
                }
                let zt64: Vec<f64> = z_fl[t * dl..(t + 1) * dl].iter().map(|&v| v as f64).collect();
                for (slot_idx, &(eid, wt)) in sel.iter().enumerate() {
                    routes_fl.push(BatchExpertRoute {
                        token_idx: t,
                        slot_idx,
                        expert_id: eid,
                        weight: wt,
                    });
                    let up_e = &up_raw[eid * up_exp_bytes..(eid + 1) * up_exp_bytes];
                    let dn_e = &dn_raw[eid * dn_exp_bytes..(eid + 1) * dn_exp_bytes];
                    let up_v = oracle_matvec_mxfp4_f64(up_e, fe, dl, &zt64);
                    let act_v: Vec<f64> = up_v
                        .into_iter()
                        .map(|u| oracle_relu2_tanh_clamp_f64(u, cfg.relu2_tanh_clamp as f64))
                        .collect();
                    let dn_v = oracle_matvec_mxfp4_f64(dn_e, dl, fe, &act_v);
                    for i in 0..dl {
                        oracle_fl[t * dl + i] += (wt as f64) * dn_v[i];
                    }
                }
            }

            let mut fl_sc = CpuMoeScratch::new(dl, fe, cfg.n_expert_used)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 271, "fl_sc", e))?;
            let mut fl_bsc = CpuMoeBatchScratch::new(dl, fe, m_fl, routes_fl.len())
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 272, "fl_bsc", e))?;
            let mut fl_async = AsyncCpuMoeRunner::new(dl, fe, cfg.n_expert_used, m_fl)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 273, "fl_async", e))?;

            for (pi, &prec) in [CpuMoePrecision::ExactF32, CpuMoePrecision::FastQ8_1]
                .iter()
                .enumerate()
            {
                let disp = NemochonkCpuMoeDispatcher::new(prec, cfg.relu2_tanh_clamp);
                let mut ref_m1 = vec![0.0f32; dl];
                let _ = disp
                    .dispatch_m1(
                        full_arena,
                        il,
                        &z_fl[..dl],
                        &tok0_sel,
                        &mut ref_m1,
                        false,
                        &mut fl_sc,
                        Some(pool),
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 274, "flash ref m1", e))?;
                let mut tiered_m1 = vec![0.0f32; dl];
                let st_tm1 = disp
                    .dispatch_m1_tiered(
                        Some(&partial_arena),
                        Some(&flash_dax),
                        il,
                        &z_fl[..dl],
                        &tok0_sel,
                        &mut tiered_m1,
                        false,
                        &mut fl_sc,
                        Some(pool),
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 275, "flash tiered m1", e))?;
                let g_fl = disp
                    .spawn_async_m1_tiered(
                        &mut fl_async,
                        Some(&partial_arena),
                        Some(&flash_dax),
                        Some(pool),
                        il,
                        &z_fl[..dl],
                        &tok0_sel,
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 276, "flash async m1", e))?;
                let mut async_m1 = vec![0.0f32; dl];
                let _ = disp
                    .join_async_m1(g_fl, &mut async_m1, false)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 277, "flash join m1", e))?;

                let mut ref_bg = vec![0.0f32; m_fl * dl];
                let _ = disp
                    .dispatch_batch_grouped(
                        full_arena,
                        il,
                        &z_fl,
                        m_fl,
                        &routes_fl,
                        &mut ref_bg,
                        false,
                        &mut fl_bsc,
                        Some(pool),
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 278, "flash ref bg", e))?;
                let mut tiered_bg = vec![0.0f32; m_fl * dl];
                let st_tbg = disp
                    .dispatch_batch_grouped_tiered(
                        Some(&partial_arena),
                        Some(&flash_dax),
                        il,
                        &z_fl,
                        m_fl,
                        &routes_fl,
                        &mut tiered_bg,
                        false,
                        &mut fl_bsc,
                        Some(pool),
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 279, "flash tiered bg", e))?;

                total_cold_hits += st_tm1.optane_hits + st_tbg.optane_hits;
                total_za_hits += st_tm1.zone_a_experts + st_tbg.zone_a_experts;

                let m1_eq = tiered_m1
                    .iter()
                    .zip(ref_m1.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                    && async_m1
                        .iter()
                        .zip(ref_m1.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                let bg_eq = tiered_bg
                    .iter()
                    .zip(ref_bg.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                let oracle_err = if prec == CpuMoePrecision::ExactF32 {
                    let t64: Vec<f64> = tiered_bg.iter().map(|&v| v as f64).collect();
                    rel_l2_f64(&t64, &oracle_fl)
                } else {
                    0.0
                };
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (280 + mi * 4 + pi) as u64,
                    m1_eq
                        && bg_eq
                        && oracle_err <= 1e-4
                        && st_tbg.zone_a_experts + st_tbg.optane_hits == routes_fl.len(),
                    "MiniFlash 3-tier OptaneDaxDirectStore::from_gguf cold-expert eval (trunk + non-shortcut MTP) is bit-exact vs ZoneAR4 and rel_l2 <= 1e-4 vs pure-f64 oracle",
                    || {
                        format!(
                            "il={il} prec={prec:?} m1_eq={m1_eq} bg_eq={bg_eq} oracle_err={oracle_err:.3e} za={} cold={}",
                            st_tbg.zone_a_experts, st_tbg.optane_hits
                        )
                    },
                )?;
            }
        }

        let fl_halt = flash_dax.observe_epoch(50_000_000, 25, 77, true);
        check_invariant(
            SUITE,
            scenario,
            seed,
            295,
            flash_dax.expert_count() == moe_layers.len() * n_exp
                && flash_dax.mapped_bytes() > 0
                && flash_dax.zone_b_spill_bytes() == 0
                && total_cold_hits > 0
                && total_za_hits > 0
                && flash_dax.total_optane_hits() > 0
                && flash_dax.total_optane_bytes_read() > 0
                && fl_halt.mode == DaxThrottleMode::ThermalHalt
                && flash_dax.get_expert_checked(moe_layers[0], 1).is_err(),
            "MiniFlash OptaneDaxDirectStore::from_gguf tracks cold hits/bytes, has 0 Zone-B spill, and enforces ThermalHalt at 77 C",
            || {
                format!(
                    "experts={} mapped={} za={total_za_hits} cold={total_cold_hits} tot_hits={} tot_b={}",
                    flash_dax.expert_count(),
                    flash_dax.mapped_bytes(),
                    flash_dax.total_optane_hits(),
                    flash_dax.total_optane_bytes_read()
                )
            },
        )?;
        checks += 2;
    }

    Ok(checks)
}

#[allow(clippy::too_many_arguments)]
fn verify_step_parity(
    scenario: &'static str,
    seed: u64,
    pos: usize,
    prod_logits: &[f32],
    prod_h: &[f32],
    par_logits: &[f32],
    moe_traces: &[ti_nemochonk::forward_cpu::NemoChonkMoeLayerTrace],
    wdown_stats: &ti_nemochonk::repack_r4::SparseWDownStats,
    ref_out: &OracleStepOutputF64,
    idx_top_k: usize,
) -> Result<(), SimFailure> {
    let got_l64: Vec<f64> = prod_logits.iter().map(|&v| v as f64).collect();
    let par_l64: Vec<f64> = par_logits.iter().map(|&v| v as f64).collect();
    let got_h64: Vec<f64> = prod_h.iter().map(|&v| v as f64).collect();

    let l_err = rel_l2_f64(&got_l64, &ref_out.logits);
    let h_err = rel_l2_f64(&got_h64, &ref_out.h_final);
    let par_err = rel_l2_f64(&par_l64, &got_l64);
    let got_top1 = argmax_f32(prod_logits);

    let mut routes_ok = moe_traces.len() == ref_out.layer_routes.len();
    let mut max_w_err = 0.0f64;
    if routes_ok {
        for (tr, (ref_il, ref_dec)) in moe_traces.iter().zip(ref_out.layer_routes.iter()) {
            let got_ids: Vec<usize> = tr.topk.iter().map(|&(id, _)| id).collect();
            let got_w: Vec<f64> = tr.topk.iter().map(|&(_, w)| w as f64).collect();
            let w_err = rel_l2_f64(&got_w, &ref_dec.weights);
            if w_err > max_w_err {
                max_w_err = w_err;
            }
            if tr.layer != *ref_il || got_ids != ref_dec.indices || w_err > 1e-4 {
                routes_ok = false;
                break;
            }
        }
    }

    let expected_sel = (pos + 1).min(idx_top_k);
    let dsa_ok = ref_out.mqa_selected.len() == 1 && ref_out.mqa_selected[0].1.len() == expected_sel;

    check_invariant(
        SUITE,
        scenario,
        seed,
        300 + pos as u64,
        l_err <= 1e-4
            && h_err <= 1e-4
            && par_err <= 1e-6
            && got_top1 == ref_out.greedy_tok
            && routes_ok
            && dsa_ok
            && wdown_stats.skipped_cols > 0
            && wdown_stats.bytes_read < wdown_stats.dense_bytes,
        "E2E synthetic NemoChonk matches pure-f64 oracle (rel_l2 <= 1e-4 logits & h_final, exact greedy top-1, exact top-10 routing, parallel identical, ReLU^2 zero-skip active)",
        || {
            format!(
                "pos={pos} l_err={l_err:.3e} h_err={h_err:.3e} par_err={par_err:.3e} top1={got_top1}/{} routes_ok={routes_ok} max_w_err={max_w_err:.3e} skip={} bytes={}/{}",
                ref_out.greedy_tok, wdown_stats.skipped_cols, wdown_stats.bytes_read, wdown_stats.dense_bytes
            )
        },
    )
}

fn run_r16_and_span_expert_group_diff(
    seed: u64,
    pool: Option<&PinnedWorkerPool>,
) -> Result<u64, SimFailure> {
    let scenario = "nemochonk_r16_and_span_expert_group_diff";
    let mut rng = SimRng::new(seed ^ 0x4E43_5231_3600);
    let mut checks = 0u64;

    let k_cols = 96usize;
    let nb = k_cols / QK_MXFP4;
    let rb = nb * ORACLE_MXFP4_BLOCK_BYTES;

    for (ri, &n_rows) in [32usize, 37usize].iter().enumerate() {
        let raw_w = make_mxfp4_exps(&mut rng, 1, n_rows, k_cols, 121, 5);
        let r4 = Mxfp4R4Matrix::from_row_major(&raw_w, n_rows, k_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ri as u64, "r4_from_raw", e))?;

        let mut strip_simd = vec![BlockQ8_0R16::default(); nb];
        let mut strip_sc = vec![BlockQ8_0R16::default(); nb];
        convert_mxfp4_r4_to_q8_0_r16_strip(&r4.blocks, nb, 0, &mut strip_simd)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ri as u64, "conv_r16", e))?;
        convert_mxfp4_r4_to_q8_0_r16_strip_scalar(&r4.blocks, nb, 0, &mut strip_sc)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12 + ri as u64, "conv_r16_sc", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            15 + ri as u64,
            strip_simd == strip_sc,
            "convert_mxfp4_r4_to_q8_0_r16_strip matches scalar byte-exact",
            || format!("n_rows={n_rows} strip mismatch"),
        )?;
        checks += 1;

        let max_m = 17usize;
        let mut y_q8 = vec![BlockQ8_1::default(); max_m * nb];
        let mut y_act = vec![R16ActBlock::default(); max_m * nb];
        for t in 0..max_m {
            let xt: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.4)).collect();
            quantize_row_q8_1(&xt, &mut y_q8[t * nb..(t + 1) * nb])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "quant_q8_1", e))?;
            for b in 0..nb {
                let q = y_q8[t * nb + b];
                y_act[t * nb + b] = R16ActBlock {
                    d: q.d,
                    sum_q: q.sum_q,
                    qs: q.qs,
                };
            }
        }

        for &(m_strip, row_off, row_cnt) in &[(1usize, 0usize, 16usize), (4, 2, 13), (8, 1, 16), (11, 0, 7)] {
            let stride = row_off + row_cnt + 2;
            let mut out_simd = vec![-99.0f32; m_strip * stride];
            let mut out_sc = vec![-99.0f32; m_strip * stride];
            q8_0_r16_gemm_strip(&strip_simd, nb, &y_act, m_strip, &mut out_simd, stride, row_off, row_cnt)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "r16_strip", e))?;
            q8_0_r16_gemm_strip_scalar(&strip_sc, nb, &y_act, m_strip, &mut out_sc, stride, row_off, row_cnt)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "r16_strip_sc", e))?;
            let bit_eq = out_simd
                .iter()
                .zip(out_sc.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let mut got_v = Vec::with_capacity(m_strip * row_cnt);
            let mut ref_v = Vec::with_capacity(m_strip * row_cnt);
            for t in 0..m_strip {
                for r in 0..row_cnt {
                    got_v.push(out_simd[t * stride + row_off + r] as f64);
                    let (dot_ref, _) = oracle_dot_mxfp4_q8_1_f64(
                        &raw_w[r * rb..(r + 1) * rb],
                        &y_q8[t * nb..(t + 1) * nb],
                        k_cols,
                    );
                    ref_v.push(dot_ref);
                }
            }
            let err = rel_l2_f64(&got_v, &ref_v);
            check_invariant(
                SUITE,
                scenario,
                seed,
                35,
                bit_eq && err <= 1e-5,
                "q8_0_r16_gemm_strip matches scalar bit-exact and pure-f64 oracle within 1e-5",
                || format!("m={m_strip} off={row_off} cnt={row_cnt} bit_eq={bit_eq} rel_l2={err:.3e}"),
            )?;
            checks += 1;
        }

        let slices = [(0usize, n_rows), (3, n_rows - 2), (R16_GROUP_ROWS, n_rows)];
        for &(r_start, r_end) in &slices {
            for &m in &[1usize, 4, 7, 8, 12, 17] {
                let stride = n_rows + 3;
                let mut o_r16 = vec![0.0f32; m * stride];
                let mut o_r16_sc = vec![0.0f32; m * stride];
                let mut o_r4_sc = vec![0.0f32; m * stride];
                let mut o_disp = vec![0.0f32; m * stride];
                matmul_mxfp4_r4_q8_1_r16(&r4.blocks, n_rows, nb, r_start, r_end, &y_q8, m, &mut o_r16, stride)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40, "matmul_r16", e))?;
                matmul_mxfp4_r4_q8_1_r16_scalar(&r4.blocks, n_rows, nb, r_start, r_end, &y_q8, m, &mut o_r16_sc, stride)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 41, "matmul_r16_sc", e))?;
                matmul_mxfp4_r4_q8_1_scalar(&r4.blocks, n_rows, nb, r_start, r_end, &y_q8, m, &mut o_r4_sc, stride)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 42, "matmul_r4_sc", e))?;
                matmul_mxfp4_r4_q8_1(&r4.blocks, n_rows, nb, r_start, r_end, &y_q8, m, &mut o_disp, stride)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 43, "matmul_disp", e))?;

                let mut got_v = Vec::with_capacity(m * (r_end - r_start));
                let mut ref_v = Vec::with_capacity(m * (r_end - r_start));
                let mut exact_ok = true;
                for t in 0..m {
                    for r in r_start..r_end {
                        let idx = t * stride + r;
                        if o_r16[idx].to_bits() != o_r16_sc[idx].to_bits()
                            || o_r16[idx].to_bits() != o_r4_sc[idx].to_bits()
                            || o_disp[idx].to_bits() != o_r4_sc[idx].to_bits()
                        {
                            exact_ok = false;
                        }
                        got_v.push(o_r16[idx] as f64);
                        let (dot_ref, _) = oracle_dot_mxfp4_q8_1_f64(
                            &raw_w[r * rb..(r + 1) * rb],
                            &y_q8[t * nb..(t + 1) * nb],
                            k_cols,
                        );
                        ref_v.push(dot_ref);
                    }
                }
                let err = rel_l2_f64(&got_v, &ref_v);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    45,
                    exact_ok && err <= 1e-5,
                    "matmul_mxfp4_r4_q8_1_r16 matches R4 FastQ8_1 bit-exact and pure-f64 oracle within 1e-5",
                    || format!("rows={n_rows} slice={r_start}..{r_end} m={m} exact={exact_ok} rel_l2={err:.3e}"),
                )?;
                checks += 1;
            }
        }
    }

    let dl = 64usize;
    let fe = 96usize;
    let nb_dl = dl / QK_MXFP4;
    let rb_up = nb_dl * ORACLE_MXFP4_BLOCK_BYTES;
    let n_exp = 6usize;
    let up_b = r4_matrix_bytes(fe, dl)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "r4_bytes", e))?;
    let dn_b = col_major_mxfp4_bytes(dl, fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 51, "col_bytes", e))?;
    let cap = n_exp * (up_b + dn_b + 256) + 4096;
    let mut full_arena = NemochonkCpuArena::new_indexed(cap, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 52, "full_arena", e))?;
    let mut half_arena = NemochonkCpuArena::new_indexed(cap, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 53, "half_arena", e))?;
    let mut raw_ups = Vec::with_capacity(n_exp);
    let mut raw_dns = Vec::with_capacity(n_exp);
    let mut cat_up = Vec::new();
    let mut cat_dn = Vec::new();
    for eid in 0..n_exp {
        let up = make_mxfp4_exps(&mut rng, 1, fe, dl, 121, 4);
        let dn = make_mxfp4_exps(&mut rng, 1, dl, fe, 120, 4);
        full_arena
            .insert_expert_mxfp4(0, eid, dl, fe, &up, &dn)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 54, "ins_full", e))?;
        if eid % 2 == 0 {
            half_arena
                .insert_expert_mxfp4(0, eid, dl, fe, &up, &dn)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 55, "ins_half", e))?;
        }
        cat_up.extend_from_slice(&up);
        cat_dn.extend_from_slice(&dn);
        raw_ups.push(up);
        raw_dns.push(dn);
    }
    let dax = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 0,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: cat_up,
            all_down_raw: cat_dn,
        }],
        default_dax_throttle_config(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 56, "dax_init", e))?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        57,
        full_arena.layer_dims(0) == Some((dl, fe))
            && dax.layer_dims(0) == Some((dl, fe))
            && full_arena.layer_dims(99).is_none()
            && dax.layer_dims(99).is_none(),
        "NemochonkCpuArena::layer_dims and OptaneDaxDirectStore::layer_dims return exact dims",
        || format!("arena={:?} dax={:?}", full_arena.layer_dims(0), dax.layer_dims(0)),
    )?;
    checks += 1;

    let span_len = 64usize;
    let z_span: Vec<f32> = (0..span_len * dl).map(|_| rng.signed_f32(1.2)).collect();
    let mut z_q8_all = vec![BlockQ8_1::default(); span_len * nb_dl];
    for t in 0..span_len {
        quantize_row_q8_1(&z_span[t * dl..(t + 1) * dl], &mut z_q8_all[t * nb_dl..(t + 1) * nb_dl])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 58, "z_q8_all", e))?;
    }
    let exp0 = full_arena
        .get_expert(0, 0)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 59, "get_exp0", "missing"))?;

    let mut q8_sc = vec![BlockQ8_1::default(); span_len * nb_dl];
    let mut z_sc = vec![0.0f32; span_len * dl];
    let mut inter_sc = vec![0.0f32; span_len * fe];
    let mut b_scratch = CpuMoeBatchScratch::new(dl, fe, span_len, span_len * 4)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "b_scratch", e))?;

    for &gm in &[1usize, 4, 8, 17, 35, 64] {
        let tok_ids: Vec<usize> = (0..gm).map(|k| (k * 7 + 3) % span_len).collect();
        for &prec in &[CpuMoePrecision::ExactF32, CpuMoePrecision::FastQ8_1] {
            let mut out_batched = vec![0.0f32; gm * dl];
            let mut out_q8buf = vec![0.0f32; gm * dl];
            let st1 = eval_expert_group_batched(
                exp0,
                &z_span,
                &tok_ids,
                prec,
                NEMOCHONK_RELU2_TANH_CLAMP,
                &mut out_batched,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 61, "eval_group_batched", e))?;
            let st2 = eval_expert_group_batched_with_q8(
                exp0,
                &z_span,
                &z_q8_all,
                &tok_ids,
                prec,
                NEMOCHONK_RELU2_TANH_CLAMP,
                &mut q8_sc,
                &mut z_sc,
                &mut inter_sc,
                &mut out_q8buf,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 62, "eval_group_with_q8", e))?;

            let mut ref_out = Vec::with_capacity(gm * dl);
            for &tok in &tok_ids {
                let up_f64: Vec<f64> = if prec == CpuMoePrecision::ExactF32 {
                    let zt64: Vec<f64> = z_span[tok * dl..(tok + 1) * dl]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    oracle_matvec_mxfp4_f64(&raw_ups[0], fe, dl, &zt64)
                } else {
                    (0..fe)
                        .map(|r| {
                            oracle_dot_mxfp4_q8_1_f64(
                                &raw_ups[0][r * rb_up..(r + 1) * rb_up],
                                &z_q8_all[tok * nb_dl..(tok + 1) * nb_dl],
                                dl,
                            )
                            .0
                        })
                        .collect()
                };
                let act_f64: Vec<f64> = up_f64
                    .into_iter()
                    .map(|u| oracle_relu2_tanh_clamp_f64(u, NEMOCHONK_RELU2_TANH_CLAMP as f64))
                    .collect();
                let dn_f64 = oracle_matvec_mxfp4_f64(&raw_dns[0], dl, fe, &act_f64);
                ref_out.extend_from_slice(&dn_f64);
            }
            let got64: Vec<f64> = out_batched.iter().map(|&v| v as f64).collect();
            let err = rel_l2_f64(&got64, &ref_out);
            let same_bits = out_batched
                .iter()
                .zip(out_q8buf.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            check_invariant(
                SUITE,
                scenario,
                seed,
                65,
                same_bits && st1 == st2 && err <= 1e-5,
                "eval_expert_group_batched[_with_q8] matches pure-f64 oracle within 1e-5 across M=1..64",
                || format!("gm={gm} prec={prec:?} same={same_bits} rel_l2={err:.3e}"),
            )?;
            checks += 1;
        }
    }

    let mut group_toks: Vec<Vec<usize>> = vec![Vec::new(); n_exp];
    let mut group_wts: Vec<Vec<f32>> = vec![Vec::new(); n_exp];
    let mut flat_routes: Vec<BatchExpertRoute> = Vec::with_capacity(span_len * 2);
    for t in 0..span_len {
        let e0 = if t % 3 == 0 { 0 } else { (t % 3) + 1 };
        let e1 = (e0 + 1 + (t % 2)) % n_exp;
        let w0 = 0.62f32;
        let w1 = 0.38f32;
        group_toks[e0].push(t);
        group_wts[e0].push(w0);
        group_toks[e1].push(t);
        group_wts[e1].push(w1);
        flat_routes.push(BatchExpertRoute {
            token_idx: t,
            slot_idx: 0,
            expert_id: e0,
            weight: w0,
        });
        flat_routes.push(BatchExpertRoute {
            token_idx: t,
            slot_idx: 1,
            expert_id: e1,
            weight: w1,
        });
    }
    let groups: Vec<SpanExpertGroup<'_>> = (0..n_exp)
        .filter(|&e| !group_toks[e].is_empty())
        .map(|e| SpanExpertGroup {
            expert_id: e,
            token_indices: &group_toks[e],
            token_weights: &group_wts[e],
        })
        .collect();

    for &prec in &[CpuMoePrecision::ExactF32, CpuMoePrecision::FastQ8_1] {
        let mut y_ser = vec![0.0f32; span_len * dl];
        let mut y_par = vec![0.0f32; span_len * dl];
        let mut y_disp = vec![0.0f32; span_len * dl];
        let st_ser = eval_span_expert_groups_parallel(
            None,
            Some(&half_arena),
            Some(&dax),
            0,
            &z_span,
            span_len,
            &groups,
            prec,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut y_ser,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70, "eval_span_ser", e))?;
        let st_par = eval_span_expert_groups_parallel(
            pool,
            Some(&half_arena),
            Some(&dax),
            0,
            &z_span,
            span_len,
            &groups,
            prec,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut y_par,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 71, "eval_span_par", e))?;
        let disp = NemochonkCpuMoeDispatcher::new(prec, NEMOCHONK_RELU2_TANH_CLAMP);
        let _ = disp
            .dispatch_batch_grouped_tiered(
                Some(&half_arena),
                Some(&dax),
                0,
                &z_span,
                span_len,
                &flat_routes,
                &mut y_disp,
                false,
                &mut b_scratch,
                pool,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 72, "disp_span_ref", e))?;

        let base_y: Vec<f32> = (0..span_len * dl).map(|_| rng.signed_f32(0.5)).collect();
        let mut y_acc = base_y.clone();
        let _ = accumulate_span_expert_groups_parallel(
            pool,
            Some(&half_arena),
            Some(&dax),
            0,
            &z_span,
            span_len,
            &groups,
            prec,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut y_acc,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 73, "acc_span", e))?;

        let ser_par_exact = y_ser
            .iter()
            .zip(y_par.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let disp_err = rel_l2_f64(
            &y_par.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &y_disp.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        );
        let exp_acc: Vec<f64> = base_y
            .iter()
            .zip(y_par.iter())
            .map(|(&b, &d)| (b as f64) + (d as f64))
            .collect();
        let acc_err = rel_l2_f64(
            &y_acc.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &exp_acc,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            75,
            ser_par_exact
                && disp_err <= 1e-6
                && acc_err <= 1e-6
                && st_ser.zone_a_experts == st_par.zone_a_experts
                && st_ser.optane_hits == st_par.optane_hits
                && st_par.zone_a_experts > 0
                && st_par.optane_hits > 0,
            "eval/accumulate_span_expert_groups_parallel matches serial bit-exact and tiered batch_grouped within 1e-6 across Zone-A + Optane-DAX",
            || format!("prec={prec:?} exact={ser_par_exact} disp_err={disp_err:.3e} acc_err={acc_err:.3e} za={} dax={}", st_par.zone_a_experts, st_par.optane_hits),
        )?;
        checks += 2;
    }

    Ok(checks)
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_cache_prior_rerank_f64(
    logits: &[f64],
    bias: Option<&[f64]>,
    bias_in_logit_space: bool,
    resident_bits: &[u32],
    top_k: usize,
    protected_k: usize,
    bonus_bps: u16,
    norm_topk_prob: bool,
    routed_scale: f64,
) -> (Vec<usize>, Vec<f64>) {
    let n = logits.len();
    let probs: Vec<f64> = logits.iter().map(|&z| oracle_sigmoid_f64(z)).collect();
    let b_vals: Vec<f64> = match bias {
        Some(bs) => bs.to_vec(),
        None => vec![0.0f64; n],
    };
    let base_sel: Vec<f64> = (0..n)
        .map(|e| {
            if bias_in_logit_space {
                logits[e] + b_vals[e]
            } else {
                probs[e] + b_vals[e]
            }
        })
        .collect();

    let eff_prot = protected_k.min(top_k);
    let mut order_base: Vec<usize> = (0..n).collect();
    order_base.sort_by(|&a, &b| base_sel[b].total_cmp(&base_sel[a]).then_with(|| a.cmp(&b)));
    let mut chosen = vec![false; n];
    let mut selected = Vec::with_capacity(top_k);
    for &e in order_base.iter().take(eff_prot) {
        chosen[e] = true;
        selected.push(e);
    }

    let mult = (bonus_bps as f64) / 10_000.0;
    let log_bonus = mult.ln();
    let apply_bonus = bonus_bps > 10_000;
    let mut rem: Vec<(usize, f64)> = Vec::with_capacity(n - eff_prot);
    for e in 0..n {
        if chosen[e] {
            continue;
        }
        let word = resident_bits.get(e >> 5).copied().unwrap_or(0);
        let is_res = (word & (1u32 << (e & 31))) != 0;
        let score = if apply_bonus && is_res {
            if bias_in_logit_space {
                base_sel[e] + log_bonus
            } else {
                mult * probs[e] + b_vals[e]
            }
        } else {
            base_sel[e]
        };
        rem.push((e, score));
    }
    rem.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(e, _) in rem.iter().take(top_k.saturating_sub(eff_prot)) {
        selected.push(e);
    }

    let scale = if norm_topk_prob {
        let sum_p: f64 = selected.iter().map(|&e| probs[e]).sum();
        let denom = sum_p.max(1.0 / 16_384.0);
        routed_scale / denom
    } else {
        routed_scale
    };
    let weights: Vec<f64> = selected.iter().map(|&e| probs[e] * scale).collect();
    (selected, weights)
}

fn run_trunk_q4k_oracle_diff(
    seed: u64,
    pool: Option<&PinnedWorkerPool>,
) -> Result<u64, SimFailure> {
    let scenario = if pool.is_some() {
        "diff_nemochonk_trunk_q4k_parallel"
    } else {
        "diff_nemochonk_trunk_q4k"
    };
    let mut rng = SimRng::new(seed ^ 0x4E43_5134_4B01);
    let mut checks = 0u64;

    for &nb in &[1usize, 2, 4] {
        let cols = nb * QK_K;
        let mut raw_q4k = vec![0u8; nb * BLOCK_Q4_K_BYTES];
        for b in 0..nb {
            let blk = &mut raw_q4k[b * BLOCK_Q4_K_BYTES..(b + 1) * BLOCK_Q4_K_BYTES];
            let d = oracle_f32_to_f16(0.01 + rng.next_f32() * 0.25);
            let dmin = oracle_f32_to_f16(0.01 + rng.next_f32() * 0.20);
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            rng.fill_bytes(&mut blk[4..BLOCK_Q4_K_BYTES]);
        }
        let ref_f64 = independent_dequant_q4_k_f64(&raw_q4k, nb);
        let mut got_direct = vec![0.0f32; cols];
        let mut got_any = vec![0.0f32; cols];
        dequantize_row_q4_k(&raw_q4k, &mut got_direct)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, nb as u64, "dequantize_row_q4_k", e))?;
        dequantize_row_any(GgmlType::Q4_K, &raw_q4k, &mut got_any)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, nb as u64, "dequantize_row_any Q4_K", e))?;
        let got_f64: Vec<f64> = got_direct.iter().map(|&v| v as f64).collect();
        let err = rel_l2_f64(&got_f64, &ref_f64);
        let max_scaled = got_f64
            .iter()
            .zip(ref_f64.iter())
            .map(|(&a, &b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0f64, f64::max);
        check_invariant(
            SUITE,
            scenario,
            seed,
            nb as u64,
            got_direct == got_any && err <= 1e-6 && max_scaled <= 1e-6,
            "dequantize_row_q4_k matches independent pure-f64 oracle <= 1e-6",
            || format!("nb={nb} rel_l2={err:.3e} max_scaled={max_scaled:.3e}"),
        )?;
        checks += 1;

        let x: Vec<f32> = (0..cols).map(|_| rng.signed_f32(1.2)).collect();
        let got_dot = dot_q4_k_f32(&raw_q4k, &x)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + nb as u64, "dot_q4_k_f32", e))?;
        let ref_dot: f64 = ref_f64
            .iter()
            .zip(x.iter())
            .map(|(&w, &xv)| w * (xv as f64))
            .sum();
        check_close_f64(
            SUITE,
            scenario,
            seed,
            10 + nb as u64,
            "dot_q4_k_f32 vs independent pure-f64 dot",
            got_dot as f64,
            ref_dot,
            1e-5,
            1e-5,
        )?;
        checks += 1;
    }

    let mv_rows = 8usize;
    let mv_cols = 512usize;
    let mv_nb = mv_cols / QK_K;
    let mut mv_raw = vec![0u8; mv_rows * mv_nb * BLOCK_Q4_K_BYTES];
    for b in 0..(mv_rows * mv_nb) {
        let blk = &mut mv_raw[b * BLOCK_Q4_K_BYTES..(b + 1) * BLOCK_Q4_K_BYTES];
        let d = oracle_f32_to_f16(0.02 + rng.next_f32() * 0.2);
        let dmin = oracle_f32_to_f16(0.02 + rng.next_f32() * 0.15);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin.to_le_bytes());
        rng.fill_bytes(&mut blk[4..BLOCK_Q4_K_BYTES]);
    }
    let mv_x: Vec<f32> = (0..mv_cols).map(|_| rng.signed_f32(1.0)).collect();
    let mut mv_out = vec![0.0f32; mv_rows];
    matvec_row_major_any(GgmlType::Q4_K, &mv_raw, mv_rows, mv_cols, &mv_x, &mut mv_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "matvec Q4_K", e))?;
    let mut mv_ref = vec![0.0f64; mv_rows];
    for r in 0..mv_rows {
        let row_raw = &mv_raw[r * mv_nb * BLOCK_Q4_K_BYTES..(r + 1) * mv_nb * BLOCK_Q4_K_BYTES];
        let w = independent_dequant_q4_k_f64(row_raw, mv_nb);
        mv_ref[r] = w
            .iter()
            .zip(mv_x.iter())
            .map(|(&wv, &xv)| wv * (xv as f64))
            .sum();
    }
    let mv_got64: Vec<f64> = mv_out.iter().map(|&v| v as f64).collect();
    let mv_err = rel_l2_f64(&mv_got64, &mv_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        mv_err <= 1e-6,
        "matvec_row_major_any(Q4_K) matches independent pure-f64 oracle <= 1e-6",
        || format!("mv_err={mv_err:.3e}"),
    )?;
    checks += 1;

    let q_rows = if pool.is_some() { 48usize } else { 6usize };
    let q_cols = 512usize;
    let q_nb = q_cols / QK_K;
    let mut base_f32 = vec![0.0f32; q_rows * q_cols];
    for r in 0..(q_rows - 1) {
        for g in 0..(q_cols / 32) {
            let sub_mean = if r == 0 {
                if (g & 1) == 0 { 1.0f32 } else { -1.0f32 }
            } else {
                0.0f32
            };
            let amp = if r == 0 { 0.12f32 } else { 1.5f32 };
            for j in 0..32 {
                base_f32[r * q_cols + g * 32 + j] = sub_mean + rng.signed_f32(amp);
            }
        }
    }

    for (ti, &src_ty) in [
        GgmlType::BF16,
        GgmlType::Q8_0,
        GgmlType::F16,
        GgmlType::F32,
    ]
    .iter()
    .enumerate()
    {
        let mut src_raw = Vec::new();
        for r in 0..q_rows {
            let row_f32 = &base_f32[r * q_cols..(r + 1) * q_cols];
            match src_ty {
                GgmlType::BF16 => {
                    for &v in row_f32 {
                        src_raw.extend_from_slice(&oracle_f32_to_bf16(v).to_le_bytes());
                    }
                }
                GgmlType::F16 => {
                    for &v in row_f32 {
                        src_raw.extend_from_slice(&oracle_f32_to_f16(v).to_le_bytes());
                    }
                }
                GgmlType::F32 => {
                    for &v in row_f32 {
                        src_raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::Q8_0 => {
                    let row_f64: Vec<f64> = row_f32.iter().map(|&v| v as f64).collect();
                    src_raw.extend_from_slice(&oracle_quantize_q8_0_row(&row_f64));
                }
                _ => {}
            }
        }

        let q4k_ser = quantize_matrix_to_q4_k_parallel(src_ty, &src_raw, q_rows, q_cols, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30 + ti as u64, "quant q4k ser", e))?;
        let q4k_par = quantize_matrix_to_q4_k_parallel(src_ty, &src_raw, q_rows, q_cols, pool)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30 + ti as u64, "quant q4k par", e))?;
        let row_q4k_bytes = q_nb * BLOCK_Q4_K_BYTES;
        let src_row_bytes = src_raw.len() / q_rows;

        let mut single_row = vec![0u8; row_q4k_bytes];
        quantize_src_row_to_q4_k(src_ty, &src_raw[..src_row_bytes], q_cols, &mut single_row)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40 + ti as u64, "quant src row", e))?;
        let extra_exact = match src_ty {
            GgmlType::BF16 => {
                let mut bf_row = vec![0u8; row_q4k_bytes];
                quantize_bf16_to_q4_k_row(&src_raw[..src_row_bytes], &mut bf_row).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 41, "quantize_bf16_to_q4_k_row", e)
                })?;
                bf_row == q4k_ser[..row_q4k_bytes]
            }
            GgmlType::F32 => {
                let mut f32_row = vec![0u8; row_q4k_bytes];
                quantize_row_q4_k(&base_f32[..q_cols], &mut f32_row)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 42, "quantize_row_q4_k", e))?;
                f32_row == q4k_ser[..row_q4k_bytes]
            }
            _ => true,
        };

        let src_row0_f64 = oracle_dequant_row_f64(src_ty, &src_raw[..src_row_bytes], q_cols);
        let ind_row0_f64 = independent_dequant_q4_k_f64(&q4k_ser[..row_q4k_bytes], q_nb);
        let mut prod_row0_f32 = vec![0.0f32; q_cols];
        dequantize_row_q4_k(&q4k_ser[..row_q4k_bytes], &mut prod_row0_f32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 45 + ti as u64, "dequant rt", e))?;
        let prod_row0_f64: Vec<f64> = prod_row0_f32.iter().map(|&v| v as f64).collect();
        let deq_err = rel_l2_f64(&prod_row0_f64, &ind_row0_f64);
        let rt_err_smooth = rel_l2_f64(&ind_row0_f64, &src_row0_f64);

        let src_row1_f64 = oracle_dequant_row_f64(
            src_ty,
            &src_raw[src_row_bytes..2 * src_row_bytes],
            q_cols,
        );
        let ind_row1_f64 = independent_dequant_q4_k_f64(
            &q4k_ser[row_q4k_bytes..2 * row_q4k_bytes],
            q_nb,
        );
        let rt_err_wide = rel_l2_f64(&ind_row1_f64, &src_row1_f64);

        let zero_row_q4k = &q4k_ser[(q_rows - 1) * row_q4k_bytes..];
        let zero_ok = zero_row_q4k.iter().all(|&b| b == 0)
            && independent_dequant_q4_k_f64(zero_row_q4k, q_nb)
                .iter()
                .all(|&v| v == 0.0);

        check_invariant(
            SUITE,
            scenario,
            seed,
            50 + ti as u64,
            q4k_ser == q4k_par
                && single_row == q4k_ser[..row_q4k_bytes]
                && extra_exact
                && deq_err <= 1e-6
                && rt_err_smooth <= 2e-2
                && rt_err_wide <= 0.10
                && zero_ok,
            "Q4_K quantization from BF16/Q8_0/F16/F32 is parallel-serial bit-exact, matches independent pure-f64 dequant <= 1e-6, and round-trips within theoretical Q4_K bounds",
            || format!("src={src_ty:?} deq_err={deq_err:.3e} smooth={rt_err_smooth:.3e} wide={rt_err_wide:.3e} zero={zero_ok}"),
        )?;
        checks += 1;
    }

    let passthrough = quantize_matrix_to_q4_k_parallel(GgmlType::Q4_K, &mv_raw, mv_rows, mv_cols, pool)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "q4k passthrough", e))?;
    let mut nan_row = vec![0.5f32; QK_K];
    nan_row[17] = f32::NAN;
    let mut nan_out = vec![0xAAu8; BLOCK_Q4_K_BYTES];
    quantize_row_q4_k(&nan_row, &mut nan_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 61, "quantize nan sanitize", e))?;
    let bad_err = quantize_row_q4_k(&[0.0f32; 128], &mut [0u8; BLOCK_Q4_K_BYTES]).is_err()
        && quantize_src_row_to_q4_k(GgmlType::MXFP4, &[0u8; 136], 256, &mut [0u8; BLOCK_Q4_K_BYTES])
            .is_err()
        && dequantize_row_q4_k(&[0u8; 10], &mut [0.0f32; QK_K]).is_err()
        && dot_q4_k_f32(&[0u8; BLOCK_Q4_K_BYTES], &[0.0f32; 128]).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        62,
        passthrough == mv_raw && nan_out.iter().all(|&b| b == 0) && bad_err,
        "Q4_K passthrough is byte-exact, NaN sanitizes to zero block, and malformed args return Err",
        || format!("pass_eq={} bad_err={bad_err}", passthrough == mv_raw),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_cache_prior_rerank_oracle_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "diff_nemochonk_cache_prior_rerank";
    let mut rng = SimRng::new(seed ^ 0x4E43_4350_5252);
    let mut checks = 0u64;

    let shapes: [(usize, usize, usize); 3] = [(16, 4, 2), (64, 10, 2), (512, 10, 2)];
    for (si, &(n_exp, top_k, prot_k)) in shapes.iter().enumerate() {
        let logits_f32: Vec<f32> = (0..n_exp).map(|_| rng.signed_f32(3.0)).collect();
        let bias_f32: Vec<f32> = (0..n_exp).map(|_| rng.signed_f32(0.4)).collect();
        let logits_f64: Vec<f64> = logits_f32.iter().map(|&v| v as f64).collect();
        let bias_f64: Vec<f64> = bias_f32.iter().map(|&v| v as f64).collect();

        let n_words = n_exp.div_ceil(32);
        let mut res_sparse = vec![0u32; n_words];
        let mut res_dense = vec![0u32; n_words];
        for e in 0..n_exp {
            if rng.chance(1, 5) {
                res_sparse[e >> 5] |= 1u32 << (e & 31);
            }
            if rng.chance(2, 5) {
                res_dense[e >> 5] |= 1u32 << (e & 31);
            }
        }

        for &logit_space in &[false, true] {
            let bias_space = if logit_space {
                RouterBiasSpace::Logit
            } else {
                RouterBiasSpace::Score
            };
            let unmod_ref = oracle_route_from_logits(
                &logits_f64,
                &bias_f64,
                top_k,
                bias_space,
                true,
                NEMOCHONK_DEFAULT_ROUTED_SCALE as f64,
            );
            for (mi, res_bits) in [&res_sparse[..], &res_dense[..]].iter().enumerate() {
                for &bonus_bps in &[10_000u16, 15_000, 20_000, 30_000] {
                    for &norm_prob in &[true, false] {
                        let (got_ids, got_w) = apply_cache_prior_rerank(
                            &logits_f32,
                            Some(&bias_f32),
                            logit_space,
                            res_bits,
                            top_k,
                            prot_k,
                            bonus_bps,
                            norm_prob,
                            NEMOCHONK_DEFAULT_ROUTED_SCALE,
                        )
                        .map_err(|e| {
                            SimFailure::new(SUITE, scenario, seed, (si * 10 + mi) as u64, "rerank", e)
                        })?;
                        let (ref_ids, ref_w) = oracle_cache_prior_rerank_f64(
                            &logits_f64,
                            Some(&bias_f64),
                            logit_space,
                            res_bits,
                            top_k,
                            prot_k,
                            bonus_bps,
                            norm_prob,
                            NEMOCHONK_DEFAULT_ROUTED_SCALE as f64,
                        );
                        let got_w64: Vec<f64> = got_w.iter().map(|&v| v as f64).collect();
                        let w_err = rel_l2_f64(&got_w64, &ref_w);
                        let max_w_abs = got_w64
                            .iter()
                            .zip(ref_w.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f64, f64::max);
                        let prot_exact = got_ids[..prot_k] == unmod_ref.indices[..prot_k];
                        let id10k_ok = !(bonus_bps == 10_000 && norm_prob)
                            || got_ids == unmod_ref.indices;
                        let w_sum: f64 = got_w64.iter().sum();
                        let scale_ok = !norm_prob
                            || (w_sum - (NEMOCHONK_DEFAULT_ROUTED_SCALE as f64)).abs() <= 1e-4;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            (si * 100 + mi * 10) as u64,
                            got_ids == ref_ids
                                && w_err <= 1e-6
                                && max_w_abs <= 1e-6
                                && prot_exact
                                && id10k_ok
                                && scale_ok,
                            "apply_cache_prior_rerank matches 100% independent pure-f64 oracle exactly on IDs and <= 1e-6 on unbiased weights",
                            || {
                                format!(
                                    "n={n_exp} logit={logit_space} bonus={bonus_bps} norm={norm_prob} ids_eq={} w_err={w_err:.3e} max_abs={max_w_abs:.3e} prot={prot_exact}",
                                    got_ids == ref_ids
                                )
                            },
                        )?;
                        checks += 1;
                    }
                }
            }
        }
    }

    Ok(checks)
}

fn run_arena_replace_slot_oracle_diff(
    seed: u64,
    pool: Option<&PinnedWorkerPool>,
) -> Result<u64, SimFailure> {
    let scenario = "diff_nemochonk_arena_replace_slot";
    let mut rng = SimRng::new(seed ^ 0x4E43_5245_504C);
    let mut checks = 0u64;

    let n_layers = 2usize;
    let n_exp = 8usize;
    let latent = 64usize;
    let inter = 32usize;
    let up_row_b = (latent / QK_MXFP4) * ORACLE_MXFP4_BLOCK_BYTES;
    let dn_row_b = (inter / QK_MXFP4) * ORACLE_MXFP4_BLOCK_BYTES;
    let raw_up_bytes = inter * up_row_b;
    let raw_dn_bytes = latent * dn_row_b;

    let mut all_up: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_layers);
    let mut all_dn: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let mut lup = Vec::with_capacity(n_exp);
        let mut ldn = Vec::with_capacity(n_exp);
        for _ in 0..n_exp {
            let up_vals: Vec<f64> = (0..inter * latent)
                .map(|_| rng.signed_f32(1.2) as f64)
                .collect();
            let dn_vals: Vec<f64> = (0..latent * inter)
                .map(|_| rng.signed_f32(1.2) as f64)
                .collect();
            let mut up_raw = Vec::with_capacity(raw_up_bytes);
            for r in 0..inter {
                up_raw.extend_from_slice(&oracle_quantize_mxfp4_row(
                    &up_vals[r * latent..(r + 1) * latent],
                ));
            }
            let mut dn_raw = Vec::with_capacity(raw_dn_bytes);
            for r in 0..latent {
                dn_raw.extend_from_slice(&oracle_quantize_mxfp4_row(
                    &dn_vals[r * inter..(r + 1) * inter],
                ));
            }
            lup.push(up_raw);
            ldn.push(dn_raw);
        }
        all_up.push(lup);
        all_dn.push(ldn);
    }

    let r4_b = r4_matrix_bytes(inter, latent)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "r4_matrix_bytes", e))?;
    let col_b = col_major_mxfp4_bytes(latent, inter)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "col_major_mxfp4_bytes", e))?;
    let per_exp = (r4_b + 63) / 64 * 64 + (col_b + 63) / 64 * 64 + 128;
    let init_slots = 8usize;
    let mut arena = NemochonkCpuArena::new_indexed(init_slots * per_exp, n_layers, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "NemochonkCpuArena::new_indexed", e))?;

    let mut resident: BTreeSet<(usize, usize)> = BTreeSet::new();
    for il in 0..n_layers {
        for eid in 0..4usize {
            arena
                .insert_expert_mxfp4(il, eid, latent, inter, &all_up[il][eid], &all_dn[il][eid])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "insert_expert_mxfp4", e))?;
            resident.insert((il, eid));
        }
    }

    let mut dax_layers = Vec::with_capacity(n_layers);
    for il in 0..n_layers {
        let mut concat_up = Vec::with_capacity(n_exp * raw_up_bytes);
        let mut concat_dn = Vec::with_capacity(n_exp * raw_dn_bytes);
        for eid in 0..n_exp {
            concat_up.extend_from_slice(&all_up[il][eid]);
            concat_dn.extend_from_slice(&all_dn[il][eid]);
        }
        dax_layers.push(ColdDaxLayerInit {
            layer_idx: il,
            n_expert: n_exp,
            latent_dim: latent,
            inter_dim: inter,
            all_up_raw: concat_up,
            all_down_raw: concat_dn,
        });
    }
    let dax = OptaneDaxDirectStore::from_raw_layers(
        n_layers,
        dax_layers,
        default_dax_throttle_config(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "OptaneDaxDirectStore::from_raw_layers", e))?;

    let used0 = arena.used_bytes();
    let cnt0 = arena.expert_count();

    let raw_swaps: [(usize, usize, usize, usize); 2] = [(0, 1, 0, 5), (0, 2, 1, 6)];
    for (si, &(oil, oe, nil, ne)) in raw_swaps.iter().enumerate() {
        let ok = arena
            .replace_expert_slot_from_raw(
                oil,
                oe,
                nil,
                ne,
                &all_up[nil][ne],
                &all_dn[nil][ne],
                latent,
                inter,
                pool,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + si as u64, "replace_from_raw", e))?;
        resident.remove(&(oil, oe));
        resident.insert((nil, ne));
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + si as u64,
            ok && arena.used_bytes() == used0
                && arena.expert_count() == cnt0
                && arena.zone_b_spill_bytes() == 0
                && !arena.contains_expert(oil, oe)
                && arena.contains_expert(nil, ne),
            "replace_expert_slot_from_raw overwrites slot in-place with constant used_bytes and 0 Zone-B spill",
            || format!("swap={si} ok={ok} used={}/{used0} cnt={}/{cnt0}", arena.used_bytes(), arena.expert_count()),
        )?;
        checks += 1;
    }

    let dax_swaps: [(usize, usize, usize, usize); 2] = [(1, 0, 1, 7), (1, 3, 0, 6)];
    for (si, &(oil, oe, nil, ne)) in dax_swaps.iter().enumerate() {
        let hits_before = dax.total_optane_hits();
        let ok = arena
            .replace_expert_slot_from_dax(oil, oe, nil, ne, &dax, pool)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + si as u64, "replace_from_dax", e))?;
        resident.remove(&(oil, oe));
        resident.insert((nil, ne));
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + si as u64,
            ok && arena.used_bytes() == used0
                && arena.expert_count() == cnt0
                && arena.zone_b_spill_bytes() == 0
                && !arena.contains_expert(oil, oe)
                && arena.contains_expert(nil, ne)
                && dax.total_optane_hits() == hits_before + 1,
            "replace_expert_slot_from_dax overwrites slot in-place, records cold read, and preserves constant arena bytes",
            || format!("dax_swap={si} ok={ok} used={}/{used0}", arena.used_bytes()),
        )?;
        checks += 1;
    }

    let noop_ok = arena
        .replace_expert_slot_from_raw(0, 5, 0, 5, &all_up[0][5], &all_dn[0][5], latent, inter, None)
        == Ok(true);
    let absent_old = arena
        .replace_expert_slot_from_raw(0, 1, 0, 7, &all_up[0][7], &all_dn[0][7], latent, inter, None)
        == Ok(false);
    let dup_new = arena
        .replace_expert_slot_from_raw(0, 0, 0, 5, &all_up[0][5], &all_dn[0][5], latent, inter, None)
        == Ok(false);
    let bad_len = arena
        .replace_expert_slot_from_raw(0, 0, 0, 7, &[0u8; 4], &all_dn[0][7], latent, inter, None)
        .is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        29,
        noop_ok && absent_old && dup_new && bad_len && arena.used_bytes() == used0,
        "replace_expert_slot_from_raw handles noop/absent/duplicate/malformed edge cases without mutating arena",
        || format!("noop={noop_ok} abs={absent_old} dup={dup_new} bad={bad_len}"),
    )?;
    checks += 1;

    let z_m1: Vec<f32> = (0..latent).map(|_| rng.signed_f32(1.0)).collect();
    let z_m1_f64: Vec<f64> = z_m1.iter().map(|&v| v as f64).collect();
    let mut z_q8 = vec![BlockQ8_1::default(); latent / QK8_1];
    quantize_row_q8_1(&z_m1, &mut z_q8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "quantize_row_q8_1", e))?;
    let mut z_q8_f64 = vec![0.0f64; latent];
    for (bi, blk) in z_q8.iter().enumerate() {
        for j in 0..QK8_1 {
            z_q8_f64[bi * QK8_1 + j] = (blk.d as f64) * (blk.qs[j] as f64);
        }
    }
    let mut inter_buf = vec![0.0f32; inter];

    for &(il, eid) in &resident {
        let view = arena.get_expert(il, eid).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                31,
                "arena.get_expert",
                format!("missing ({il}, {eid})"),
            )
        })?;
        let mut h_ref_ex = oracle_matvec_mxfp4_f64(&all_up[il][eid], inter, latent, &z_m1_f64);
        for v in &mut h_ref_ex {
            *v = oracle_relu2_tanh_clamp_f64(*v, NEMOCHONK_RELU2_TANH_CLAMP as f64);
        }
        let y_ref_ex = oracle_matvec_mxfp4_f64(&all_dn[il][eid], latent, inter, &h_ref_ex);

        let mut h_ref_q8 = oracle_matvec_mxfp4_f64(&all_up[il][eid], inter, latent, &z_q8_f64);
        for v in &mut h_ref_q8 {
            *v = oracle_relu2_tanh_clamp_f64(*v, NEMOCHONK_RELU2_TANH_CLAMP as f64);
        }
        let y_ref_q8 = oracle_matvec_mxfp4_f64(&all_dn[il][eid], latent, inter, &h_ref_q8);

        let mut y_exact = vec![0.0f32; latent];
        let mut y_fast = vec![0.0f32; latent];
        eval_routed_expert_m1(
            view,
            &z_m1,
            &z_q8,
            CpuMoePrecision::ExactF32,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut inter_buf,
            &mut y_exact,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 32, "eval_routed_expert_m1 exact", e))?;
        eval_routed_expert_m1(
            view,
            &z_m1,
            &z_q8,
            CpuMoePrecision::FastQ8_1,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut inter_buf,
            &mut y_fast,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 33, "eval_routed_expert_m1 fast", e))?;
        let err_ex = rel_l2_f64(
            &y_exact.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &y_ref_ex,
        );
        let err_fa = rel_l2_f64(
            &y_fast.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &y_ref_q8,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            34,
            err_ex <= 1e-5 && err_fa <= 1e-5,
            "every surviving and replaced arena expert matches independent pure-f64 MXFP4 oracle <= 1e-5 with 0 neighbor corruption",
            || format!("({il},{eid}) err_ex={err_ex:.3e} err_fa={err_fa:.3e}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn run_wave_a5_row_tiled_tiered_oracle_diff(
    seed: u64,
    pool: Option<&PinnedWorkerPool>,
) -> Result<u64, SimFailure> {
    let scenario = if pool.is_some() {
        "diff_nemochonk_wave_a5_row_tiled_parallel"
    } else {
        "diff_nemochonk_wave_a5_row_tiled_serial"
    };
    let mut rng = SimRng::new(seed ^ 0x4E43_4135_5449);
    let mut checks = 0u64;

    let dl = 128usize;
    let fe = 1024usize;
    let n_exp = 6usize;
    let up_row_b = (dl / QK_MXFP4) * ORACLE_MXFP4_BLOCK_BYTES;
    let dn_row_b = (fe / QK_MXFP4) * ORACLE_MXFP4_BLOCK_BYTES;
    let raw_up_bytes = fe * up_row_b;
    let raw_dn_bytes = dl * dn_row_b;

    let mut raw_ups: Vec<Vec<u8>> = Vec::with_capacity(n_exp);
    let mut raw_dns: Vec<Vec<u8>> = Vec::with_capacity(n_exp);
    for _ in 0..n_exp {
        let up_vals: Vec<f64> = (0..fe * dl).map(|_| rng.signed_f32(1.1) as f64).collect();
        let dn_vals: Vec<f64> = (0..dl * fe).map(|_| rng.signed_f32(1.1) as f64).collect();
        let mut up = Vec::with_capacity(raw_up_bytes);
        for r in 0..fe {
            up.extend_from_slice(&oracle_quantize_mxfp4_row(&up_vals[r * dl..(r + 1) * dl]));
        }
        let mut dn = Vec::with_capacity(raw_dn_bytes);
        for r in 0..dl {
            dn.extend_from_slice(&oracle_quantize_mxfp4_row(&dn_vals[r * fe..(r + 1) * fe]));
        }
        raw_ups.push(up);
        raw_dns.push(dn);
    }

    let col_dn0 = ColMajorMxfp4WDown::from_row_major(&raw_dns[0], dl, fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "ColMajorMxfp4WDown", e))?;
    let mut h_m1 = vec![0.0f32; fe];
    for (i, v) in h_m1.iter_mut().enumerate() {
        *v = if i % 4 == 0 { rng.next_f32() * 1.5 } else { 0.0 };
    }
    let mut y_col_full = vec![0.0f32; dl];
    let mut y_col_sliced = vec![0.0f32; dl];
    let mut y_raw_full = vec![0.0f32; dl];
    let mut y_raw_sliced = vec![0.0f32; dl];
    let _ = col_dn0
        .sparse_matvec_into(&h_m1, &mut y_col_full)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "col full m1", e))?;
    let _ = sparse_matmul_mxfp4_raw_wdown_into(&raw_dns[0], dl, fe, &h_m1, &mut y_raw_full)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "raw full m1", e))?;
    for s in 0..4usize {
        let r0 = s * 32;
        let r1 = r0 + 32;
        let _ = col_dn0
            .sparse_matvec_rows_into(&h_m1, r0, r1, &mut y_col_sliced[r0..r1])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "col rows m1", e))?;
        let _ = sparse_matmul_mxfp4_raw_wdown_rows_into(
            &raw_dns[0],
            dl,
            fe,
            &h_m1,
            r0,
            r1,
            &mut y_raw_sliced[r0..r1],
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "raw rows m1", e))?;
    }
    let h_m1_f64: Vec<f64> = h_m1.iter().map(|&v| v as f64).collect();
    let y_m1_ref = oracle_matvec_mxfp4_f64(&raw_dns[0], dl, fe, &h_m1_f64);
    let col_m1_err = rel_l2_f64(&y_col_full.iter().map(|&v| v as f64).collect::<Vec<_>>(), &y_m1_ref);
    let raw_m1_err = rel_l2_f64(&y_raw_full.iter().map(|&v| v as f64).collect::<Vec<_>>(), &y_m1_ref);
    let m1_bit_exact = y_col_full
        .iter()
        .zip(y_col_sliced.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && y_raw_full
            .iter()
            .zip(y_raw_sliced.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && y_col_full
            .iter()
            .zip(y_raw_full.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        m1_bit_exact && col_m1_err <= 1e-5 && raw_m1_err <= 1e-5,
        "Wave A5 L1D-tiled sequential raw W_down and row-sliced ColMajor/ColdDax match bit-exact and pure-f64 oracle <= 1e-5 (m=1)",
        || format!("bit_exact={m1_bit_exact} col_err={col_m1_err:.3e} raw_err={raw_m1_err:.3e}"),
    )?;
    checks += 1;

    let m_w = 4usize;
    let mut h_batch = vec![0.0f32; m_w * fe];
    for t in 0..m_w {
        for i in 0..fe {
            if (i + t) % 5 == 0 {
                h_batch[t * fe + i] = rng.next_f32() * 1.4;
            }
        }
    }
    let mut y_col_b = vec![0.0f32; m_w * dl];
    let mut y_raw_b = vec![0.0f32; m_w * dl];
    let mut y_raw_b_full = vec![0.0f32; m_w * dl];
    let _ = sparse_matmul_mxfp4_raw_wdown_batch(
        &raw_dns[0],
        dl,
        fe,
        &h_batch,
        m_w,
        &mut y_raw_b_full,
        dl,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "raw batch full", e))?;
    for s in 0..4usize {
        let r0 = s * 32;
        let r1 = r0 + 32;
        let mut slice_col = vec![0.0f32; m_w * 32];
        let mut slice_raw = vec![0.0f32; m_w * 32];
        let _ = col_dn0
            .sparse_matmul_rows_into_batch(&h_batch, m_w, r0, r1, &mut slice_col, 32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "col rows batch", e))?;
        let _ = sparse_matmul_mxfp4_raw_wdown_rows_batch(
            &raw_dns[0],
            dl,
            fe,
            &h_batch,
            m_w,
            r0,
            r1,
            &mut slice_raw,
            32,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "raw rows batch", e))?;
        for t in 0..m_w {
            y_col_b[t * dl + r0..t * dl + r1].copy_from_slice(&slice_col[t * 32..(t + 1) * 32]);
            y_raw_b[t * dl + r0..t * dl + r1].copy_from_slice(&slice_raw[t * 32..(t + 1) * 32]);
        }
    }
    let mut y_b_ref = vec![0.0f64; m_w * dl];
    for t in 0..m_w {
        let ht: Vec<f64> = h_batch[t * fe..(t + 1) * fe].iter().map(|&v| v as f64).collect();
        let yt = oracle_matvec_mxfp4_f64(&raw_dns[0], dl, fe, &ht);
        y_b_ref[t * dl..(t + 1) * dl].copy_from_slice(&yt);
    }
    let batch_bit_exact = y_col_b
        .iter()
        .zip(y_raw_b.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && y_raw_b
            .iter()
            .zip(y_raw_b_full.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let batch_err = rel_l2_f64(&y_raw_b.iter().map(|&v| v as f64).collect::<Vec<_>>(), &y_b_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        batch_bit_exact && batch_err <= 1e-5,
        "Wave A5 batch row-sliced L1D-tiled raw W_down and ColMajor match bit-exact and pure-f64 oracle <= 1e-5 (m=4)",
        || format!("bit_exact={batch_bit_exact} err={batch_err:.3e}"),
    )?;
    checks += 1;

    let nb_dn = fe / QK8_1;
    for &m_q in &[1usize, 3, 4, 6] {
        let mut x_q_f32 = vec![0.0f32; m_q * fe];
        let mut x_q8 = vec![BlockQ8_1::default(); m_q * nb_dn];
        let mut x_q8_f64 = vec![0.0f64; m_q * fe];
        for t in 0..m_q {
            for b in 0..nb_dn {
                if (b % 3) != 0 {
                    for j in 0..QK8_1 {
                        x_q_f32[t * fe + b * QK8_1 + j] = rng.signed_f32(1.0);
                    }
                }
            }
            quantize_row_q8_1(
                &x_q_f32[t * fe..(t + 1) * fe],
                &mut x_q8[t * nb_dn..(t + 1) * nb_dn],
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "quant q8_1 raw", e))?;
            for b in 0..nb_dn {
                let blk = &x_q8[t * nb_dn + b];
                for j in 0..QK8_1 {
                    x_q8_f64[t * fe + b * QK8_1 + j] = (blk.d as f64) * (blk.qs[j] as f64);
                }
            }
        }
        let mut y_got = vec![0.0f32; m_q * dl];
        matmul_mxfp4_raw_q8_1(&raw_dns[0], dl, nb_dn, 0, dl, &x_q8, m_q, &mut y_got, dl)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "matmul_mxfp4_raw_q8_1", e))?;
        let mut y_ref = vec![0.0f64; m_q * dl];
        for t in 0..m_q {
            let yt = oracle_matvec_mxfp4_f64(&raw_dns[0], dl, fe, &x_q8_f64[t * fe..(t + 1) * fe]);
            y_ref[t * dl..(t + 1) * dl].copy_from_slice(&yt);
        }
        let err = rel_l2_f64(&y_got.iter().map(|&v| v as f64).collect::<Vec<_>>(), &y_ref);
        check_invariant(
            SUITE,
            scenario,
            seed,
            13 + m_q as u64,
            err <= 1e-5,
            "Wave A5 4-row XPLine-prefetched zero-skip matmul_mxfp4_raw_q8_1 matches pure-f64 oracle <= 1e-5",
            || format!("m={m_q} err={err:.3e}"),
        )?;
        checks += 1;
    }

    let r4_b = r4_matrix_bytes(fe, dl)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "r4_matrix_bytes", e))?;
    let col_b = col_major_mxfp4_bytes(dl, fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 21, "col_major_mxfp4_bytes", e))?;
    let per_exp = (r4_b + 63) / 64 * 64 + (col_b + 63) / 64 * 64 + 128;
    let mut arena = NemochonkCpuArena::new_indexed(3 * per_exp, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "arena", e))?;
    for eid in 0..3usize {
        arena
            .insert_expert_mxfp4(0, eid, dl, fe, &raw_ups[eid], &raw_dns[eid])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 23, "insert arena", e))?;
    }
    let mut concat_up = Vec::with_capacity(n_exp * raw_up_bytes);
    let mut concat_dn = Vec::with_capacity(n_exp * raw_dn_bytes);
    for eid in 0..n_exp {
        concat_up.extend_from_slice(&raw_ups[eid]);
        concat_dn.extend_from_slice(&raw_dns[eid]);
    }
    let dax = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 0,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: concat_up,
            all_down_raw: concat_dn,
        }],
        default_dax_throttle_config(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 24, "dax", e))?;

    let z_m1: Vec<f32> = (0..dl).map(|_| rng.signed_f32(1.0)).collect();
    let z_m1_f64: Vec<f64> = z_m1.iter().map(|&v| v as f64).collect();
    let mut z_m1_q8 = vec![BlockQ8_1::default(); dl / QK8_1];
    quantize_row_q8_1(&z_m1, &mut z_m1_q8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 25, "quant z_m1", e))?;
    let mut z_m1_q8_f64 = vec![0.0f64; dl];
    for (b, blk) in z_m1_q8.iter().enumerate() {
        for j in 0..QK8_1 {
            z_m1_q8_f64[b * QK8_1 + j] = (blk.d as f64) * (blk.qs[j] as f64);
        }
    }
    let m1_experts: [(usize, f32); 5] = [(0, 0.35), (4, 0.25), (1, 0.18), (5, 0.12), (2, 0.10)];

    let m_b = 4usize;
    let z_b: Vec<f32> = (0..m_b * dl).map(|_| rng.signed_f32(1.0)).collect();
    let mut z_b_q8_f64 = vec![0.0f64; m_b * dl];
    for t in 0..m_b {
        let mut q8t = vec![BlockQ8_1::default(); dl / QK8_1];
        quantize_row_q8_1(&z_b[t * dl..(t + 1) * dl], &mut q8t)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "quant z_b", e))?;
        for (b, blk) in q8t.iter().enumerate() {
            for j in 0..QK8_1 {
                z_b_q8_f64[t * dl + b * QK8_1 + j] = (blk.d as f64) * (blk.qs[j] as f64);
            }
        }
    }
    let routes: Vec<BatchExpertRoute> = vec![
        BatchExpertRoute { token_idx: 0, slot_idx: 0, expert_id: 0, weight: 0.40 },
        BatchExpertRoute { token_idx: 0, slot_idx: 1, expert_id: 3, weight: 0.35 },
        BatchExpertRoute { token_idx: 0, slot_idx: 2, expert_id: 5, weight: 0.25 },
        BatchExpertRoute { token_idx: 1, slot_idx: 0, expert_id: 0, weight: 0.50 },
        BatchExpertRoute { token_idx: 1, slot_idx: 1, expert_id: 4, weight: 0.30 },
        BatchExpertRoute { token_idx: 1, slot_idx: 2, expert_id: 1, weight: 0.20 },
        BatchExpertRoute { token_idx: 2, slot_idx: 0, expert_id: 0, weight: 0.45 },
        BatchExpertRoute { token_idx: 2, slot_idx: 1, expert_id: 3, weight: 0.35 },
        BatchExpertRoute { token_idx: 2, slot_idx: 2, expert_id: 2, weight: 0.20 },
        BatchExpertRoute { token_idx: 3, slot_idx: 0, expert_id: 0, weight: 0.30 },
        BatchExpertRoute { token_idx: 3, slot_idx: 1, expert_id: 4, weight: 0.40 },
        BatchExpertRoute { token_idx: 3, slot_idx: 2, expert_id: 3, weight: 0.30 },
    ];

    let mut sc_ser = CpuMoeScratch::new(dl, fe, m1_experts.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 27, "sc_ser", e))?;
    let mut sc_par = CpuMoeScratch::new(dl, fe, m1_experts.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "sc_par", e))?;
    let mut bsc_ser = CpuMoeBatchScratch::new(dl, fe, m_b, routes.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 29, "bsc_ser", e))?;
    let mut bsc_par = CpuMoeBatchScratch::new(dl, fe, m_b, routes.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "bsc_par", e))?;

    for &prec in &[CpuMoePrecision::ExactF32, CpuMoePrecision::FastQ8_1] {
        let disp = NemochonkCpuMoeDispatcher::new(prec, NEMOCHONK_RELU2_TANH_CLAMP);
        let mut y_m1_ser = vec![0.0f32; dl];
        let mut y_m1_par = vec![0.0f32; dl];
        let _ = disp
            .dispatch_m1_tiered(
                Some(&arena),
                Some(&dax),
                0,
                &z_m1,
                &m1_experts,
                &mut y_m1_ser,
                false,
                &mut sc_ser,
                None,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "m1 ser", e))?;
        let _ = disp
            .dispatch_m1_tiered(
                Some(&arena),
                Some(&dax),
                0,
                &z_m1,
                &m1_experts,
                &mut y_m1_par,
                false,
                &mut sc_par,
                pool,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 32, "m1 par", e))?;

        let z_ref = if prec == CpuMoePrecision::ExactF32 {
            &z_m1_f64[..]
        } else {
            &z_m1_q8_f64[..]
        };
        let mut y_m1_ref = vec![0.0f64; dl];
        for &(eid, wt) in &m1_experts {
            let mut h = oracle_matvec_mxfp4_f64(&raw_ups[eid], fe, dl, z_ref);
            for v in &mut h {
                *v = oracle_relu2_tanh_clamp_f64(*v, NEMOCHONK_RELU2_TANH_CLAMP as f64);
            }
            let y_e = oracle_matvec_mxfp4_f64(&raw_dns[eid], dl, fe, &h);
            for d in 0..dl {
                y_m1_ref[d] += (wt as f64) * y_e[d];
            }
        }
        let m1_par_eq = y_m1_ser
            .iter()
            .zip(y_m1_par.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let m1_oracle_err = rel_l2_f64(
            &y_m1_par.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &y_m1_ref,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            33,
            m1_par_eq && m1_oracle_err <= 1e-5,
            "Wave A5 row-tiled dispatch_m1_tiered (Zone-A + Cold-DAX) is bit-exact parallel vs serial and <= 1e-5 vs pure-f64 oracle",
            || format!("prec={prec:?} eq={m1_par_eq} err={m1_oracle_err:.3e}"),
        )?;
        checks += 1;

        let mut y_b_ser = vec![0.0f32; m_b * dl];
        let mut y_b_par = vec![0.0f32; m_b * dl];
        let _ = disp
            .dispatch_batch_grouped_tiered(
                Some(&arena),
                Some(&dax),
                0,
                &z_b,
                m_b,
                &routes,
                &mut y_b_ser,
                false,
                &mut bsc_ser,
                None,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 34, "batch ser", e))?;
        let _ = disp
            .dispatch_batch_grouped_tiered(
                Some(&arena),
                Some(&dax),
                0,
                &z_b,
                m_b,
                &routes,
                &mut y_b_par,
                false,
                &mut bsc_par,
                pool,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 35, "batch par", e))?;

        let mut y_b_ref_all = vec![0.0f64; m_b * dl];
        for r in &routes {
            let zt_ref: Vec<f64> = if prec == CpuMoePrecision::ExactF32 {
                z_b[r.token_idx * dl..(r.token_idx + 1) * dl]
                    .iter()
                    .map(|&v| v as f64)
                    .collect()
            } else {
                z_b_q8_f64[r.token_idx * dl..(r.token_idx + 1) * dl].to_vec()
            };
            let mut h = oracle_matvec_mxfp4_f64(&raw_ups[r.expert_id], fe, dl, &zt_ref);
            for v in &mut h {
                *v = oracle_relu2_tanh_clamp_f64(*v, NEMOCHONK_RELU2_TANH_CLAMP as f64);
            }
            let y_e = oracle_matvec_mxfp4_f64(&raw_dns[r.expert_id], dl, fe, &h);
            for d in 0..dl {
                y_b_ref_all[r.token_idx * dl + d] += (r.weight as f64) * y_e[d];
            }
        }
        let b_par_eq = y_b_ser
            .iter()
            .zip(y_b_par.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let b_oracle_err = rel_l2_f64(
            &y_b_par.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &y_b_ref_all,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            36,
            b_par_eq && b_oracle_err <= 1e-5,
            "Wave A5 Optane-first row-tiled dispatch_batch_grouped_tiered (Zone-A + Cold-DAX) is bit-exact parallel vs serial and <= 1e-5 vs pure-f64 oracle",
            || format!("prec={prec:?} eq={b_par_eq} err={b_oracle_err:.3e}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let mut checks = 0u64;
        checks += run_quants_r4_and_col_wdown_diff(seed)?;
        checks += run_ops_wide_res_and_router_diff(seed)?;
        checks += run_r16_and_span_expert_group_diff(seed, None)?;
        checks += run_trunk_q4k_oracle_diff(seed, None)?;
        checks += run_cache_prior_rerank_oracle_diff(seed)?;
        checks += run_arena_replace_slot_oracle_diff(seed, None)?;
        checks += run_wave_a5_row_tiled_tiered_oracle_diff(seed, None)?;
        Ok(checks)
    })?;
    for checks in phase1 {
        report.seeds_run += 1;
        report.ticks_total += 32;
        report.checks_passed += checks;
    }

    let heavy = cfg.heavy_seeds();
    if !heavy.is_empty() {
        report.checks_passed += with_pinned_pool(2, || -> Result<u64, SimFailure> {
            let pool = PinnedWorkerPool::new(2);
            let mut c = 0u64;
            for &seed in heavy {
                c += run_cpu_moe_arena_and_batch_diff(seed, &pool)?;
                c += run_r16_and_span_expert_group_diff(seed, Some(&pool))?;
                c += run_trunk_q4k_oracle_diff(seed, Some(&pool))?;
                c += run_arena_replace_slot_oracle_diff(seed, Some(&pool))?;
                c += run_wave_a5_row_tiled_tiered_oracle_diff(seed, Some(&pool))?;
                c += run_synth_gguf_e2e_diff(seed, SynthNemoChonkVariant::MiniNano, &pool)?;
                c += run_synth_gguf_e2e_diff(seed, SynthNemoChonkVariant::MiniFlash, &pool)?;
            }
            Ok(c)
        })?;
    }

    Ok(report)
}
