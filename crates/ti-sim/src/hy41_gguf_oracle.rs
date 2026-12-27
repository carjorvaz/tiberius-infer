use std::collections::BTreeMap;
#[cfg(not(miri))]
use std::path::PathBuf;
#[cfg(not(miri))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(not(miri))]
use ti_cpu::PinnedWorkerPool;
use ti_cpu::gguf_kquant::{
    dequantize_row_any, dequantize_row_q2_k, dequantize_row_q3_k, dot_iq4_xs_q8_k_scalar,
    dot_q2_k_q8_k_scalar, dot_q3_k_q8_k_scalar, dot_q4_k_q8_k_scalar, dot_q5_k_q8_k_scalar,
    dot_q6_k_q8_k_scalar, dot_q8_0_q8_0_scalar, dot_row_any_f32, eval_kquant_moe_batch_r4,
    matmul_kquant_r4_f32, matmul_kquant_r4_q8_k, matmul_kquant_r4_q8_k_scalar,
    matmul_q8_0_r4_act, matmul_q8_0_r4_act_scalar, matmul_row_major_f32,
    plan_kquant_hugetlb_1g_bytes, quantize_row_q8_0_act, quantize_row_q8_0_act_scalar,
    quantize_row_q8_k, quantize_row_q8_k_scalar, r4_matrix_bytes, repack_kquant_to_r4_bytes,
    repack_kquant_to_r4_vec, swiglu_limit_inplace, swiglu_unclamped_inplace, unpack_q3_k_scales,
    BlockQ2KR4, BlockQ3KR4, BlockQ8K, BlockQ8_0Act, KQuantExpertR4View, KQuantR4Type,
    ZoneAKQuantArena, BLOCK_Q2_K_BYTES, BLOCK_Q2_K_R4_BYTES, BLOCK_Q3_K_BYTES,
    BLOCK_Q3_K_R4_BYTES, DEFAULT_ZONE_A_CAP_BYTES, HUGETLB_1G_MAX_WASTE_BYTES, HUGE_PAGE_1GIB,
    HY4_ROUTED_SWIGLU_LIMIT, QK_Q8_0,
};
use ti_engram::gguf_engram::{
    dequant_bf16_row, dequant_bf16_row_scalar, dequant_f8_e4m3_row, dequant_f8_e4m3_row_scalar,
    dequant_gguf_engram_row, dequant_iq4_nl_row, dequant_iq4_nl_row_scalar, dequant_q8_0_row,
    dequant_q8_0_row_scalar, is_supported_gguf_engram_dtype, GgufEngramReader,
};
use ti_format::gguf::{
    f8_e4m3_to_f32, GgmlType, GgufMemoryModel, F8_E4M3_BF16_LUT, F8_E4M3_LUT,
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION,
};
#[cfg(not(miri))]
use ti_format::gguf::GgufModel;
use ti_format::ortho_proj::{
    apply_ortho_proj_layer_f32, OrthoProjBasis, OrthoProjLayerBasis, OrthoProjMode,
};
use ti_format::router_steer::{RouterSteerBias, RouterSteerSpace};
use ti_format::safetensors::{write_safetensors_bytes, SafetensorsDtype, SafetensorsWriteEntry};
use ti_hy4::gguf::config::{
    DFly21QuantMode, Hy4GgufConfig, Hy4GgufRuntimeConfig, Hy4GgufTensorMap, HY4_GGUF_ARCH,
    HY4_GGUF_ENGRAM_EPS, HY4_GGUF_MIN_HOT_EXPERTS_PER_LAYER_FOR_DRAFTER, HY4_GGUF_ROUTER_NORM_EPS,
    HY4_GGUF_SWIGLU_LIMIT, HY4_GGUF_VRAM_CAP_MIB, HY4_GGUF_ZONE_A_CAP_MIB,
};
use ti_hy4::gguf::cpu_forward::{
    add_rms_post_gguf, hc_pre_mix_norm_gguf, route_topk_hy4_gguf, Hy4GgufCpuAdapters,
    Hy4GgufCpuRuntime,
};
use ti_hy4::gguf::dfly21::{
    dfly21_draft_block_cpu, DFly21SourceKind, DFly21TargetKvLayerView, DFly21Weights,
    DFLY21_DEFAULT_MASK_TOKEN_ID,
};
use ti_hy4::gguf::ptx::{
    validate_smem_caps as hy4g_validate_smem_caps, Hy4gCompactLogitsScratchLayout,
    Hy4gCompactTopK64Wire, Hy4gHist1024ScratchLayout, Hy4gHist1024Wire, Hy4gMoeFmt,
    HY4G_HIST1024_BINS, HY4G_HIST1024_MAX_CANDS, HY4G_LOGITS_HIST1024_S1_SMEM_BYTES,
    HY4G_LOGITS_HIST1024_S2_SMEM_BYTES, HY4G_SMEM_CAP_BYTES, HY4G_SMEM_TABLE, HY4G_TOPK64_K,
};
use ti_kv::{KvDtype, PagedKvPool, KV_BLOCK_SIZE};
use ti_moe::tables::KVALUES_IQ4NL;
use ti_server::tokenizer::{
    format_hy4_prompt_with_tags, parse_assistant_completion_with_tags, ChatDialect, ChatMessage,
    Hy4Tokenizer, ReasoningEffort, ToolSpec, HY4_TAGS_ANGELSLIM, HY4_TAGS_OPENSOURCE,
};

use crate::bmc_dst::BmcStats;
#[cfg(not(miri))]
use crate::harness::with_pinned_pool;
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};
use crate::oracle_quants::{
    independent_dequant_bf16_f64, independent_dequant_f16_f64, independent_dequant_f32_f64,
    independent_dequant_iq4_nl_f64, independent_dequant_iq4_xs_f64, independent_dequant_q4_k_f64,
    independent_dequant_q5_k_f64, independent_dequant_q6_k_f64, independent_dequant_q8_0_f64,
    oracle_f16_to_f64, QK_K,
};

pub const SUITE: &str = "hy41_gguf_oracle";

pub const HY41_ENGRAM_EPS_F64: f64 = 1.1920929e-7;
pub const HY41_ROUTER_NORM_FLOOR_F64: f64 = 6.103515625e-5;
pub const HY41_SWIGLU_LIMIT_F64: f64 = 10.0;
pub const HY41_HC_MULT: usize = 4;
pub const HY41_HC_EPS_F64: f64 = 1e-6;
pub const HY41_HC_MAG_F64: f64 = 2.0;

#[inline]
pub fn oracle_f8_e4m3_to_f64(code: u8) -> f64 {
    let sign = if (code & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((code >> 3) & 0x0F) as i32;
    let mant = (code & 0x07) as u32;
    if exp == 0x0F && mant == 0x07 {
        return 0.0;
    }
    let pow2 = |e: i32| -> f64 { f64::from_bits(((e + 1023) as u64) << 52) };
    if exp == 0 {
        if mant == 0 {
            return 0.0;
        }
        sign * (mant as f64) * pow2(-9)
    } else {
        sign * (1.0 + (mant as f64) * 0.125) * pow2(exp - 7)
    }
}

#[inline]
pub fn oracle_f64_to_f8_e4m3(v: f64) -> u8 {
    if !v.is_finite() || v == 0.0 {
        return 0;
    }
    let sign_bit = if v < 0.0 { 0x80u8 } else { 0u8 };
    let av = v.abs();
    let mut best_code = 0u8;
    let mut best_err = f64::INFINITY;
    for code in 0u8..127u8 {
        let cand = oracle_f8_e4m3_to_f64(code);
        let err = (cand - av).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    sign_bit | best_code
}

pub fn oracle_dequant_f8_e4m3_f64(raw: &[u8], n: usize) -> Vec<f64> {
    assert_eq!(raw.len(), n);
    raw.iter().map(|&b| oracle_f8_e4m3_to_f64(b)).collect()
}

#[inline]
pub fn oracle_f32_to_f16_bits(v: f32) -> u16 {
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
pub fn oracle_f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let bias = 0x0000_7FFFu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(bias) >> 16) as u16
}

#[inline]
pub fn oracle_f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    let pow2 = |e: i32| -> f64 { f64::from_bits(((e + 1023) as u64) << 52) };
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * pow2(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (frac as f64) * pow2(-10)) * pow2(exp - 15)
    }
}

pub fn oracle_unpack_q3_k_scales(sc_raw: &[u8]) -> [i32; 16] {
    assert_eq!(sc_raw.len(), 12);
    let mut scales = [0i32; 16];
    for j in 0..4 {
        scales[j] = (((sc_raw[j] & 0x0F) | ((sc_raw[8 + j] & 0x03) << 4)) as i32) - 32;
        scales[4 + j] =
            (((sc_raw[4 + j] & 0x0F) | (((sc_raw[8 + j] >> 2) & 0x03) << 4)) as i32) - 32;
        scales[8 + j] =
            ((((sc_raw[j] >> 4) & 0x0F) | (((sc_raw[8 + j] >> 4) & 0x03) << 4)) as i32) - 32;
        scales[12 + j] =
            ((((sc_raw[4 + j] >> 4) & 0x0F) | (((sc_raw[8 + j] >> 6) & 0x03) << 4)) as i32) - 32;
    }
    scales
}

pub fn oracle_dequant_q2_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    assert_eq!(raw.len(), nb * 84);
    let mut out = vec![0.0f64; nb * QK_K];
    for b in 0..nb {
        let blk = &raw[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = oracle_f16_bits_to_f64(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = oracle_f16_bits_to_f64(u16::from_le_bytes([blk[82], blk[83]]));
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

pub fn oracle_dequant_q3_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    assert_eq!(raw.len(), nb * 110);
    let mut out = vec![0.0f64; nb * QK_K];
    for b in 0..nb {
        let blk = &raw[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales = oracle_unpack_q3_k_scales(&blk[96..108]);
        let d = oracle_f16_bits_to_f64(u16::from_le_bytes([blk[108], blk[109]]));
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
                    let qv = (((q[l] >> shift) & 3) as i32) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dst[y_off + l] = dl0 * (qv as f64);
                }
                y_off += 16;
                let dl1 = d * (scales[is] as f64);
                is += 1;
                for l in 0..16 {
                    let qv = (((q[16 + l] >> shift) & 3) as i32) - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    dst[y_off + l] = dl1 * (qv as f64);
                }
                y_off += 16;
            }
        }
    }
    out
}

pub fn oracle_quantize_q8_0_row(vals: &[f64]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let nb = vals.len() / 32;
    let mut out = Vec::with_capacity(nb * 34);
    for b in 0..nb {
        let sl = &vals[b * 32..(b + 1) * 32];
        let mut amax = 0.0f64;
        for &v in sl {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d_f32 = (amax / 127.0) as f32;
        let d_bits = oracle_f32_to_f16_bits(d_f32);
        let d_eff = oracle_f16_to_f64(d_bits);
        out.extend_from_slice(&d_bits.to_le_bytes());
        for &v in sl {
            let q = if d_eff > 0.0 {
                (v / d_eff).round().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            out.push(q as u8);
        }
    }
    out
}

pub fn oracle_quantize_iq4_nl_row(vals: &[f64]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let nb = vals.len() / 32;
    let mut out = Vec::with_capacity(nb * 18);
    for b in 0..nb {
        let sl = &vals[b * 32..(b + 1) * 32];
        let mut amax = 0.0f64;
        for &v in sl {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d_bits = oracle_f32_to_f16_bits((amax / 127.0) as f32);
        let d_eff = oracle_f16_to_f64(d_bits);
        out.extend_from_slice(&d_bits.to_le_bytes());
        let mut nibs = [0u8; 32];
        for (idx, &v) in sl.iter().enumerate() {
            let target = if d_eff > 0.0 { v / d_eff } else { 0.0 };
            let mut best_k = 0u8;
            let mut best_e = f64::INFINITY;
            for (k, &kv) in KVALUES_IQ4NL.iter().enumerate() {
                let err = (kv as f64 - target).abs();
                if err < best_e {
                    best_e = err;
                    best_k = k as u8;
                }
            }
            nibs[idx] = best_k;
        }
        for j in 0..16 {
            out.push((nibs[j] & 0x0F) | ((nibs[16 + j] & 0x0F) << 4));
        }
    }
    out
}

pub fn oracle_make_random_kquant_blocks(
    rng: &mut SimRng,
    ty: GgmlType,
    n_rows: usize,
    k_cols: usize,
    scale: f32,
) -> Vec<u8> {
    match ty {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(n_rows * k_cols * 4);
            for _ in 0..(n_rows * k_cols) {
                out.extend_from_slice(&rng.signed_f32(scale).to_le_bytes());
            }
            out
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(n_rows * k_cols * 2);
            for _ in 0..(n_rows * k_cols) {
                out.extend_from_slice(&oracle_f32_to_f16_bits(rng.signed_f32(scale)).to_le_bytes());
            }
            out
        }
        GgmlType::BF16 => {
            let mut out = Vec::with_capacity(n_rows * k_cols * 2);
            for _ in 0..(n_rows * k_cols) {
                out.extend_from_slice(&oracle_f32_to_bf16_bits(rng.signed_f32(scale)).to_le_bytes());
            }
            out
        }
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
            for _ in 0..n_rows {
                let row: Vec<f64> = (0..k_cols).map(|_| rng.signed_f32(scale) as f64).collect();
                out.extend_from_slice(&oracle_quantize_q8_0_row(&row));
            }
            out
        }
        GgmlType::IQ4_NL => {
            let mut out = Vec::with_capacity(n_rows * (k_cols / 32) * 18);
            for _ in 0..n_rows {
                let row: Vec<f64> = (0..k_cols).map(|_| rng.signed_f32(scale) as f64).collect();
                out.extend_from_slice(&oracle_quantize_iq4_nl_row(&row));
            }
            out
        }
        GgmlType::Q2_K => {
            assert_eq!(k_cols % QK_K, 0);
            let nb = n_rows * (k_cols / QK_K);
            let mut out = vec![0u8; nb * 84];
            let d_scale = (scale / 24.0).max(1e-4);
            for b in 0..nb {
                let blk = &mut out[b * 84..(b + 1) * 84];
                for s in &mut blk[0..16] {
                    let lo = 1 + (rng.next_u8() % 15);
                    let hi = 1 + (rng.next_u8() % 15);
                    *s = lo | (hi << 4);
                }
                rng.fill_bytes(&mut blk[16..80]);
                let d_val = d_scale * (0.4 + 0.6 * rng.next_f32());
                let dm_val = d_val * (1.2 + 0.6 * rng.next_f32());
                let d_bits = oracle_f32_to_f16_bits(d_val);
                let dm_bits = oracle_f32_to_f16_bits(dm_val);
                blk[80..82].copy_from_slice(&d_bits.to_le_bytes());
                blk[82..84].copy_from_slice(&dm_bits.to_le_bytes());
            }
            out
        }
        GgmlType::Q3_K => {
            assert_eq!(k_cols % QK_K, 0);
            let nb = n_rows * (k_cols / QK_K);
            let mut out = vec![0u8; nb * 110];
            let d_scale = (scale / 128.0).max(1e-4);
            for b in 0..nb {
                let blk = &mut out[b * 110..(b + 1) * 110];
                rng.fill_bytes(&mut blk[0..108]);
                let mag = d_scale * (0.4 + 0.6 * rng.next_f32());
                let signed = if rng.chance(1, 2) { mag } else { -mag };
                let d_bits = oracle_f32_to_f16_bits(signed);
                blk[108..110].copy_from_slice(&d_bits.to_le_bytes());
            }
            out
        }
        GgmlType::Q4_K => {
            assert_eq!(k_cols % QK_K, 0);
            let nb = n_rows * (k_cols / QK_K);
            let mut out = vec![0u8; nb * 144];
            let d_scale = (scale / 384.0).max(1e-4);
            for b in 0..nb {
                let blk = &mut out[b * 144..(b + 1) * 144];
                let d_val = d_scale * (0.4 + 0.6 * rng.next_f32());
                let dm_val = d_val * (6.5 + 2.0 * rng.next_f32());
                let d_bits = oracle_f32_to_f16_bits(d_val);
                let dm_bits = oracle_f32_to_f16_bits(dm_val);
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                rng.fill_bytes(&mut blk[4..16]);
                rng.fill_bytes(&mut blk[16..144]);
            }
            out
        }
        GgmlType::Q5_K => {
            assert_eq!(k_cols % QK_K, 0);
            let nb = n_rows * (k_cols / QK_K);
            let mut out = vec![0u8; nb * 176];
            let d_scale = (scale / 768.0).max(1e-4);
            for b in 0..nb {
                let blk = &mut out[b * 176..(b + 1) * 176];
                let d_val = d_scale * (0.4 + 0.6 * rng.next_f32());
                let dm_val = d_val * (13.5 + 4.0 * rng.next_f32());
                let d_bits = oracle_f32_to_f16_bits(d_val);
                let dm_bits = oracle_f32_to_f16_bits(dm_val);
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                rng.fill_bytes(&mut blk[4..16]);
                rng.fill_bytes(&mut blk[16..176]);
            }
            out
        }
        GgmlType::Q6_K => {
            assert_eq!(k_cols % QK_K, 0);
            let nb = n_rows * (k_cols / QK_K);
            let mut out = vec![0u8; nb * 210];
            let d_scale = (scale / 1024.0).max(1e-4);
            for b in 0..nb {
                let blk = &mut out[b * 210..(b + 1) * 210];
                rng.fill_bytes(&mut blk[0..192]);
                for s in &mut blk[192..208] {
                    *s = ((rng.next_usize(31) as i8) - 15) as u8;
                }
                let d_bits = oracle_f32_to_f16_bits(d_scale * (0.4 + 0.6 * rng.next_f32()));
                blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
            out
        }
        GgmlType::IQ4_XS => {
            assert_eq!(k_cols % QK_K, 0);
            let nb = n_rows * (k_cols / QK_K);
            let mut out = vec![0u8; nb * 136];
            let d_scale = (scale / 1024.0).max(1e-4);
            for b in 0..nb {
                let blk = &mut out[b * 136..(b + 1) * 136];
                let d_bits = oracle_f32_to_f16_bits(d_scale * (0.4 + 0.6 * rng.next_f32()));
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                rng.fill_bytes(&mut blk[2..136]);
            }
            out
        }
        other => panic!("unsupported synthetic matrix type {other:?}"),
    }
}

pub fn oracle_dequant_row_hy41_f64(ty: GgmlType, raw: &[u8], k_cols: usize) -> Vec<f64> {
    match ty {
        GgmlType::F32 => independent_dequant_f32_f64(raw, k_cols),
        GgmlType::F16 => independent_dequant_f16_f64(raw, k_cols),
        GgmlType::BF16 => independent_dequant_bf16_f64(raw, k_cols),
        GgmlType::Q8_0 => independent_dequant_q8_0_f64(raw, k_cols),
        GgmlType::IQ4_NL => independent_dequant_iq4_nl_f64(raw, k_cols),
        GgmlType::IQ4_XS => independent_dequant_iq4_xs_f64(raw, k_cols / QK_K),
        GgmlType::Q2_K => oracle_dequant_q2_k_f64(raw, k_cols / QK_K),
        GgmlType::Q3_K => oracle_dequant_q3_k_f64(raw, k_cols / QK_K),
        GgmlType::Q4_K => independent_dequant_q4_k_f64(raw, k_cols / QK_K),
        GgmlType::Q5_K => independent_dequant_q5_k_f64(raw, k_cols / QK_K),
        GgmlType::Q6_K => independent_dequant_q6_k_f64(raw, k_cols / QK_K),
        other => panic!("unsupported dequant type {other:?}"),
    }
}

#[inline]
pub fn oracle_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn oracle_silu_f64(x: f64) -> f64 {
    x * oracle_sigmoid_f64(x)
}

#[inline]
pub fn oracle_swiglu_unclamped_f64(g: f64, u: f64) -> f64 {
    oracle_silu_f64(g) * u
}

#[inline]
pub fn oracle_swiglu_clamped_f64(g: f64, u: f64, limit: f64) -> f64 {
    let si = oracle_silu_f64(g).min(limit);
    let cu = u.clamp(-limit, limit);
    si * cu
}

pub fn oracle_rmsnorm_f64(x: &[f64], w: Option<&[f64]>, eps: f64) -> Vec<f64> {
    let d = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / ((ss / (d as f64)) + eps).sqrt();
    let mut out = vec![0.0f64; d];
    if let Some(nw) = w {
        for i in 0..d {
            out[i] = x[i] * inv * nw[i];
        }
    } else {
        for i in 0..d {
            out[i] = x[i] * inv;
        }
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

pub fn oracle_rope_interleaved_f64(v: &mut [f64], pos: usize, theta: f64) {
    let d = v.len();
    assert_eq!(d % 2, 0);
    let pairs = d / 2;
    let p = pos as f64;
    for i in 0..pairs {
        let freq = theta.powf(-(2.0 * (i as f64)) / (d as f64));
        let ang = p * freq;
        let (s, c) = ang.sin_cos();
        let x0 = v[2 * i];
        let x1 = v[2 * i + 1];
        v[2 * i] = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_hc_pre_mix_norm_f64(
    x: &[f64],
    hc_fn: &[f64],
    hc_scale: &[f64],
    hc_base: &[f64],
    norm_w: Option<&[f64]>,
    nout: usize,
    hid: usize,
    nhc: usize,
    rms_eps: f64,
    hc_eps: f64,
    hc_mag: f64,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let k = nhc * hid;
    assert_eq!(x.len(), k);
    assert_eq!(hc_fn.len(), nout * k);
    let mut ss = 0.0f64;
    let mut acc = vec![0.0f64; nout];
    for i in 0..k {
        let v = x[i];
        ss += v * v;
        for j in 0..nout {
            acc[j] += v * hc_fn[j * k + i];
        }
    }
    let inv = 1.0 / ((ss / (k as f64)) + rms_eps).sqrt();
    let mut pre = vec![0.0f64; nhc];
    for h in 0..nhc {
        let m = acc[h] * inv;
        pre[h] = oracle_sigmoid_f64(m * hc_scale[0] + hc_base[h]) + hc_eps;
    }
    let post = if nout == 2 * nhc {
        let mut p = vec![0.0f64; nhc];
        for h in 0..nhc {
            let m = acc[nhc + h] * inv;
            p[h] = hc_mag * oracle_sigmoid_f64(m * hc_scale[1] + hc_base[nhc + h]) + hc_eps;
        }
        Some(p)
    } else {
        None
    };
    let mut cur = vec![0.0f64; hid];
    for d in 0..hid {
        let mut sum = 0.0f64;
        for h in 0..nhc {
            sum += x[h * hid + d] * pre[h];
        }
        cur[d] = sum;
    }
    let cur_norm = oracle_rmsnorm_f64(&cur, norm_w, rms_eps);
    (cur_norm, post)
}

pub fn oracle_add_rms_post_f64(
    a: &[f64],
    b_opt: Option<&[f64]>,
    norm_w: &[f64],
    x: &mut [f64],
    post: &[f64],
    hid: usize,
    nhc: usize,
    rms_eps: f64,
) {
    let mut tmp = vec![0.0f64; hid];
    if let Some(b) = b_opt {
        for d in 0..hid {
            tmp[d] = a[d] + b[d];
        }
    } else {
        tmp.copy_from_slice(a);
    }
    let normed = oracle_rmsnorm_f64(&tmp, Some(norm_w), rms_eps);
    for h in 0..nhc {
        for d in 0..hid {
            x[h * hid + d] += normed[d] * post[h];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_engram_hash_single(
    mults: &[u64; 3],
    primes: &[u64],
    offs: &[u64],
    token_map: &[i32],
    pad_cid: i32,
    toks: &[i32],
    pos: usize,
    n_head: usize,
) -> (Vec<u64>, bool) {
    let n_cols = 2 * n_head;
    let cid = |j: isize| -> i64 {
        if j < 0 {
            return -1;
        }
        let t = toks[j as usize];
        if t >= 0 && (t as usize) < token_map.len() {
            token_map[t as usize] as i64
        } else {
            -1
        }
    };
    let ii = pos as isize;
    let c0 = cid(ii);
    let dead = c0 < 0;
    let c1 = cid(ii - 1);
    let c2 = cid(ii - 2);
    let pad = (pad_cid as i64) as u64;
    let u0 = if dead { pad } else { c0 as u64 };
    let u1 = if c1 < 0 { pad } else { c1 as u64 };
    let u2 = if c2 < 0 { pad } else { c2 as u64 };
    let r1 = u0.wrapping_mul(mults[0]) ^ u1.wrapping_mul(mults[1]);
    let r2 = r1 ^ u2.wrapping_mul(mults[2]);
    let mut row_ids = vec![0u64; n_cols];
    for h in 0..n_head {
        row_ids[h] = (r1 % primes[h]).wrapping_add(offs[h]);
        row_ids[n_head + h] = (r2 % primes[n_head + h]).wrapping_add(offs[n_head + h]);
    }
    (row_ids, !dead)
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_engram_apply_gguf_f64(
    x: &mut [f64],
    raw_rows_f64: &[f64],
    alive: bool,
    lookup_norm: &[f64],
    engram_kv: &[f64],
    engram_kv_b: &[f64],
    engram_gate: &[f64],
    engram_hc_scale: &[f64],
    engram_pre_gamma: &[f64],
    hid: usize,
    nhc: usize,
    n_cols: usize,
    ple_dim: usize,
) {
    if !alive {
        return;
    }
    let width = n_cols * ple_dim;
    let mut er = vec![0.0f64; width];
    for c in 0..n_cols {
        let src = &raw_rows_f64[c * ple_dim..(c + 1) * ple_dim];
        let nw = &lookup_norm[c * ple_dim..(c + 1) * ple_dim];
        let normed = oracle_rmsnorm_f64(src, Some(nw), HY41_ENGRAM_EPS_F64);
        er[c * ple_dim..(c + 1) * ple_dim].copy_from_slice(&normed);
    }
    let kv_out = oracle_matvec_f64(engram_kv, (nhc + 1) * hid, width, &er);
    let val_raw = &kv_out[nhc * hid..(nhc + 1) * hid];
    let val_b = &engram_kv_b[nhc * hid..(nhc + 1) * hid];
    let mut val_plus_b = vec![0.0f64; hid];
    let mut sv = 0.0f64;
    for d in 0..hid {
        let v = val_raw[d] + val_b[d];
        val_plus_b[d] = v;
        sv += v * v;
    }
    let vi = 1.0 / ((sv / (hid as f64)) + HY41_ENGRAM_EPS_F64).sqrt();
    let inv_sqrt_hid = 1.0 / (hid as f64).sqrt();

    for j in 0..nhc {
        let xs = &mut x[j * hid..(j + 1) * hid];
        let k_raw = &kv_out[j * hid..(j + 1) * hid];
        let k_b = &engram_kv_b[j * hid..(j + 1) * hid];
        let eg = &engram_gate[j * hid..(j + 1) * hid];
        let hc = &engram_hc_scale[j * hid..(j + 1) * hid];

        let mut sx = 0.0f64;
        let mut sk = 0.0f64;
        for d in 0..hid {
            let a = xs[d];
            let k = k_raw[d] + k_b[d];
            sx += a * a;
            sk += k * k;
        }
        let xi = 1.0 / ((sx / (hid as f64)) + HY41_ENGRAM_EPS_F64).sqrt();
        let ki = 1.0 / ((sk / (hid as f64)) + HY41_ENGRAM_EPS_F64).sqrt();
        let mut dot = 0.0f64;
        for d in 0..hid {
            let a = xs[d];
            let k = k_raw[d] + k_b[d];
            dot += (a * xi) * (k * ki) * eg[d];
        }
        dot *= inv_sqrt_hid;
        let mag = dot.abs().max(1e-6).sqrt();
        let gate = oracle_sigmoid_f64(if dot < 0.0 { -mag } else { mag });
        for d in 0..hid {
            xs[d] += (val_plus_b[d] * vi * engram_pre_gamma[d]) * (gate + hc[d]);
        }
    }
}

pub fn oracle_hy41_router_topk_f64(
    logits: &[f64],
    bias: &[f64],
    top_k: usize,
    scale: f64,
    norm_probs: bool,
) -> (Vec<(usize, f64)>, f64) {
    let n_exp = logits.len();
    assert_eq!(bias.len(), n_exp);
    let probs: Vec<f64> = logits.iter().map(|&v| oracle_sigmoid_f64(v)).collect();
    let mut ranked: Vec<(usize, f64)> = (0..n_exp).map(|e| (e, probs[e] + bias[e])).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let margin = if top_k < n_exp {
        (ranked[top_k - 1].1 - ranked[top_k].1).abs()
    } else {
        f64::INFINITY
    };
    ranked.truncate(top_k);
    let mut sum_p = 0.0f64;
    for &(e, _) in &ranked {
        sum_p += probs[e];
    }
    let denom = if norm_probs {
        sum_p.max(HY41_ROUTER_NORM_FLOOR_F64)
    } else {
        1.0
    };
    let out: Vec<(usize, f64)> = ranked
        .into_iter()
        .map(|(e, _)| (e, probs[e] * scale / denom))
        .collect();
    (out, margin)
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_dfly21_fuse012_f64(
    blocks: &mut [Vec<f64>],
    anchor_emb: &[f64],
    target_h: &[f64],
    enorm: &[f64],
    hnorm: &[f64],
    eh_proj: &[f64],
    gate: &[f64],
    gate1: &[f64],
    gate2: &[f64],
    rms_eps: f64,
) {
    let d = anchor_emb.len();
    let en = oracle_rmsnorm_f64(anchor_emb, Some(enorm), rms_eps);
    let hn = oracle_rmsnorm_f64(target_h, Some(hnorm), rms_eps);
    let mut cat = Vec::with_capacity(2 * d);
    cat.extend_from_slice(&en);
    cat.extend_from_slice(&hn);
    let fused = oracle_matvec_f64(eh_proj, d, 2 * d, &cat);
    if !blocks.is_empty() {
        for i in 0..d {
            blocks[0][i] += gate[i] * fused[i];
        }
    }
    if blocks.len() > 1 {
        for i in 0..d {
            blocks[1][i] += gate1[i] * fused[i];
        }
    }
    if blocks.len() > 2 {
        for i in 0..d {
            blocks[2][i] += gate2[i] * fused[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_dfly21_logit_correction_slot_f64(
    h_slot: &[f64],
    prev_emb: &[f64],
    base_logits: &[f64],
    hidden_norm: &[f64],
    embed_norm: &[f64],
    gate_proj: &[f64],
    up_proj: &[f64],
    down_proj: &[f64],
    out_proj: &[f64],
    slot_scale: f64,
    conf_w: &[f64],
    conf_b: f64,
    inter: usize,
    rank: usize,
    rms_eps: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let d = h_slot.len();
    let vocab = base_logits.len();
    let hn = oracle_rmsnorm_f64(h_slot, Some(hidden_norm), rms_eps);
    let en = oracle_rmsnorm_f64(prev_emb, Some(embed_norm), rms_eps);
    let mut cat = Vec::with_capacity(2 * d);
    cat.extend_from_slice(&hn);
    cat.extend_from_slice(&en);
    let g = oracle_matvec_f64(gate_proj, inter, 2 * d, &cat);
    let u = oracle_matvec_f64(up_proj, inter, 2 * d, &cat);
    let mut act = vec![0.0f64; inter];
    for i in 0..inter {
        act[i] = oracle_swiglu_unclamped_f64(g[i], u[i]);
    }
    let mut lc_low = oracle_matvec_f64(down_proj, rank, inter, &act);
    for v in &mut lc_low {
        *v *= slot_scale;
    }
    let delta = oracle_matvec_f64(out_proj, vocab, rank, &lc_low);
    let mut logits = vec![0.0f64; vocab];
    for i in 0..vocab {
        logits[i] = base_logits[i] + delta[i];
    }
    let mut conf_dot = conf_b;
    for i in 0..d {
        conf_dot += conf_w[i] * h_slot[i];
    }
    for i in 0..rank {
        conf_dot += conf_w[d + i] * lc_low[i];
    }
    let conf = oracle_sigmoid_f64(conf_dot);
    (logits, lc_low, conf)
}

pub enum SynthGgufVal {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    ArrU32(Vec<u32>),
    ArrI32(Vec<i32>),
    ArrU64(Vec<u64>),
    ArrBool(Vec<bool>),
    ArrStr(Vec<String>),
}

pub struct SynthGgufBuilder {
    kvs: Vec<(String, SynthGgufVal)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl SynthGgufBuilder {
    pub fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn kv(&mut self, key: impl Into<String>, val: SynthGgufVal) {
        self.kvs.push((key.into(), val));
    }

    pub fn tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, ggml_type_id: u32, data: Vec<u8>) {
        self.tensors.push((name.into(), dims, ggml_type_id, data));
    }

    pub fn add_mat(
        &mut self,
        name: String,
        rows: usize,
        cols: usize,
        ty: GgmlType,
        scale: f32,
        r: &mut SimRng,
    ) -> Vec<f64> {
        let raw = oracle_make_random_kquant_blocks(r, ty, rows, cols, scale);
        let row_bytes = raw.len() / rows;
        let mut mat = Vec::with_capacity(rows * cols);
        for row_i in 0..rows {
            mat.extend_from_slice(&oracle_dequant_row_hy41_f64(
                ty,
                &raw[row_i * row_bytes..(row_i + 1) * row_bytes],
                cols,
            ));
        }
        self.tensor(name, vec![cols as u64, rows as u64], ty as u32, raw);
        mat
    }

    pub fn add_f32_vec(&mut self, name: String, dims: Vec<u64>, vals: &[f32]) -> Vec<f64> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.tensor(name, dims, GgmlType::F32 as u32, raw);
        vals.iter().map(|&v| v as f64).collect()
    }

    pub fn build(self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        for (k, v) in &self.kvs {
            write_str(&mut buf, k);
            match v {
                SynthGgufVal::U32(x) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                SynthGgufVal::I32(x) => {
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                SynthGgufVal::F32(x) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                SynthGgufVal::Bool(x) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*x));
                }
                SynthGgufVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut buf, s);
                }
                SynthGgufVal::U64(x) => {
                    buf.extend_from_slice(&10u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                SynthGgufVal::ArrU32(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for x in a {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                SynthGgufVal::ArrI32(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for x in a {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                SynthGgufVal::ArrU64(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&10u32.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for x in a {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                SynthGgufVal::ArrBool(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for x in a {
                        buf.push(u8::from(*x));
                    }
                }
                SynthGgufVal::ArrStr(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for s in a {
                        write_str(&mut buf, s);
                    }
                }
            }
        }

        let align = GGUF_DEFAULT_ALIGNMENT;
        let mut rel_offs = Vec::with_capacity(self.tensors.len());
        let mut cur_off = 0usize;
        for (_, _, _, data) in &self.tensors {
            let rem = cur_off % align;
            if rem != 0 {
                cur_off += align - rem;
            }
            rel_offs.push(cur_off as u64);
            cur_off += data.len();
        }

        for ((name, dims, ty_id, _), &off) in self.tensors.iter().zip(rel_offs.iter()) {
            write_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty_id.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }

        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), 0);
        }
        let data_start = buf.len();
        for ((_, _, _, data), &off) in self.tensors.iter().zip(rel_offs.iter()) {
            let target = data_start + (off as usize);
            if buf.len() < target {
                buf.resize(target, 0);
            }
            buf.extend_from_slice(data);
        }
        buf
    }
}

pub fn build_synth_hy41_tokenizer_gguf_bytes(namespace_tag: &str) -> Vec<u8> {
    let mut b = SynthGgufBuilder::new();
    let mut tokens: Vec<String> = (0..128).map(|i| format!("tok_{i}")).collect();
    let mut types = vec![1i32; 128];
    tokens[0] = format!("<｜hy_start:{namespace_tag}｜>");
    types[0] = 3;
    tokens[1] = format!("<｜hy_middle:{namespace_tag}｜>");
    types[1] = 3;
    tokens[2] = format!("<｜hy_pad:{namespace_tag}｜>");
    types[2] = 3;
    tokens[8] = "<｜hy_EOT｜>".to_string();
    types[8] = 3;
    tokens[9] = format!("<｜hy_mask:{namespace_tag}｜>");
    types[9] = 3;
    tokens[25] = format!("<｜hy_end:{namespace_tag}｜>");
    types[25] = 3;
    tokens[26] = format!("<｜reasoning_mode:{namespace_tag}｜>");
    types[26] = 3;
    tokens[29] = format!("<think:{namespace_tag}>");
    types[29] = 3;
    tokens[30] = format!("</think:{namespace_tag}>");
    types[30] = 3;
    tokens[31] = format!("<tool_call:{namespace_tag}>");
    types[31] = 3;
    tokens[32] = format!("</tool_call:{namespace_tag}>");
    types[32] = 3;
    tokens[33] = format!("<tool_calls:{namespace_tag}>");
    types[33] = 3;
    tokens[34] = format!("</tool_calls:{namespace_tag}>");
    types[34] = 3;
    tokens[35] = format!("<tool_response:{namespace_tag}>");
    types[35] = 3;
    tokens[36] = format!("</tool_response:{namespace_tag}>");
    types[36] = 3;
    tokens[37] = format!("<arg_key:{namespace_tag}>");
    types[37] = 3;
    tokens[38] = format!("</arg_key:{namespace_tag}>");
    types[38] = 3;
    tokens[39] = format!("<arg_value:{namespace_tag}>");
    types[39] = 3;
    tokens[40] = format!("</arg_value:{namespace_tag}>");
    types[40] = 3;
    for ch in b'a'..=b'z' {
        let idx = 48 + (ch - b'a') as usize;
        tokens[idx] = (ch as char).to_string();
    }
    tokens[74] = " ".to_string();
    tokens[75] = "\n".to_string();
    tokens[76] = "hello".to_string();
    tokens[77] = "world".to_string();
    b.kv("general.architecture", SynthGgufVal::Str("hy_v4_flash".to_string()));
    b.kv("tokenizer.ggml.model", SynthGgufVal::Str("gpt2".to_string()));
    b.kv("tokenizer.ggml.pre", SynthGgufVal::Str("hy_v4".to_string()));
    b.kv("tokenizer.ggml.tokens", SynthGgufVal::ArrStr(tokens));
    b.kv("tokenizer.ggml.token_type", SynthGgufVal::ArrI32(types));
    b.kv("tokenizer.ggml.merges", SynthGgufVal::ArrStr(vec!["h e".to_string()]));
    b.kv("tokenizer.ggml.bos_token_id", SynthGgufVal::U32(0));
    b.kv("tokenizer.ggml.eos_token_id", SynthGgufVal::U32(25));
    b.kv("tokenizer.ggml.padding_token_id", SynthGgufVal::U32(2));
    b.kv("tokenizer.ggml.add_bos_token", SynthGgufVal::Bool(false));
    b.kv("tokenizer.ggml.add_eos_token", SynthGgufVal::Bool(false));
    b.build()
}

pub fn build_synth_hy41_engram_gguf_bytes(
    seed: u64,
    ggml_type_id: u32,
    n_rows: usize,
    ple_dim: usize,
) -> (Vec<u8>, Vec<f64>) {
    let mut rng = SimRng::new(seed ^ 0xE96A_0041 ^ (ggml_type_id as u64));
    let mut raw = Vec::new();
    let mut ref_f64 = Vec::with_capacity(n_rows * ple_dim);
    match ggml_type_id {
        20 => {
            for _ in 0..n_rows {
                let row: Vec<f64> = (0..ple_dim).map(|_| rng.signed_f32(0.8) as f64).collect();
                let enc = oracle_quantize_iq4_nl_row(&row);
                ref_f64.extend_from_slice(&independent_dequant_iq4_nl_f64(&enc, ple_dim));
                raw.extend_from_slice(&enc);
            }
        }
        43 => {
            for _ in 0..(n_rows * ple_dim) {
                let code = oracle_f64_to_f8_e4m3(rng.signed_f32(1.5) as f64);
                raw.push(code);
                ref_f64.push(oracle_f8_e4m3_to_f64(code));
            }
        }
        8 => {
            for _ in 0..n_rows {
                let row: Vec<f64> = (0..ple_dim).map(|_| rng.signed_f32(0.8) as f64).collect();
                let enc = oracle_quantize_q8_0_row(&row);
                ref_f64.extend_from_slice(&independent_dequant_q8_0_f64(&enc, ple_dim));
                raw.extend_from_slice(&enc);
            }
        }
        30 => {
            for _ in 0..(n_rows * ple_dim) {
                let bits = oracle_f32_to_bf16_bits(rng.signed_f32(0.8));
                raw.extend_from_slice(&bits.to_le_bytes());
                ref_f64.push(f32::from_bits((bits as u32) << 16) as f64);
            }
        }
        1 => {
            for _ in 0..(n_rows * ple_dim) {
                let bits = oracle_f32_to_f16_bits(rng.signed_f32(0.8));
                raw.extend_from_slice(&bits.to_le_bytes());
                ref_f64.push(oracle_f16_to_f64(bits));
            }
        }
        0 => {
            for _ in 0..(n_rows * ple_dim) {
                let v = rng.signed_f32(0.8);
                raw.extend_from_slice(&v.to_le_bytes());
                ref_f64.push(v as f64);
            }
        }
        other => panic!("unsupported synthetic engram ggml_type_id {other}"),
    }
    let mut b = SynthGgufBuilder::new();
    b.kv("general.architecture", SynthGgufVal::Str("hy_v4_flash".to_string()));
    b.kv("general.type", SynthGgufVal::Str("model".to_string()));
    b.tensor(
        "per_layer_token_embd.weight",
        vec![ple_dim as u64, n_rows as u64],
        ggml_type_id,
        raw,
    );
    (b.build(), ref_f64)
}

pub fn build_synth_dfly21_safetensors_bytes(
    seed: u64,
    n_layers: usize,
    hid: usize,
    q_lora: usize,
    kv_lora: usize,
    n_head: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head: usize,
    ff: usize,
    lc_rank: usize,
    lc_inter: usize,
    lc_slots: usize,
    vocab: usize,
) -> Result<(Vec<u8>, SynthDfly21WeightsF64), String> {
    let mut rng = SimRng::new(seed ^ 0xDF21_5AFE_51A0);
    let mut owned: Vec<(String, SafetensorsDtype, Vec<u64>, Vec<u8>)> = Vec::new();
    let push_bf16 = |dst: &mut Vec<(String, SafetensorsDtype, Vec<u64>, Vec<u8>)>, name: String, shape: Vec<u64>, scale: f32, r: &mut SimRng| {
        let n: usize = shape.iter().map(|&x| x as usize).product();
        let mut bytes = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let bits = oracle_f32_to_bf16_bits(r.signed_f32(scale));
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        dst.push((name, SafetensorsDtype::BF16, shape, bytes));
    };
    let push_norm_bf16 = |dst: &mut Vec<(String, SafetensorsDtype, Vec<u64>, Vec<u8>)>, name: String, n: usize, r: &mut SimRng| {
        let mut bytes = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let bits = oracle_f32_to_bf16_bits(0.85 + 0.3 * r.next_f32());
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        dst.push((name, SafetensorsDtype::BF16, vec![n as u64], bytes));
    };

    let q_head = qk_nope + qk_rope;
    for l in 0..n_layers {
        let p = format!("model.dfly_layers.{l}");
        push_norm_bf16(&mut owned, format!("{p}.input_layernorm.weight"), hid, &mut rng);
        push_norm_bf16(&mut owned, format!("{p}.post_attention_layernorm.weight"), hid, &mut rng);
        push_bf16(&mut owned, format!("{p}.self_attn.q_a_proj.weight"), vec![q_lora as u64, hid as u64], 0.12, &mut rng);
        push_norm_bf16(&mut owned, format!("{p}.self_attn.q_a_layernorm.weight"), q_lora, &mut rng);
        push_bf16(&mut owned, 
            format!("{p}.self_attn.q_b_proj.weight"),
            vec![(n_head * q_head) as u64, q_lora as u64],
            0.12,
            &mut rng,
        );
        push_bf16(&mut owned, 
            format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            vec![(kv_lora + qk_rope) as u64, hid as u64],
            0.12,
            &mut rng,
        );
        push_norm_bf16(&mut owned, format!("{p}.self_attn.kv_a_layernorm.weight"), kv_lora, &mut rng);
        push_bf16(&mut owned, 
            format!("{p}.self_attn.kv_b_proj.weight"),
            vec![(n_head * (qk_nope + v_head)) as u64, kv_lora as u64],
            0.12,
            &mut rng,
        );
        push_bf16(&mut owned, 
            format!("{p}.self_attn.linear_gate.weight"),
            vec![(n_head * v_head) as u64, hid as u64],
            0.12,
            &mut rng,
        );
        push_bf16(&mut owned, 
            format!("{p}.self_attn.learnable_sink_param"),
            vec![n_head as u64],
            0.25,
            &mut rng,
        );
        push_bf16(&mut owned, 
            format!("{p}.self_attn.o_proj.weight"),
            vec![hid as u64, (n_head * v_head) as u64],
            0.12,
            &mut rng,
        );
        push_norm_bf16(&mut owned, format!("{p}.self_attn.post_proj_norm.weight"), hid, &mut rng);
        push_bf16(&mut owned, format!("{p}.mlp.gate_proj.weight"), vec![ff as u64, hid as u64], 0.12, &mut rng);
        push_bf16(&mut owned, format!("{p}.mlp.up_proj.weight"), vec![ff as u64, hid as u64], 0.12, &mut rng);
        push_bf16(&mut owned, format!("{p}.mlp.down_proj.weight"), vec![hid as u64, ff as u64], 0.12, &mut rng);
    }

    push_bf16(&mut owned, "mtp_fusion.eh_proj.weight".to_string(), vec![hid as u64, (2 * hid) as u64], 0.12, &mut rng);
    push_norm_bf16(&mut owned, "mtp_fusion.enorm.weight".to_string(), hid, &mut rng);
    push_norm_bf16(&mut owned, "mtp_fusion.hnorm.weight".to_string(), hid, &mut rng);
    push_bf16(&mut owned, "mtp_fusion.gate".to_string(), vec![hid as u64], 0.2, &mut rng);
    push_bf16(&mut owned, "mtp_fusion.gate1".to_string(), vec![hid as u64], 0.2, &mut rng);
    push_bf16(&mut owned, "mtp_fusion.gate2".to_string(), vec![hid as u64], 0.2, &mut rng);
    push_norm_bf16(&mut owned, "final_norm.weight".to_string(), hid, &mut rng);

    push_norm_bf16(&mut owned, "logit_correction.embed_norm.weight".to_string(), hid, &mut rng);
    push_norm_bf16(&mut owned, "logit_correction.hidden_norm.weight".to_string(), hid, &mut rng);
    push_bf16(&mut owned, 
        "logit_correction.gate_proj.weight".to_string(),
        vec![lc_inter as u64, (2 * hid) as u64],
        0.12,
        &mut rng,
    );
    push_bf16(&mut owned, 
        "logit_correction.up_proj.weight".to_string(),
        vec![lc_inter as u64, (2 * hid) as u64],
        0.12,
        &mut rng,
    );
    push_bf16(&mut owned, 
        "logit_correction.down_proj.weight".to_string(),
        vec![lc_rank as u64, lc_inter as u64],
        0.12,
        &mut rng,
    );
    push_bf16(&mut owned, 
        "logit_correction.out_proj.weight".to_string(),
        vec![vocab as u64, lc_rank as u64],
        0.12,
        &mut rng,
    );
    push_bf16(&mut owned, 
        "logit_correction.slot_scale".to_string(),
        vec![lc_slots as u64],
        0.35,
        &mut rng,
    );
    push_bf16(&mut owned, 
        "confidence_head.proj.weight".to_string(),
        vec![1, (hid + lc_rank) as u64],
        0.15,
        &mut rng,
    );
    push_bf16(&mut owned, "confidence_head.proj.bias".to_string(), vec![1], 0.1, &mut rng);

    let entries: Vec<SafetensorsWriteEntry<'_>> = owned
        .iter()
        .map(|(n, dt, sh, data)| SafetensorsWriteEntry {
            name: n.as_str(),
            dtype: *dt,
            shape: sh.as_slice(),
            data: data.as_slice(),
        })
        .collect();
    let meta = BTreeMap::new();
    let bytes = write_safetensors_bytes(Some(&meta), &entries)?;

    let mut raw_map: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (name, _, sh, data) in &owned {
        let n: usize = sh.iter().map(|&x| x as usize).product();
        raw_map.insert(name.clone(), independent_dequant_bf16_f64(data, n));
    }
    let get = |k: &str| -> Vec<f64> {
        raw_map
            .get(k)
            .cloned()
            .unwrap_or_else(|| panic!("missing synth dfly21 safetensors tensor {k}"))
    };
    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let p = format!("model.dfly_layers.{l}");
        let kv_b_unsplit = get(&format!("{p}.self_attn.kv_b_proj.weight"));
        let (k_b, v_b) = oracle_split_kv_b_f64(&kv_b_unsplit, n_head, qk_nope, v_head, kv_lora);
        layers.push(SynthDfly21LayerF64 {
            input_norm: get(&format!("{p}.input_layernorm.weight")),
            post_attn_norm: get(&format!("{p}.post_attention_layernorm.weight")),
            q_a: get(&format!("{p}.self_attn.q_a_proj.weight")),
            q_a_norm: get(&format!("{p}.self_attn.q_a_layernorm.weight")),
            q_b: get(&format!("{p}.self_attn.q_b_proj.weight")),
            kv_a: get(&format!("{p}.self_attn.kv_a_proj_with_mqa.weight")),
            kv_a_norm: get(&format!("{p}.self_attn.kv_a_layernorm.weight")),
            k_b,
            v_b,
            linear_gate: get(&format!("{p}.self_attn.linear_gate.weight")),
            sinks: get(&format!("{p}.self_attn.learnable_sink_param")),
            o_proj: get(&format!("{p}.self_attn.o_proj.weight")),
            post_proj_norm: get(&format!("{p}.self_attn.post_proj_norm.weight")),
            mlp_gate: get(&format!("{p}.mlp.gate_proj.weight")),
            mlp_up: get(&format!("{p}.mlp.up_proj.weight")),
            mlp_down: get(&format!("{p}.mlp.down_proj.weight")),
        });
    }
    let conf_b_vec = get("confidence_head.proj.bias");
    let ref_w = SynthDfly21WeightsF64 {
        layers,
        mtp_eh_proj: get("mtp_fusion.eh_proj.weight"),
        mtp_enorm: get("mtp_fusion.enorm.weight"),
        mtp_hnorm: get("mtp_fusion.hnorm.weight"),
        mtp_gate: get("mtp_fusion.gate"),
        mtp_gate1: get("mtp_fusion.gate1"),
        mtp_gate2: get("mtp_fusion.gate2"),
        final_norm: get("final_norm.weight"),
        lc_embed_norm: get("logit_correction.embed_norm.weight"),
        lc_hidden_norm: get("logit_correction.hidden_norm.weight"),
        lc_gate: get("logit_correction.gate_proj.weight"),
        lc_up: get("logit_correction.up_proj.weight"),
        lc_down: get("logit_correction.down_proj.weight"),
        lc_out: get("logit_correction.out_proj.weight"),
        lc_slot_scale: get("logit_correction.slot_scale"),
        conf_w: get("confidence_head.proj.weight"),
        conf_b: conf_b_vec[0],
    };
    Ok((bytes, ref_w))
}

pub fn oracle_ortho_proj_4stream_f64(
    x: &mut [f64],
    hid: usize,
    rank: usize,
    basis: &[f64],
    thresholds: &[f64],
    strength: f64,
    half_space: bool,
) {
    assert_eq!(x.len() % hid, 0);
    if strength == 0.0 || rank == 0 {
        return;
    }
    assert_eq!(basis.len(), rank * hid);
    assert_eq!(thresholds.len(), rank);
    let mut coeffs = vec![0.0f64; rank];
    for row in x.chunks_exact_mut(hid) {
        for j in 0..rank {
            let dj = &basis[j * hid..(j + 1) * hid];
            let mut dot = 0.0f64;
            for c in 0..hid {
                dot += row[c] * dj[c];
            }
            let proj = if half_space {
                (dot - thresholds[j]).max(0.0)
            } else {
                dot
            };
            coeffs[j] = strength * proj;
        }
        for j in 0..rank {
            let cf = coeffs[j];
            if cf == 0.0 {
                continue;
            }
            let dj = &basis[j * hid..(j + 1) * hid];
            for c in 0..hid {
                row[c] -= cf * dj[c];
            }
        }
    }
}

pub fn oracle_split_kv_b_f64(
    kv_b_unsplit: &[f64],
    n_head: usize,
    qk_nope: usize,
    v_head: usize,
    kv_lora: usize,
) -> (Vec<f64>, Vec<f64>) {
    let head_rows = qk_nope + v_head;
    assert_eq!(kv_b_unsplit.len(), n_head * head_rows * kv_lora);
    let mut k_b = vec![0.0f64; n_head * kv_lora * qk_nope];
    let mut v_b = vec![0.0f64; n_head * v_head * kv_lora];
    for h in 0..n_head {
        let base_row = h * head_rows;
        for i in 0..qk_nope {
            for k in 0..kv_lora {
                k_b[(h * kv_lora + k) * qk_nope + i] = kv_b_unsplit[(base_row + i) * kv_lora + k];
            }
        }
        for j in 0..v_head {
            let src = &kv_b_unsplit[(base_row + qk_nope + j) * kv_lora..(base_row + qk_nope + j + 1) * kv_lora];
            let dst = &mut v_b[(h * v_head + j) * kv_lora..(h * v_head + j + 1) * kv_lora];
            dst.copy_from_slice(src);
        }
    }
    (k_b, v_b)
}

#[derive(Clone, Debug)]
pub struct SynthHy41Cfg {
    pub n_layers: usize,
    pub nextn_predict_layers: usize,
    pub leading_dense: usize,
    pub hid: usize,
    pub dense_ff: usize,
    pub vocab: usize,
    pub hc_mult: usize,
    pub hc_eps: f64,
    pub hc_mag: f64,
    pub rms_eps: f64,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub heads_dsa: usize,
    pub heads_swa: usize,
    pub is_swa: Vec<bool>,
    pub window: usize,
    pub theta_dsa: f64,
    pub theta_swa: f64,
    pub n_idx_head: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub idx_kpool: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub latent_dim: usize,
    pub exp_ff: usize,
    pub shared_ff: usize,
    pub routed_scale: f64,
    pub swiglu_limit: f64,
    pub engram_layers: Vec<usize>,
    pub ple_n_head: usize,
    pub ple_dim: usize,
    pub ple_pad_id: i32,
    pub exp_ty: GgmlType,
    pub exp_gate_ty: GgmlType,
    pub exp_up_ty: GgmlType,
    pub exp_down_ty: GgmlType,
    pub dense_ffn_ty: GgmlType,
    pub attn_proj_ty: GgmlType,
    pub engram_ty_id: u32,
    pub namespace_tag: String,
}

impl SynthHy41Cfg {
    pub fn mini(exp_ty: GgmlType, engram_ty_id: u32, with_nextn: bool, namespace_tag: &str) -> Self {
        Self {
            n_layers: 2,
            nextn_predict_layers: usize::from(with_nextn),
            leading_dense: 1,
            hid: 256,
            dense_ff: 256,
            vocab: 128,
            hc_mult: HY41_HC_MULT,
            hc_eps: HY41_HC_EPS_F64,
            hc_mag: HY41_HC_MAG_F64,
            rms_eps: 1e-5,
            q_lora: 64,
            kv_lora: 64,
            qk_nope: 64,
            qk_rope: 64,
            v_head: 64,
            heads_dsa: 2,
            heads_swa: 4,
            is_swa: vec![false, true],
            window: 4,
            theta_dsa: 10_000_000.0,
            theta_swa: 10_000.0,
            n_idx_head: 2,
            idx_dim: 128,
            idx_topk: 8,
            idx_kpool: 4,
            n_experts: 6,
            top_k: 2,
            latent_dim: 256,
            exp_ff: 256,
            shared_ff: 256,
            routed_scale: 3.998,
            swiglu_limit: HY41_SWIGLU_LIMIT_F64,
            engram_layers: vec![1],
            ple_n_head: 2,
            ple_dim: 96,
            ple_pad_id: 2,
            exp_ty,
            exp_gate_ty: exp_ty,
            exp_up_ty: exp_ty,
            exp_down_ty: exp_ty,
            dense_ffn_ty: GgmlType::Q8_0,
            attn_proj_ty: GgmlType::Q8_0,
            engram_ty_id,
            namespace_tag: namespace_tag.to_string(),
        }
    }

    pub fn mini_ista_gsq_rco(profile: usize) -> Self {
        let (exp_gate_ty, exp_up_ty, exp_down_ty, dense_ffn_ty, attn_proj_ty, engram_ty_id) =
            match profile % 3 {
                0 => (
                    GgmlType::Q3_K,
                    GgmlType::Q3_K,
                    GgmlType::Q4_K,
                    GgmlType::Q4_K,
                    GgmlType::IQ4_XS,
                    30u32,
                ),
                1 => (
                    GgmlType::Q2_K,
                    GgmlType::Q3_K,
                    GgmlType::Q3_K,
                    GgmlType::IQ4_XS,
                    GgmlType::Q3_K,
                    30u32,
                ),
                _ => (
                    GgmlType::Q2_K,
                    GgmlType::Q2_K,
                    GgmlType::Q4_K,
                    GgmlType::Q3_K,
                    GgmlType::Q4_K,
                    20u32,
                ),
            };
        let mut cfg = Self::mini(exp_gate_ty, engram_ty_id, false, "opensource");
        cfg.exp_gate_ty = exp_gate_ty;
        cfg.exp_up_ty = exp_up_ty;
        cfg.exp_down_ty = exp_down_ty;
        cfg.dense_ffn_ty = dense_ffn_ty;
        cfg.attn_proj_ty = attn_proj_ty;
        cfg
    }

    pub fn mini_miri(engram_ty_id: u32, with_nextn: bool, namespace_tag: &str) -> Self {
        Self {
            n_layers: 2,
            nextn_predict_layers: usize::from(with_nextn),
            leading_dense: 1,
            hid: 32,
            dense_ff: 32,
            vocab: 40,
            hc_mult: HY41_HC_MULT,
            hc_eps: HY41_HC_EPS_F64,
            hc_mag: HY41_HC_MAG_F64,
            rms_eps: 1e-5,
            q_lora: 32,
            kv_lora: 32,
            qk_nope: 32,
            qk_rope: 32,
            v_head: 32,
            heads_dsa: 1,
            heads_swa: 2,
            is_swa: vec![false, true],
            window: 4,
            theta_dsa: 10_000_000.0,
            theta_swa: 10_000.0,
            n_idx_head: 1,
            idx_dim: 64,
            idx_topk: 4,
            idx_kpool: 2,
            n_experts: 2,
            top_k: 1,
            latent_dim: 32,
            exp_ff: 32,
            shared_ff: 32,
            routed_scale: 3.998,
            swiglu_limit: HY41_SWIGLU_LIMIT_F64,
            engram_layers: vec![1],
            ple_n_head: 1,
            ple_dim: 32,
            ple_pad_id: 2,
            exp_ty: GgmlType::Q8_0,
            exp_gate_ty: GgmlType::Q8_0,
            exp_up_ty: GgmlType::Q8_0,
            exp_down_ty: GgmlType::Q8_0,
            dense_ffn_ty: GgmlType::Q8_0,
            attn_proj_ty: GgmlType::Q8_0,
            engram_ty_id,
            namespace_tag: namespace_tag.to_string(),
        }
    }
}

pub struct SynthHy41IndexerF64 {
    pub attn_k: Vec<f64>,
    pub k_norm: Vec<f64>,
    pub attn_q_b: Vec<f64>,
    pub proj: Vec<f64>,
    pub comp_ape: Vec<f64>,
    pub comp_norm: Vec<f64>,
    pub comp_gate: Vec<f64>,
    pub comp_value: Vec<f64>,
}

pub struct SynthHy41EngramLayerF64 {
    pub kv: Vec<f64>,
    pub kv_b: Vec<f64>,
    pub gate: Vec<f64>,
    pub lookup_norm: Vec<f64>,
    pub hc_scale: Vec<f64>,
    pub pre_gamma: Vec<f64>,
}

pub enum SynthHy41FfnF64 {
    Dense {
        gate: Vec<f64>,
        up: Vec<f64>,
        down: Vec<f64>,
    },
    LatentMoe {
        router_w: Vec<f64>,
        router_b: Vec<f64>,
        routed_down: Vec<f64>,
        routed_up: Vec<f64>,
        exp_gate: Vec<Vec<f64>>,
        exp_up: Vec<Vec<f64>>,
        exp_down: Vec<Vec<f64>>,
        sh_gate: Vec<f64>,
        sh_up: Vec<f64>,
        sh_down: Vec<f64>,
    },
}

pub struct SynthHy41LayerF64 {
    pub is_swa: bool,
    pub n_head: usize,
    pub hc_attn_fn: Vec<f64>,
    pub hc_attn_scale: Vec<f64>,
    pub hc_attn_base: Vec<f64>,
    pub attn_norm: Vec<f64>,
    pub q_a: Vec<f64>,
    pub q_a_norm: Vec<f64>,
    pub q_b: Vec<f64>,
    pub kv_a_mqa: Vec<f64>,
    pub kv_a_norm: Vec<f64>,
    pub k_b: Vec<f64>,
    pub v_b: Vec<f64>,
    pub attn_gate: Vec<f64>,
    pub attn_sinks: Vec<f64>,
    pub attn_output: Vec<f64>,
    pub post_attention_norm: Vec<f64>,
    pub indexer: Option<SynthHy41IndexerF64>,
    pub hc_ffn_fn: Vec<f64>,
    pub hc_ffn_scale: Vec<f64>,
    pub hc_ffn_base: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub post_ffw_norm: Vec<f64>,
    pub ffn: SynthHy41FfnF64,
    pub engram: Option<SynthHy41EngramLayerF64>,
}

pub struct SynthHy41WeightsF64 {
    pub cfg: SynthHy41Cfg,
    pub token_embd: Vec<f64>,
    pub output_w: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub output_hc_fn: Vec<f64>,
    pub output_hc_scale: Vec<f64>,
    pub output_hc_base: Vec<f64>,
    pub layers: Vec<SynthHy41LayerF64>,
    pub ple_mults: Vec<u64>,
    pub ple_offs: Vec<u64>,
    pub ple_primes: Vec<u64>,
    pub engram_token_map: Vec<i32>,
    pub engram_rows_f64: Vec<f64>,
}

pub struct SynthHy41AttnCacheF64 {
    pub is_swa: bool,
    pub window: usize,
    pub row_dim: usize,
    pub kcache: Vec<f64>,
    pub ivg: Vec<f64>,
    pub pooled: Vec<f64>,
}

impl SynthHy41AttnCacheF64 {
    pub fn new(is_swa: bool, window: usize, kv_lora: usize, qk_rope: usize) -> Self {
        let row_dim = kv_lora + qk_rope;
        let kcache = if is_swa {
            vec![0.0f64; window * row_dim]
        } else {
            Vec::new()
        };
        Self {
            is_swa,
            window,
            row_dim,
            kcache,
            ivg: Vec::new(),
            pooled: Vec::new(),
        }
    }

    pub fn write_slot(&mut self, pos: usize, kv_cmpr: &[f64], k_pe: &[f64]) {
        let kl = kv_cmpr.len();
        let slot = if self.is_swa { pos % self.window } else { pos };
        let need = (slot + 1) * self.row_dim;
        if self.kcache.len() < need {
            self.kcache.resize(need, 0.0);
        }
        let off = slot * self.row_dim;
        self.kcache[off..off + kl].copy_from_slice(kv_cmpr);
        self.kcache[off + kl..off + self.row_dim].copy_from_slice(k_pe);
    }

    pub fn read_slot(&self, pos: usize) -> &[f64] {
        let slot = if self.is_swa { pos % self.window } else { pos };
        let off = slot * self.row_dim;
        &self.kcache[off..off + self.row_dim]
    }
}

pub struct OracleHy41StepOut {
    pub logits: Vec<f64>,
    pub final_hidden: Vec<f64>,
    pub x_4stream: Vec<f64>,
    pub routed_top_k: Vec<Vec<(usize, f64)>>,
    pub min_router_margin: f64,
    pub min_top1_margin: f64,
}

pub struct OracleOrthoLayerF64<'a> {
    pub rank: usize,
    pub basis: &'a [f64],
    pub thresholds: &'a [f64],
}

pub fn oracle_quantize_dequant_q8k_f64(x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len() % QK_K, 0);
    let mut out = vec![0.0f64; x.len()];
    for (bi, chunk) in x.chunks_exact(QK_K).enumerate() {
        let mut amax = 0.0f64;
        let mut max_v = 0.0f64;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_v = v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let iscale = -127.0f64 / max_v;
        let d = 1.0f64 / iscale;
        let dst = &mut out[bi * QK_K..(bi + 1) * QK_K];
        for j in 0..QK_K {
            let q = (iscale * chunk[j]).round_ties_even().clamp(-127.0, 127.0);
            dst[j] = d * q;
        }
    }
    out
}

pub fn oracle_quantize_dequant_q8_0_act_f64(x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len() % QK_Q8_0, 0);
    let mut out = vec![0.0f64; x.len()];
    for (bi, chunk) in x.chunks_exact(QK_Q8_0).enumerate() {
        let mut amax = 0.0f64;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let d = amax / 127.0f64;
        let id = 127.0f64 / amax;
        let dst = &mut out[bi * QK_Q8_0..(bi + 1) * QK_Q8_0];
        for j in 0..QK_Q8_0 {
            let q = (chunk[j] * id).round_ties_even().clamp(-127.0, 127.0);
            dst[j] = d * q;
        }
    }
    out
}

pub fn oracle_hy41_forward_f64(
    w: &SynthHy41WeightsF64,
    caches: &mut [SynthHy41AttnCacheF64],
    tok_history: &mut Vec<i32>,
    tokens: &[i32],
    use_engram: bool,
    ortho_layers: &BTreeMap<usize, OracleOrthoLayerF64<'_>>,
    ortho_strength: f64,
    ortho_half_space: bool,
) -> OracleHy41StepOut {
    oracle_hy41_forward_f64_inner(
        w,
        caches,
        tok_history,
        tokens,
        use_engram,
        ortho_layers,
        ortho_strength,
        ortho_half_space,
        false,
    )
}

pub fn oracle_hy41_forward_f64_r4_moe(
    w: &SynthHy41WeightsF64,
    caches: &mut [SynthHy41AttnCacheF64],
    tok_history: &mut Vec<i32>,
    tokens: &[i32],
    use_engram: bool,
    ortho_layers: &BTreeMap<usize, OracleOrthoLayerF64<'_>>,
    ortho_strength: f64,
    ortho_half_space: bool,
) -> OracleHy41StepOut {
    oracle_hy41_forward_f64_inner(
        w,
        caches,
        tok_history,
        tokens,
        use_engram,
        ortho_layers,
        ortho_strength,
        ortho_half_space,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn oracle_hy41_forward_f64_inner(
    w: &SynthHy41WeightsF64,
    caches: &mut [SynthHy41AttnCacheF64],
    tok_history: &mut Vec<i32>,
    tokens: &[i32],
    use_engram: bool,
    ortho_layers: &BTreeMap<usize, OracleOrthoLayerF64<'_>>,
    ortho_strength: f64,
    ortho_half_space: bool,
    quantize_moe_r4: bool,
) -> OracleHy41StepOut {
    let cfg = &w.cfg;
    let t = tokens.len();
    let hid = cfg.hid;
    let nhc = cfg.hc_mult;
    let q_head = cfg.qk_nope + cfg.qk_rope;
    let kv_row = cfg.kv_lora + cfg.qk_rope;
    let attn_scale = 1.0f64 / (q_head as f64).sqrt();
    let p0 = tok_history.len();
    tok_history.extend_from_slice(tokens);

    let mut x = vec![0.0f64; t * nhc * hid];
    for (ti, &tok) in tokens.iter().enumerate() {
        let row = &w.token_embd[(tok as usize) * hid..(tok as usize + 1) * hid];
        for h in 0..nhc {
            x[(ti * nhc + h) * hid..(ti * nhc + h + 1) * hid].copy_from_slice(row);
        }
    }

    let mut routed_top_k: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut min_router_margin = f64::INFINITY;

    for il in 0..cfg.n_layers {
        let ly = &w.layers[il];

        if use_engram {
            if let Some(ref eng) = ly.engram {
                let mo = cfg
                    .engram_layers
                    .iter()
                    .position(|&l| l == il)
                    .expect("engram layer index");
                let n_head_e = cfg.ple_n_head;
                let n_cols = 2 * n_head_e;
                let mults = [
                    w.ple_mults[mo * 3],
                    w.ple_mults[mo * 3 + 1],
                    w.ple_mults[mo * 3 + 2],
                ];
                let primes = &w.ple_primes[mo * n_cols..(mo + 1) * n_cols];
                let offs = &w.ple_offs[mo * n_cols..(mo + 1) * n_cols];
                for ti in 0..t {
                    let (rids, alive) = oracle_engram_hash_single(
                        &mults,
                        primes,
                        offs,
                        &w.engram_token_map,
                        cfg.ple_pad_id,
                        tok_history,
                        p0 + ti,
                        n_head_e,
                    );
                    let mut raw_rows = Vec::with_capacity(n_cols * cfg.ple_dim);
                    for &rid in &rids {
                        let r = rid as usize;
                        raw_rows.extend_from_slice(&w.engram_rows_f64[r * cfg.ple_dim..(r + 1) * cfg.ple_dim]);
                    }
                    oracle_engram_apply_gguf_f64(
                        &mut x[ti * nhc * hid..(ti + 1) * nhc * hid],
                        &raw_rows,
                        alive,
                        &eng.lookup_norm,
                        &eng.kv,
                        &eng.kv_b,
                        &eng.gate,
                        &eng.hc_scale,
                        &eng.pre_gamma,
                        hid,
                        nhc,
                        n_cols,
                        cfg.ple_dim,
                    );
                }
            }
        }

        let nh = ly.n_head;
        let theta = if ly.is_swa { cfg.theta_swa } else { cfg.theta_dsa };
        let mut cur_all = vec![0.0f64; t * hid];
        let mut post_attn_all = vec![0.0f64; t * nhc];
        for ti in 0..t {
            let (cn, post_opt) = oracle_hc_pre_mix_norm_f64(
                &x[ti * nhc * hid..(ti + 1) * nhc * hid],
                &ly.hc_attn_fn,
                &ly.hc_attn_scale,
                &ly.hc_attn_base,
                Some(&ly.attn_norm),
                2 * nhc,
                hid,
                nhc,
                cfg.rms_eps,
                cfg.hc_eps,
                cfg.hc_mag,
            );
            cur_all[ti * hid..(ti + 1) * hid].copy_from_slice(&cn);
            post_attn_all[ti * nhc..(ti + 1) * nhc].copy_from_slice(&post_opt.expect("post"));
        }

        let mut qr_all = vec![0.0f64; t * cfg.q_lora];
        let mut qa_all = vec![0.0f64; t * nh * kv_row];
        let mut gate_all = vec![0.0f64; t * nh * cfg.v_head];
        let mut swa_kv_stage = vec![0.0f64; t * kv_row];

        for ti in 0..t {
            let pos = p0 + ti;
            let cur = &cur_all[ti * hid..(ti + 1) * hid];
            let q_a = oracle_matvec_f64(&ly.q_a, cfg.q_lora, hid, cur);
            let qr = oracle_rmsnorm_f64(&q_a, Some(&ly.q_a_norm), cfg.rms_eps);
            qr_all[ti * cfg.q_lora..(ti + 1) * cfg.q_lora].copy_from_slice(&qr);
            let q_b = oracle_matvec_f64(&ly.q_b, nh * q_head, cfg.q_lora, &qr);
            let gate = oracle_matvec_f64(&ly.attn_gate, nh * cfg.v_head, hid, cur);
            gate_all[ti * nh * cfg.v_head..(ti + 1) * nh * cfg.v_head].copy_from_slice(&gate);

            let kv_a = oracle_matvec_f64(&ly.kv_a_mqa, kv_row, hid, cur);
            let kv_norm = oracle_rmsnorm_f64(&kv_a[..cfg.kv_lora], Some(&ly.kv_a_norm), cfg.rms_eps);
            let mut k_pe = kv_a[cfg.kv_lora..kv_row].to_vec();
            oracle_rope_interleaved_f64(&mut k_pe, pos, theta);
            if ly.is_swa {
                swa_kv_stage[ti * kv_row..ti * kv_row + cfg.kv_lora].copy_from_slice(&kv_norm);
                swa_kv_stage[ti * kv_row + cfg.kv_lora..(ti + 1) * kv_row].copy_from_slice(&k_pe);
            } else {
                caches[il].write_slot(pos, &kv_norm, &k_pe);
            }

            for h in 0..nh {
                let qb_h = &q_b[h * q_head..(h + 1) * q_head];
                let kb_h = &ly.k_b[h * cfg.kv_lora * cfg.qk_nope..(h + 1) * cfg.kv_lora * cfg.qk_nope];
                let qa_nope = oracle_matvec_f64(kb_h, cfg.kv_lora, cfg.qk_nope, &qb_h[..cfg.qk_nope]);
                let mut q_pe = qb_h[cfg.qk_nope..q_head].to_vec();
                oracle_rope_interleaved_f64(&mut q_pe, pos, theta);
                let dst = &mut qa_all[(ti * nh + h) * kv_row..(ti * nh + h + 1) * kv_row];
                dst[..cfg.kv_lora].copy_from_slice(&qa_nope);
                dst[cfg.kv_lora..kv_row].copy_from_slice(&q_pe);
            }
        }

        let mut sparse_keys: Option<Vec<Vec<usize>>> = None;
        if let Some(ref idx) = ly.indexer {
            let idx_dim = cfg.idx_dim;
            let kpool = cfg.idx_kpool;
            let rope_start = idx_dim - cfg.qk_rope;
            let need_ivg = (p0 + t) * (2 * idx_dim);
            if caches[il].ivg.len() < need_ivg {
                caches[il].ivg.resize(need_ivg, 0.0);
            }
            for ti in 0..t {
                let cur = &cur_all[ti * hid..(ti + 1) * hid];
                let ik_f = oracle_matvec_f64(&idx.attn_k, idx_dim, hid, cur);
                let ik_h = oracle_rmsnorm_f64(&ik_f, Some(&idx.k_norm), cfg.rms_eps);
                let iv_f = oracle_matvec_f64(&idx.comp_value, idx_dim, idx_dim, &ik_h);
                let ig_f = oracle_matvec_f64(&idx.comp_gate, idx_dim, idx_dim, &ik_h);
                let off = (p0 + ti) * (2 * idx_dim);
                caches[il].ivg[off..off + idx_dim].copy_from_slice(&iv_f);
                caches[il].ivg[off + idx_dim..off + 2 * idx_dim].copy_from_slice(&ig_f);
            }
            let g_lo = p0 / kpool;
            let n_grp_total = (p0 + t) / kpool;
            if n_grp_total > g_lo {
                if caches[il].pooled.len() < n_grp_total * idx_dim {
                    caches[il].pooled.resize(n_grp_total * idx_dim, 0.0);
                }
                for g in g_lo..n_grp_total {
                    let mut acc = vec![0.0f64; idx_dim];
                    for d in 0..idx_dim {
                        let mut lg = vec![0.0f64; kpool];
                        let mut mx = f64::NEG_INFINITY;
                        for j in 0..kpool {
                            let v = caches[il].ivg[(kpool * g + j) * (2 * idx_dim) + idx_dim + d]
                                + idx.comp_ape[j * idx_dim + d];
                            lg[j] = v;
                            if v > mx {
                                mx = v;
                            }
                        }
                        let mut s = 0.0f64;
                        for j in 0..kpool {
                            lg[j] = (lg[j] - mx).exp();
                            s += lg[j];
                        }
                        let mut wv = 0.0f64;
                        for j in 0..kpool {
                            wv += (lg[j] / s) * caches[il].ivg[(kpool * g + j) * (2 * idx_dim) + d];
                        }
                        acc[d] = wv;
                    }
                    let mut normed = oracle_rmsnorm_f64(&acc, Some(&idx.comp_norm), cfg.rms_eps);
                    oracle_rope_interleaved_f64(&mut normed[rope_start..idx_dim], kpool * g, theta);
                    caches[il].pooled[g * idx_dim..(g + 1) * idx_dim].copy_from_slice(&normed);
                }
            }
            if p0 + t > cfg.idx_topk {
                let n_ih = cfg.n_idx_head;
                let hscale = 1.0f64 / ((idx_dim * n_ih) as f64).sqrt();
                let n_top = cfg.idx_topk / kpool - 1;
                let mut per_tok = Vec::with_capacity(t);
                for ti in 0..t {
                    let pos = p0 + ti;
                    let grp = pos / kpool;
                    let cur = &cur_all[ti * hid..(ti + 1) * hid];
                    let qr = &qr_all[ti * cfg.q_lora..(ti + 1) * cfg.q_lora];
                    let mut iq = oracle_matvec_f64(&idx.attn_q_b, n_ih * idx_dim, cfg.q_lora, qr);
                    let hw = oracle_matvec_f64(&idx.proj, n_ih, hid, cur);
                    for h in 0..n_ih {
                        oracle_rope_interleaved_f64(
                            &mut iq[h * idx_dim + rope_start..(h + 1) * idx_dim],
                            pos,
                            theta,
                        );
                    }
                    if grp <= n_top {
                        per_tok.push((0..=pos).collect());
                    } else {
                        let mut scored: Vec<(f64, usize)> = (0..grp)
                            .map(|g| {
                                let pk = &caches[il].pooled[g * idx_dim..(g + 1) * idx_dim];
                                let mut res = 0.0f64;
                                for h in 0..n_ih {
                                    let qh = &iq[h * idx_dim..(h + 1) * idx_dim];
                                    let mut ds = 0.0f64;
                                    for d in 0..idx_dim {
                                        ds += qh[d] * pk[d];
                                    }
                                    res += ds.max(0.0) * hw[h] * hscale;
                                }
                                (res, g)
                            })
                            .collect();
                        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        let mut kl = Vec::with_capacity(cfg.idx_topk);
                        for &(_, g) in scored.iter().take(n_top) {
                            for j in 0..kpool {
                                kl.push(g * kpool + j);
                            }
                        }
                        for p_own in (grp * kpool)..=pos {
                            kl.push(p_own);
                        }
                        per_tok.push(kl);
                    }
                }
                sparse_keys = Some(per_tok);
            }
        }

        for ti in 0..t {
            let pos = p0 + ti;
            if ly.is_swa {
                let st = &swa_kv_stage[ti * kv_row..(ti + 1) * kv_row];
                caches[il].write_slot(pos, &st[..cfg.kv_lora], &st[cfg.kv_lora..kv_row]);
            }
            let (lo, hi_inc) = if ly.is_swa {
                ((pos + 1).saturating_sub(cfg.window), pos)
            } else {
                (0usize, pos)
            };
            let mut o_buf = vec![0.0f64; nh * cfg.v_head];
            for h in 0..nh {
                let qa_h = &qa_all[(ti * nh + h) * kv_row..(ti * nh + h + 1) * kv_row];
                let keys: Vec<usize> = if let Some(ref sk) = sparse_keys {
                    sk[ti].clone()
                } else {
                    (lo..=hi_inc).collect()
                };
                let mut scores = Vec::with_capacity(keys.len());
                let mut max_s = ly.attn_sinks[h];
                for &kp in &keys {
                    let kr = caches[il].read_slot(kp);
                    let mut dot = 0.0f64;
                    for i in 0..kv_row {
                        dot += qa_h[i] * kr[i];
                    }
                    let s = dot * attn_scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push((kp, s));
                }
                let mut l_sum = (ly.attn_sinks[h] - max_s).exp();
                let mut ctx_h = vec![0.0f64; cfg.kv_lora];
                for &(kp, s) in &scores {
                    let we = (s - max_s).exp();
                    l_sum += we;
                    let vr = caches[il].read_slot(kp);
                    for d in 0..cfg.kv_lora {
                        ctx_h[d] += we * vr[d];
                    }
                }
                for v in &mut ctx_h {
                    *v /= l_sum;
                }
                let vb_h = &ly.v_b[h * cfg.v_head * cfg.kv_lora..(h + 1) * cfg.v_head * cfg.kv_lora];
                let v_out = oracle_matvec_f64(vb_h, cfg.v_head, cfg.kv_lora, &ctx_h);
                let g_base = (ti * nh + h) * cfg.v_head;
                for j in 0..cfg.v_head {
                    o_buf[h * cfg.v_head + j] = v_out[j] * oracle_sigmoid_f64(gate_all[g_base + j]);
                }
            }
            let o_proj = oracle_matvec_f64(&ly.attn_output, hid, nh * cfg.v_head, &o_buf);
            oracle_add_rms_post_f64(
                &o_proj,
                None,
                &ly.post_attention_norm,
                &mut x[ti * nhc * hid..(ti + 1) * nhc * hid],
                &post_attn_all[ti * nhc..(ti + 1) * nhc],
                hid,
                nhc,
                cfg.rms_eps,
            );
        }

        for ti in 0..t {
            let (cur, post_opt) = oracle_hc_pre_mix_norm_f64(
                &x[ti * nhc * hid..(ti + 1) * nhc * hid],
                &ly.hc_ffn_fn,
                &ly.hc_ffn_scale,
                &ly.hc_ffn_base,
                Some(&ly.ffn_norm),
                2 * nhc,
                hid,
                nhc,
                cfg.rms_eps,
                cfg.hc_eps,
                cfg.hc_mag,
            );
            let post = post_opt.expect("post ffn");
            match &ly.ffn {
                SynthHy41FfnF64::Dense { gate, up, down } => {
                    let g = oracle_matvec_f64(gate, cfg.dense_ff, hid, &cur);
                    let u = oracle_matvec_f64(up, cfg.dense_ff, hid, &cur);
                    let act: Vec<f64> = (0..cfg.dense_ff)
                        .map(|i| oracle_swiglu_unclamped_f64(g[i], u[i]))
                        .collect();
                    let dn = oracle_matvec_f64(down, hid, cfg.dense_ff, &act);
                    oracle_add_rms_post_f64(
                        &dn,
                        None,
                        &ly.post_ffw_norm,
                        &mut x[ti * nhc * hid..(ti + 1) * nhc * hid],
                        &post,
                        hid,
                        nhc,
                        cfg.rms_eps,
                    );
                }
                SynthHy41FfnF64::LatentMoe {
                    router_w,
                    router_b,
                    routed_down,
                    routed_up,
                    exp_gate,
                    exp_up,
                    exp_down,
                    sh_gate,
                    sh_up,
                    sh_down,
                } => {
                    let r_logits = oracle_matvec_f64(router_w, cfg.n_experts, hid, &cur);
                    let (chosen, r_margin) = oracle_hy41_router_topk_f64(
                        &r_logits,
                        router_b,
                        cfg.top_k,
                        cfg.routed_scale,
                        true,
                    );
                    if r_margin < min_router_margin {
                        min_router_margin = r_margin;
                    }
                    let z_in = oracle_matvec_f64(routed_down, cfg.latent_dim, hid, &cur);
                    let z_q_gate = if quantize_moe_r4 {
                        if cfg.exp_gate_ty == GgmlType::Q8_0 {
                            oracle_quantize_dequant_q8_0_act_f64(&z_in)
                        } else {
                            oracle_quantize_dequant_q8k_f64(&z_in)
                        }
                    } else {
                        Vec::new()
                    };
                    let z_q_up = if quantize_moe_r4 {
                        if cfg.exp_up_ty == GgmlType::Q8_0 {
                            oracle_quantize_dequant_q8_0_act_f64(&z_in)
                        } else {
                            oracle_quantize_dequant_q8k_f64(&z_in)
                        }
                    } else {
                        Vec::new()
                    };
                    let z_for_gate = if quantize_moe_r4 { &z_q_gate } else { &z_in };
                    let z_for_up = if quantize_moe_r4 { &z_q_up } else { &z_in };
                    let mut z_out = vec![0.0f64; cfg.latent_dim];
                    for &(eid, weight) in &chosen {
                        let eg = oracle_matvec_f64(&exp_gate[eid], cfg.exp_ff, cfg.latent_dim, z_for_gate);
                        let eu = oracle_matvec_f64(&exp_up[eid], cfg.exp_ff, cfg.latent_dim, z_for_up);
                        let act: Vec<f64> = (0..cfg.exp_ff)
                            .map(|i| oracle_swiglu_clamped_f64(eg[i], eu[i], cfg.swiglu_limit))
                            .collect();
                        let act_q = if quantize_moe_r4 {
                            if cfg.exp_down_ty == GgmlType::Q8_0 {
                                oracle_quantize_dequant_q8_0_act_f64(&act)
                            } else {
                                oracle_quantize_dequant_q8k_f64(&act)
                            }
                        } else {
                            Vec::new()
                        };
                        let act_for_dn = if quantize_moe_r4 { &act_q } else { &act };
                        let ed = oracle_matvec_f64(&exp_down[eid], cfg.latent_dim, cfg.exp_ff, act_for_dn);
                        for d in 0..cfg.latent_dim {
                            z_out[d] += weight * ed[d];
                        }
                    }
                    routed_top_k.push(chosen);
                    let f_routed = oracle_matvec_f64(routed_up, hid, cfg.latent_dim, &z_out);
                    let sg = oracle_matvec_f64(sh_gate, cfg.shared_ff, hid, &cur);
                    let su = oracle_matvec_f64(sh_up, cfg.shared_ff, hid, &cur);
                    let s_act: Vec<f64> = (0..cfg.shared_ff)
                        .map(|i| oracle_swiglu_unclamped_f64(sg[i], su[i]))
                        .collect();
                    let f_shared = oracle_matvec_f64(sh_down, hid, cfg.shared_ff, &s_act);
                    oracle_add_rms_post_f64(
                        &f_routed,
                        Some(&f_shared),
                        &ly.post_ffw_norm,
                        &mut x[ti * nhc * hid..(ti + 1) * nhc * hid],
                        &post,
                        hid,
                        nhc,
                        cfg.rms_eps,
                    );
                }
            }
        }

        if let Some(ol) = ortho_layers.get(&il) {
            oracle_ortho_proj_4stream_f64(
                &mut x,
                hid,
                ol.rank,
                ol.basis,
                ol.thresholds,
                ortho_strength,
                ortho_half_space,
            );
        }
    }

    let mut final_hidden = vec![0.0f64; t * hid];
    let mut logits = vec![0.0f64; t * cfg.vocab];
    let mut min_top1_margin = f64::INFINITY;
    for ti in 0..t {
        let (hfin, _) = oracle_hc_pre_mix_norm_f64(
            &x[ti * nhc * hid..(ti + 1) * nhc * hid],
            &w.output_hc_fn,
            &w.output_hc_scale,
            &w.output_hc_base,
            Some(&w.output_norm),
            nhc,
            hid,
            nhc,
            cfg.rms_eps,
            cfg.hc_eps,
            cfg.hc_mag,
        );
        final_hidden[ti * hid..(ti + 1) * hid].copy_from_slice(&hfin);
        let lg = oracle_matvec_f64(&w.output_w, cfg.vocab, hid, &hfin);
        let mut best = f64::NEG_INFINITY;
        let mut second = f64::NEG_INFINITY;
        for &v in &lg {
            if v > best {
                second = best;
                best = v;
            } else if v > second {
                second = v;
            }
        }
        let m = best - second;
        if m < min_top1_margin {
            min_top1_margin = m;
        }
        logits[ti * cfg.vocab..(ti + 1) * cfg.vocab].copy_from_slice(&lg);
    }

    OracleHy41StepOut {
        logits,
        final_hidden,
        x_4stream: x,
        routed_top_k,
        min_router_margin,
        min_top1_margin,
    }
}

pub fn build_synth_hy41_gguf_bytes(
    seed: u64,
    cfg: &SynthHy41Cfg,
) -> (Vec<u8>, Vec<u8>, SynthHy41WeightsF64) {
    let mut rng = SimRng::new(seed ^ 0x4141_660F_51A0);
    let mut b = SynthGgufBuilder::new();
    let total_blocks = cfg.n_layers + cfg.nextn_predict_layers;
    let q_head = cfg.qk_nope + cfg.qk_rope;
    let kv_row = cfg.kv_lora + cfg.qk_rope;
    let nhc = cfg.hc_mult;
    let hid = cfg.hid;

    let mut head_counts = Vec::with_capacity(total_blocks);
    let mut swa_pat = Vec::with_capacity(total_blocks);
    let mut idx_types = Vec::with_capacity(total_blocks);
    for il in 0..total_blocks {
        let is_swa = cfg.is_swa.get(il).copied().unwrap_or(false);
        swa_pat.push(is_swa);
        idx_types.push(!is_swa);
        head_counts.push(if is_swa { cfg.heads_swa as u32 } else { cfg.heads_dsa as u32 });
    }

    let n_eng_layers = cfg.engram_layers.len();
    let n_cols = 2 * cfg.ple_n_head;
    let mut ple_mults = Vec::with_capacity(n_eng_layers * 3);
    let mut ple_offs = Vec::with_capacity(n_eng_layers * n_cols);
    let mut ple_primes = Vec::with_capacity(n_eng_layers * n_cols);
    let base_primes: [u64; 8] = [17, 19, 23, 29, 31, 37, 41, 43];
    let mut cur_off = 0u64;
    for mo in 0..n_eng_layers {
        ple_mults.push(2654435761u64 + (mo as u64) * 101);
        ple_mults.push(2246822519u64 + (mo as u64) * 131);
        ple_mults.push(3266489917u64 + (mo as u64) * 173);
        for c in 0..n_cols {
            let p = base_primes[(mo * n_cols + c) % base_primes.len()];
            ple_primes.push(p);
            ple_offs.push(cur_off);
            cur_off += p;
        }
    }
    let total_engram_rows = (cur_off as usize).max(16);
    let mut engram_token_map = Vec::with_capacity(cfg.vocab);
    for tok in 0..cfg.vocab {
        if tok == cfg.ple_pad_id as usize {
            engram_token_map.push(cfg.ple_pad_id);
        } else {
            engram_token_map.push(((tok * 7 + 3) % (cfg.vocab - 1)) as i32);
        }
    }

    let mut tokens: Vec<String> = (0..cfg.vocab).map(|i| format!("tok_{i}")).collect();
    let mut tok_types = vec![1i32; cfg.vocab];
    let ns = &cfg.namespace_tag;
    tokens[0] = format!("<｜hy_start:{ns}｜>");
    tok_types[0] = 3;
    tokens[1] = format!("<｜hy_middle:{ns}｜>");
    tok_types[1] = 3;
    tokens[2] = format!("<｜hy_pad:{ns}｜>");
    tok_types[2] = 3;
    tokens[8] = "<｜hy_EOT｜>".to_string();
    tok_types[8] = 3;
    tokens[9] = format!("<｜hy_mask:{ns}｜>");
    tok_types[9] = 3;
    tokens[25] = format!("<｜hy_end:{ns}｜>");
    tok_types[25] = 3;
    tokens[26] = format!("<｜reasoning_mode:{ns}｜>");
    tok_types[26] = 3;
    tokens[29] = format!("<think:{ns}>");
    tok_types[29] = 3;
    tokens[30] = format!("</think:{ns}>");
    tok_types[30] = 3;
    tokens[31] = format!("<tool_call:{ns}>");
    tok_types[31] = 3;
    tokens[32] = format!("</tool_call:{ns}>");
    tok_types[32] = 3;

    b.kv("general.architecture", SynthGgufVal::Str("hy_v4_flash".to_string()));
    b.kv("general.name", SynthGgufVal::Str("synth-hy41-flash".to_string()));
    b.kv("hy_v4_flash.block_count", SynthGgufVal::U32(total_blocks as u32));
    if cfg.nextn_predict_layers > 0 {
        b.kv(
            "hy_v4_flash.nextn_predict_layers",
            SynthGgufVal::U32(cfg.nextn_predict_layers as u32),
        );
    }
    b.kv(
        "hy_v4_flash.leading_dense_block_count",
        SynthGgufVal::U32(cfg.leading_dense as u32),
    );
    b.kv("hy_v4_flash.embedding_length", SynthGgufVal::U32(hid as u32));
    b.kv(
        "hy_v4_flash.feed_forward_length",
        SynthGgufVal::U32(cfg.dense_ff as u32),
    );
    b.kv("hy_v4_flash.vocab_size", SynthGgufVal::U32(cfg.vocab as u32));
    b.kv(
        "hy_v4_flash.attention.layer_norm_rms_epsilon",
        SynthGgufVal::F32(cfg.rms_eps as f32),
    );
    b.kv("hy_v4_flash.attention.head_count", SynthGgufVal::ArrU32(head_counts));
    b.kv("hy_v4_flash.attention.head_count_kv", SynthGgufVal::U32(1));
    b.kv(
        "hy_v4_flash.attention.q_lora_rank",
        SynthGgufVal::U32(cfg.q_lora as u32),
    );
    b.kv(
        "hy_v4_flash.attention.kv_lora_rank",
        SynthGgufVal::U32(cfg.kv_lora as u32),
    );
    b.kv(
        "hy_v4_flash.attention.key_length_mla",
        SynthGgufVal::U32(q_head as u32),
    );
    b.kv(
        "hy_v4_flash.attention.value_length_mla",
        SynthGgufVal::U32(cfg.v_head as u32),
    );
    b.kv(
        "hy_v4_flash.rope.dimension_count",
        SynthGgufVal::U32(cfg.qk_rope as u32),
    );
    b.kv("hy_v4_flash.rope.freq_base", SynthGgufVal::F32(cfg.theta_dsa as f32));
    b.kv(
        "hy_v4_flash.rope.freq_base_swa",
        SynthGgufVal::F32(cfg.theta_swa as f32),
    );
    b.kv(
        "hy_v4_flash.attention.sliding_window",
        SynthGgufVal::U32(cfg.window as u32),
    );
    b.kv(
        "hy_v4_flash.attention.sliding_window_pattern",
        SynthGgufVal::ArrBool(swa_pat),
    );
    b.kv(
        "hy_v4_flash.attention.indexer.head_count",
        SynthGgufVal::U32(cfg.n_idx_head as u32),
    );
    b.kv(
        "hy_v4_flash.attention.indexer.key_length",
        SynthGgufVal::U32(cfg.idx_dim as u32),
    );
    b.kv(
        "hy_v4_flash.attention.indexer.top_k",
        SynthGgufVal::U32(cfg.idx_topk as u32),
    );
    b.kv(
        "hy_v4_flash.attention.indexer.kpool",
        SynthGgufVal::U32(cfg.idx_kpool as u32),
    );
    b.kv(
        "hy_v4_flash.attention.indexer.kpool_select_tail",
        SynthGgufVal::Bool(true),
    );
    b.kv(
        "hy_v4_flash.attention.indexer.types",
        SynthGgufVal::ArrBool(idx_types),
    );
    b.kv(
        "hy_v4_flash.hyper_connection.count",
        SynthGgufVal::U32(nhc as u32),
    );
    b.kv(
        "hy_v4_flash.hyper_connection.epsilon",
        SynthGgufVal::F32(cfg.hc_eps as f32),
    );
    b.kv(
        "hy_v4_flash.hyper_connection.magnitude",
        SynthGgufVal::F32(cfg.hc_mag as f32),
    );
    b.kv(
        "hy_v4_flash.expert_count",
        SynthGgufVal::U32(cfg.n_experts as u32),
    );
    b.kv(
        "hy_v4_flash.expert_used_count",
        SynthGgufVal::U32(cfg.top_k as u32),
    );
    b.kv(
        "hy_v4_flash.expert_feed_forward_length",
        SynthGgufVal::U32(cfg.exp_ff as u32),
    );
    b.kv(
        "hy_v4_flash.expert_latent_length",
        SynthGgufVal::U32(cfg.latent_dim as u32),
    );
    b.kv("hy_v4_flash.expert_shared_count", SynthGgufVal::U32(1));
    b.kv(
        "hy_v4_flash.expert_weights_scale",
        SynthGgufVal::F32(cfg.routed_scale as f32),
    );
    b.kv("hy_v4_flash.expert_weights_norm", SynthGgufVal::Bool(true));
    b.kv("hy_v4_flash.expert_gating_func", SynthGgufVal::U32(2));
    b.kv(
        "hy_v4_flash.swiglu_clamp_exp",
        SynthGgufVal::F32(cfg.swiglu_limit as f32),
    );
    b.kv(
        "hy_v4_flash.ple.layers",
        SynthGgufVal::ArrU32(cfg.engram_layers.iter().map(|&x| x as u32).collect()),
    );
    b.kv("hy_v4_flash.ple.ngram_size", SynthGgufVal::U32(3));
    b.kv(
        "hy_v4_flash.ple.heads_per_ngram",
        SynthGgufVal::U32(cfg.ple_n_head as u32),
    );
    b.kv(
        "hy_v4_flash.embedding_length_per_layer_input",
        SynthGgufVal::U32(cfg.ple_dim as u32),
    );
    b.kv(
        "hy_v4_flash.ple.layer_multipliers",
        SynthGgufVal::ArrU64(ple_mults.clone()),
    );
    b.kv(
        "hy_v4_flash.ple.head_offsets",
        SynthGgufVal::ArrU64(ple_offs.clone()),
    );
    b.kv(
        "hy_v4_flash.ple.head_vocab_sizes",
        SynthGgufVal::ArrU64(ple_primes.clone()),
    );
    b.kv(
        "hy_v4_flash.engram.pad_token_id",
        SynthGgufVal::I32(cfg.ple_pad_id),
    );
    b.kv(
        "hy_v4_flash.engram.token_map",
        SynthGgufVal::ArrI32(engram_token_map.clone()),
    );
    b.kv("tokenizer.ggml.model", SynthGgufVal::Str("gpt2".to_string()));
    b.kv("tokenizer.ggml.pre", SynthGgufVal::Str("hy_v4".to_string()));
    b.kv("tokenizer.ggml.tokens", SynthGgufVal::ArrStr(tokens));
    b.kv("tokenizer.ggml.token_type", SynthGgufVal::ArrI32(tok_types));
    b.kv("tokenizer.ggml.merges", SynthGgufVal::ArrStr(Vec::new()));
    b.kv("tokenizer.ggml.bos_token_id", SynthGgufVal::U32(0));
    b.kv("tokenizer.ggml.eos_token_id", SynthGgufVal::U32(25));
    b.kv("tokenizer.ggml.padding_token_id", SynthGgufVal::U32(2));
    b.kv("tokenizer.ggml.add_bos_token", SynthGgufVal::Bool(false));


    let mk_norm = |n: usize, r: &mut SimRng| -> Vec<f32> {
        (0..n).map(|_| 0.85 + 0.3 * r.next_f32()).collect()
    };
    let mk_signed = |n: usize, sc: f32, r: &mut SimRng| -> Vec<f32> {
        (0..n).map(|_| r.signed_f32(sc)).collect()
    };

    let token_embd = b.add_mat("token_embd.weight".to_string(), cfg.vocab, hid, GgmlType::Q8_0, 0.35, &mut rng);
    let output_w = b.add_mat("output.weight".to_string(), cfg.vocab, hid, GgmlType::BF16, 0.25, &mut rng);
    let output_norm = b.add_f32_vec("output_norm.weight".to_string(), vec![hid as u64], &mk_norm(hid, &mut rng));
    let output_hc_fn = b.add_f32_vec(
        "output_hc_fn.weight".to_string(),
        vec![(nhc * hid) as u64, nhc as u64],
        &mk_signed(nhc * nhc * hid, 0.08, &mut rng),
    );
    let output_hc_scale = b.add_f32_vec(
        "output_hc_scale.weight".to_string(),
        vec![1],
        &[0.15f32],
    );
    let output_hc_base = b.add_f32_vec(
        "output_hc_base.weight".to_string(),
        vec![nhc as u64],
        &mk_signed(nhc, 0.2, &mut rng),
    );

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for il in 0..cfg.n_layers {
        let is_swa = cfg.is_swa[il];
        let nh = if is_swa { cfg.heads_swa } else { cfg.heads_dsa };
        let hc_attn_fn = b.add_f32_vec(
            format!("blk.{il}.hc_attn_fn.weight"),
            vec![(nhc * hid) as u64, (2 * nhc) as u64],
            &mk_signed(2 * nhc * nhc * hid, 0.08, &mut rng),
        );
        let hc_attn_scale = b.add_f32_vec(
            format!("blk.{il}.hc_attn_scale.weight"),
            vec![2],
            &[0.15f32, 0.15f32],
        );
        let hc_attn_base = b.add_f32_vec(
            format!("blk.{il}.hc_attn_base.weight"),
            vec![(2 * nhc) as u64],
            &mk_signed(2 * nhc, 0.2, &mut rng),
        );
        let attn_norm = b.add_f32_vec(
            format!("blk.{il}.attn_norm.weight"),
            vec![hid as u64],
            &mk_norm(hid, &mut rng),
        );
        let attn_hid_ty = if hid % QK_K == 0 {
            cfg.attn_proj_ty
        } else {
            GgmlType::Q8_0
        };
        let q_a = b.add_mat(format!("blk.{il}.attn_q_a.weight"), cfg.q_lora, hid, attn_hid_ty, 0.12, &mut rng);
        let q_a_norm = b.add_f32_vec(
            format!("blk.{il}.attn_q_a_norm.weight"),
            vec![cfg.q_lora as u64],
            &mk_norm(cfg.q_lora, &mut rng),
        );
        let q_b = b.add_mat(format!("blk.{il}.attn_q_b.weight"), nh * q_head, cfg.q_lora, GgmlType::Q8_0, 0.12, &mut rng);
        let kv_a_mqa = b.add_mat(format!("blk.{il}.attn_kv_a_mqa.weight"), kv_row, hid, attn_hid_ty, 0.12, &mut rng);
        let kv_a_norm = b.add_f32_vec(
            format!("blk.{il}.attn_kv_a_norm.weight"),
            vec![cfg.kv_lora as u64],
            &mk_norm(cfg.kv_lora, &mut rng),
        );

        let kb_raw = oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, nh * cfg.kv_lora, cfg.qk_nope, 0.12);
        let kb_rb = kb_raw.len() / (nh * cfg.kv_lora);
        let mut k_b = Vec::with_capacity(nh * cfg.kv_lora * cfg.qk_nope);
        for r_i in 0..(nh * cfg.kv_lora) {
            k_b.extend_from_slice(&oracle_dequant_row_hy41_f64(
                GgmlType::Q8_0,
                &kb_raw[r_i * kb_rb..(r_i + 1) * kb_rb],
                cfg.qk_nope,
            ));
        }
        b.tensor(
            format!("blk.{il}.attn_k_b.weight"),
            vec![cfg.qk_nope as u64, cfg.kv_lora as u64, nh as u64],
            GgmlType::Q8_0 as u32,
            kb_raw,
        );

        let vb_raw = oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, nh * cfg.v_head, cfg.kv_lora, 0.12);
        let vb_rb = vb_raw.len() / (nh * cfg.v_head);
        let mut v_b = Vec::with_capacity(nh * cfg.v_head * cfg.kv_lora);
        for r_i in 0..(nh * cfg.v_head) {
            v_b.extend_from_slice(&oracle_dequant_row_hy41_f64(
                GgmlType::Q8_0,
                &vb_raw[r_i * vb_rb..(r_i + 1) * vb_rb],
                cfg.kv_lora,
            ));
        }
        b.tensor(
            format!("blk.{il}.attn_v_b.weight"),
            vec![cfg.kv_lora as u64, cfg.v_head as u64, nh as u64],
            GgmlType::Q8_0 as u32,
            vb_raw,
        );

        let attn_gate = b.add_mat(format!("blk.{il}.attn_gate.weight"), nh * cfg.v_head, hid, attn_hid_ty, 0.12, &mut rng);
        let attn_sinks = b.add_f32_vec(
            format!("blk.{il}.attn_sinks.weight"),
            vec![nh as u64],
            &mk_signed(nh, 0.3, &mut rng),
        );
        let attn_out_ty = if (nh * cfg.v_head) % QK_K == 0 {
            cfg.attn_proj_ty
        } else {
            GgmlType::Q8_0
        };
        let attn_output = b.add_mat(format!("blk.{il}.attn_output.weight"), hid, nh * cfg.v_head, attn_out_ty, 0.12, &mut rng);
        let post_attention_norm = b.add_f32_vec(
            format!("blk.{il}.post_attention_norm.weight"),
            vec![hid as u64],
            &mk_norm(hid, &mut rng),
        );

        let indexer = if !is_swa {
            let attn_k = b.add_mat(format!("blk.{il}.indexer.attn_k.weight"), cfg.idx_dim, hid, GgmlType::Q8_0, 0.12, &mut rng);
            let k_norm = b.add_f32_vec(
                format!("blk.{il}.indexer.k_norm.weight"),
                vec![cfg.idx_dim as u64],
                &mk_norm(cfg.idx_dim, &mut rng),
            );
            let attn_q_b = b.add_mat(
                format!("blk.{il}.indexer.attn_q_b.weight"),
                cfg.n_idx_head * cfg.idx_dim,
                cfg.q_lora,
                GgmlType::Q8_0,
                0.12,
                &mut rng,
            );
            let proj = b.add_mat(format!("blk.{il}.indexer.proj.weight"), cfg.n_idx_head, hid, GgmlType::F32, 0.15, &mut rng);
            let comp_ape = b.add_f32_vec(
                format!("blk.{il}.indexer_compressor_ape.weight"),
                vec![cfg.idx_dim as u64, cfg.idx_kpool as u64],
                &mk_signed(cfg.idx_kpool * cfg.idx_dim, 0.2, &mut rng),
            );
            let comp_norm = b.add_f32_vec(
                format!("blk.{il}.indexer_compressor_norm.weight"),
                vec![cfg.idx_dim as u64],
                &mk_norm(cfg.idx_dim, &mut rng),
            );
            let comp_gate = b.add_mat(
                format!("blk.{il}.indexer_compressor_gate.weight"),
                cfg.idx_dim,
                cfg.idx_dim,
                GgmlType::Q8_0,
                0.12,
                &mut rng,
            );
            let comp_value = b.add_mat(
                format!("blk.{il}.indexer_compressor_value.weight"),
                cfg.idx_dim,
                cfg.idx_dim,
                GgmlType::Q8_0,
                0.12,
                &mut rng,
            );
            Some(SynthHy41IndexerF64 {
                attn_k,
                k_norm,
                attn_q_b,
                proj,
                comp_ape,
                comp_norm,
                comp_gate,
                comp_value,
            })
        } else {
            None
        };

        let hc_ffn_fn = b.add_f32_vec(
            format!("blk.{il}.hc_ffn_fn.weight"),
            vec![(nhc * hid) as u64, (2 * nhc) as u64],
            &mk_signed(2 * nhc * nhc * hid, 0.08, &mut rng),
        );
        let hc_ffn_scale = b.add_f32_vec(
            format!("blk.{il}.hc_ffn_scale.weight"),
            vec![2],
            &[0.15f32, 0.15f32],
        );
        let hc_ffn_base = b.add_f32_vec(
            format!("blk.{il}.hc_ffn_base.weight"),
            vec![(2 * nhc) as u64],
            &mk_signed(2 * nhc, 0.2, &mut rng),
        );
        let ffn_norm = b.add_f32_vec(
            format!("blk.{il}.ffn_norm.weight"),
            vec![hid as u64],
            &mk_norm(hid, &mut rng),
        );
        let post_ffw_norm = b.add_f32_vec(
            format!("blk.{il}.post_ffw_norm.weight"),
            vec![hid as u64],
            &mk_norm(hid, &mut rng),
        );

        let ffn_hid_ty = if hid % QK_K == 0 {
            cfg.dense_ffn_ty
        } else {
            GgmlType::Q8_0
        };
        let ffn = if il < cfg.leading_dense {
            let dense_down_ty = if cfg.dense_ff % QK_K == 0 {
                cfg.dense_ffn_ty
            } else {
                GgmlType::Q8_0
            };
            let gate = b.add_mat(format!("blk.{il}.ffn_gate.weight"), cfg.dense_ff, hid, ffn_hid_ty, 0.14, &mut rng);
            let up = b.add_mat(format!("blk.{il}.ffn_up.weight"), cfg.dense_ff, hid, ffn_hid_ty, 0.14, &mut rng);
            let down = b.add_mat(format!("blk.{il}.ffn_down.weight"), hid, cfg.dense_ff, dense_down_ty, 0.14, &mut rng);
            SynthHy41FfnF64::Dense { gate, up, down }
        } else {
            let router_w = b.add_mat(format!("blk.{il}.ffn_gate_inp.weight"), cfg.n_experts, hid, GgmlType::F32, 0.3, &mut rng);
            let router_b = b.add_f32_vec(
                format!("blk.{il}.ffn_exp_probs_b.bias"),
                vec![cfg.n_experts as u64],
                &mk_signed(cfg.n_experts, 0.25, &mut rng),
            );
            let routed_up_ty = if cfg.latent_dim % QK_K == 0 {
                cfg.dense_ffn_ty
            } else {
                GgmlType::Q8_0
            };
            let routed_down = b.add_mat(
                format!("blk.{il}.ffn_routed_down.weight"),
                cfg.latent_dim,
                hid,
                ffn_hid_ty,
                0.14,
                &mut rng,
            );
            let routed_up = b.add_mat(
                format!("blk.{il}.ffn_routed_up.weight"),
                hid,
                cfg.latent_dim,
                routed_up_ty,
                0.14,
                &mut rng,
            );

            let eg_raw = oracle_make_random_kquant_blocks(&mut rng, cfg.exp_gate_ty, cfg.n_experts * cfg.exp_ff, cfg.latent_dim, 0.25);
            let eu_raw = oracle_make_random_kquant_blocks(&mut rng, cfg.exp_up_ty, cfg.n_experts * cfg.exp_ff, cfg.latent_dim, 0.25);
            let ed_raw = oracle_make_random_kquant_blocks(&mut rng, cfg.exp_down_ty, cfg.n_experts * cfg.latent_dim, cfg.exp_ff, 0.25);
            let eg_rb = eg_raw.len() / (cfg.n_experts * cfg.exp_ff);
            let eu_rb = eu_raw.len() / (cfg.n_experts * cfg.exp_ff);
            let ed_rb = ed_raw.len() / (cfg.n_experts * cfg.latent_dim);
            let mut exp_gate = Vec::with_capacity(cfg.n_experts);
            let mut exp_up = Vec::with_capacity(cfg.n_experts);
            let mut exp_down = Vec::with_capacity(cfg.n_experts);
            for e in 0..cfg.n_experts {
                let mut mg = Vec::with_capacity(cfg.exp_ff * cfg.latent_dim);
                let mut mu = Vec::with_capacity(cfg.exp_ff * cfg.latent_dim);
                let mut md = Vec::with_capacity(cfg.latent_dim * cfg.exp_ff);
                for r in 0..cfg.exp_ff {
                    let gi = e * cfg.exp_ff + r;
                    mg.extend_from_slice(&oracle_dequant_row_hy41_f64(cfg.exp_gate_ty, &eg_raw[gi * eg_rb..(gi + 1) * eg_rb], cfg.latent_dim));
                    mu.extend_from_slice(&oracle_dequant_row_hy41_f64(cfg.exp_up_ty, &eu_raw[gi * eu_rb..(gi + 1) * eu_rb], cfg.latent_dim));
                }
                for r in 0..cfg.latent_dim {
                    let di = e * cfg.latent_dim + r;
                    md.extend_from_slice(&oracle_dequant_row_hy41_f64(cfg.exp_down_ty, &ed_raw[di * ed_rb..(di + 1) * ed_rb], cfg.exp_ff));
                }
                exp_gate.push(mg);
                exp_up.push(mu);
                exp_down.push(md);
            }
            b.tensor(
                format!("blk.{il}.ffn_gate_exps.weight"),
                vec![cfg.latent_dim as u64, cfg.exp_ff as u64, cfg.n_experts as u64],
                cfg.exp_gate_ty as u32,
                eg_raw,
            );
            b.tensor(
                format!("blk.{il}.ffn_up_exps.weight"),
                vec![cfg.latent_dim as u64, cfg.exp_ff as u64, cfg.n_experts as u64],
                cfg.exp_up_ty as u32,
                eu_raw,
            );
            b.tensor(
                format!("blk.{il}.ffn_down_exps.weight"),
                vec![cfg.exp_ff as u64, cfg.latent_dim as u64, cfg.n_experts as u64],
                cfg.exp_down_ty as u32,
                ed_raw,
            );

            let sh_down_ty = if cfg.shared_ff % QK_K == 0 {
                cfg.dense_ffn_ty
            } else {
                GgmlType::Q8_0
            };
            let sh_gate = b.add_mat(format!("blk.{il}.ffn_gate_shexp.weight"), cfg.shared_ff, hid, ffn_hid_ty, 0.14, &mut rng);
            let sh_up = b.add_mat(format!("blk.{il}.ffn_up_shexp.weight"), cfg.shared_ff, hid, ffn_hid_ty, 0.14, &mut rng);
            let sh_down = b.add_mat(format!("blk.{il}.ffn_down_shexp.weight"), hid, cfg.shared_ff, sh_down_ty, 0.14, &mut rng);
            SynthHy41FfnF64::LatentMoe {
                router_w,
                router_b,
                routed_down,
                routed_up,
                exp_gate,
                exp_up,
                exp_down,
                sh_gate,
                sh_up,
                sh_down,
            }
        };

        let engram = if cfg.engram_layers.contains(&il) {
            let width = n_cols * cfg.ple_dim;
            let kv = b.add_mat(format!("blk.{il}.engram_kv.weight"), (nhc + 1) * hid, width, GgmlType::Q8_0, 0.12, &mut rng);
            let kv_b = b.add_f32_vec(
                format!("blk.{il}.engram_kv_b.weight"),
                vec![hid as u64, (nhc + 1) as u64],
                &mk_signed((nhc + 1) * hid, 0.08, &mut rng),
            );
            let gate = b.add_f32_vec(
                format!("blk.{il}.engram_gate.weight"),
                vec![hid as u64, nhc as u64],
                &mk_norm(nhc * hid, &mut rng),
            );
            let lookup_norm = b.add_f32_vec(
                format!("blk.{il}.engram_lookup_norm.weight"),
                vec![cfg.ple_dim as u64, n_cols as u64],
                &mk_norm(n_cols * cfg.ple_dim, &mut rng),
            );
            let hc_scale = b.add_f32_vec(
                format!("blk.{il}.engram_hc_scale.weight"),
                vec![hid as u64, nhc as u64],
                &mk_signed(nhc * hid, 0.1, &mut rng),
            );
            let pre_gamma = b.add_f32_vec(
                format!("blk.{il}.engram_pre_gamma.weight"),
                vec![hid as u64],
                &mk_norm(hid, &mut rng),
            );
            Some(SynthHy41EngramLayerF64 {
                kv,
                kv_b,
                gate,
                lookup_norm,
                hc_scale,
                pre_gamma,
            })
        } else {
            None
        };

        layers.push(SynthHy41LayerF64 {
            is_swa,
            n_head: nh,
            hc_attn_fn,
            hc_attn_scale,
            hc_attn_base,
            attn_norm,
            q_a,
            q_a_norm,
            q_b,
            kv_a_mqa,
            kv_a_norm,
            k_b,
            v_b,
            attn_gate,
            attn_sinks,
            attn_output,
            post_attention_norm,
            indexer,
            hc_ffn_fn,
            hc_ffn_scale,
            hc_ffn_base,
            ffn_norm,
            post_ffw_norm,
            ffn,
            engram,
        });
    }

    for extra in 0..cfg.nextn_predict_layers {
        let blk_id = cfg.n_layers + extra;
        let _ = b.add_f32_vec(
            format!("blk.{blk_id}.attn_norm.weight"),
            vec![hid as u64],
            &mk_norm(hid, &mut rng),
        );
    }

    let (engram_bytes, engram_rows_f64) = build_synth_hy41_engram_gguf_bytes(
        seed ^ 0xA11E_96A1,
        cfg.engram_ty_id,
        total_engram_rows,
        cfg.ple_dim,
    );

    let model_bytes = b.build();
    let weights_f64 = SynthHy41WeightsF64 {
        cfg: cfg.clone(),
        token_embd,
        output_w,
        output_norm,
        output_hc_fn,
        output_hc_scale,
        output_hc_base,
        layers,
        ple_mults,
        ple_offs,
        ple_primes,
        engram_token_map,
        engram_rows_f64,
    };
    (model_bytes, engram_bytes, weights_f64)
}

#[derive(Clone, Debug)]
pub struct SynthDfly21Cfg {
    pub n_layers: usize,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_kv_layers: Vec<u32>,
    pub target_index_topk: usize,
    pub hid: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub n_head: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub ff: usize,
    pub lc_rank: usize,
    pub lc_inter: usize,
    pub lc_slots: usize,
    pub vocab: usize,
    pub rms_eps: f64,
    pub theta: f64,
}

impl SynthDfly21Cfg {
    pub fn mini() -> Self {
        Self {
            n_layers: 2,
            block_size: 4,
            mask_token_id: 9,
            target_kv_layers: vec![0, 0],
            target_index_topk: 8,
            hid: 256,
            q_lora: 256,
            kv_lora: 256,
            n_head: 4,
            qk_nope: 64,
            qk_rope: 64,
            v_head: 64,
            ff: 256,
            lc_rank: 64,
            lc_inter: 256,
            lc_slots: 3,
            vocab: 128,
            rms_eps: 1e-5,
            theta: 10_000_000.0,
        }
    }

    pub fn mini_miri() -> Self {
        Self {
            n_layers: 1,
            block_size: 3,
            mask_token_id: 9,
            target_kv_layers: vec![0],
            target_index_topk: 4,
            hid: 32,
            q_lora: 32,
            kv_lora: 32,
            n_head: 2,
            qk_nope: 32,
            qk_rope: 32,
            v_head: 32,
            ff: 32,
            lc_rank: 32,
            lc_inter: 32,
            lc_slots: 2,
            vocab: 40,
            rms_eps: 1e-5,
            theta: 10_000_000.0,
        }
    }
}

pub struct SynthDfly21LayerF64 {
    pub input_norm: Vec<f64>,
    pub post_attn_norm: Vec<f64>,
    pub q_a: Vec<f64>,
    pub q_a_norm: Vec<f64>,
    pub q_b: Vec<f64>,
    pub kv_a: Vec<f64>,
    pub kv_a_norm: Vec<f64>,
    pub k_b: Vec<f64>,
    pub v_b: Vec<f64>,
    pub linear_gate: Vec<f64>,
    pub sinks: Vec<f64>,
    pub o_proj: Vec<f64>,
    pub post_proj_norm: Vec<f64>,
    pub mlp_gate: Vec<f64>,
    pub mlp_up: Vec<f64>,
    pub mlp_down: Vec<f64>,
}

pub struct SynthDfly21WeightsF64 {
    pub layers: Vec<SynthDfly21LayerF64>,
    pub mtp_eh_proj: Vec<f64>,
    pub mtp_enorm: Vec<f64>,
    pub mtp_hnorm: Vec<f64>,
    pub mtp_gate: Vec<f64>,
    pub mtp_gate1: Vec<f64>,
    pub mtp_gate2: Vec<f64>,
    pub final_norm: Vec<f64>,
    pub lc_embed_norm: Vec<f64>,
    pub lc_hidden_norm: Vec<f64>,
    pub lc_gate: Vec<f64>,
    pub lc_up: Vec<f64>,
    pub lc_down: Vec<f64>,
    pub lc_out: Vec<f64>,
    pub lc_slot_scale: Vec<f64>,
    pub conf_w: Vec<f64>,
    pub conf_b: f64,
}

pub struct OracleDfly21StepOut {
    pub final_hidden: Vec<Vec<f64>>,
    pub base_logits: Vec<Vec<f64>>,
    pub corrected_logits: Vec<Vec<f64>>,
    pub lc_lows: Vec<Vec<f64>>,
    pub confs: Vec<f64>,
    pub greedy_toks: Vec<i32>,
}

pub fn build_synth_dfly21_gguf_bytes(
    seed: u64,
    cfg: &SynthDfly21Cfg,
    q4km_mixed: bool,
) -> (Vec<u8>, SynthDfly21WeightsF64) {
    let mut rng = SimRng::new(seed ^ 0xDF21_660F_51A0 ^ u64::from(q4km_mixed));
    let mut b = SynthGgufBuilder::new();
    let hid = cfg.hid;
    let q_head = cfg.qk_nope + cfg.qk_rope;
    let kv_row = cfg.kv_lora + cfg.qk_rope;
    let body_ty = if q4km_mixed { GgmlType::Q4_K } else { GgmlType::Q8_0 };
    let hi_ty = if q4km_mixed { GgmlType::Q5_K } else { GgmlType::Q8_0 };

    b.kv("general.architecture", SynthGgufVal::Str("hy_v4_flash_dfly".to_string()));
    b.kv("hy_v4_flash_dfly.block_count", SynthGgufVal::U32(cfg.n_layers as u32));
    b.kv("hy_v4_flash_dfly.embedding_length", SynthGgufVal::U32(hid as u32));
    b.kv("hy_v4_flash_dfly.feed_forward_length", SynthGgufVal::U32(cfg.ff as u32));
    b.kv("hy_v4_flash_dfly.attention.head_count", SynthGgufVal::U32(cfg.n_head as u32));
    b.kv("hy_v4_flash_dfly.attention.q_lora_rank", SynthGgufVal::U32(cfg.q_lora as u32));
    b.kv("hy_v4_flash_dfly.attention.kv_lora_rank", SynthGgufVal::U32(cfg.kv_lora as u32));
    b.kv("hy_v4_flash_dfly.attention.key_length_mla", SynthGgufVal::U32(q_head as u32));
    b.kv("hy_v4_flash_dfly.attention.value_length_mla", SynthGgufVal::U32(cfg.v_head as u32));
    b.kv("hy_v4_flash_dfly.rope.dimension_count", SynthGgufVal::U32(cfg.qk_rope as u32));
    b.kv("hy_v4_flash_dfly.rope.freq_base", SynthGgufVal::F32(cfg.theta as f32));
    b.kv(
        "hy_v4_flash_dfly.attention.layer_norm_rms_epsilon",
        SynthGgufVal::F32(cfg.rms_eps as f32),
    );
    b.kv("dfly2.block_size", SynthGgufVal::U32(cfg.block_size as u32));
    b.kv("dfly2.mask_token_id", SynthGgufVal::I32(cfg.mask_token_id));
    b.kv("dfly2.target_kv_layers", SynthGgufVal::ArrU32(cfg.target_kv_layers.clone()));
    b.kv("dfly2.target_index_topk", SynthGgufVal::U32(cfg.target_index_topk as u32));
    b.kv("dfly2.mtp_fusion", SynthGgufVal::Str("fuse012".to_string()));
    b.kv("dfly2.sample_from_anchor", SynthGgufVal::Bool(true));
    b.kv("dfly2.attn_post_proj_norm", SynthGgufVal::Bool(true));
    b.kv("dfly2.gated_mla", SynthGgufVal::Bool(true));
    b.kv("dfly2.learnable_sink", SynthGgufVal::Bool(true));
    b.kv("dfly2.enable_hidden_correction", SynthGgufVal::Bool(false));
    b.kv("dfly2.enable_logit_correction", SynthGgufVal::Bool(true));
    b.kv("dfly2.logit_correction_rank", SynthGgufVal::U32(cfg.lc_rank as u32));
    b.kv(
        "dfly2.logit_correction_intermediate_size",
        SynthGgufVal::U32(cfg.lc_inter as u32),
    );
    b.kv(
        "dfly2.logit_correction_num_slots",
        SynthGgufVal::U32(cfg.lc_slots as u32),
    );
    b.kv("dfly2.enable_confidence_head", SynthGgufVal::Bool(true));
    b.kv("dfly2.confidence_head_with_lc", SynthGgufVal::Bool(true));


    let mk_norm = |n: usize, r: &mut SimRng| -> Vec<f32> {
        (0..n).map(|_| 0.85 + 0.3 * r.next_f32()).collect()
    };
    let mk_signed = |n: usize, sc: f32, r: &mut SimRng| -> Vec<f32> {
        (0..n).map(|_| r.signed_f32(sc)).collect()
    };

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let input_norm = b.add_f32_vec(format!("blk.{l}.attn_norm.weight"), vec![hid as u64], &mk_norm(hid, &mut rng));
        let post_attn_norm = b.add_f32_vec(format!("blk.{l}.ffn_norm.weight"), vec![hid as u64], &mk_norm(hid, &mut rng));
        let q_a = b.add_mat(format!("blk.{l}.attn_q_a.weight"), cfg.q_lora, hid, body_ty, 0.14, &mut rng);
        let q_a_norm = b.add_f32_vec(format!("blk.{l}.attn_q_a_norm.weight"), vec![cfg.q_lora as u64], &mk_norm(cfg.q_lora, &mut rng));
        let q_b = b.add_mat(format!("blk.{l}.attn_q_b.weight"), cfg.n_head * q_head, cfg.q_lora, body_ty, 0.14, &mut rng);
        let kv_a = b.add_mat(format!("blk.{l}.attn_kv_a_mqa.weight"), kv_row, hid, body_ty, 0.14, &mut rng);
        let kv_a_norm = b.add_f32_vec(format!("blk.{l}.attn_kv_a_norm.weight"), vec![cfg.kv_lora as u64], &mk_norm(cfg.kv_lora, &mut rng));
        let kv_b_unsplit = b.add_mat(
            format!("blk.{l}.attn_kv_b.weight"),
            cfg.n_head * (cfg.qk_nope + cfg.v_head),
            cfg.kv_lora,
            body_ty,
            0.14,
            &mut rng,
        );
        let (k_b, v_b) = oracle_split_kv_b_f64(&kv_b_unsplit, cfg.n_head, cfg.qk_nope, cfg.v_head, cfg.kv_lora);
        let linear_gate = b.add_mat(format!("blk.{l}.attn_gate.weight"), cfg.n_head * cfg.v_head, hid, body_ty, 0.14, &mut rng);
        let sinks = b.add_f32_vec(format!("blk.{l}.attn_sinks.weight"), vec![cfg.n_head as u64], &mk_signed(cfg.n_head, 0.25, &mut rng));
        let o_proj = b.add_mat(format!("blk.{l}.attn_output.weight"), hid, cfg.n_head * cfg.v_head, hi_ty, 0.14, &mut rng);
        let post_proj_norm = b.add_f32_vec(format!("blk.{l}.post_attention_norm.weight"), vec![hid as u64], &mk_norm(hid, &mut rng));
        let mlp_gate = b.add_mat(format!("blk.{l}.ffn_gate.weight"), cfg.ff, hid, body_ty, 0.14, &mut rng);
        let mlp_up = b.add_mat(format!("blk.{l}.ffn_up.weight"), cfg.ff, hid, body_ty, 0.14, &mut rng);
        let mlp_down = b.add_mat(format!("blk.{l}.ffn_down.weight"), hid, cfg.ff, hi_ty, 0.14, &mut rng);
        layers.push(SynthDfly21LayerF64 {
            input_norm,
            post_attn_norm,
            q_a,
            q_a_norm,
            q_b,
            kv_a,
            kv_a_norm,
            k_b,
            v_b,
            linear_gate,
            sinks,
            o_proj,
            post_proj_norm,
            mlp_gate,
            mlp_up,
            mlp_down,
        });
    }

    let mtp_eh_proj = b.add_mat("dfly2.mtp_eh_proj.weight".to_string(), hid, 2 * hid, body_ty, 0.14, &mut rng);
    let mtp_enorm = b.add_f32_vec("dfly2.mtp_enorm.weight".to_string(), vec![hid as u64], &mk_norm(hid, &mut rng));
    let mtp_hnorm = b.add_f32_vec("dfly2.mtp_hnorm.weight".to_string(), vec![hid as u64], &mk_norm(hid, &mut rng));
    let mtp_gate = b.add_f32_vec("dfly2.mtp_gate.weight".to_string(), vec![hid as u64], &mk_signed(hid, 0.2, &mut rng));
    let mtp_gate1 = b.add_f32_vec("dfly2.mtp_gate1.weight".to_string(), vec![hid as u64], &mk_signed(hid, 0.2, &mut rng));
    let mtp_gate2 = b.add_f32_vec("dfly2.mtp_gate2.weight".to_string(), vec![hid as u64], &mk_signed(hid, 0.2, &mut rng));
    let final_norm = b.add_f32_vec("output_norm.weight".to_string(), vec![hid as u64], &mk_norm(hid, &mut rng));

    let lc_embed_norm = b.add_f32_vec("dfly2.lc_embed_norm.weight".to_string(), vec![hid as u64], &mk_norm(hid, &mut rng));
    let lc_hidden_norm = b.add_f32_vec("dfly2.lc_hidden_norm.weight".to_string(), vec![hid as u64], &mk_norm(hid, &mut rng));
    let lc_gate = b.add_mat("dfly2.lc_gate.weight".to_string(), cfg.lc_inter, 2 * hid, body_ty, 0.14, &mut rng);
    let lc_up = b.add_mat("dfly2.lc_up.weight".to_string(), cfg.lc_inter, 2 * hid, body_ty, 0.14, &mut rng);
    let lc_down = b.add_mat("dfly2.lc_down.weight".to_string(), cfg.lc_rank, cfg.lc_inter, body_ty, 0.14, &mut rng);
    let lc_out = b.add_mat("dfly2.lc_out.weight".to_string(), cfg.vocab, cfg.lc_rank, GgmlType::Q8_0, 0.14, &mut rng);
    let lc_slot_scale = b.add_f32_vec(
        "dfly2.lc_slot_scale.weight".to_string(),
        vec![cfg.lc_slots as u64],
        &mk_signed(cfg.lc_slots, 0.35, &mut rng),
    );
    let conf_w = b.add_f32_vec(
        "dfly2.conf_proj.weight".to_string(),
        vec![(hid + cfg.lc_rank) as u64, 1],
        &mk_signed(hid + cfg.lc_rank, 0.15, &mut rng),
    );
    let conf_b_v = b.add_f32_vec("dfly2.conf_proj.bias".to_string(), vec![1], &[rng.signed_f32(0.1)]);

    let ref_w = SynthDfly21WeightsF64 {
        layers,
        mtp_eh_proj,
        mtp_enorm,
        mtp_hnorm,
        mtp_gate,
        mtp_gate1,
        mtp_gate2,
        final_norm,
        lc_embed_norm,
        lc_hidden_norm,
        lc_gate,
        lc_up,
        lc_down,
        lc_out,
        lc_slot_scale,
        conf_w,
        conf_b: conf_b_v[0],
    };
    (b.build(), ref_w)
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_dfly21_forward_f64(
    cfg: &SynthDfly21Cfg,
    w: &SynthDfly21WeightsF64,
    token_embd: &[f64],
    lm_head: &[f64],
    target_kvs: &[&[f64]],
    anchor_pos: usize,
    anchor_tok: i32,
    target_h: &[f64],
    k_draft: usize,
) -> OracleDfly21StepOut {
    let b = k_draft.min(cfg.block_size);
    let hid = cfg.hid;
    let q_head = cfg.qk_nope + cfg.qk_rope;
    let kv_row = cfg.kv_lora + cfg.qk_rope;
    let attn_scale = 1.0f64 / (q_head as f64).sqrt();

    let emb_row = |tok: i32| -> Vec<f64> {
        let idx = tok as usize;
        token_embd[idx * hid..(idx + 1) * hid].to_vec()
    };
    let anchor_emb = emb_row(anchor_tok);
    let mask_emb = emb_row(cfg.mask_token_id);
    let mut blocks: Vec<Vec<f64>> = Vec::with_capacity(b);
    blocks.push(anchor_emb.clone());
    for _ in 1..b {
        blocks.push(mask_emb.clone());
    }
    oracle_dfly21_fuse012_f64(
        &mut blocks,
        &anchor_emb,
        target_h,
        &w.mtp_enorm,
        &w.mtp_hnorm,
        &w.mtp_eh_proj,
        &w.mtp_gate,
        &w.mtp_gate1,
        &w.mtp_gate2,
        cfg.rms_eps,
    );

    for (d, ly) in w.layers.iter().enumerate() {
        let mut cur_all: Vec<Vec<f64>> = Vec::with_capacity(b);
        let mut qa_all: Vec<Vec<f64>> = Vec::with_capacity(b);
        let mut gate_all: Vec<Vec<f64>> = Vec::with_capacity(b);
        let mut draft_kv: Vec<Vec<f64>> = Vec::with_capacity(b);
        for m in 0..b {
            let pos = anchor_pos + m;
            let cur = oracle_rmsnorm_f64(&blocks[m], Some(&ly.input_norm), cfg.rms_eps);
            let q_a = oracle_matvec_f64(&ly.q_a, cfg.q_lora, hid, &cur);
            let qr = oracle_rmsnorm_f64(&q_a, Some(&ly.q_a_norm), cfg.rms_eps);
            let q_b = oracle_matvec_f64(&ly.q_b, cfg.n_head * q_head, cfg.q_lora, &qr);
            let gate = oracle_matvec_f64(&ly.linear_gate, cfg.n_head * cfg.v_head, hid, &cur);
            let kv_a = oracle_matvec_f64(&ly.kv_a, kv_row, hid, &cur);
            let kv_norm = oracle_rmsnorm_f64(&kv_a[..cfg.kv_lora], Some(&ly.kv_a_norm), cfg.rms_eps);
            let mut k_pe = kv_a[cfg.kv_lora..kv_row].to_vec();
            oracle_rope_interleaved_f64(&mut k_pe, pos, cfg.theta);
            let mut dkv_row = Vec::with_capacity(kv_row);
            dkv_row.extend_from_slice(&kv_norm);
            dkv_row.extend_from_slice(&k_pe);
            draft_kv.push(dkv_row);

            let mut qa_m = vec![0.0f64; cfg.n_head * kv_row];
            for h in 0..cfg.n_head {
                let qb_h = &q_b[h * q_head..(h + 1) * q_head];
                let kb_h = &ly.k_b[h * cfg.kv_lora * cfg.qk_nope..(h + 1) * cfg.kv_lora * cfg.qk_nope];
                let qa_nope = oracle_matvec_f64(kb_h, cfg.kv_lora, cfg.qk_nope, &qb_h[..cfg.qk_nope]);
                let mut q_pe = qb_h[cfg.qk_nope..q_head].to_vec();
                oracle_rope_interleaved_f64(&mut q_pe, pos, cfg.theta);
                qa_m[h * kv_row..h * kv_row + cfg.kv_lora].copy_from_slice(&qa_nope);
                qa_m[h * kv_row + cfg.kv_lora..(h + 1) * kv_row].copy_from_slice(&q_pe);
            }
            cur_all.push(cur);
            qa_all.push(qa_m);
            gate_all.push(gate);
        }
        let _ = cur_all;

        let t_kv = target_kvs[d];
        for m in 0..b {
            let pos = anchor_pos + m;
            let mut o_buf = vec![0.0f64; cfg.n_head * cfg.v_head];
            for h in 0..cfg.n_head {
                let qa_h = &qa_all[m][h * kv_row..(h + 1) * kv_row];
                let mut scores = Vec::with_capacity(pos + 1);
                let mut max_s = ly.sinks[h];
                for kp in 0..=pos {
                    let kr = if kp < anchor_pos {
                        &t_kv[kp * kv_row..(kp + 1) * kv_row]
                    } else {
                        &draft_kv[kp - anchor_pos]
                    };
                    let mut dot = 0.0f64;
                    for i in 0..kv_row {
                        dot += qa_h[i] * kr[i];
                    }
                    let s = dot * attn_scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push((kp, s));
                }
                let mut l_sum = (ly.sinks[h] - max_s).exp();
                let mut ctx_h = vec![0.0f64; cfg.kv_lora];
                for &(kp, s) in &scores {
                    let we = (s - max_s).exp();
                    l_sum += we;
                    let vr = if kp < anchor_pos {
                        &t_kv[kp * kv_row..(kp + 1) * kv_row]
                    } else {
                        &draft_kv[kp - anchor_pos]
                    };
                    for i in 0..cfg.kv_lora {
                        ctx_h[i] += we * vr[i];
                    }
                }
                for v in &mut ctx_h {
                    *v /= l_sum;
                }
                let vb_h = &ly.v_b[h * cfg.v_head * cfg.kv_lora..(h + 1) * cfg.v_head * cfg.kv_lora];
                let v_out = oracle_matvec_f64(vb_h, cfg.v_head, cfg.kv_lora, &ctx_h);
                for j in 0..cfg.v_head {
                    o_buf[h * cfg.v_head + j] =
                        v_out[j] * oracle_sigmoid_f64(gate_all[m][h * cfg.v_head + j]);
                }
            }
            let o_proj = oracle_matvec_f64(&ly.o_proj, hid, cfg.n_head * cfg.v_head, &o_buf);
            let o_norm = oracle_rmsnorm_f64(&o_proj, Some(&ly.post_proj_norm), cfg.rms_eps);
            for i in 0..hid {
                blocks[m][i] += o_norm[i];
            }
            let cur_mlp = oracle_rmsnorm_f64(&blocks[m], Some(&ly.post_attn_norm), cfg.rms_eps);
            let g = oracle_matvec_f64(&ly.mlp_gate, cfg.ff, hid, &cur_mlp);
            let u = oracle_matvec_f64(&ly.mlp_up, cfg.ff, hid, &cur_mlp);
            let act: Vec<f64> = (0..cfg.ff)
                .map(|i| oracle_swiglu_unclamped_f64(g[i], u[i]))
                .collect();
            let dn = oracle_matvec_f64(&ly.mlp_down, hid, cfg.ff, &act);
            for i in 0..hid {
                blocks[m][i] += dn[i];
            }
        }
    }

    let final_hidden: Vec<Vec<f64>> = blocks
        .iter()
        .map(|h| oracle_rmsnorm_f64(h, Some(&w.final_norm), cfg.rms_eps))
        .collect();

    let mut base_logits = Vec::with_capacity(b);
    for s in 0..b {
        base_logits.push(oracle_matvec_f64(lm_head, cfg.vocab, hid, &final_hidden[s]));
    }
    let mut corrected_logits = Vec::with_capacity(b);
    let mut lc_lows = Vec::with_capacity(b);
    let mut confs = Vec::with_capacity(b);
    let mut greedy_toks = Vec::with_capacity(b);
    let mut prev_tok = anchor_tok;
    for s in 0..b {
        let prev_emb = emb_row(prev_tok);
        let (lg, low, conf) = oracle_dfly21_logit_correction_slot_f64(
            &final_hidden[s],
            &prev_emb,
            &base_logits[s],
            &w.lc_hidden_norm,
            &w.lc_embed_norm,
            &w.lc_gate,
            &w.lc_up,
            &w.lc_down,
            &w.lc_out,
            w.lc_slot_scale[s],
            &w.conf_w,
            w.conf_b,
            cfg.lc_inter,
            cfg.lc_rank,
            cfg.rms_eps,
        );
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        prev_tok = best_i as i32;
        corrected_logits.push(lg);
        lc_lows.push(low);
        confs.push(conf);
        greedy_toks.push(prev_tok);
    }

    OracleDfly21StepOut {
        final_hidden,
        base_logits,
        corrected_logits,
        lc_lows,
        confs,
        greedy_toks,
    }
}

#[inline]
pub fn rel_l2_f32_vs_f64(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = (g as f64) - w;
        num += d * d;
        den += w * w;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

#[inline]
fn fold_digest(acc: &mut u64, v: u64) {
    *acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(v ^ (*acc >> 29));
}

#[cfg(not(miri))]
static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(not(miri))]
struct TempFileGuard {
    path: PathBuf,
}

#[cfg(not(miri))]
impl TempFileGuard {
    fn write_bytes(tag: &str, seed: u64, bytes: &[u8]) -> Result<Self, String> {
        let id = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ti_sim_hy41_{tag}_{pid}_{seed:x}_{id}.bin"));
        std::fs::write(&path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(Self { path })
    }
}

#[cfg(not(miri))]
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub fn verify_f8_e4m3_lut_exhaustive(stats: &mut BmcStats) -> Result<(), SimFailure> {
    let scenario = "bmc_hy41_f8_e4m3_lut";
    let ty_ok = GgmlType::from_u32(43).ok() == Some(GgmlType::F8E4M3)
        && GgmlType::F8E4M3.block_info() == (1, 1)
        && GgmlType::F8E4M3.nbytes(96).ok() == Some(96)
        && is_supported_gguf_engram_dtype(GgmlType::F8E4M3)
        && !is_supported_gguf_engram_dtype(GgmlType::Q4_K);
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        ty_ok,
        "GgmlType::F8E4M3 id=43 block_info=(1,1) and GgufEngramReader dtype allowlist match spec",
        || format!("from_u32={:?}", GgmlType::from_u32(43)),
    )?;
    stats.checks_passed += 1;

    for code in 0u16..256u16 {
        let b = code as u8;
        let ref_v = oracle_f8_e4m3_to_f64(b);
        let fn_v = f8_e4m3_to_f32(b);
        let lut_v = F8_E4M3_LUT[b as usize];
        let bf16_v = F8_E4M3_BF16_LUT[b as usize];
        let exp_bf16 = (lut_v.to_bits() >> 16) as u16;
        let is_nan_code = b == 0x7F || b == 0xFF;
        let exact = fn_v.is_finite()
            && lut_v.is_finite()
            && fn_v.to_bits() == lut_v.to_bits()
            && ((fn_v as f64) - ref_v).abs() == 0.0
            && bf16_v == exp_bf16
            && (!is_nan_code || (fn_v == 0.0 && lut_v == 0.0));
        check_invariant(
            SUITE,
            scenario,
            0,
            2 + code as u64,
            exact,
            "OCP E4M3FN LUT, const fn, and BF16 LUT match independent pure-f64 decode across all 256 codes with 0x7F/0xFF->0.0",
            || format!("code=0x{b:02x} fn={fn_v} lut={lut_v} ref={ref_v} bf16=0x{bf16_v:04x} exp=0x{exp_bf16:04x}"),
        )?;
        stats.states_explored += 1;
        stats.transitions_checked += 1;
        stats.checks_passed += 1;
    }

    let all_bytes: Vec<u8> = (0u8..=255u8).collect();
    let mut dq_simd = vec![0.0f32; 256];
    let mut dq_scalar = vec![0.0f32; 256];
    dequant_f8_e4m3_row(&all_bytes, &mut dq_simd);
    dequant_f8_e4m3_row_scalar(&all_bytes, &mut dq_scalar);
    let simd_exact = dq_simd
        .iter()
        .zip(dq_scalar.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        0,
        260,
        simd_exact,
        "zero-VBMI AVX-512 vpermt2w F8_E4M3 decode is bit-exact vs scalar across all 256 codes",
        || "F8_E4M3 SIMD vs scalar mismatch".to_string(),
    )?;
    stats.checks_passed += 1;
    Ok(())
}

pub fn verify_gguf_engram_reader_diff(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "diff_gguf_engram_reader";
    let mut checks = 0u64;
    let mut digest = 0u64;
    let ple_dim = 96usize;
    let n_rows = 24usize;
    let dtypes: [(u32, GgmlType); 6] = [
        (20, GgmlType::IQ4_NL),
        (43, GgmlType::F8E4M3),
        (8, GgmlType::Q8_0),
        (30, GgmlType::BF16),
        (1, GgmlType::F16),
        (0, GgmlType::F32),
    ];

    for (ti, &(ty_id, ty)) in dtypes.iter().enumerate() {
        let (bytes, ref_f64) = build_synth_hy41_engram_gguf_bytes(seed ^ (ti as u64), ty_id, n_rows, ple_dim);
        let mem = GgufMemoryModel::from_bytes(bytes.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "GgufMemoryModel::from_bytes", e.to_string()))?;
        let rdr = GgufEngramReader::from_gguf_bytes(bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "GgufEngramReader::from_gguf_bytes", e))?;
        let meta_ok = rdr.dim() == ple_dim
            && rdr.n_rows() == n_rows as u64
            && rdr.dtype() == ty
            && mem.tensor_info("per_layer_token_embd.weight").is_some();
        check_invariant(
            SUITE,
            scenario,
            seed,
            (ti as u64) * 10,
            meta_ok,
            "GgufEngramReader header dimensions and dtype match synthetic shard",
            || format!("ty={ty:?} dim={} n_rows={}", rdr.dim(), rdr.n_rows()),
        )?;
        checks += 1;

        let mut rng = SimRng::new(seed ^ 0xE96A_F000 ^ (ty_id as u64));
        let row_ids: Vec<u64> = (0..16).map(|_| rng.next_usize(n_rows) as u64).collect();
        let valid: Vec<u8> = (0..16).map(|i| u8::from(i % 3 != 1)).collect();
        let mut out_all = vec![0.0f32; 16 * ple_dim];
        let mut out_masked = vec![9.0f32; 16 * ple_dim];
        rdr.fetch_dequant_rows_f32(&row_ids, &mut out_all)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti as u64) * 10 + 1, "fetch_dequant_rows_f32", e))?;
        rdr.fetch_dequant_f32(&row_ids, &valid, &mut out_masked)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti as u64) * 10 + 2, "fetch_dequant_f32", e))?;

        let mut want_all = Vec::with_capacity(16 * ple_dim);
        let mut want_masked = Vec::with_capacity(16 * ple_dim);
        for (idx, &rid) in row_ids.iter().enumerate() {
            let sl = &ref_f64[(rid as usize) * ple_dim..(rid as usize + 1) * ple_dim];
            want_all.extend_from_slice(sl);
            if valid[idx] != 0 {
                want_masked.extend_from_slice(sl);
            } else {
                want_masked.extend(core::iter::repeat_n(0.0f64, ple_dim));
            }
        }
        let err_all = rel_l2_f32_vs_f64(&out_all, &want_all);
        let err_masked = rel_l2_f32_vs_f64(&out_masked, &want_masked);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (ti as u64) * 10 + 3,
            err_all <= 1e-6 && err_masked <= 1e-6,
            "GgufEngramReader fetch_dequant matches pure-f64 oracle across all 6 dtypes",
            || format!("ty={ty:?} err_all={err_all:.3e} err_masked={err_masked:.3e}"),
        )?;
        checks += 1;

        let mut raw_one = vec![0u8; rdr.row_bytes()];
        rdr.fetch_raw(&[row_ids[0]], &mut raw_one)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti as u64) * 10 + 4, "fetch_raw", e))?;
        let mut dq_dispatch = vec![0.0f32; ple_dim];
        dequant_gguf_engram_row(ty, &raw_one, &mut dq_dispatch)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti as u64) * 10 + 5, "dequant_gguf_engram_row", e))?;
        let mut dq_sc = vec![0.0f32; ple_dim];
        let mut dq_direct = vec![0.0f32; ple_dim];
        match ty {
            GgmlType::F8E4M3 => {
                dequant_f8_e4m3_row_scalar(&raw_one, &mut dq_sc);
                dequant_f8_e4m3_row(&raw_one, &mut dq_direct);
            }
            GgmlType::IQ4_NL => {
                dequant_iq4_nl_row_scalar(&raw_one, &mut dq_sc);
                dequant_iq4_nl_row(&raw_one, &mut dq_direct);
            }
            GgmlType::Q8_0 => {
                dequant_q8_0_row_scalar(&raw_one, &mut dq_sc);
                dequant_q8_0_row(&raw_one, &mut dq_direct);
            }
            GgmlType::BF16 => {
                dequant_bf16_row_scalar(&raw_one, &mut dq_sc);
                dequant_bf16_row(&raw_one, &mut dq_direct);
            }
            _ => {
                dq_sc.copy_from_slice(&dq_dispatch);
                dq_direct.copy_from_slice(&dq_dispatch);
            }
        }
        let parity_ok = dq_dispatch
            .iter()
            .zip(dq_sc.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && dq_direct
                .iter()
                .zip(dq_sc.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        check_invariant(
            SUITE,
            scenario,
            seed,
            (ti as u64) * 10 + 6,
            parity_ok,
            "GgufEngramReader SIMD row decode is bit-exact vs scalar",
            || format!("ty={ty:?} SIMD vs scalar mismatch"),
        )?;
        checks += 1;

        let oob_err = rdr.fetch_dequant_rows_f32(&[n_rows as u64], &mut dq_sc).is_err();
        check_invariant(
            SUITE,
            scenario,
            seed,
            (ti as u64) * 10 + 7,
            oob_err,
            "GgufEngramReader rejects out-of-bounds row id",
            || format!("ty={ty:?} accepted oob row"),
        )?;
        checks += 1;

        fold_digest(&mut digest, out_all[0].to_bits() as u64);
        fold_digest(&mut digest, out_masked[ple_dim * 2].to_bits() as u64);
    }

    let bf16_dim = 72usize;
    let bf16_rows = 8usize;
    let bf16_edges: [u16; 12] = [
        0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x4000, 0xC000, 0x7F7F, 0xFF7F,
        0x3EAB,
    ];
    let mut bf16_rng = SimRng::new(seed ^ 0xBF16_E96A);
    let mut bf16_raw = Vec::with_capacity(bf16_rows * bf16_dim * 2);
    let mut bf16_ref = Vec::with_capacity(bf16_rows * bf16_dim);
    for idx in 0..(bf16_rows * bf16_dim) {
        let bits = if idx < bf16_edges.len() {
            bf16_edges[idx]
        } else {
            oracle_f32_to_bf16_bits(bf16_rng.signed_f32(3.5))
        };
        bf16_raw.extend_from_slice(&bits.to_le_bytes());
        bf16_ref.push(f32::from_bits((bits as u32) << 16) as f64);
    }
    let mut bf16_builder = SynthGgufBuilder::new();
    bf16_builder.kv("general.architecture", SynthGgufVal::Str("hy_v4_flash".to_string()));
    bf16_builder.kv("general.type", SynthGgufVal::Str("model".to_string()));
    bf16_builder.tensor(
        "per_layer_token_embd.weight",
        vec![bf16_dim as u64, bf16_rows as u64],
        30,
        bf16_raw,
    );
    let bf16_rdr = GgufEngramReader::from_gguf_bytes(bf16_builder.build())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 90, "BF16 GgufEngramReader", e))?;
    let bf16_qids: [u64; 5] = [0, 7, 3, 0, 5];
    let bf16_valid: [u8; 5] = [1, 1, 0, 1, 1];
    let mut bf16_out = vec![7.0f32; 5 * bf16_dim];
    bf16_rdr
        .fetch_dequant_f32(&bf16_qids, &bf16_valid, &mut bf16_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 91, "BF16 fetch_dequant_f32", e))?;
    let mut bf16_exact = bf16_rdr.dtype() == GgmlType::BF16
        && bf16_rdr.dim() == bf16_dim
        && bf16_rdr.row_bytes() == bf16_dim * 2;
    for (qi, &rid) in bf16_qids.iter().enumerate() {
        for c in 0..bf16_dim {
            let got = bf16_out[qi * bf16_dim + c];
            let want = if bf16_valid[qi] != 0 {
                bf16_ref[(rid as usize) * bf16_dim + c] as f32
            } else {
                0.0f32
            };
            if got.to_bits() != want.to_bits() {
                bf16_exact = false;
            }
        }
    }
    let mut bf16_raw0 = vec![0u8; bf16_rdr.row_bytes()];
    bf16_rdr
        .fetch_raw(&[0], &mut bf16_raw0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 92, "BF16 fetch_raw", e))?;
    let mut bf16_simd = vec![0.0f32; bf16_dim];
    let mut bf16_sc = vec![0.0f32; bf16_dim];
    dequant_bf16_row(&bf16_raw0, &mut bf16_simd);
    dequant_bf16_row_scalar(&bf16_raw0, &mut bf16_sc);
    bf16_exact &= bf16_simd
        .iter()
        .zip(bf16_sc.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        93,
        bf16_exact,
        "BF16 Engram GgufEngramReader handles subnormals, -0.0, max finite, and non-16-multiple dim=72 bit-exact vs pure-f64 oracle",
        || format!("bf16_exact={bf16_exact}"),
    )?;
    checks += 1;
    fold_digest(&mut digest, bf16_out[5].to_bits() as u64);

    Ok((checks, digest))
}

pub fn verify_hy41_tokenizer_dual_namespace(stats: &mut BmcStats) -> Result<(), SimFailure> {
    let scenario = "bmc_hy41_tokenizer_dual_namespace";
    let msgs = vec![
        ChatMessage {
            role: "system".to_string(),
            content: "Be terse.".to_string(),
            reasoning_content: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: "hello".to_string(),
            reasoning_content: None,
            tool_calls: Vec::new(),
        },
    ];
    let tools = vec![ToolSpec {
        name: "lookup".to_string(),
        description: "Find item".to_string(),
        parameters_json: r#"{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}"#.to_string(),
    }];

    for (ni, &(ns, exp_tags)) in [
        ("opensource", &HY4_TAGS_OPENSOURCE),
        ("6124c78e", &HY4_TAGS_ANGELSLIM),
    ]
    .iter()
    .enumerate()
    {
        let prompt = format_hy4_prompt_with_tags(&msgs, &tools, ReasoningEffort::High, true, exp_tags);
        let prompt_ok = prompt.contains(exp_tags.bos)
            && prompt.contains(exp_tags.mid)
            && prompt.contains(exp_tags.think_open);
        let sample_raw = format!(
            "{}plan{}ok{}lookup{}q{}42{}{}{}",
            exp_tags.think_open,
            exp_tags.think_close,
            exp_tags.tool_call_open,
            exp_tags.arg_key_open,
            exp_tags.arg_key_close,
            exp_tags.arg_val_open,
            exp_tags.arg_val_close,
            exp_tags.tool_call_close,
        );
        let parsed = parse_assistant_completion_with_tags(&sample_raw, false, exp_tags);
        let parse_ok = parsed.reasoning_content == "plan"
            && parsed.content == "ok"
            && parsed.tool_calls.len() == 1
            && parsed.tool_calls[0].name == "lookup";
        check_invariant(
            SUITE,
            scenario,
            0,
            (ni as u64) * 10 + 1,
            prompt_ok && parse_ok,
            "Hy4 prompt formatter and completion parser honor both :opensource and :6124c78e namespaces",
            || format!("ns={ns} prompt_ok={prompt_ok} parse_ok={parse_ok} parsed={parsed:?}"),
        )?;
        stats.states_explored += 1;
        stats.transitions_checked += 1;
        stats.checks_passed += 1;

        let tok_json = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{"{bos}":0,"{mid}":1,"{pad}":2,"<｜hy_EOT｜>":8,"{eos}":25,"{to}":29,"{tc}":30,"{tco}":31,"{tcc}":32,"a":40}},"merges":[]}},"added_tokens":[{{"id":0,"content":"{bos}","special":true}},{{"id":8,"content":"<｜hy_EOT｜>","special":true}},{{"id":25,"content":"{eos}","special":true}},{{"id":29,"content":"{to}","special":false}},{{"id":30,"content":"{tc}","special":false}},{{"id":31,"content":"{tco}","special":false}},{{"id":32,"content":"{tcc}","special":false}}]}}"#,
            bos = exp_tags.bos,
            mid = exp_tags.mid,
            pad = exp_tags.pad,
            eos = exp_tags.eos,
            to = exp_tags.think_open,
            tc = exp_tags.think_close,
            tco = exp_tags.tool_call_open,
            tcc = exp_tags.tool_call_close,
        );
        let hf_tok = Hy4Tokenizer::from_hf_tokenizer_json(&tok_json, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, (ni as u64) * 10 + 2, "from_hf_tokenizer_json", e))?;
        let hf_ok = hf_tok.dialect == ChatDialect::Hy4
            && hf_tok.hy4_tag_namespace() == ns
            && hf_tok.bos_id == Some(0)
            && hf_tok.eos_id == 25
            && hf_tok.stop_tokens.contains(&25)
            && hf_tok.stop_tokens.contains(&8)
            && hf_tok.think_open_id == Some(29)
            && hf_tok.think_close_id == Some(30)
            && hf_tok.tool_call_open_id == Some(31)
            && hf_tok.tool_call_close_id == Some(32);
        check_invariant(
            SUITE,
            scenario,
            0,
            (ni as u64) * 10 + 3,
            hf_ok,
            "Hy4Tokenizer::from_hf_tokenizer_json detects :opensource and :6124c78e namespaces",
            || format!("ns={ns} dialect={:?} got_ns={}", hf_tok.dialect, hf_tok.hy4_tag_namespace()),
        )?;
        stats.checks_passed += 1;

        #[cfg(not(miri))]
        {
            let gguf_bytes = build_synth_hy41_tokenizer_gguf_bytes(ns);
            let tmp = TempFileGuard::write_bytes(&format!("tok_{ns}"), ni as u64, &gguf_bytes)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, (ni as u64) * 10 + 4, "write synth tok gguf", e))?;
            let gguf = GgufModel::open(&tmp.path)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, (ni as u64) * 10 + 5, "GgufModel::open", e.to_string()))?;
            let tok = Hy4Tokenizer::from_gguf(&gguf)
                .map_err(|e| SimFailure::new(SUITE, scenario, 0, (ni as u64) * 10 + 6, "Hy4Tokenizer::from_gguf", e))?;
            let dec_skip = tok.decode(&[0, 29, 76, 30, 25, 8], true);
            let gguf_ok = tok.dialect == ChatDialect::Hy4
                && tok.hy4_tag_namespace() == ns
                && tok.hy4_tags().bos == exp_tags.bos
                && tok.bos_id == Some(0)
                && tok.eos_id == 25
                && tok.stop_tokens.contains(&25)
                && tok.stop_tokens.contains(&8)
                && tok.think_open_id == Some(29)
                && tok.think_close_id == Some(30)
                && tok.tool_call_open_id == Some(31)
                && tok.tool_call_close_id == Some(32)
                && !dec_skip.contains(exp_tags.bos)
                && !dec_skip.contains(exp_tags.eos)
                && dec_skip.contains(exp_tags.think_open)
                && dec_skip.contains(exp_tags.think_close);
            check_invariant(
                SUITE,
                scenario,
                0,
                (ni as u64) * 10 + 7,
                gguf_ok,
                "Hy4Tokenizer::from_gguf detects hy_v4_flash ChatDialect::Hy4 and auto-selects :opensource vs :6124c78e tags",
                || format!("ns={ns} dialect={:?} got_ns={} dec_skip={dec_skip:?}", tok.dialect, tok.hy4_tag_namespace()),
            )?;
            stats.checks_passed += 1;
        }
    }
    Ok(())
}

pub fn verify_decensor_basis_4stream(seed: u64, stats: &mut BmcStats) -> Result<u64, SimFailure> {
    let scenario = "bmc_hy41_decensor_4stream";
    let mut rng = SimRng::new(seed ^ 0xDEC0_4571);
    let hid = 64usize;
    let rank = 2usize;
    let mut basis_f64 = vec![0.0f64; rank * hid];
    for r in 0..rank {
        for c in 0..hid {
            basis_f64[r * hid + c] = rng.signed_f32(1.0) as f64;
        }
        for prev in 0..r {
            let mut dot = 0.0f64;
            for c in 0..hid {
                dot += basis_f64[r * hid + c] * basis_f64[prev * hid + c];
            }
            for c in 0..hid {
                basis_f64[r * hid + c] -= dot * basis_f64[prev * hid + c];
            }
        }
        let mut n2 = 0.0f64;
        for c in 0..hid {
            n2 += basis_f64[r * hid + c] * basis_f64[r * hid + c];
        }
        let inv = 1.0 / n2.sqrt();
        for c in 0..hid {
            basis_f64[r * hid + c] *= inv;
        }
    }
    let basis_f32: Vec<f32> = basis_f64.iter().map(|&v| v as f32).collect();
    let basis_f64_from_f32: Vec<f64> = basis_f32.iter().map(|&v| v as f64).collect();
    let thr_f32 = vec![0.15f32, 0.02f32];
    let thr_f64: Vec<f64> = thr_f32.iter().map(|&v| v as f64).collect();
    let layer = OrthoProjLayerBasis {
        layer_idx: 1,
        rank,
        basis: basis_f32,
        thresholds: thr_f32,
    };

    let x_orig: Vec<f32> = (0..(2 * HY41_HC_MULT * hid))
        .map(|_| rng.signed_f32(1.5))
        .collect();
    let mut x_zero = x_orig.clone();
    apply_ortho_proj_layer_f32(&mut x_zero, hid, &layer, 0.0, OrthoProjMode::HalfSpace)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "apply_ortho_proj strength=0", e))?;
    let noop_exact = x_zero
        .iter()
        .zip(x_orig.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        noop_exact,
        "--decensor-basis n_streams=4 strength=0.0 is 100% bit-exact no-op",
        || "strength=0.0 modified 4-stream residual".to_string(),
    )?;
    stats.checks_passed += 1;

    let mut digest = 0u64;
    for (mi, &(mode, is_half)) in [
        (OrthoProjMode::HalfSpace, true),
        (OrthoProjMode::FullSpace, false),
    ]
    .iter()
    .enumerate()
    {
        let mut x_got = x_orig.clone();
        let mut x_ref: Vec<f64> = x_orig.iter().map(|&v| v as f64).collect();
        apply_ortho_proj_layer_f32(&mut x_got, hid, &layer, 1.25, mode)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2 + mi as u64, "apply_ortho_proj", e))?;
        oracle_ortho_proj_4stream_f64(
            &mut x_ref,
            hid,
            rank,
            &basis_f64_from_f32,
            &thr_f64,
            1.25,
            is_half,
        );
        let err = rel_l2_f32_vs_f64(&x_got, &x_ref);
        check_invariant(
            SUITE,
            scenario,
            seed,
            2 + mi as u64,
            err <= 1e-6,
            "--decensor-basis n_streams=4 matches pure-f64 orthogonal projection oracle",
            || format!("mode={mode:?} rel_l2={err:.3e}"),
        )?;
        stats.states_explored += 1;
        stats.transitions_checked += 1;
        stats.checks_passed += 1;
        fold_digest(&mut digest, x_got[0].to_bits() as u64);
    }
    Ok(digest)
}

pub fn verify_kquant_arena_and_swiglu_bmc(stats: &mut BmcStats) -> Result<(), SimFailure> {
    let scenario = "bmc_hy41_kquant_arena_swiglu";

    let g_vals: [f32; 10] = [-100.0, -15.0, -10.0, -1.0, 0.0, 1.0, 9.5, 10.0, 12.0, 40.0];
    let u_vals: [f32; 10] = [-25.0, -10.5, -10.0, -0.5, 0.0, 0.5, 9.5, 10.0, 10.5, 25.0];
    let mut g_clamped = g_vals.to_vec();
    let mut g_unclamped = g_vals.to_vec();
    swiglu_limit_inplace(&mut g_clamped, &u_vals, HY4_ROUTED_SWIGLU_LIMIT);
    swiglu_unclamped_inplace(&mut g_unclamped, &u_vals);
    let mut sw_ok = (HY4_ROUTED_SWIGLU_LIMIT - 10.0).abs() == 0.0;
    for i in 0..g_vals.len() {
        let ref_c = oracle_swiglu_clamped_f64(g_vals[i] as f64, u_vals[i] as f64, HY41_SWIGLU_LIMIT_F64);
        let ref_u = oracle_swiglu_unclamped_f64(g_vals[i] as f64, u_vals[i] as f64);
        if ((g_clamped[i] as f64) - ref_c).abs() > 1e-4 * ref_c.abs().max(1.0) {
            sw_ok = false;
        }
        if ((g_unclamped[i] as f64) - ref_u).abs() > 1e-4 * ref_u.abs().max(1.0) {
            sw_ok = false;
        }
        if g_clamped[i].abs() > 100.0 + 1e-4 {
            sw_ok = false;
        }
        stats.states_explored += 1;
        stats.transitions_checked += 1;
    }
    let diverge_ok = (g_clamped[9] - g_unclamped[9]).abs() > 100.0;
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        sw_ok && diverge_ok,
        "swiglu_limit_inplace(10.0) clamps routed experts while swiglu_unclamped_inplace leaves shared/dense unclamped",
        || format!("sw_ok={sw_ok} diverge_ok={diverge_ok} c9={} u9={}", g_clamped[9], g_unclamped[9]),
    )?;
    stats.checks_passed += 1;

    let plan_ok = plan_kquant_hugetlb_1g_bytes(HUGE_PAGE_1GIB, DEFAULT_ZONE_A_CAP_BYTES, false).is_none()
        && plan_kquant_hugetlb_1g_bytes(HUGE_PAGE_1GIB - 1, DEFAULT_ZONE_A_CAP_BYTES, true).is_none()
        && plan_kquant_hugetlb_1g_bytes(HUGE_PAGE_1GIB, DEFAULT_ZONE_A_CAP_BYTES, true) == Some(HUGE_PAGE_1GIB)
        && plan_kquant_hugetlb_1g_bytes(
            2 * HUGE_PAGE_1GIB - HUGETLB_1G_MAX_WASTE_BYTES,
            DEFAULT_ZONE_A_CAP_BYTES,
            true,
        ) == Some(2 * HUGE_PAGE_1GIB)
        && plan_kquant_hugetlb_1g_bytes(
            2 * HUGE_PAGE_1GIB - HUGETLB_1G_MAX_WASTE_BYTES - 1,
            DEFAULT_ZONE_A_CAP_BYTES,
            true,
        )
        .is_none()
        && plan_kquant_hugetlb_1g_bytes(DEFAULT_ZONE_A_CAP_BYTES + 1, DEFAULT_ZONE_A_CAP_BYTES, true)
            .is_none();
    check_invariant(
        SUITE,
        scenario,
        0,
        2,
        plan_ok,
        "plan_kquant_hugetlb_1g_bytes enforces enabled gate, 1 GiB minimum, 256 MiB waste cap, and Zone-A ceiling",
        || "plan_kquant_hugetlb_1g_bytes boundary check failed".to_string(),
    )?;
    stats.checks_passed += 1;

    let mut arena = ZoneAKQuantArena::new(4096, 8192, false, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 3, "ZoneAKQuantArena::new", e))?;
    let s0 = arena
        .alloc_slot(130)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 4, "alloc_slot s0", e))?;
    let s1 = arena
        .alloc_slot(256)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "alloc_slot s1", e))?;
    arena.slot_bytes_mut(s0).fill(0x5A);
    arena.slot_bytes_mut(s1).fill(0xA5);
    let arena_ok = s0.offset == 0
        && s1.offset == 192
        && (s1.offset % 64) == 0
        && arena.slot_bytes(s0).iter().all(|&b| b == 0x5A)
        && arena.slot_bytes(s1).iter().all(|&b| b == 0xA5)
        && arena.used_bytes() == 192 + 256
        && arena.capacity_bytes() >= 4096
        && arena.max_zone_a_bytes() == 8192
        && arena.alloc_slot(4096).is_err()
        && ZoneAKQuantArena::new(0, 8192, false, false).is_err()
        && ZoneAKQuantArena::new(8193, 8192, false, false).is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        6,
        arena_ok,
        "ZoneAKQuantArena 64-byte slot alignment, bounds checks, and fallback work UB-free",
        || format!("s0={s0:?} s1={s1:?} used={}", arena.used_bytes()),
    )?;
    stats.states_explored += 3;
    stats.transitions_checked += 3;
    stats.checks_passed += 1;

    let mut q23_layout_ok = BLOCK_Q2_K_BYTES == 84
        && BLOCK_Q3_K_BYTES == 110
        && BLOCK_Q2_K_R4_BYTES == 336
        && BLOCK_Q3_K_R4_BYTES == 440
        && core::mem::size_of::<BlockQ2KR4>() == 336
        && core::mem::size_of::<BlockQ3KR4>() == 440
        && KQuantR4Type::from_ggml(GgmlType::Q2_K) == Some(KQuantR4Type::Q2K)
        && KQuantR4Type::from_ggml(GgmlType::Q3_K) == Some(KQuantR4Type::Q3K)
        && KQuantR4Type::Q2K.to_ggml() == GgmlType::Q2_K
        && KQuantR4Type::Q3K.to_ggml() == GgmlType::Q3_K
        && KQuantR4Type::Q2K.raw_block_bytes() == 84
        && KQuantR4Type::Q3K.raw_block_bytes() == 110
        && KQuantR4Type::Q2K.r4_block_bytes() == 336
        && KQuantR4Type::Q3K.r4_block_bytes() == 440
        && r4_matrix_bytes(GgmlType::Q2_K, 7, 256) == Ok(2 * 336)
        && r4_matrix_bytes(GgmlType::Q3_K, 7, 256) == Ok(2 * 440);
    let mut sc_cases: Vec<[u8; 12]> = vec![[0u8; 12], [0xFFu8; 12], [0xAAu8; 12], [0x55u8; 12]];
    for bit in 0..96usize {
        let mut arr = [0u8; 12];
        arr[bit / 8] = 1u8 << (bit % 8);
        sc_cases.push(arr);
    }
    for sc_raw in &sc_cases {
        let got = unpack_q3_k_scales(sc_raw);
        let want = oracle_unpack_q3_k_scales(sc_raw);
        for i in 0..16 {
            if (got[i] as i32) != want[i] {
                q23_layout_ok = false;
            }
        }
        stats.states_explored += 1;
        stats.transitions_checked += 1;
    }
    let mut q2_edge = vec![0u8; 2 * 84];
    q2_edge[0..16].fill(0xFF);
    q2_edge[16..80].fill(0xE4);
    q2_edge[80..82].copy_from_slice(&oracle_f32_to_f16_bits(0.125).to_le_bytes());
    q2_edge[82..84].copy_from_slice(&oracle_f32_to_f16_bits(0.0625).to_le_bytes());
    q2_edge[84..100].fill(0x00);
    q2_edge[100..164].fill(0xFF);
    q2_edge[164..166].copy_from_slice(&oracle_f32_to_f16_bits(0.0).to_le_bytes());
    q2_edge[166..168].copy_from_slice(&oracle_f32_to_f16_bits(0.0).to_le_bytes());
    let mut q2_dq = vec![0.0f32; 512];
    dequantize_row_q2_k(&q2_edge, &mut q2_dq);
    let q2_ref = oracle_dequant_q2_k_f64(&q2_edge, 2);
    let q2_edge_err = rel_l2_f32_vs_f64(&q2_dq, &q2_ref);

    let mut q3_edge = vec![0u8; 2 * 110];
    q3_edge[0..32].fill(0x00);
    q3_edge[32..96].fill(0xE4);
    q3_edge[96..108].fill(0x00);
    q3_edge[108..110].copy_from_slice(&oracle_f32_to_f16_bits(-0.0625).to_le_bytes());
    q3_edge[110..142].fill(0xFF);
    q3_edge[142..206].fill(0x1B);
    q3_edge[206..218].fill(0xFF);
    q3_edge[218..220].copy_from_slice(&oracle_f32_to_f16_bits(0.0625).to_le_bytes());
    let mut q3_dq = vec![0.0f32; 512];
    dequantize_row_q3_k(&q3_edge, &mut q3_dq);
    let q3_ref = oracle_dequant_q3_k_f64(&q3_edge, 2);
    let q3_edge_err = rel_l2_f32_vs_f64(&q3_dq, &q3_ref);

    check_invariant(
        SUITE,
        scenario,
        0,
        7,
        q23_layout_ok && q2_edge_err <= 1e-6 && q3_edge_err <= 1e-6,
        "Q2_K/Q3_K BlockR4 layouts (336/440 B), 96-bit scale unpack walk, and extreme dequant blocks match pure-f64 oracle",
        || format!("layout={q23_layout_ok} q2_err={q2_edge_err:.3e} q3_err={q3_edge_err:.3e}"),
    )?;
    stats.checks_passed += 1;
    Ok(())
}

pub fn verify_gguf_kquant_r4_and_moe_diff(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "diff_gguf_kquant_r4_and_moe";
    let mut rng = SimRng::new(seed ^ 0x44A1_1001);
    let mut checks = 0u64;
    let mut digest = 0u64;

    let k_cols = 256usize;
    let rows_list: [usize; 2] = [7, 12];
    let m_list: [usize; 5] = [1, 2, 3, 4, 6];
    let q8k_types: [GgmlType; 6] = [
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_XS,
    ];

    for (ti, &ty) in q8k_types.iter().enumerate() {
        for (ri, &rows) in rows_list.iter().enumerate() {
            let raw = oracle_make_random_kquant_blocks(&mut rng, ty, rows, k_cols, 0.35);
            let rb = raw.len() / rows;
            let mut w_f64 = Vec::with_capacity(rows * k_cols);
            for r in 0..rows {
                let row_raw = &raw[r * rb..(r + 1) * rb];
                let ref_row = oracle_dequant_row_hy41_f64(ty, row_raw, k_cols);
                let mut got_row = vec![0.0f32; k_cols];
                dequantize_row_any(ty, row_raw, &mut got_row)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti * 10 + ri) as u64, "dequantize_row_any", e))?;
                let dq_err = rel_l2_f32_vs_f64(&got_row, &ref_row);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (ti * 10 + ri) as u64,
                    dq_err <= 1e-6,
                    "gguf_kquant dequantize_row_any matches independent pure-f64 oracle",
                    || format!("ty={ty:?} rows={rows} r={r} rel_l2={dq_err:.3e}"),
                )?;
                w_f64.extend_from_slice(&ref_row);
            }
            checks += 1;

            let r4 = repack_kquant_to_r4_vec(ty, &raw, rows, k_cols)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti * 10 + ri) as u64, "repack_kquant_to_r4_vec", e))?;
            let mut arena = ZoneAKQuantArena::new(r4.len() + 64, r4.len() + 128, false, false)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti * 10 + ri) as u64, "arena", e))?;
            let slot = arena
                .alloc_slot(r4_matrix_bytes(ty, rows, k_cols).expect("r4 bytes"))
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti * 10 + ri) as u64, "slot", e))?;
            repack_kquant_to_r4_bytes(ty, &raw, rows, k_cols, arena.slot_bytes_mut(slot))
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (ti * 10 + ri) as u64, "repack_bytes", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                (ti * 10 + ri) as u64,
                arena.slot_bytes(slot) == r4.as_slice(),
                "repack_kquant_to_r4_bytes into ZoneAKQuantArena matches repack_kquant_to_r4_vec bit-exact",
                || format!("ty={ty:?} rows={rows}"),
            )?;
            checks += 1;

            for &m in &m_list {
                let x_f32: Vec<f32> = (0..(m * k_cols)).map(|_| rng.signed_f32(1.2)).collect();
                let mut x_q8k = vec![BlockQ8K::default(); m * (k_cols / QK_K)];
                let mut x_q8k_sc = vec![BlockQ8K::default(); m * (k_cols / QK_K)];
                for mi in 0..m {
                    quantize_row_q8_k(&x_f32[mi * k_cols..(mi + 1) * k_cols], &mut x_q8k[mi..mi + 1]);
                    quantize_row_q8_k_scalar(&x_f32[mi * k_cols..(mi + 1) * k_cols], &mut x_q8k_sc[mi..mi + 1]);
                }

                let mut out_simd = vec![0.0f32; m * rows];
                let mut out_scalar = vec![0.0f32; m * rows];
                let mut out_f32_api = vec![0.0f32; m * rows];
                let mut out_row_major = vec![0.0f32; m * rows];
                matmul_kquant_r4_q8_k(ty, &r4, rows, k_cols, &x_q8k, m, &mut out_simd)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, m as u64, "matmul_kquant_r4_q8_k", e))?;
                matmul_kquant_r4_q8_k_scalar(ty, &r4, rows, k_cols, &x_q8k_sc, m, &mut out_scalar)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, m as u64, "matmul_kquant_r4_q8_k_scalar", e))?;
                matmul_kquant_r4_f32(ty, &r4, rows, k_cols, &x_f32, m, &mut out_f32_api)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, m as u64, "matmul_kquant_r4_f32", e))?;
                matmul_row_major_f32(ty, &raw, rows, k_cols, &x_f32, m, &mut out_row_major)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, m as u64, "matmul_row_major_f32", e))?;

                let mut ref_q8k_f64 = Vec::with_capacity(m * rows);
                let mut ref_unq_f64 = Vec::with_capacity(m * rows);
                for mi in 0..m {
                    let x_dq: Vec<f64> = (0..k_cols)
                        .map(|c| (x_q8k[mi].d as f64) * (x_q8k[mi].qs[c] as f64))
                        .collect();
                    let x_unq: Vec<f64> = x_f32[mi * k_cols..(mi + 1) * k_cols]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    ref_q8k_f64.extend_from_slice(&oracle_matvec_f64(&w_f64, rows, k_cols, &x_dq));
                    ref_unq_f64.extend_from_slice(&oracle_matvec_f64(&w_f64, rows, k_cols, &x_unq));
                }

                let err_rm = rel_l2_f32_vs_f64(&out_row_major, &ref_unq_f64);
                let err_simd_ref = rel_l2_f32_vs_f64(&out_simd, &ref_q8k_f64);
                let err_sc_ref = rel_l2_f32_vs_f64(&out_scalar, &ref_q8k_f64);
                let err_f32_api = rel_l2_f32_vs_f64(&out_f32_api, &ref_q8k_f64);
                let dot0_sc = match ty {
                    GgmlType::Q2_K => dot_q2_k_q8_k_scalar(&raw[..rb], &x_q8k[..1]),
                    GgmlType::Q3_K => dot_q3_k_q8_k_scalar(&raw[..rb], &x_q8k[..1]),
                    GgmlType::Q4_K => dot_q4_k_q8_k_scalar(&raw[..rb], &x_q8k[..1]),
                    GgmlType::Q5_K => dot_q5_k_q8_k_scalar(&raw[..rb], &x_q8k[..1]),
                    GgmlType::Q6_K => dot_q6_k_q8_k_scalar(&raw[..rb], &x_q8k[..1]),
                    GgmlType::IQ4_XS => dot_iq4_xs_q8_k_scalar(&raw[..rb], &x_q8k[..1]),
                    _ => unreachable!(),
                };
                let dot0_any = dot_row_any_f32(ty, &raw[..rb], &x_f32[..k_cols])
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, m as u64, "dot_row_any_f32", e))?;
                let dot0_ok = ((dot0_sc as f64) - ref_q8k_f64[0]).abs() <= 1e-4 * ref_q8k_f64[0].abs().max(1.0)
                    && ((dot0_any as f64) - ref_unq_f64[0]).abs() <= 1e-4 * ref_unq_f64[0].abs().max(1.0);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (ti * 100 + ri * 10 + m) as u64,
                    err_rm <= 1e-5 && err_simd_ref <= 1e-4 && err_sc_ref <= 1e-4 && err_f32_api <= 1e-4 && dot0_ok,
                    "K-quant R4 SIMD vpdpbusd, scalar R4, and row-major GEMM match independent pure-f64 oracle",
                    || format!("ty={ty:?} rows={rows} m={m} rm={err_rm:.3e} simd={err_simd_ref:.3e} sc={err_sc_ref:.3e} api={err_f32_api:.3e}"),
                )?;
                checks += 1;
                fold_digest(&mut digest, out_simd[0].to_bits() as u64);
            }
        }
    }

    let q8_rows = 10usize;
    let q8_raw = oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, q8_rows, k_cols, 0.35);
    let q8_rb = q8_raw.len() / q8_rows;
    let mut q8_f64 = Vec::with_capacity(q8_rows * k_cols);
    for r in 0..q8_rows {
        q8_f64.extend_from_slice(&oracle_dequant_row_hy41_f64(
            GgmlType::Q8_0,
            &q8_raw[r * q8_rb..(r + 1) * q8_rb],
            k_cols,
        ));
    }
    let q8_r4 = repack_kquant_to_r4_vec(GgmlType::Q8_0, &q8_raw, q8_rows, k_cols)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 500, "repack Q8_0 R4", e))?;
    let nb_q8 = k_cols / QK_Q8_0;
    for &m in &[1usize, 3, 6] {
        let x_f32: Vec<f32> = (0..(m * k_cols)).map(|_| rng.signed_f32(1.2)).collect();
        let mut x_act = vec![BlockQ8_0Act::default(); m * nb_q8];
        let mut x_act_sc = vec![BlockQ8_0Act::default(); m * nb_q8];
        for mi in 0..m {
            quantize_row_q8_0_act(&x_f32[mi * k_cols..(mi + 1) * k_cols], &mut x_act[mi * nb_q8..(mi + 1) * nb_q8]);
            quantize_row_q8_0_act_scalar(&x_f32[mi * k_cols..(mi + 1) * k_cols], &mut x_act_sc[mi * nb_q8..(mi + 1) * nb_q8]);
        }
        let mut out_simd = vec![0.0f32; m * q8_rows];
        let mut out_sc = vec![0.0f32; m * q8_rows];
        matmul_q8_0_r4_act(&q8_r4, q8_rows, k_cols, &x_act, m, &mut out_simd)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 500 + m as u64, "matmul_q8_0_r4_act", e))?;
        matmul_q8_0_r4_act_scalar(&q8_r4, q8_rows, k_cols, &x_act_sc, m, &mut out_sc)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 500 + m as u64, "matmul_q8_0_r4_act_scalar", e))?;
        let mut ref_q8_f64 = Vec::with_capacity(m * q8_rows);
        for mi in 0..m {
            let mut x_dq = Vec::with_capacity(k_cols);
            for b in 0..nb_q8 {
                let blk = &x_act[mi * nb_q8 + b];
                for j in 0..QK_Q8_0 {
                    x_dq.push((blk.d as f64) * (blk.qs[j] as f64));
                }
            }
            ref_q8_f64.extend_from_slice(&oracle_matvec_f64(&q8_f64, q8_rows, k_cols, &x_dq));
        }
        let err_simd = rel_l2_f32_vs_f64(&out_simd, &ref_q8_f64);
        let err_sc = rel_l2_f32_vs_f64(&out_sc, &ref_q8_f64);
        let dot0 = dot_q8_0_q8_0_scalar(&q8_raw[..q8_rb], &x_act[..nb_q8]);
        let dot0_ok = ((dot0 as f64) - ref_q8_f64[0]).abs() <= 1e-4 * ref_q8_f64[0].abs().max(1.0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            510 + m as u64,
            err_simd <= 1e-4 && err_sc <= 1e-4 && dot0_ok,
            "Q8_0 R4 SIMD and scalar GEMM match pure-f64 quantized-act oracle",
            || format!("m={m} simd={err_simd:.3e} sc={err_sc:.3e}"),
        )?;
        checks += 1;
        fold_digest(&mut digest, out_simd[0].to_bits() as u64);
    }

    let latent = 256usize;
    let ff_exp = 256usize;
    let n_exp = 4usize;
    let top_k = 2usize;
    let m_moe = 3usize;
    let moe_ty = GgmlType::Q5_K;
    let mut g_r4s = Vec::with_capacity(n_exp);
    let mut u_r4s = Vec::with_capacity(n_exp);
    let mut d_r4s = Vec::with_capacity(n_exp);
    let mut g_f64s = Vec::with_capacity(n_exp);
    let mut u_f64s = Vec::with_capacity(n_exp);
    let mut d_f64s = Vec::with_capacity(n_exp);
    for _ in 0..n_exp {
        let g_raw = oracle_make_random_kquant_blocks(&mut rng, moe_ty, ff_exp, latent, 0.25);
        let u_raw = oracle_make_random_kquant_blocks(&mut rng, moe_ty, ff_exp, latent, 0.25);
        let d_raw = oracle_make_random_kquant_blocks(&mut rng, moe_ty, latent, ff_exp, 0.25);
        let rb = g_raw.len() / ff_exp;
        let mut gf = Vec::with_capacity(ff_exp * latent);
        let mut uf = Vec::with_capacity(ff_exp * latent);
        let mut df = Vec::with_capacity(latent * ff_exp);
        for r in 0..ff_exp {
            gf.extend_from_slice(&oracle_dequant_row_hy41_f64(moe_ty, &g_raw[r * rb..(r + 1) * rb], latent));
            uf.extend_from_slice(&oracle_dequant_row_hy41_f64(moe_ty, &u_raw[r * rb..(r + 1) * rb], latent));
            df.extend_from_slice(&oracle_dequant_row_hy41_f64(moe_ty, &d_raw[r * rb..(r + 1) * rb], ff_exp));
        }
        g_r4s.push(repack_kquant_to_r4_vec(moe_ty, &g_raw, ff_exp, latent).expect("g r4"));
        u_r4s.push(repack_kquant_to_r4_vec(moe_ty, &u_raw, ff_exp, latent).expect("u r4"));
        d_r4s.push(repack_kquant_to_r4_vec(moe_ty, &d_raw, latent, ff_exp).expect("d r4"));
        g_f64s.push(gf);
        u_f64s.push(uf);
        d_f64s.push(df);
    }
    let views: Vec<Option<KQuantExpertR4View<'_>>> = (0..n_exp)
        .map(|e| {
            Some(KQuantExpertR4View {
                gate_ty: moe_ty,
                gate_r4: &g_r4s[e],
                up_ty: moe_ty,
                up_r4: &u_r4s[e],
                down_ty: moe_ty,
                down_r4: &d_r4s[e],
            })
        })
        .collect();
    let z_in: Vec<f32> = (0..(m_moe * latent)).map(|_| rng.signed_f32(2.5)).collect();
    let expert_ids: Vec<i32> = vec![0, 2, 1, 3, 2, 0];
    let expert_weights: Vec<f32> = vec![2.4, 1.598, 1.9, 2.098, 3.1, 0.898];
    let mut z_out_clamped = vec![0.0f32; m_moe * latent];
    eval_kquant_moe_batch_r4(
        None,
        &views,
        latent,
        ff_exp,
        top_k,
        m_moe,
        &z_in,
        &expert_ids,
        &expert_weights,
        Some(HY4_ROUTED_SWIGLU_LIMIT),
        &mut z_out_clamped,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 600, "eval_kquant_moe_batch_r4", e))?;

    let mut z_out_unclamped = vec![0.0f32; m_moe * latent];
    eval_kquant_moe_batch_r4(
        None,
        &views,
        latent,
        ff_exp,
        top_k,
        m_moe,
        &z_in,
        &expert_ids,
        &expert_weights,
        None,
        &mut z_out_unclamped,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 600, "eval_kquant_moe_batch_r4 unclamped", e))?;

    let mut z_ref_f64 = vec![0.0f64; m_moe * latent];
    let mut z_ref_unclamped_f64 = vec![0.0f64; m_moe * latent];
    for mi in 0..m_moe {
        let mut qz = [BlockQ8K::default()];
        quantize_row_q8_k(&z_in[mi * latent..(mi + 1) * latent], &mut qz);
        let z_dq: Vec<f64> = (0..latent).map(|c| (qz[0].d as f64) * (qz[0].qs[c] as f64)).collect();
        for k in 0..top_k {
            let eid = expert_ids[mi * top_k + k] as usize;
            let ew = expert_weights[mi * top_k + k] as f64;
            let g = oracle_matvec_f64(&g_f64s[eid], ff_exp, latent, &z_dq);
            let u = oracle_matvec_f64(&u_f64s[eid], ff_exp, latent, &z_dq);
            let h_c_f32: Vec<f32> = (0..ff_exp)
                .map(|i| oracle_swiglu_clamped_f64(g[i], u[i], HY41_SWIGLU_LIMIT_F64) as f32)
                .collect();
            let h_u_f32: Vec<f32> = (0..ff_exp)
                .map(|i| oracle_swiglu_unclamped_f64(g[i], u[i]) as f32)
                .collect();
            let mut qh_c = [BlockQ8K::default()];
            let mut qh_u = [BlockQ8K::default()];
            quantize_row_q8_k(&h_c_f32, &mut qh_c);
            quantize_row_q8_k(&h_u_f32, &mut qh_u);
            let hc_dq: Vec<f64> = (0..ff_exp).map(|c| (qh_c[0].d as f64) * (qh_c[0].qs[c] as f64)).collect();
            let hu_dq: Vec<f64> = (0..ff_exp).map(|c| (qh_u[0].d as f64) * (qh_u[0].qs[c] as f64)).collect();
            let dn_c = oracle_matvec_f64(&d_f64s[eid], latent, ff_exp, &hc_dq);
            let dn_u = oracle_matvec_f64(&d_f64s[eid], latent, ff_exp, &hu_dq);
            for d in 0..latent {
                z_ref_f64[mi * latent + d] += ew * dn_c[d];
                z_ref_unclamped_f64[mi * latent + d] += ew * dn_u[d];
            }
        }
    }
    let moe_err = rel_l2_f32_vs_f64(&z_out_clamped, &z_ref_f64);
    let moe_u_err = rel_l2_f32_vs_f64(&z_out_unclamped, &z_ref_unclamped_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        601,
        moe_err <= 3e-3 && moe_u_err <= 3e-3,
        "eval_kquant_moe_batch_r4 (swiglu_limit=10.0 and unclamped) matches independent pure-f64 LatentMoE oracle",
        || format!("clamped_rel_l2={moe_err:.3e} unclamped_rel_l2={moe_u_err:.3e}"),
    )?;
    checks += 1;
    fold_digest(&mut digest, z_out_clamped[0].to_bits() as u64);

    let (c_addr, d_addr) = verify_kquant_moe_address_sorted_parity_inner(seed, None)?;
    checks += c_addr;
    fold_digest(&mut digest, d_addr);

    Ok((checks, digest))
}

fn verify_kquant_moe_address_sorted_parity_inner(
    seed: u64,
    pool: Option<&ti_cpu::PinnedWorkerPool>,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "diff_kquant_moe_address_sorted_parity";
    let mut rng = SimRng::new(seed ^ 0xA112_AD50);
    let latent = 256usize;
    let ff_exp = 256usize;
    let n_exp = 6usize;
    let top_k = 3usize;
    let m_moe = 3usize;
    let exp_specs: [(GgmlType, GgmlType, GgmlType); 6] = [
        (GgmlType::Q2_K, GgmlType::Q2_K, GgmlType::Q3_K),
        (GgmlType::Q3_K, GgmlType::Q3_K, GgmlType::Q4_K),
        (GgmlType::Q2_K, GgmlType::Q3_K, GgmlType::IQ4_XS),
        (GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q2_K),
        (GgmlType::Q4_K, GgmlType::IQ4_XS, GgmlType::Q3_K),
        (GgmlType::Q2_K, GgmlType::Q2_K, GgmlType::Q2_K),
    ];

    let mut g_r4s = Vec::with_capacity(n_exp);
    let mut u_r4s = Vec::with_capacity(n_exp);
    let mut d_r4s = Vec::with_capacity(n_exp);
    let mut g_f64s = Vec::with_capacity(n_exp);
    let mut u_f64s = Vec::with_capacity(n_exp);
    let mut d_f64s = Vec::with_capacity(n_exp);
    let mut total_bytes = 0usize;
    for &(g_ty, u_ty, d_ty) in &exp_specs {
        let g_raw = oracle_make_random_kquant_blocks(&mut rng, g_ty, ff_exp, latent, 0.25);
        let u_raw = oracle_make_random_kquant_blocks(&mut rng, u_ty, ff_exp, latent, 0.25);
        let d_raw = oracle_make_random_kquant_blocks(&mut rng, d_ty, latent, ff_exp, 0.25);
        let g_rb = g_raw.len() / ff_exp;
        let u_rb = u_raw.len() / ff_exp;
        let d_rb = d_raw.len() / latent;
        let mut gf = Vec::with_capacity(ff_exp * latent);
        let mut uf = Vec::with_capacity(ff_exp * latent);
        let mut df = Vec::with_capacity(latent * ff_exp);
        for r in 0..ff_exp {
            gf.extend_from_slice(&oracle_dequant_row_hy41_f64(g_ty, &g_raw[r * g_rb..(r + 1) * g_rb], latent));
            uf.extend_from_slice(&oracle_dequant_row_hy41_f64(u_ty, &u_raw[r * u_rb..(r + 1) * u_rb], latent));
        }
        for r in 0..latent {
            df.extend_from_slice(&oracle_dequant_row_hy41_f64(d_ty, &d_raw[r * d_rb..(r + 1) * d_rb], ff_exp));
        }
        let gr4 = repack_kquant_to_r4_vec(g_ty, &g_raw, ff_exp, latent)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "repack gate", e))?;
        let ur4 = repack_kquant_to_r4_vec(u_ty, &u_raw, ff_exp, latent)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "repack up", e))?;
        let dr4 = repack_kquant_to_r4_vec(d_ty, &d_raw, latent, ff_exp)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "repack down", e))?;
        total_bytes += gr4.len() + ur4.len() + dr4.len() + 512;
        g_r4s.push(gr4);
        u_r4s.push(ur4);
        d_r4s.push(dr4);
        g_f64s.push(gf);
        u_f64s.push(uf);
        d_f64s.push(df);
    }

    let cap = total_bytes + 4096;
    let mut arena_asc = ZoneAKQuantArena::new(cap, cap + 4096, false, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "arena_asc", e))?;
    let mut arena_scr = ZoneAKQuantArena::new(cap, cap + 4096, false, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "arena_scr", e))?;

    let mut asc_g = Vec::with_capacity(n_exp);
    let mut asc_u = Vec::with_capacity(n_exp);
    let mut asc_d = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let sg = arena_asc.alloc_slot(g_r4s[e].len()).map_err(|er| SimFailure::new(SUITE, scenario, seed, 6, "asc sg", er))?;
        let su = arena_asc.alloc_slot(u_r4s[e].len()).map_err(|er| SimFailure::new(SUITE, scenario, seed, 7, "asc su", er))?;
        let sd = arena_asc.alloc_slot(d_r4s[e].len()).map_err(|er| SimFailure::new(SUITE, scenario, seed, 8, "asc sd", er))?;
        arena_asc.slot_bytes_mut(sg).copy_from_slice(&g_r4s[e]);
        arena_asc.slot_bytes_mut(su).copy_from_slice(&u_r4s[e]);
        arena_asc.slot_bytes_mut(sd).copy_from_slice(&d_r4s[e]);
        asc_g.push(sg);
        asc_u.push(su);
        asc_d.push(sd);
    }

    let perm_gu: [usize; 6] = [5, 2, 0, 4, 1, 3];
    let perm_dn: [usize; 6] = [3, 0, 4, 2, 5, 1];
    let mut scr_g = [None; 6];
    let mut scr_u = [None; 6];
    let mut scr_d = [None; 6];
    for &e in &perm_gu {
        let sg = arena_scr.alloc_slot(g_r4s[e].len()).map_err(|er| SimFailure::new(SUITE, scenario, seed, 9, "scr sg", er))?;
        let su = arena_scr.alloc_slot(u_r4s[e].len()).map_err(|er| SimFailure::new(SUITE, scenario, seed, 10, "scr su", er))?;
        arena_scr.slot_bytes_mut(sg).copy_from_slice(&g_r4s[e]);
        arena_scr.slot_bytes_mut(su).copy_from_slice(&u_r4s[e]);
        scr_g[e] = Some(sg);
        scr_u[e] = Some(su);
    }
    for &e in &perm_dn {
        let sd = arena_scr.alloc_slot(d_r4s[e].len()).map_err(|er| SimFailure::new(SUITE, scenario, seed, 11, "scr sd", er))?;
        arena_scr.slot_bytes_mut(sd).copy_from_slice(&d_r4s[e]);
        scr_d[e] = Some(sd);
    }

    let views_asc: Vec<Option<KQuantExpertR4View<'_>>> = (0..n_exp)
        .map(|e| {
            let (g_ty, u_ty, d_ty) = exp_specs[e];
            Some(KQuantExpertR4View {
                gate_ty: g_ty,
                gate_r4: arena_asc.slot_bytes(asc_g[e]),
                up_ty: u_ty,
                up_r4: arena_asc.slot_bytes(asc_u[e]),
                down_ty: d_ty,
                down_r4: arena_asc.slot_bytes(asc_d[e]),
            })
        })
        .collect();
    let views_scr: Vec<Option<KQuantExpertR4View<'_>>> = (0..n_exp)
        .map(|e| {
            let (g_ty, u_ty, d_ty) = exp_specs[e];
            Some(KQuantExpertR4View {
                gate_ty: g_ty,
                gate_r4: arena_scr.slot_bytes(scr_g[e].expect("scr g")),
                up_ty: u_ty,
                up_r4: arena_scr.slot_bytes(scr_u[e].expect("scr u")),
                down_ty: d_ty,
                down_r4: arena_scr.slot_bytes(scr_d[e].expect("scr d")),
            })
        })
        .collect();

    let ptr_order_differs = (views_asc[0].as_ref().expect("a0").gate_r4.as_ptr() as usize)
        < (views_asc[5].as_ref().expect("a5").gate_r4.as_ptr() as usize)
        && (views_scr[5].as_ref().expect("s5").gate_r4.as_ptr() as usize)
            < (views_scr[0].as_ref().expect("s0").gate_r4.as_ptr() as usize)
        && (views_scr[3].as_ref().expect("s3").down_r4.as_ptr() as usize)
            < (views_scr[1].as_ref().expect("s1").down_r4.as_ptr() as usize);

    let z_in: Vec<f32> = (0..(m_moe * latent)).map(|_| rng.signed_f32(2.2)).collect();
    let expert_ids: Vec<i32> = vec![5, 1, 3, 0, 5, 2, 3, 4, 0];
    let expert_weights: Vec<f32> = vec![1.6, 1.3, 1.098, 2.1, 1.1, 0.798, 1.4, 1.5, 1.098];

    let mut out_asc_seq = vec![0.0f32; m_moe * latent];
    let mut out_scr_seq = vec![0.0f32; m_moe * latent];
    eval_kquant_moe_batch_r4(
        None,
        &views_asc,
        latent,
        ff_exp,
        top_k,
        m_moe,
        &z_in,
        &expert_ids,
        &expert_weights,
        Some(HY4_ROUTED_SWIGLU_LIMIT),
        &mut out_asc_seq,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "asc seq", e))?;
    eval_kquant_moe_batch_r4(
        None,
        &views_scr,
        latent,
        ff_exp,
        top_k,
        m_moe,
        &z_in,
        &expert_ids,
        &expert_weights,
        Some(HY4_ROUTED_SWIGLU_LIMIT),
        &mut out_scr_seq,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "scr seq", e))?;

    let mut out_asc_u = vec![0.0f32; m_moe * latent];
    let mut out_scr_u = vec![0.0f32; m_moe * latent];
    eval_kquant_moe_batch_r4(
        None,
        &views_asc,
        latent,
        ff_exp,
        top_k,
        m_moe,
        &z_in,
        &expert_ids,
        &expert_weights,
        None,
        &mut out_asc_u,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "asc unclamped", e))?;
    eval_kquant_moe_batch_r4(
        None,
        &views_scr,
        latent,
        ff_exp,
        top_k,
        m_moe,
        &z_in,
        &expert_ids,
        &expert_weights,
        None,
        &mut out_scr_u,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15, "scr unclamped", e))?;

    let mut mt_exact = true;
    if let Some(p) = pool {
        let mut out_asc_mt = vec![0.0f32; m_moe * latent];
        let mut out_scr_mt = vec![0.0f32; m_moe * latent];
        eval_kquant_moe_batch_r4(
            Some(p),
            &views_asc,
            latent,
            ff_exp,
            top_k,
            m_moe,
            &z_in,
            &expert_ids,
            &expert_weights,
            Some(HY4_ROUTED_SWIGLU_LIMIT),
            &mut out_asc_mt,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 16, "asc mt", e))?;
        eval_kquant_moe_batch_r4(
            Some(p),
            &views_scr,
            latent,
            ff_exp,
            top_k,
            m_moe,
            &z_in,
            &expert_ids,
            &expert_weights,
            Some(HY4_ROUTED_SWIGLU_LIMIT),
            &mut out_scr_mt,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 17, "scr mt", e))?;
        mt_exact = out_asc_mt
            .iter()
            .zip(out_asc_seq.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && out_scr_mt
                .iter()
                .zip(out_asc_seq.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
    }

    let mut z_ref_f64 = vec![0.0f64; m_moe * latent];
    for mi in 0..m_moe {
        let mut qz = [BlockQ8K::default()];
        quantize_row_q8_k(&z_in[mi * latent..(mi + 1) * latent], &mut qz);
        let z_dq: Vec<f64> = (0..latent).map(|c| (qz[0].d as f64) * (qz[0].qs[c] as f64)).collect();
        for k in 0..top_k {
            let eid = expert_ids[mi * top_k + k] as usize;
            let ew = expert_weights[mi * top_k + k] as f64;
            let g = oracle_matvec_f64(&g_f64s[eid], ff_exp, latent, &z_dq);
            let u = oracle_matvec_f64(&u_f64s[eid], ff_exp, latent, &z_dq);
            let h_c_f32: Vec<f32> = (0..ff_exp)
                .map(|i| oracle_swiglu_clamped_f64(g[i], u[i], HY41_SWIGLU_LIMIT_F64) as f32)
                .collect();
            let mut qh_c = [BlockQ8K::default()];
            quantize_row_q8_k(&h_c_f32, &mut qh_c);
            let hc_dq: Vec<f64> = (0..ff_exp).map(|c| (qh_c[0].d as f64) * (qh_c[0].qs[c] as f64)).collect();
            let dn_c = oracle_matvec_f64(&d_f64s[eid], latent, ff_exp, &hc_dq);
            for d in 0..latent {
                z_ref_f64[mi * latent + d] += ew * dn_c[d];
            }
        }
    }

    let eq_vec = |a: &[f32], b: &[f32]| -> bool {
        if cfg!(miri) {
            a.iter()
                .zip(b.iter())
                .all(|(x, y)| (x - y).abs() <= 1e-5 * y.abs().max(1.0))
        } else {
            a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
        }
    };
    let seq_exact = eq_vec(&out_asc_seq, &out_scr_seq) && eq_vec(&out_asc_u, &out_scr_u);
    let ref_err = rel_l2_f32_vs_f64(&out_asc_seq, &z_ref_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        18,
        ptr_order_differs && seq_exact && mt_exact && ref_err <= 3e-3,
        "ascending arena-address-sorted CPU MoE dispatch (mixed Q2_K/Q3_K/Q4_K/IQ4_XS) is bit-exact invariant to physical arena layout and thread pool",
        || format!("ptr_diff={ptr_order_differs} seq_exact={seq_exact} mt_exact={mt_exact} ref_err={ref_err:.3e}"),
    )?;

    let mut d = 0u64;
    if !cfg!(miri) {
        fold_digest(&mut d, out_asc_seq[0].to_bits() as u64);
        fold_digest(&mut d, out_scr_u[latent - 1].to_bits() as u64);
    }
    Ok((1, d))
}

pub fn verify_hy41_router_floor_bmc(stats: &mut BmcStats) -> Result<(), SimFailure> {
    let scenario = "bmc_hy41_router_floor";
    let extreme_logits: [f64; 8] = if cfg!(miri) {
        [-30.0, -32.0, -34.0, -36.0, -40.0, -42.0, -44.0, -46.0]
    } else {
        [-50.0; 8]
    };
    let zero_bias = [0.0f64; 8];
    let (chosen_tiny, _) = oracle_hy41_router_topk_f64(&extreme_logits, &zero_bias, 4, 3.998, true);
    let tiny_cap = if cfg!(miri) { 1e-6 } else { 1e-10 };
    let tiny_ok = chosen_tiny.len() == 4
        && chosen_tiny.iter().map(|&(e, _)| e).collect::<Vec<_>>() == vec![0, 1, 2, 3]
        && chosen_tiny.iter().all(|&(_, w)| w.is_finite() && w >= 0.0 && w < tiny_cap);
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        tiny_ok,
        "2^-14 router norm floor prevents denormal blowup under extreme negative logits and breaks ties deterministically",
        || format!("chosen_tiny={chosen_tiny:?}"),
    )?;
    stats.states_explored += 1;
    stats.transitions_checked += 1;
    stats.checks_passed += 1;

    let normal_logits = [1.0, -0.5, 2.0, 0.25, -1.5, 0.75, 0.0, 1.5];
    let biases = [0.0, 0.8, -0.1, 0.0, 0.2, 0.0, 0.0, 0.0];
    let (chosen_norm, margin) = oracle_hy41_router_topk_f64(&normal_logits, &biases, 2, 3.998, true);
    let w_sum: f64 = chosen_norm.iter().map(|&(_, w)| w).sum();
    let norm_ok = chosen_norm.len() == 2 && (w_sum - 3.998).abs() <= 1e-12 && margin > 0.0;
    check_invariant(
        SUITE,
        scenario,
        0,
        2,
        norm_ok,
        "Hy4.1 sigmoid router weights sum to routed_scale=3.998 when above 2^-14 floor",
        || format!("w_sum={w_sum} margin={margin} chosen={chosen_norm:?}"),
    )?;
    stats.states_explored += 1;
    stats.transitions_checked += 1;
    stats.checks_passed += 1;

    let ext_f32: [f32; 8] = if cfg!(miri) {
        [-30.0, -32.0, -34.0, -36.0, -40.0, -42.0, -44.0, -46.0]
    } else {
        [-50.0; 8]
    };
    let zero_f32 = [0.0f32; 8];
    let (p_ext_ids, p_ext_w) =
        route_topk_hy4_gguf(&ext_f32, &zero_f32, None, 1, 8, 4, 3.998, true)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 3, "route_topk extreme", e))?;
    let norm_f32: Vec<f32> = normal_logits.iter().map(|&v| v as f32).collect();
    let bias_f32: Vec<f32> = biases.iter().map(|&v| v as f32).collect();
    let steer_b = [0.0f32, 0.0, -2.5, 0.0, 0.0, 3.0, 0.0, 0.0];
    let (p_ids, p_w) = route_topk_hy4_gguf(&norm_f32, &bias_f32, None, 1, 8, 2, 3.998, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 4, "route_topk normal", e))?;
    let (p_z0_ids, p_z0_w) = route_topk_hy4_gguf(
        &norm_f32,
        &bias_f32,
        Some((&steer_b, RouterSteerSpace::Selection, 0.0)),
        1,
        8,
        2,
        3.998,
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "route_topk steer=0", e))?;
    let (p_st_ids, p_st_w) = route_topk_hy4_gguf(
        &norm_f32,
        &bias_f32,
        Some((&steer_b, RouterSteerSpace::Selection, 1.5)),
        1,
        8,
        2,
        3.998,
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "route_topk steer=1.5", e))?;
    let z0_w_ok = if cfg!(miri) {
        p_z0_w.iter().zip(p_w.iter()).all(|(a, b)| (a - b).abs() <= 1e-5)
    } else {
        p_z0_w.iter().zip(p_w.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
    };
    let prod_router_ok = p_ext_ids == vec![0, 1, 2, 3]
        && p_ext_w.iter().all(|&w| w.is_finite() && w >= 0.0 && (w as f64) < tiny_cap)
        && p_ids == chosen_norm.iter().map(|&(e, _)| e as i32).collect::<Vec<_>>()
        && p_w
            .iter()
            .zip(chosen_norm.iter())
            .all(|(&got, &(_, want))| ((got as f64) - want).abs() <= 1e-5)
        && p_z0_ids == p_ids
        && z0_w_ok
        && p_st_ids[0] == 5
        && p_st_w.iter().all(|&w| w.is_finite() && w > 0.0);
    check_invariant(
        SUITE,
        scenario,
        0,
        7,
        prod_router_ok,
        "production route_topk_hy4_gguf matches pure-f64 2^-14 floor oracle and SteerMoE 0.0 bit-exact no-op",
        || format!("p_ids={p_ids:?} p_w={p_w:?} p_st_ids={p_st_ids:?}"),
    )?;
    stats.states_explored += 3;
    stats.transitions_checked += 3;
    stats.checks_passed += 1;

    let mcfg = SynthHy41Cfg::mini_miri(20, false, "opensource");
    let (mbytes, _, _) = build_synth_hy41_gguf_bytes(0xA11_1C00, &mcfg);
    let mmem = GgufMemoryModel::from_bytes(mbytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "hc mem", e.to_string()))?;
    let hcfg = Hy4GgufConfig::from_source(&mmem)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "hc cfg", e))?;
    let mut rng = SimRng::new(0xA11_1C01);
    let hid = hcfg.hidden;
    let nhc = hcfg.hc_mult;
    let x_f32: Vec<f32> = (0..(nhc * hid)).map(|_| rng.signed_f32(1.0)).collect();
    let hfn_f32: Vec<f32> = (0..(2 * nhc * nhc * hid)).map(|_| rng.signed_f32(0.1)).collect();
    let hsc_f32 = [0.15f32, 0.2f32];
    let hbs_f32: Vec<f32> = (0..(2 * nhc)).map(|_| rng.signed_f32(0.2)).collect();
    let nw_f32: Vec<f32> = (0..hid).map(|_| 0.9 + 0.2 * rng.next_f32()).collect();
    let mut cur_got = vec![0.0f32; hid];
    let mut post_got = vec![0.0f32; nhc];
    hc_pre_mix_norm_gguf(
        &x_f32,
        &hfn_f32,
        &hsc_f32,
        &hbs_f32,
        &nw_f32,
        2 * nhc,
        1,
        &hcfg,
        &mut cur_got,
        Some(&mut post_got),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 10, "hc_pre_mix_norm_gguf", e))?;
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
    let hfn_f64: Vec<f64> = hfn_f32.iter().map(|&v| v as f64).collect();
    let hsc_f64: Vec<f64> = hsc_f32.iter().map(|&v| v as f64).collect();
    let hbs_f64: Vec<f64> = hbs_f32.iter().map(|&v| v as f64).collect();
    let nw_f64: Vec<f64> = nw_f32.iter().map(|&v| v as f64).collect();
    let (cur_ref, post_ref_opt) = oracle_hc_pre_mix_norm_f64(
        &x_f64,
        &hfn_f64,
        &hsc_f64,
        &hbs_f64,
        Some(&nw_f64),
        2 * nhc,
        hid,
        nhc,
        hcfg.rms_eps as f64,
        hcfg.hc_eps as f64,
        hcfg.hc_mag as f64,
    );
    let post_ref = post_ref_opt.expect("post ref");
    let mut x_post_got = x_f32.clone();
    let mut x_post_ref = x_f64.clone();
    let a_f32: Vec<f32> = (0..hid).map(|_| rng.signed_f32(0.8)).collect();
    let b_f32: Vec<f32> = (0..hid).map(|_| rng.signed_f32(0.5)).collect();
    let a_f64: Vec<f64> = a_f32.iter().map(|&v| v as f64).collect();
    let b_f64: Vec<f64> = b_f32.iter().map(|&v| v as f64).collect();
    add_rms_post_gguf(&a_f32, Some(&b_f32), &nw_f32, &mut x_post_got, &post_got, 1, hid, nhc, hcfg.rms_eps);
    oracle_add_rms_post_f64(&a_f64, Some(&b_f64), &nw_f64, &mut x_post_ref, &post_ref, hid, nhc, hcfg.rms_eps as f64);
    let hc_err = rel_l2_f32_vs_f64(&cur_got, &cur_ref);
    let post_err = rel_l2_f32_vs_f64(&post_got, &post_ref);
    let x_err = rel_l2_f32_vs_f64(&x_post_got, &x_post_ref);
    check_invariant(
        SUITE,
        scenario,
        0,
        11,
        hc_err <= 1e-5 && post_err <= 1e-5 && x_err <= 1e-5,
        "hc_pre_mix_norm_gguf and add_rms_post_gguf match pure-f64 iHC oracle <= 1e-5",
        || format!("hc={hc_err:.3e} post={post_err:.3e} x={x_err:.3e}"),
    )?;
    stats.checks_passed += 1;
    Ok(())
}

pub fn verify_hy41_config_ptx_and_dfly21_bmc(stats: &mut BmcStats) -> Result<(), SimFailure> {
    let scenario = "bmc_hy41_config_ptx_dfly21";

    let const_ok = HY4_GGUF_ARCH == "hy_v4_flash"
        && (HY4_GGUF_ROUTER_NORM_EPS as f64 - HY41_ROUTER_NORM_FLOOR_F64).abs() == 0.0
        && (HY4_GGUF_SWIGLU_LIMIT as f64 - HY41_SWIGLU_LIMIT_F64).abs() == 0.0
        && (HY4_GGUF_ENGRAM_EPS as f64 - HY41_ENGRAM_EPS_F64).abs() < 1e-12
        && HY4_GGUF_VRAM_CAP_MIB == 21_504
        && HY4_GGUF_ZONE_A_CAP_MIB <= 130_714
        && HY4_GGUF_MIN_HOT_EXPERTS_PER_LAYER_FOR_DRAFTER == 8;
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        const_ok,
        "Hy4.1 GGUF architecture constants match spec (2^-14 router floor, swiglu_limit=10, VRAM<=21504 MiB, min_hot=8)",
        || "Hy4.1 GGUF constant mismatch".to_string(),
    )?;
    stats.checks_passed += 1;

    let rt_def = Hy4GgufRuntimeConfig::default();
    let rt_on = Hy4GgufRuntimeConfig::parse_from(|k| match k {
        "TI_HY4_HIST1024" => Some("1".to_string()),
        "TI_HUGETLB_1G" => Some("1".to_string()),
        "TI_HY4_DFLY21_QUANT" => Some("q4_0".to_string()),
        "TI_HY4_DETERMINISTIC" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 2, "Hy4GgufRuntimeConfig::parse_from", e))?;
    let rt_bad_vram = Hy4GgufRuntimeConfig::parse_from(|k| {
        (k == "TI_HY4_VRAM_CAP_MIB").then(|| "22000".to_string())
    })
    .is_err();
    let rt_ok = !rt_def.hist1024_sampling
        && !rt_def.hugetlb_1g
        && rt_def.compact_logits_with_z
        && rt_def.dfly21_quant == DFly21QuantMode::Auto
        && rt_on.hist1024_sampling
        && rt_on.hugetlb_1g
        && rt_on.dfly21_quant == DFly21QuantMode::Q4_0
        && rt_on.deterministic
        && rt_bad_vram
        && rt_def.drafter_fits(&[8, 12, 8])
        && !rt_def.drafter_fits(&[8, 7, 12])
        && rt_def.drafter_fits(&[])
        && DFly21QuantMode::parse("auto") == Ok(DFly21QuantMode::Auto)
        && DFly21QuantMode::parse("q8_0") == Ok(DFly21QuantMode::Q8_0)
        && DFly21QuantMode::parse("q4_0") == Ok(DFly21QuantMode::Q4_0)
        && DFly21QuantMode::parse("native") == Ok(DFly21QuantMode::Native)
        && DFly21QuantMode::parse("bogus").is_err();
    check_invariant(
        SUITE,
        scenario,
        0,
        3,
        rt_ok,
        "Hy4GgufRuntimeConfig enforces TI_HY4_HIST1024/TI_HUGETLB_1G default-OFF, VRAM cap, and drafter_fits>=8 guard",
        || format!("rt_def={rt_def:?} rt_on={rt_on:?}"),
    )?;
    stats.states_explored += 4;
    stats.transitions_checked += 4;
    stats.checks_passed += 1;

    let smem_ok = hy4g_validate_smem_caps().is_ok()
        && HY4G_SMEM_CAP_BYTES == 17_920
        && HY4G_SMEM_TABLE.len() >= 19
        && HY4G_SMEM_TABLE.iter().all(|&(_, b)| b <= HY4G_SMEM_CAP_BYTES)
        && HY4G_LOGITS_HIST1024_S1_SMEM_BYTES as usize <= HY4G_SMEM_CAP_BYTES
        && HY4G_LOGITS_HIST1024_S2_SMEM_BYTES == 8_192
        && HY4G_HIST1024_BINS == 1024
        && HY4G_HIST1024_MAX_CANDS == 2048
        && HY4G_TOPK64_K == 64;
    let c_lay = Hy4gCompactLogitsScratchLayout::for_max_rows(8);
    let h_lay = Hy4gHist1024ScratchLayout::for_max_rows(8);
    let mut w64 = Hy4gCompactTopK64Wire::default();
    w64.count = 2;
    w64.max_logit = 3.0;
    w64.sum_exp_all = 1.5;
    w64.ids[0] = 5;
    w64.vals[0] = 3.0;
    w64.ids[1] = 9;
    w64.vals[1] = 2.0;
    let (p64, z64) = w64.to_pairs_and_z(128);
    let mut wh = Hy4gHist1024Wire::default();
    let ov_def = wh.is_overflow() && wh.to_pairs_and_z(128).is_none();
    wh.overflow = 0;
    wh.count = 2;
    wh.sum_exp_all = 1.25;
    wh.max_logit = 4.0;
    wh.ids[0] = 7;
    wh.vals[0] = 4.0;
    wh.ids[1] = 3;
    wh.vals[1] = 2.0;
    let wire_ok = p64 == vec![(5, 3.0), (9, 2.0)]
        && (z64 - 1.5).abs() == 0.0
        && ov_def
        && !wh.is_overflow()
        && wh.to_pairs_and_z(128) == Some((vec![(7, 4.0), (3, 2.0)], 1.25))
        && c_lay.total_bytes > c_lay.part_vals_off
        && h_lay.total_bytes > h_lay.part_sum_off
        && Hy4gMoeFmt::from_ggml(GgmlType::Q5_K, true) == Ok(Hy4gMoeFmt::Q5KSoa16)
        && Hy4gMoeFmt::from_ggml(GgmlType::Q4_K, false) == Ok(Hy4gMoeFmt::Q4K)
        && Hy4gMoeFmt::from_ggml(GgmlType::F32, false).is_ok_and(|f| !f.needs_q8_1())
        && Hy4gMoeFmt::supports_soa16(GgmlType::IQ4_XS)
        && !Hy4gMoeFmt::supports_soa16(GgmlType::F32);
    check_invariant(
        SUITE,
        scenario,
        0,
        4,
        smem_ok && wire_ok,
        "hy4_gguf_sm75 SMEM table <= 17920 B, CompactTopK64Wire, Hist1024Wire, and Hy4gMoeFmt invariants hold",
        || format!("smem_ok={smem_ok} wire_ok={wire_ok}"),
    )?;
    stats.states_explored += 3;
    stats.transitions_checked += 3;
    stats.checks_passed += 1;

    for (ci, &(exp_ty, eng_ty_id, with_nextn, ns)) in [
        (GgmlType::Q5_K, 20u32, false, "opensource"),
        (GgmlType::Q4_K, 43u32, true, "6124c78e"),
    ]
    .iter()
    .enumerate()
    {
        let scfg = if cfg!(miri) {
            SynthHy41Cfg::mini_miri(eng_ty_id, with_nextn, ns)
        } else {
            SynthHy41Cfg::mini(exp_ty, eng_ty_id, with_nextn, ns)
        };
        let eff_exp_ty = scfg.exp_ty;
        let (mbytes, _, _) = build_synth_hy41_gguf_bytes(0xA11_B000 + ci as u64, &scfg);
        let mem = GgufMemoryModel::from_bytes(mbytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 10 + ci as u64, "GgufMemoryModel::from_bytes", e.to_string()))?;
        let cfg = Hy4GgufConfig::from_source(&mem)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 10 + ci as u64, "Hy4GgufConfig::from_source", e))?;
        let tmap = Hy4GgufTensorMap::from_source(&mem, &cfg)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 10 + ci as u64, "Hy4GgufTensorMap::from_source", e))?;
        let hist = tmap.expert_dtype_histogram();
        let cfg_ok = cfg.n_layers == 2
            && cfg.block_count_raw == 2 + usize::from(with_nextn)
            && cfg.nextn_predict_layers == usize::from(with_nextn)
            && cfg.n_moe_layers() == 1
            && !cfg.is_moe_layer(0)
            && cfg.is_moe_layer(1)
            && cfg.engram_module_for_layer(1) == Some(0)
            && cfg.engram_module_for_layer(0).is_none()
            && cfg.heads_at(0) == scfg.heads_dsa
            && cfg.heads_at(1) == scfg.heads_swa
            && tmap.layers.len() == 2
            && hist.get(&format!("{eff_exp_ty:?}")).copied() == Some(3);
        check_invariant(
            SUITE,
            scenario,
            0,
            10 + ci as u64,
            cfg_ok,
            "Hy4GgufConfig and Hy4GgufTensorMap parse synthetic Xylolabs (nextn=0) and AngelSlim (nextn=1 skip blk.2) GGUFs",
            || format!("with_nextn={with_nextn} n_layers={} raw={} hist={hist:?}", cfg.n_layers, cfg.block_count_raw),
        )?;
        stats.states_explored += 1;
        stats.transitions_checked += 1;
        stats.checks_passed += 1;
    }

    if !cfg!(miri) {
        let ista_scfg = SynthHy41Cfg::mini_ista_gsq_rco(1);
        let (ista_bytes, _, _) = build_synth_hy41_gguf_bytes(0xA112_157A, &ista_scfg);
        let ista_mem = GgufMemoryModel::from_bytes(ista_bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 15, "ista GgufMemoryModel", e.to_string()))?;
        let ista_cfg = Hy4GgufConfig::from_source(&ista_mem)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 16, "ista Hy4GgufConfig", e))?;
        let ista_tmap = Hy4GgufTensorMap::from_source(&ista_mem, &ista_cfg)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 17, "ista Hy4GgufTensorMap", e))?;
        let ista_hist = ista_tmap.expert_dtype_histogram();
        let ista_ok = ista_tmap.layers.len() == 2
            && ista_hist.get("Q2_K").copied() == Some(1)
            && ista_hist.get("Q3_K").copied() == Some(2);
        check_invariant(
            SUITE,
            scenario,
            0,
            18,
            ista_ok,
            "Hy4GgufTensorMap accepts mixed ISTA GSQ-RCO Q2_K/Q3_K/IQ4_XS dense and asymmetric routed expert tensors",
            || format!("ista_hist={ista_hist:?}"),
        )?;
        stats.states_explored += 1;
        stats.transitions_checked += 1;
        stats.checks_passed += 1;
    }

    Ok(())
}

pub fn verify_dfly21_dual_loader_diff(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "diff_dfly21_dual_loader";
    let mut checks = 0u64;
    let mut digest = 0u64;

    let scfg = SynthHy41Cfg::mini(GgmlType::Q5_K, 20, false, "opensource");
    let (mbytes, _, _) = build_synth_hy41_gguf_bytes(seed ^ 0xDF21_0001, &scfg);
    let mem = GgufMemoryModel::from_bytes(mbytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "target mem", e.to_string()))?;
    let target_cfg = Hy4GgufConfig::from_source(&mem)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "target cfg", e))?;

    let dcfg = SynthDfly21Cfg::mini();
    let mut rng = SimRng::new(seed ^ 0xDF21_AC70);
    let tok_embd_f32: Vec<f32> = (0..(dcfg.vocab * dcfg.hid))
        .map(|_| rng.signed_f32(0.35))
        .collect();
    let lm_head_f32: Vec<f32> = (0..(dcfg.vocab * dcfg.hid))
        .map(|_| rng.signed_f32(0.25))
        .collect();
    let tok_embd_f64: Vec<f64> = tok_embd_f32.iter().map(|&v| v as f64).collect();
    let lm_head_f64: Vec<f64> = lm_head_f32.iter().map(|&v| v as f64).collect();

    let anchor_pos = 3usize;
    let anchor_tok = 11i32;
    let k_draft = 3usize;
    let kv_row = dcfg.kv_lora + dcfg.qk_rope;
    let target_kv0_f32: Vec<f32> = (0..(anchor_pos * kv_row))
        .map(|_| rng.signed_f32(0.25))
        .collect();
    let target_kv1_f32: Vec<f32> = (0..(anchor_pos * kv_row))
        .map(|_| rng.signed_f32(0.25))
        .collect();
    let target_kv0_f64: Vec<f64> = target_kv0_f32.iter().map(|&v| v as f64).collect();
    let target_kv1_f64: Vec<f64> = target_kv1_f32.iter().map(|&v| v as f64).collect();
    let target_h_f32: Vec<f32> = (0..dcfg.hid).map(|_| rng.signed_f32(0.45)).collect();
    let target_h_f64: Vec<f64> = target_h_f32.iter().map(|&v| v as f64).collect();

    let (gguf_q4km_bytes, ref_q4km_w) = build_synth_dfly21_gguf_bytes(seed, &dcfg, true);
    let (gguf_q8_bytes, ref_q8_w) = build_synth_dfly21_gguf_bytes(seed ^ 0x55, &dcfg, false);
    let (st_bytes, ref_st_w) = build_synth_dfly21_safetensors_bytes(
        seed ^ 0xAA,
        dcfg.n_layers,
        dcfg.hid,
        dcfg.q_lora,
        dcfg.kv_lora,
        dcfg.n_head,
        dcfg.qk_nope,
        dcfg.qk_rope,
        dcfg.v_head,
        dcfg.ff,
        dcfg.lc_rank,
        dcfg.lc_inter,
        dcfg.lc_slots,
        dcfg.vocab,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "build_synth_dfly21_safetensors_bytes", e))?;

    let w_q4km_native = DFly21Weights::from_gguf_bytes(gguf_q4km_bytes.clone(), DFly21QuantMode::Native, &target_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "from_gguf_bytes q4km native", e))?;
    let w_q4km_auto = DFly21Weights::from_gguf_bytes(gguf_q4km_bytes, DFly21QuantMode::Auto, &target_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "from_gguf_bytes q4km auto", e))?;
    let w_q8_native = DFly21Weights::from_gguf_bytes(gguf_q8_bytes, DFly21QuantMode::Native, &target_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "from_gguf_bytes q8 native", e))?;
    let w_st_native = DFly21Weights::from_safetensors_bytes(&st_bytes, DFly21QuantMode::Native, &target_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "from_safetensors_bytes native", e))?;
    let w_st_auto = DFly21Weights::from_safetensors_bytes(&st_bytes, DFly21QuantMode::Auto, &target_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "from_safetensors_bytes auto", e))?;

    let vram_ok = w_q4km_auto.source_kind == DFly21SourceKind::Gguf
        && w_st_native.source_kind == DFly21SourceKind::Safetensors
        && w_q4km_auto.estimated_vram_bytes() < w_q8_native.estimated_vram_bytes()
        && w_st_auto.estimated_vram_bytes() < w_st_native.estimated_vram_bytes()
        && w_q4km_auto.cfg.fuse012
        && w_q4km_auto.cfg.enable_logit_correction
        && !w_q4km_auto.cfg.enable_hidden_correction
        && w_q4km_auto.cfg.confidence_head_with_lc
        && w_q4km_auto.lc_out.ty == GgmlType::Q8_0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        vram_ok,
        "DFly2.1 dual loader preserves Q4_K_M/Q8_0/BF16 source kinds, fuse012+LC+conf_lc config, and Q4_K_M < Q8_0 VRAM savings",
        || format!("q4km={} q8={} st_auto={} st_nat={}", w_q4km_auto.estimated_vram_bytes(), w_q8_native.estimated_vram_bytes(), w_st_auto.estimated_vram_bytes(), w_st_native.estimated_vram_bytes()),
    )?;
    checks += 1;

    let tkv_views = [
        DFly21TargetKvLayerView {
            kv_cache: &target_kv0_f32,
            kv_row_stride: kv_row,
            sparse_keys: None,
        },
        DFly21TargetKvLayerView {
            kv_cache: &target_kv1_f32,
            kv_row_stride: kv_row,
            sparse_keys: None,
        },
    ];
    let tkv_f64: [&[f64]; 2] = [&target_kv0_f64, &target_kv1_f64];

    for (wi, (tag, w_prod, w_ref)) in [
        ("gguf_q4km_native", &w_q4km_native, &ref_q4km_w),
        ("gguf_q8_native", &w_q8_native, &ref_q8_w),
        ("safetensors_bf16_native", &w_st_native, &ref_st_w),
    ]
    .iter()
    .enumerate()
    {
        let out_prod = dfly21_draft_block_cpu(
            w_prod,
            anchor_tok,
            &target_h_f32,
            anchor_pos,
            k_draft,
            &tkv_views,
            |tok, dst| {
                let idx = if tok == DFLY21_DEFAULT_MASK_TOKEN_ID {
                    dcfg.mask_token_id as usize
                } else {
                    tok as usize
                };
                dst.copy_from_slice(&tok_embd_f32[idx * dcfg.hid..(idx + 1) * dcfg.hid]);
                Ok(())
            },
            |h_rows, m, out_logits| {
                for mi in 0..m {
                    let hr = &h_rows[mi * dcfg.hid..(mi + 1) * dcfg.hid];
                    for v in 0..dcfg.vocab {
                        let wr = &lm_head_f32[v * dcfg.hid..(v + 1) * dcfg.hid];
                        let mut acc = 0.0f64;
                        for c in 0..dcfg.hid {
                            acc += (wr[c] as f64) * (hr[c] as f64);
                        }
                        out_logits[mi * dcfg.vocab + v] = acc as f32;
                    }
                }
                Ok(())
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + wi as u64, *tag, e))?;

        let out_ref = oracle_dfly21_forward_f64(
            &dcfg,
            w_ref,
            &tok_embd_f64,
            &lm_head_f64,
            &tkv_f64,
            anchor_pos,
            anchor_tok,
            &target_h_f64,
            k_draft,
        );

        let mut min_slot_margin = f64::INFINITY;
        for s in 0..k_draft {
            let mut b1 = f64::NEG_INFINITY;
            let mut b2 = f64::NEG_INFINITY;
            for &v in &out_ref.corrected_logits[s] {
                if v > b1 {
                    b2 = b1;
                    b1 = v;
                } else if v > b2 {
                    b2 = v;
                }
            }
            let m = b1 - b2;
            if m < min_slot_margin {
                min_slot_margin = m;
            }
        }

        let ref_h_flat: Vec<f64> = out_ref.final_hidden.iter().flatten().copied().collect();
        let h_err = rel_l2_f32_vs_f64(&out_prod.h_final, &ref_h_flat);
        let lg0_err = rel_l2_f32_vs_f64(&out_prod.slot_logits[0], &out_ref.corrected_logits[0]);
        let conf0_err = ((out_prod.confs[0] as f64) - out_ref.confs[0]).abs();
        let all_slots_match = out_prod.draft_tokens == out_ref.greedy_toks;
        let mut lc_err = 0.0f64;
        let mut max_lg_err = lg0_err;
        let mut max_conf_err = conf0_err;
        if all_slots_match {
            let ref_lc_flat: Vec<f64> = out_ref.lc_lows.iter().flatten().copied().collect();
            lc_err = rel_l2_f32_vs_f64(&out_prod.lc_low, &ref_lc_flat);
            for s in 0..k_draft {
                let le = rel_l2_f32_vs_f64(&out_prod.slot_logits[s], &out_ref.corrected_logits[s]);
                if le > max_lg_err {
                    max_lg_err = le;
                }
                let ce = ((out_prod.confs[s] as f64) - out_ref.confs[s]).abs();
                if ce > max_conf_err {
                    max_conf_err = ce;
                }
            }
        }
        let toks_ok = all_slots_match || min_slot_margin < 2e-3;
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + wi as u64,
            h_err <= 1e-4 && lc_err <= 1e-4 && max_lg_err <= 1e-4 && max_conf_err <= 1e-4 && toks_ok,
            "DFly2.1 dual loader (GGUF Q4_K_M/Q8_0 and BF16 safetensors) matches independent pure-f64 fuse012+LC+conf_lc oracle <= 1e-4",
            || format!("tag={tag} h={h_err:.3e} lc={lc_err:.3e} logits={max_lg_err:.3e} conf={max_conf_err:.3e} min_margin={min_slot_margin:.3e} prod={:?} ref={:?}", out_prod.draft_tokens, out_ref.greedy_toks),
        )?;
        checks += 1;
        fold_digest(&mut digest, out_prod.h_final[0].to_bits() as u64);
        fold_digest(&mut digest, out_prod.slot_logits[0][0].to_bits() as u64);
    }

    let out_auto = dfly21_draft_block_cpu(
        &w_q4km_auto,
        anchor_tok,
        &target_h_f32,
        anchor_pos,
        k_draft,
        &tkv_views,
        |tok, dst| {
            let idx = tok as usize;
            dst.copy_from_slice(&tok_embd_f32[idx * dcfg.hid..(idx + 1) * dcfg.hid]);
            Ok(())
        },
        |h_rows, m, out_logits| {
            for mi in 0..m {
                let hr = &h_rows[mi * dcfg.hid..(mi + 1) * dcfg.hid];
                for v in 0..dcfg.vocab {
                    let wr = &lm_head_f32[v * dcfg.hid..(v + 1) * dcfg.hid];
                    let mut acc = 0.0f32;
                    for c in 0..dcfg.hid {
                        acc += wr[c] * hr[c];
                    }
                    out_logits[mi * dcfg.vocab + v] = acc;
                }
            }
            Ok(())
        },
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "dfly21 auto", e))?;
    let auto_finite = out_auto.h_final.iter().all(|v| v.is_finite())
        && out_auto.confs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
        && out_auto.draft_tokens.len() == k_draft;
    check_invariant(
        SUITE,
        scenario,
        seed,
        31,
        auto_finite,
        "DFly2.1 Q4_K_M Auto mode produces finite hidden states, bounded confs in [0,1], and K draft tokens",
        || format!("confs={:?}", out_auto.confs),
    )?;
    checks += 1;

    Ok((checks, digest))
}

fn build_ortho_basis_pair(seed: u64, hid: usize, layer_idx: usize, mode: OrthoProjMode) -> Result<(OrthoProjBasis, Vec<f64>, Vec<f64>), String> {
    let mut rng = SimRng::new(seed ^ 0xDEC0_BEEF);
    let rank = 2usize;
    let mut basis_f64 = vec![0.0f64; rank * hid];
    for r in 0..rank {
        for c in 0..hid {
            basis_f64[r * hid + c] = rng.signed_f32(1.0) as f64;
        }
        for prev in 0..r {
            let mut dot = 0.0f64;
            for c in 0..hid {
                dot += basis_f64[r * hid + c] * basis_f64[prev * hid + c];
            }
            for c in 0..hid {
                basis_f64[r * hid + c] -= dot * basis_f64[prev * hid + c];
            }
        }
        let mut n2 = 0.0f64;
        for c in 0..hid {
            n2 += basis_f64[r * hid + c] * basis_f64[r * hid + c];
        }
        let inv = 1.0 / n2.sqrt();
        for c in 0..hid {
            basis_f64[r * hid + c] *= inv;
        }
    }
    let basis_f32: Vec<f32> = basis_f64.iter().map(|&v| v as f32).collect();
    let basis_f64_q: Vec<f64> = basis_f32.iter().map(|&v| v as f64).collect();
    let thr_f32 = vec![0.05f32, 0.02f32];
    let thr_f64: Vec<f64> = thr_f32.iter().map(|&v| v as f64).collect();
    let mut layers = BTreeMap::new();
    layers.insert(
        layer_idx,
        OrthoProjLayerBasis {
            layer_idx,
            rank,
            basis: basis_f32,
            thresholds: thr_f32,
        },
    );
    let basis = OrthoProjBasis::from_layers("hy_v4_flash", hid, mode, 1.0, 0, layers)?;
    Ok((basis, basis_f64_q, thr_f64))
}

pub fn verify_hy41_cpu_runtime_end_to_end_diff(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "diff_hy41_cpu_runtime_e2e";
    let mut checks = 0u64;
    let mut digest = 0u64;

    let exp_types = [
        GgmlType::Q5_K,
        GgmlType::Q4_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_XS,
        GgmlType::Q8_0,
        GgmlType::Q3_K,
        GgmlType::Q2_K,
    ];
    let exp_ty = exp_types[(seed as usize) % exp_types.len()];
    let is_angelslim = (seed & 1) == 1;
    let engram_ty_ids: [u32; 3] = [20, 43, 30];
    let engram_ty_id = engram_ty_ids[(seed as usize) % engram_ty_ids.len()];
    let ns = if is_angelslim { "6124c78e" } else { "opensource" };
    let scfg = SynthHy41Cfg::mini(exp_ty, engram_ty_id, is_angelslim, ns);

    let prefill_toks = [10i32, 22, 35, 17, 41];
    let dec_tok = [28i32];
    let empty_ortho: BTreeMap<usize, OracleOrthoLayerF64<'_>> = BTreeMap::new();

    let mut chosen_attempt = 0u64;
    let mut chosen_data = None;
    for attempt in 0u64..32u64 {
        let s_try = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (mbytes, ebytes, wf64) = build_synth_hy41_gguf_bytes(s_try, &scfg);
        let mut caches: Vec<SynthHy41AttnCacheF64> = scfg
            .is_swa
            .iter()
            .map(|&swa| SynthHy41AttnCacheF64::new(swa, scfg.window, scfg.kv_lora, scfg.qk_rope))
            .collect();
        let mut hist = Vec::new();
        let o1 = oracle_hy41_forward_f64(&wf64, &mut caches, &mut hist, &prefill_toks, true, &empty_ortho, 0.0, true);
        let o2 = oracle_hy41_forward_f64(&wf64, &mut caches, &mut hist, &dec_tok, true, &empty_ortho, 0.0, true);
        if o1.min_router_margin >= 5e-3
            && o2.min_router_margin >= 5e-3
            && o2.min_top1_margin >= 5e-3
        {
            chosen_attempt = attempt;
            chosen_data = Some((mbytes, ebytes, wf64, o1, o2, caches, hist));
            break;
        }
        if attempt == 31 {
            chosen_attempt = attempt;
            chosen_data = Some((mbytes, ebytes, wf64, o1, o2, caches, hist));
        }
    }
    let _ = chosen_attempt;
    let (mbytes, ebytes, wf64, o1_ref, o2_ref, mut caches_ref, mut hist_ref) =
        chosen_data.expect("synth hy41 attempt");

    let engram_rdr = GgufEngramReader::from_gguf_bytes(ebytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "GgufEngramReader::from_gguf_bytes", e))?;
    let mut rt = Hy4GgufCpuRuntime::from_gguf_bytes(mbytes, Some(engram_rdr))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "Hy4GgufCpuRuntime::from_gguf_bytes", e))?;

    let mut st = rt.new_state();
    let out1 = rt
        .forward_chunk(&mut st, &prefill_toks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "forward_chunk prefill", e))?;
    let cp = st.checkpoint();

    let out2 = rt
        .forward_chunk(&mut st, &dec_tok)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "forward_chunk decode", e))?;

    let prefill_x_err = rel_l2_f32_vs_f64(&out1.x_streams, &o1_ref.x_4stream);
    let prefill_h_err = rel_l2_f32_vs_f64(&out1.h_final, &o1_ref.final_hidden);
    let prefill_l_err = rel_l2_f32_vs_f64(&out1.logits, &o1_ref.logits);
    let dec_x_err = rel_l2_f32_vs_f64(&out2.x_streams, &o2_ref.x_4stream);
    let dec_h_err = rel_l2_f32_vs_f64(&out2.h_final, &o2_ref.final_hidden);
    let dec_l_err = rel_l2_f32_vs_f64(&out2.logits, &o2_ref.logits);

    let argmax_f32_idx = |v: &[f32]| -> usize {
        let mut bi = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > bv {
                bv = x;
                bi = i;
            }
        }
        bi
    };
    let argmax_f64_idx = |v: &[f64]| -> usize {
        let mut bi = 0usize;
        let mut bv = f64::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > bv {
                bv = x;
                bi = i;
            }
        }
        bi
    };
    let top1_prod = argmax_f32_idx(&out2.logits);
    let top1_ref = argmax_f64_idx(&o2_ref.logits);
    let top1_ok = top1_prod == top1_ref || o2_ref.min_top1_margin < 2e-3;
    let margin_ok = o1_ref.min_router_margin >= 2e-3 && o2_ref.min_router_margin >= 2e-3;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        (!margin_ok
            || (prefill_x_err <= 1e-4
                && prefill_h_err <= 1e-4
                && prefill_l_err <= 1e-4
                && dec_x_err <= 1e-4
                && dec_h_err <= 1e-4
                && dec_l_err <= 1e-4))
            && top1_ok,
        "Hy4GgufCpuRuntime (2-layer dense DSA + LatentMoE SWA + IQ4_NL/F8_E4M3 Engram + AngelSlim nextn skip) matches independent pure-f64 oracle <= 1e-4",
        || format!("exp={exp_ty:?} eng={engram_ty_id} px={prefill_x_err:.3e} ph={prefill_h_err:.3e} pl={prefill_l_err:.3e} dx={dec_x_err:.3e} dh={dec_h_err:.3e} dl={dec_l_err:.3e} top1={top1_prod}/{top1_ref}"),
    )?;
    checks += 1;

    let mut st_rb = st.clone();
    let _ = rt
        .forward_chunk(&mut st_rb, &[44, 55])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "speculative advance", e))?;
    st_rb.rollback_to(cp.clone());
    let out2_rb = rt
        .forward_chunk(&mut st_rb, &dec_tok)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "post-rollback decode", e))?;
    let rb_exact = out2_rb
        .logits
        .iter()
        .zip(out2.logits.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && out2_rb
            .h_final
            .iter()
            .zip(out2.h_final.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        rb_exact,
        "Hy4GgufCpuState checkpoint/rollback produces 100% bit-exact logits and hidden states",
        || "rollback logits differed from non-speculative decode".to_string(),
    )?;
    checks += 1;

    let (ortho_basis, ortho_b_f64, ortho_t_f64) =
        build_ortho_basis_pair(seed, scfg.hid, 1, OrthoProjMode::HalfSpace)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "build_ortho_basis_pair", e))?;
    let steer_vec: Vec<f32> = (0..scfg.n_experts).map(|i| if i == 0 { 1.5 } else { -0.5 }).collect();
    let steer_bias = RouterSteerBias::new(
        "hy_v4_flash".to_string(),
        1,
        scfg.n_experts,
        RouterSteerSpace::Selection,
        1.0,
        steer_vec,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "RouterSteerBias::new", e))?;

    let mut st_z0 = rt.new_state();
    let ad_z0 = Hy4GgufCpuAdapters {
        ortho_proj: Some(&ortho_basis),
        ortho_strength: 0.0,
        ortho_mode_override: None,
        router_steer: Some(&steer_bias),
        steer_strength: 0.0,
    };
    let _ = rt
        .forward_chunk_with_adapters(&mut st_z0, &prefill_toks, &ad_z0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "forward adapters=0 prefill", e))?;
    let out2_z0 = rt
        .forward_chunk_with_adapters(&mut st_z0, &dec_tok, &ad_z0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "forward adapters=0 decode", e))?;
    let ad_noop_exact = out2_z0
        .logits
        .iter()
        .zip(out2.logits.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        13,
        ad_noop_exact,
        "--decensor-basis (n_streams=4) and RouterSteerBias with strength=0.0 are 100% bit-exact no-ops in Hy4GgufCpuRuntime",
        || "strength=0.0 adapter altered Hy4GgufCpuRuntime logits".to_string(),
    )?;
    checks += 1;

    let mut ortho_map: BTreeMap<usize, OracleOrthoLayerF64<'_>> = BTreeMap::new();
    ortho_map.insert(
        1,
        OracleOrthoLayerF64 {
            rank: 2,
            basis: &ortho_b_f64,
            thresholds: &ortho_t_f64,
        },
    );
    let mut st_dec = rt.new_state();
    let ad_dec = Hy4GgufCpuAdapters {
        ortho_proj: Some(&ortho_basis),
        ortho_strength: 1.25,
        ortho_mode_override: Some(OrthoProjMode::HalfSpace),
        router_steer: None,
        steer_strength: 0.0,
    };
    let out_dec_prod = rt
        .forward_chunk_with_adapters(&mut st_dec, &prefill_toks, &ad_dec)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "forward decensor active", e))?;
    let mut caches_dec: Vec<SynthHy41AttnCacheF64> = scfg
        .is_swa
        .iter()
        .map(|&swa| SynthHy41AttnCacheF64::new(swa, scfg.window, scfg.kv_lora, scfg.qk_rope))
        .collect();
    let mut hist_dec = Vec::new();
    let out_dec_ref = oracle_hy41_forward_f64(
        &wf64,
        &mut caches_dec,
        &mut hist_dec,
        &prefill_toks,
        true,
        &ortho_map,
        1.25,
        true,
    );
    let dec_active_err = rel_l2_f32_vs_f64(&out_dec_prod.logits, &out_dec_ref.logits);
    check_invariant(
        SUITE,
        scenario,
        seed,
        15,
        !margin_ok || dec_active_err <= 1e-4,
        "Hy4GgufCpuRuntime --decensor-basis n_streams=4 active HalfSpace projection matches pure-f64 oracle <= 1e-4",
        || format!("dec_active_err={dec_active_err:.3e}"),
    )?;
    checks += 1;

    let dcfg_int = SynthDfly21Cfg {
        n_layers: 1,
        block_size: 4,
        mask_token_id: 9,
        target_kv_layers: vec![0],
        target_index_topk: scfg.idx_topk,
        hid: scfg.hid,
        q_lora: scfg.q_lora,
        kv_lora: scfg.kv_lora,
        n_head: scfg.heads_dsa,
        qk_nope: scfg.qk_nope,
        qk_rope: scfg.qk_rope,
        v_head: scfg.v_head,
        ff: scfg.dense_ff,
        lc_rank: 64,
        lc_inter: scfg.hid,
        lc_slots: 3,
        vocab: scfg.vocab,
        rms_eps: scfg.rms_eps,
        theta: scfg.theta_dsa,
    };
    let (dfly_bytes, dfly_ref_w) = build_synth_dfly21_gguf_bytes(seed ^ 0xDF21_1234, &dcfg_int, false);
    let dfly_w = DFly21Weights::from_gguf_bytes(dfly_bytes, DFly21QuantMode::Native, &rt.cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 16, "integrated dfly21 load", e))?;
    rt.set_dfly21(Some(dfly_w));
    let draft_prod = rt
        .draft_block_dfly21(&st, dec_tok[0], 3)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 17, "rt.draft_block_dfly21", e))?;
    let target_kv0_f64 = caches_ref[0].kcache.as_slice();
    let last_h_ref = &o2_ref.final_hidden[o2_ref.final_hidden.len() - scfg.hid..];
    let draft_ref = oracle_dfly21_forward_f64(
        &dcfg_int,
        &dfly_ref_w,
        &wf64.token_embd,
        &wf64.output_w,
        &[target_kv0_f64],
        hist_ref.len(),
        dec_tok[0],
        last_h_ref,
        3,
    );
    let ref_dh_flat: Vec<f64> = draft_ref.final_hidden.iter().flatten().copied().collect();
    let int_dh_err = rel_l2_f32_vs_f64(&draft_prod.h_final, &ref_dh_flat);
    let int_dl0_err = rel_l2_f32_vs_f64(&draft_prod.slot_logits[0], &draft_ref.corrected_logits[0]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        18,
        !margin_ok || (int_dh_err <= 1e-4 && int_dl0_err <= 1e-4),
        "integrated Hy4GgufCpuRuntime::draft_block_dfly21 sharing target KV and lm_head matches pure-f64 oracle <= 1e-4",
        || format!("int_dh={int_dh_err:.3e} int_dl0={int_dl0_err:.3e}"),
    )?;
    checks += 1;

    let extra_toks = [13i32, 27, 19, 31];
    let out_sparse = rt
        .forward_chunk(&mut st, &extra_toks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 19, "sparse indexer forward", e))?;
    let o_sparse_ref = oracle_hy41_forward_f64(
        &wf64,
        &mut caches_ref,
        &mut hist_ref,
        &extra_toks,
        true,
        &empty_ortho,
        0.0,
        true,
    );
    let sparse_keys_ok = st.caches[0]
        .last_sparse_keys
        .as_ref()
        .is_some_and(|kl| !kl.is_empty() && kl.len() <= scfg.idx_topk)
        && out_sparse.logits.iter().all(|v| v.is_finite())
        && o_sparse_ref.logits.iter().all(|v| v.is_finite());
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        sparse_keys_ok,
        "DSA Compressed Indexer activates kpool=4 gated key pooling and top_k sparse selection past idx_topk=8",
        || format!("last_sparse_keys={:?}", st.caches[0].last_sparse_keys),
    )?;
    checks += 1;

    rt.set_use_r4_moe(true);
    let mut st_r4 = rt.new_state();
    let out_r4 = rt
        .forward_chunk(&mut st_r4, &prefill_toks[..2])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 21, "forward_chunk use_r4_moe=true", e))?;
    let mut caches_r4_ref: Vec<SynthHy41AttnCacheF64> = scfg
        .is_swa
        .iter()
        .map(|&swa| SynthHy41AttnCacheF64::new(swa, scfg.window, scfg.kv_lora, scfg.qk_rope))
        .collect();
    let mut hist_r4_ref = Vec::new();
    let o1_r4_ref = oracle_hy41_forward_f64_r4_moe(
        &wf64,
        &mut caches_r4_ref,
        &mut hist_r4_ref,
        &prefill_toks[..2],
        true,
        &empty_ortho,
        0.0,
        true,
    );
    let r4_q8_err = rel_l2_f32_vs_f64(&out_r4.logits, &o1_r4_ref.logits);
    let r4_err = rel_l2_f32_vs_f64(
        &out_r4.logits,
        &o1_ref.logits[..2 * scfg.vocab],
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        22,
        out_r4.logits.iter().all(|v| v.is_finite())
            && (!margin_ok || (r4_q8_err <= 1e-2 && r4_err <= 5e-2)),
        "Hy4GgufCpuRuntime use_r4_moe=true matches pure-f64 R4-Q8K oracle <= 1e-2 and unquantized oracle <= 5e-2",
        || format!("exp={exp_ty:?} r4_q8_err={r4_q8_err:.3e} r4_err={r4_err:.3e}"),
    )?;
    checks += 1;

    fold_digest(&mut digest, out2.logits[0].to_bits() as u64);
    fold_digest(&mut digest, out_dec_prod.logits[0].to_bits() as u64);
    fold_digest(&mut digest, draft_prod.h_final[0].to_bits() as u64);

    let ista_cfg = SynthHy41Cfg::mini_ista_gsq_rco(seed as usize);
    let mut ista_chosen = None;
    for attempt in 0u64..32u64 {
        let s_try = (seed ^ 0x157A_650C).wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (mb, eb, wf) = build_synth_hy41_gguf_bytes(s_try, &ista_cfg);
        let mut cs: Vec<SynthHy41AttnCacheF64> = ista_cfg
            .is_swa
            .iter()
            .map(|&swa| SynthHy41AttnCacheF64::new(swa, ista_cfg.window, ista_cfg.kv_lora, ista_cfg.qk_rope))
            .collect();
        let mut hs = Vec::new();
        let r1 = oracle_hy41_forward_f64(&wf, &mut cs, &mut hs, &prefill_toks, true, &empty_ortho, 0.0, true);
        let r2 = oracle_hy41_forward_f64(&wf, &mut cs, &mut hs, &dec_tok, true, &empty_ortho, 0.0, true);
        if (r1.min_router_margin >= 5e-3 && r2.min_router_margin >= 5e-3 && r2.min_top1_margin >= 5e-3)
            || attempt == 31
        {
            ista_chosen = Some((mb, eb, wf, r1, r2));
            break;
        }
    }
    let (ista_mbytes, ista_ebytes, ista_wf64, ista_o1_ref, ista_o2_ref) =
        ista_chosen.expect("synth ista gsq-rco attempt");
    let ista_eng_rdr = GgufEngramReader::from_gguf_bytes(ista_ebytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "ista engram reader", e))?;
    let mut ista_rt = Hy4GgufCpuRuntime::from_gguf_bytes(ista_mbytes, Some(ista_eng_rdr))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "ista Hy4GgufCpuRuntime", e))?;
    let mut ista_st = ista_rt.new_state();
    let ista_out1 = ista_rt
        .forward_chunk(&mut ista_st, &prefill_toks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 32, "ista prefill", e))?;
    let ista_cp = ista_st.checkpoint();
    let ista_out2 = ista_rt
        .forward_chunk(&mut ista_st, &dec_tok)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 33, "ista decode", e))?;

    let ista_px = rel_l2_f32_vs_f64(&ista_out1.x_streams, &ista_o1_ref.x_4stream);
    let ista_ph = rel_l2_f32_vs_f64(&ista_out1.h_final, &ista_o1_ref.final_hidden);
    let ista_pl = rel_l2_f32_vs_f64(&ista_out1.logits, &ista_o1_ref.logits);
    let ista_dx = rel_l2_f32_vs_f64(&ista_out2.x_streams, &ista_o2_ref.x_4stream);
    let ista_dh = rel_l2_f32_vs_f64(&ista_out2.h_final, &ista_o2_ref.final_hidden);
    let ista_dl = rel_l2_f32_vs_f64(&ista_out2.logits, &ista_o2_ref.logits);
    let ista_top1_ok = argmax_f32_idx(&ista_out2.logits) == argmax_f64_idx(&ista_o2_ref.logits)
        || ista_o2_ref.min_top1_margin < 2e-3;
    let ista_margin_ok =
        ista_o1_ref.min_router_margin >= 2e-3 && ista_o2_ref.min_router_margin >= 2e-3;
    check_invariant(
        SUITE,
        scenario,
        seed,
        34,
        (!ista_margin_ok
            || (ista_px <= 1e-4
                && ista_ph <= 1e-4
                && ista_pl <= 1e-4
                && ista_dx <= 1e-4
                && ista_dh <= 1e-4
                && ista_dl <= 1e-4))
            && ista_top1_ok,
        "mixed ISTA GSQ-RCO (Q2_K/Q3_K/Q4_K/IQ4_XS + BF16/IQ4_NL Engram) synthetic Hy4.1 GGUF matches independent pure-f64 oracle <= 1e-4",
        || format!("g={:?} u={:?} d={:?} eng={} px={ista_px:.3e} pl={ista_pl:.3e} dx={ista_dx:.3e} dl={ista_dl:.3e}", ista_cfg.exp_gate_ty, ista_cfg.exp_up_ty, ista_cfg.exp_down_ty, ista_cfg.engram_ty_id),
    )?;
    checks += 1;

    ista_st.rollback_to(ista_cp);
    let ista_out2_rb = ista_rt
        .forward_chunk(&mut ista_st, &dec_tok)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 35, "ista rollback decode", e))?;
    let ista_rb_exact = ista_out2_rb
        .logits
        .iter()
        .zip(ista_out2.logits.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    ista_rt.set_use_r4_moe(true);
    let mut ista_st_r4 = ista_rt.new_state();
    let ista_out_r4 = ista_rt
        .forward_chunk(&mut ista_st_r4, &prefill_toks[..2])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 36, "ista r4 moe", e))?;
    let mut ista_cs_r4: Vec<SynthHy41AttnCacheF64> = ista_cfg
        .is_swa
        .iter()
        .map(|&swa| SynthHy41AttnCacheF64::new(swa, ista_cfg.window, ista_cfg.kv_lora, ista_cfg.qk_rope))
        .collect();
    let mut ista_hs_r4 = Vec::new();
    let ista_o1_r4_ref = oracle_hy41_forward_f64_r4_moe(
        &ista_wf64,
        &mut ista_cs_r4,
        &mut ista_hs_r4,
        &prefill_toks[..2],
        true,
        &empty_ortho,
        0.0,
        true,
    );
    let ista_r4_q8_err = rel_l2_f32_vs_f64(&ista_out_r4.logits, &ista_o1_r4_ref.logits);
    let ista_r4_err = rel_l2_f32_vs_f64(
        &ista_out_r4.logits,
        &ista_o1_ref.logits[..2 * ista_cfg.vocab],
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        37,
        ista_rb_exact
            && ista_out_r4.logits.iter().all(|v| v.is_finite())
            && (!ista_margin_ok || (ista_r4_q8_err <= 1e-2 && ista_r4_err <= 5e-2)),
        "mixed ISTA GSQ-RCO Hy4GgufCpuRuntime rollback is bit-exact and use_r4_moe=true matches pure-f64 R4-Q8K oracle <= 1e-2 and unquantized oracle <= 5e-2",
        || format!("rb={ista_rb_exact} r4_q8_err={ista_r4_q8_err:.3e} r4_err={ista_r4_err:.3e}"),
    )?;
    checks += 1;
    fold_digest(&mut digest, ista_out2.logits[0].to_bits() as u64);

    Ok((checks, digest))
}

pub fn verify_hy41_swa_ring_cap_bmc(stats: &mut BmcStats) -> Result<(), SimFailure> {
    let scenario = "bmc_hy41_swa_ring_cap";
    let is_swa = vec![false, true, true, false];
    let n_swa = 2usize;
    let max_dsa_blocks = 256usize;
    let max_swa_rings = 4usize;
    let window = 512usize;
    let ring_cap = 768usize;
    let shared_prefix = 1344usize;
    let cold_prompt_len = 1376usize;
    let cold_decode_len = 32usize;
    let cold_total_len = cold_prompt_len + cold_decode_len;
    let win_blocks = window / KV_BLOCK_SIZE;
    let shared_blocks = shared_prefix / KV_BLOCK_SIZE;

    let mut cold_tokens: Vec<i32> = (0..cold_total_len).map(|i| (i as i32) + 100).collect();
    let mut warm_tokens: Vec<i32> = cold_tokens[..shared_prefix].to_vec();
    for j in 0..32 {
        warm_tokens.push(90_000 + j);
    }

    let mut pool_old = PagedKvPool::new(is_swa.clone(), window, KvDtype::Fp16, max_dsa_blocks, max_swa_rings);
    pool_old.set_require_swa_snapshots(true);
    let default_cap_ok = pool_old.swa_ring_cap() == window;
    let vram_512 = pool_old.total_vram_bytes();
    let (mut seq_old, _) = pool_old
        .allocate_seq(&cold_tokens[..cold_prompt_len])
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 1, "old allocate_seq", e))?;
    let _ = pool_old
        .reserve_positions(&mut seq_old, cold_total_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 2, "old reserve", e))?;
    let miss_old = pool_old.missing_swa_blocks_in_window(&seq_old, &cold_tokens);
    let snaps_old: Vec<(usize, Arc<Vec<u8>>)> = miss_old
        .iter()
        .map(|&b| (b, Arc::new(vec![b as u8; 16])))
        .collect();
    pool_old.commit_prefix(&seq_old, &cold_tokens, &snaps_old);
    pool_old.free_seq(seq_old);
    let (seq_old_warm, _) = pool_old
        .allocate_seq(&warm_tokens)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 3, "old warm allocate_seq", e))?;
    let old_regressed_zero = miss_old == (56..88).collect::<Vec<usize>>()
        && seq_old_warm.cached_tokens == 0
        && pool_old.check_invariants().is_ok();
    pool_old.free_seq(seq_old_warm);

    let mut pool = PagedKvPool::new(is_swa.clone(), window, KvDtype::Fp16, max_dsa_blocks, max_swa_rings);
    pool.set_swa_ring_cap(ring_cap);
    pool.set_require_swa_snapshots(true);
    let expected_vram_delta =
        n_swa * max_swa_rings * (ring_cap - window) * KvDtype::Fp16.slot_bytes();
    let cap_vram_ok = pool.swa_ring_cap() == ring_cap
        && pool.window == window
        && pool.total_vram_bytes() == vram_512 + expected_vram_delta
        && pool.check_invariants().is_ok();

    let (mut seq_cold, swa_cold_init) = pool
        .allocate_seq(&cold_tokens[..cold_prompt_len])
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 4, "cold allocate_seq", e))?;
    let slots_pre = pool
        .reserve_positions(&mut seq_cold, cold_prompt_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "cold reserve prefill", e))?;
    let slots_dec = pool
        .reserve_positions(&mut seq_cold, cold_decode_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "cold reserve decode", e))?;
    let mut swa_slots_ok = swa_cold_init.is_empty()
        && seq_cold.cached_tokens == 0
        && seq_cold.seq_len == cold_total_len;
    for (pos, &(_, swa_slot)) in slots_pre.iter().chain(slots_dec.iter()).enumerate() {
        let want_swa = seq_cold.swa_ring_id * ring_cap + (pos % ring_cap);
        if swa_slot != want_swa {
            swa_slots_ok = false;
        }
    }
    let miss_cold = pool.missing_swa_blocks_in_window(&seq_cold, &cold_tokens);
    let snaps_cold: Vec<(usize, Arc<Vec<u8>>)> = miss_cold
        .iter()
        .map(|&b| (b, Arc::new(vec![b as u8; 16])))
        .collect();
    pool.commit_prefix(&seq_cold, &cold_tokens, &snaps_cold);
    pool.free_seq(seq_cold);

    let (seq_warm, swa_warm) = pool
        .allocate_seq(&warm_tokens)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 7, "warm allocate_seq", e))?;
    let warm_block_indices: Vec<usize> = swa_warm.iter().map(|&(b, _)| b).collect();
    let warm_payloads_ok = swa_warm
        .iter()
        .all(|(b, arc)| arc.len() == 16 && arc.iter().all(|&v| v == (*b as u8)));
    let warm_hit_ok = miss_cold == (40..88).collect::<Vec<usize>>()
        && seq_warm.cached_tokens == shared_prefix
        && seq_warm.block_table.len() == shared_blocks
        && swa_warm.len() == win_blocks
        && warm_block_indices == ((shared_blocks - win_blocks)..shared_blocks).collect::<Vec<usize>>()
        && warm_payloads_ok
        && pool.check_invariants().is_ok();
    pool.free_seq(seq_warm);

    let mut inv_after_free = pool.check_invariants().is_ok() && pool.free_swa_rings() == max_swa_rings;
    check_invariant(
        SUITE,
        scenario,
        0,
        8,
        default_cap_ok && old_regressed_zero && cap_vram_ok && swa_slots_ok && warm_hit_ok && inv_after_free,
        "PagedKvPool(window=512, swa_ring_cap=768) commits SWA blocks 40..88 on r_cold=1408 so r_warm(shared=1344) achieves 100% Radix hit (cached=1344, 32 SWA blocks)",
        || {
            format!(
                "def={default_cap_ok} old_reg={old_regressed_zero} cap_vram={cap_vram_ok} slots={swa_slots_ok} warm={warm_hit_ok} free={inv_after_free} miss_cold={}..{}",
                miss_cold.first().copied().unwrap_or(0),
                miss_cold.last().map_or(0, |x| x + 1)
            )
        },
    )?;
    stats.states_explored += 4;
    stats.transitions_checked += 8;
    stats.checks_passed += 1;

    let max_extra_blocks = (ring_cap - window) / KV_BLOCK_SIZE;
    let extra_cases: Vec<usize> = if cfg!(miri) {
        vec![0, 4, max_extra_blocks, max_extra_blocks + 1]
    } else {
        (0..=18usize).collect()
    };
    let mut sweep_ok = true;
    for extra_blocks in extra_cases {
        let mut p = PagedKvPool::new(is_swa.clone(), window, KvDtype::Fp16, max_dsa_blocks, 2);
        p.set_swa_ring_cap(ring_cap);
        p.set_require_swa_snapshots(true);
        let cold_len = shared_prefix + extra_blocks * KV_BLOCK_SIZE;
        cold_tokens.clear();
        cold_tokens.extend((0..cold_len).map(|i| (i as i32) + 100));
        let (mut sc, _) = p
            .allocate_seq(&cold_tokens)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 10 + extra_blocks as u64, "sweep cold", e))?;
        let _ = p
            .reserve_positions(&mut sc, cold_len)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 10 + extra_blocks as u64, "sweep reserve", e))?;
        let miss = p.missing_swa_blocks_in_window(&sc, &cold_tokens);
        let snaps: Vec<(usize, Arc<Vec<u8>>)> = miss
            .iter()
            .map(|&b| (b, Arc::new(vec![b as u8; 8])))
            .collect();
        p.commit_prefix(&sc, &cold_tokens, &snaps);
        p.free_seq(sc);

        let (sw, sw_snaps) = p
            .allocate_seq(&warm_tokens)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 30 + extra_blocks as u64, "sweep warm", e))?;
        if extra_blocks <= max_extra_blocks {
            if sw.cached_tokens != shared_prefix || sw_snaps.len() != win_blocks {
                sweep_ok = false;
            }
        } else if sw.cached_tokens >= shared_prefix {
            sweep_ok = false;
        }
        p.free_seq(sw);
        inv_after_free &= p.check_invariants().is_ok();
        stats.states_explored += 1;
        stats.transitions_checked += 2;
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        50,
        sweep_ok && inv_after_free,
        "PagedKvPool(window=512, swa_ring_cap=768) guarantees 100% prefix hit for all extra_tokens <= 256 and safe backoff for extra_tokens > 256",
        || format!("sweep_ok={sweep_ok} inv={inv_after_free}"),
    )?;
    stats.checks_passed += 1;
    Ok(())
}

pub fn run_bmc_hy41_gguf() -> Result<BmcStats, SimFailure> {
    let mut stats = BmcStats::default();
    verify_f8_e4m3_lut_exhaustive(&mut stats)?;
    verify_hy41_tokenizer_dual_namespace(&mut stats)?;
    let _ = verify_decensor_basis_4stream(0xA11_DEC0, &mut stats)?;
    verify_kquant_arena_and_swiglu_bmc(&mut stats)?;
    verify_hy41_router_floor_bmc(&mut stats)?;
    verify_hy41_config_ptx_and_dfly21_bmc(&mut stats)?;
    verify_hy41_swa_ring_cap_bmc(&mut stats)?;
    Ok(stats)
}

fn run_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let mut checks = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    let (c_eng, d_eng) = verify_gguf_engram_reader_diff(seed)?;
    checks += c_eng;
    fold_digest(&mut digest, d_eng);

    let (c_kq, d_kq) = verify_gguf_kquant_r4_and_moe_diff(seed)?;
    checks += c_kq;
    fold_digest(&mut digest, d_kq);

    let (c_df, d_df) = verify_dfly21_dual_loader_diff(seed)?;
    checks += c_df;
    fold_digest(&mut digest, d_df);

    #[cfg(not(miri))]
    {
        let (c_e2e, d_e2e) = verify_hy41_cpu_runtime_end_to_end_diff(seed)?;
        checks += c_e2e;
        fold_digest(&mut digest, d_e2e);
    }

    let mut dec_stats = BmcStats::default();
    let d_dec = verify_decensor_basis_4stream(seed, &mut dec_stats)?;
    checks += dec_stats.checks_passed;
    fold_digest(&mut digest, d_dec);

    Ok((checks, digest))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().max(1) };
    let seeds = &cfg.seeds[..max_seeds];
    let first_seed = seeds[0];
    let (c0, d0) = run_seed(first_seed)?;
    report.seeds_run += 1;
    report.ticks_total += 64;
    report.checks_passed += c0;

    if seeds.len() > 1 {
        let rest: Vec<u64> = seeds[1..].to_vec();
        let res = run_seeds_parallel(&rest, sim_threads(), |_idx, seed| run_seed(seed))?;
        for (c, _) in res {
            report.seeds_run += 1;
            report.ticks_total += 64;
            report.checks_passed += c;
        }
    }

    #[cfg(not(miri))]
    {
        let heavy = cfg.heavy_seeds();
        if !heavy.is_empty() {
            let mt_checks = with_pinned_pool(2, || -> Result<u64, SimFailure> {
                let pool = PinnedWorkerPool::new(2);
                let mut total = 0u64;
                for &seed in heavy {
                    let (c_mt, _) = verify_kquant_moe_address_sorted_parity_inner(seed, Some(&pool))?;
                    total += c_mt;
                }
                Ok(total)
            })?;
            report.checks_passed += mt_checks;
        }
    }

    let (_, d0_replay) = run_seed(first_seed)?;
    check_invariant(
        SUITE,
        "deterministic_replay",
        first_seed,
        0,
        d0_replay == d0,
        "hy41_gguf_oracle deterministic replay matches bit-exact",
        || format!("replay=0x{d0_replay:016x} exp=0x{d0:016x}"),
    )?;
    report.checks_passed += 1;
    Ok(report)
}
