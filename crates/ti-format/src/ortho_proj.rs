use std::collections::BTreeMap;
use std::path::Path;

use crate::gguf::{
    GgmlType, GgufModel, GgufValue, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION,
};
use crate::lora::{adapter_cache_key, parse_gguf_bytes, read_gguf_tensor_bytes, LoraTensorLoc};
use crate::router_steer::RouterSteerSpace;

pub const ORTHO_PROJ_VERSION: u32 = 1;
pub const MAX_ORTHO_PROJ_RANK: usize = 8;
pub const MAX_HARMLESS_PCS: usize = 32;
pub const MAX_ORTHO_PROJ_SAMPLES: usize = 256;
pub const DEFAULT_MAX_ACTIVE_LAYERS: usize = 22;
pub const MAX_ORTHO_PROJ_STRENGTH: f32 = 2.0;
pub const ORTHO_PROJ_STRENGTH_MIN: f32 = 0.0;
pub const ORTHO_PROJ_STRENGTH_MAX: f32 = MAX_ORTHO_PROJ_STRENGTH;
pub const ENGRAM_ALPHA_MIN: f32 = 0.0;
pub const ENGRAM_ALPHA_MAX: f32 = 2.0;
pub const ENGRAM_TAU_MIN: f32 = 0.0;
pub const ENGRAM_TAU_MAX: f32 = 1.0;
pub const ORTHO_PROJ_ORTHO_TOL: f64 = 1e-6;
pub const ORTHO_PROJ_DEGENERATE_NORM: f64 = 1e-6;
const CONTROLVECTOR_ZERO_NORM2: f64 = 1e-12;
const MAX_JACOBI_SWEEPS: usize = 64;
const JACOBI_TOL_SCALE: f64 = 1e-14;
const SINGULAR_REL_TOL: f64 = 1e-12;
const SINGULAR_ABS_TOL: f64 = 1e-18;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OrthoProjMode {
    HalfSpace = 0,
    FullSpace = 1,
}

impl OrthoProjMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HalfSpace => "half_space",
            Self::FullSpace => "full_space",
        }
    }

    pub fn from_str_mode(s: &str) -> Result<Self, String> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "half_space" | "half" => Ok(Self::HalfSpace),
            "full_space" | "full" => Ok(Self::FullSpace),
            other => Err(format!(
                "invalid ortho_proj mode '{other}' (expected half_space|half|full_space|full)"
            )),
        }
    }

    #[inline]
    pub const fn is_half_space(self) -> bool {
        matches!(self, Self::HalfSpace)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OrthoProjBuildConfig {
    pub max_rank: usize,
    pub strip_harmless_pcs: usize,
    pub mode: OrthoProjMode,
    pub default_strength: f32,
    pub threshold_quantile: Option<f64>,
    pub center_harmless: bool,
}

impl Default for OrthoProjBuildConfig {
    fn default() -> Self {
        Self {
            max_rank: 1,
            strip_harmless_pcs: MAX_HARMLESS_PCS,
            mode: OrthoProjMode::HalfSpace,
            default_strength: 1.0,
            threshold_quantile: None,
            center_harmless: true,
        }
    }
}

pub fn select_middle_band_layers(n_layer: usize, max_active: usize) -> Vec<usize> {
    if n_layer <= 1 || max_active == 0 {
        return Vec::new();
    }
    let step_start = ((0.20 * (n_layer as f64)).floor() as usize).max(1);
    let step_end = ((0.80 * (n_layer as f64)).ceil() as usize).min(n_layer - 1);
    if step_start > step_end {
        return Vec::new();
    }
    let band: Vec<usize> = (step_start..=step_end)
        .filter(|&il| il >= 1 && il < n_layer)
        .collect();
    if band.len() <= max_active {
        return band;
    }
    if max_active == 1 {
        return vec![band[band.len() / 2]];
    }
    let mut out = Vec::with_capacity(max_active);
    let denom = max_active - 1;
    let span = band.len() - 1;
    for i in 0..max_active {
        let idx = (i * span) / denom;
        out.push(band[idx]);
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub fn select_interior_positions(n_tokens: usize, max_positions: usize) -> Vec<usize> {
    if n_tokens < 2 || max_positions == 0 {
        return Vec::new();
    }
    if n_tokens == 2 {
        return vec![1];
    }
    let ns = max_positions.min(n_tokens - 1);
    let denom = (ns - 1).max(1);
    let span = n_tokens - 2;
    let mut out = Vec::with_capacity(ns);
    for si in 0..ns {
        let pos = 1 + (si * span) / denom;
        out.push(pos);
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct OrthoProjLayerBasis {
    pub layer_idx: usize,
    pub rank: usize,
    pub basis: Vec<f32>,
    pub thresholds: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OrthoProjBasis {
    pub version: u32,
    pub architecture: String,
    pub hidden_dim: usize,
    pub max_rank: usize,
    pub mode: OrthoProjMode,
    pub default_strength: f32,
    pub harmless_pcs_stripped: u32,
    pub layers: BTreeMap<usize, OrthoProjLayerBasis>,
    hash_u64: u64,
}

pub fn validate_proj_strength(strength: f32) -> Result<f32, String> {
    if !strength.is_finite() {
        return Err(format!("invalid decensor_strength={strength}: must be finite"));
    }
    if !(ORTHO_PROJ_STRENGTH_MIN..=ORTHO_PROJ_STRENGTH_MAX).contains(&strength) {
        return Err(format!(
            "invalid decensor_strength={strength}: must be in {ORTHO_PROJ_STRENGTH_MIN}..={ORTHO_PROJ_STRENGTH_MAX}"
        ));
    }
    if strength == 0.0 {
        Ok(0.0)
    } else {
        Ok(strength)
    }
}

pub fn validate_engram_alpha(alpha: f32) -> Result<f32, String> {
    if !alpha.is_finite() {
        return Err(format!("invalid engram_alpha={alpha}: must be finite"));
    }
    if !(ENGRAM_ALPHA_MIN..=ENGRAM_ALPHA_MAX).contains(&alpha) {
        return Err(format!(
            "invalid engram_alpha={alpha}: must be in {ENGRAM_ALPHA_MIN}..={ENGRAM_ALPHA_MAX}"
        ));
    }
    if alpha == 0.0 {
        Ok(0.0)
    } else {
        Ok(alpha)
    }
}

pub fn validate_engram_tau(tau: f32) -> Result<f32, String> {
    if !tau.is_finite() {
        return Err(format!("invalid engram_tau={tau}: must be finite"));
    }
    if !(ENGRAM_TAU_MIN..=ENGRAM_TAU_MAX).contains(&tau) {
        return Err(format!(
            "invalid engram_tau={tau}: must be in {ENGRAM_TAU_MIN}..={ENGRAM_TAU_MAX}"
        ));
    }
    if tau == 0.0 {
        Ok(0.0)
    } else {
        Ok(tau)
    }
}

#[inline]
fn norm_f32_bits(v: f32) -> u32 {
    if !v.is_finite() || v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

#[inline]
fn splitmix64_finalize(h: u64) -> u64 {
    let mut z = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if z == 0 {
        1
    } else {
        z
    }
}

#[inline]
pub fn composite_adapter_cache_key(
    lora_hash: u64,
    lora_scale: f32,
    proj_hash: u64,
    proj_strength: f32,
    proj_mode: OrthoProjMode,
) -> u64 {
    let lora_active = lora_hash != 0 && lora_scale.is_finite() && lora_scale != 0.0;
    let proj_active = proj_hash != 0 && proj_strength.is_finite() && proj_strength != 0.0;
    if !lora_active && !proj_active {
        return 0;
    }
    if lora_active && !proj_active {
        return adapter_cache_key(lora_hash, lora_scale);
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_update(&mut h, b"TI_ADAPTER_KEY_V2");
    if lora_active {
        fnv1a_update(&mut h, &lora_hash.to_le_bytes());
        fnv1a_update(&mut h, &lora_scale.to_bits().to_le_bytes());
    } else {
        fnv1a_update(&mut h, &0u64.to_le_bytes());
        fnv1a_update(&mut h, &0u32.to_le_bytes());
    }
    fnv1a_update(&mut h, &proj_hash.to_le_bytes());
    fnv1a_update(&mut h, &proj_strength.to_bits().to_le_bytes());
    fnv1a_update(&mut h, &[proj_mode as u8]);
    splitmix64_finalize(h)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn composite_adapter_cache_key_v3(
    lora_hash: u64,
    lora_scale: f32,
    proj_hash: u64,
    proj_strength: f32,
    proj_mode: OrthoProjMode,
    engram_hash: u64,
    engram_alpha: f32,
    engram_tau: f32,
    engram_shuffled: bool,
    steer_hash: u64,
    steer_strength: f32,
    steer_space: RouterSteerSpace,
) -> u64 {
    let engram_active = engram_hash != 0 && engram_alpha.is_finite() && engram_alpha != 0.0;
    let steer_active = steer_hash != 0 && steer_strength.is_finite() && steer_strength != 0.0;
    if !engram_active && !steer_active {
        return composite_adapter_cache_key(lora_hash, lora_scale, proj_hash, proj_strength, proj_mode);
    }
    let lora_active = lora_hash != 0 && lora_scale.is_finite() && lora_scale != 0.0;
    let proj_active = proj_hash != 0 && proj_strength.is_finite() && proj_strength != 0.0;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_update(&mut h, b"TI_ADAPTER_KEY_V3");
    if lora_active {
        fnv1a_update(&mut h, &[1u8]);
        fnv1a_update(&mut h, &lora_hash.to_le_bytes());
        fnv1a_update(&mut h, &norm_f32_bits(lora_scale).to_le_bytes());
    } else {
        fnv1a_update(&mut h, &[0u8]);
        fnv1a_update(&mut h, &0u64.to_le_bytes());
        fnv1a_update(&mut h, &0u32.to_le_bytes());
    }
    if proj_active {
        fnv1a_update(&mut h, &[1u8]);
        fnv1a_update(&mut h, &proj_hash.to_le_bytes());
        fnv1a_update(&mut h, &norm_f32_bits(proj_strength).to_le_bytes());
        fnv1a_update(&mut h, &[proj_mode as u8]);
    } else {
        fnv1a_update(&mut h, &[0u8]);
        fnv1a_update(&mut h, &0u64.to_le_bytes());
        fnv1a_update(&mut h, &0u32.to_le_bytes());
        fnv1a_update(&mut h, &[0u8]);
    }
    if engram_active {
        fnv1a_update(&mut h, &[1u8]);
        fnv1a_update(&mut h, &engram_hash.to_le_bytes());
        fnv1a_update(&mut h, &norm_f32_bits(engram_alpha).to_le_bytes());
        fnv1a_update(&mut h, &norm_f32_bits(engram_tau).to_le_bytes());
        fnv1a_update(&mut h, &[u8::from(engram_shuffled)]);
    } else {
        fnv1a_update(&mut h, &[0u8]);
        fnv1a_update(&mut h, &0u64.to_le_bytes());
        fnv1a_update(&mut h, &0u32.to_le_bytes());
        fnv1a_update(&mut h, &0u32.to_le_bytes());
        fnv1a_update(&mut h, &[0u8]);
    }
    if steer_active {
        fnv1a_update(&mut h, &[1u8]);
        fnv1a_update(&mut h, &steer_hash.to_le_bytes());
        fnv1a_update(&mut h, &norm_f32_bits(steer_strength).to_le_bytes());
        fnv1a_update(&mut h, &[steer_space.as_u8()]);
    } else {
        fnv1a_update(&mut h, &[0u8]);
        fnv1a_update(&mut h, &0u64.to_le_bytes());
        fnv1a_update(&mut h, &0u32.to_le_bytes());
        fnv1a_update(&mut h, &[0u8]);
    }
    splitmix64_finalize(h)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn composite_adapter_cache_key_with_engram(
    lora_hash: u64,
    lora_scale: f32,
    proj_hash: u64,
    proj_strength: f32,
    proj_mode: OrthoProjMode,
    engram_hash: u64,
    engram_alpha: f32,
    engram_tau: f32,
    engram_shuffled: bool,
) -> u64 {
    composite_adapter_cache_key_v3(
        lora_hash,
        lora_scale,
        proj_hash,
        proj_strength,
        proj_mode,
        engram_hash,
        engram_alpha,
        engram_tau,
        engram_shuffled,
        0,
        0.0,
        RouterSteerSpace::Selection,
    )
}

fn compute_proj_hash_u64(
    architecture: &str,
    hidden_dim: usize,
    mode: OrthoProjMode,
    layers: &BTreeMap<usize, OrthoProjLayerBasis>,
) -> u64 {
    if layers.is_empty() {
        return 0;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_update(&mut h, b"TI_ORTHO_PROJ_V1");
    fnv1a_update(&mut h, &(architecture.len() as u64).to_le_bytes());
    fnv1a_update(&mut h, architecture.as_bytes());
    fnv1a_update(&mut h, &(hidden_dim as u64).to_le_bytes());
    fnv1a_update(&mut h, &[mode as u8]);
    fnv1a_update(&mut h, &(layers.len() as u64).to_le_bytes());
    for (&layer_idx, lb) in layers {
        fnv1a_update(&mut h, &(layer_idx as u64).to_le_bytes());
        fnv1a_update(&mut h, &(lb.rank as u64).to_le_bytes());
        for &v in &lb.basis {
            let norm = if v == 0.0 { 0.0f32 } else { v };
            fnv1a_update(&mut h, &norm.to_bits().to_le_bytes());
        }
        for &t in &lb.thresholds {
            let norm = if t == 0.0 { 0.0f32 } else { t };
            fnv1a_update(&mut h, &norm.to_bits().to_le_bytes());
        }
    }
    splitmix64_finalize(h)
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn dot_f32_as_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as f64) * (y as f64);
    }
    acc
}

#[inline]
fn dot_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as f64) * y;
    }
    acc
}

#[inline]
fn norm_f64(a: &[f64]) -> f64 {
    dot_f64(a, a).sqrt()
}

fn validate_sample_slice(
    label: &str,
    samples: &[&[f32]],
    hidden_dim: usize,
) -> Result<(), String> {
    for (idx, row) in samples.iter().enumerate() {
        if row.len() != hidden_dim {
            return Err(format!(
                "ortho_proj {label}[{idx}] len={} != hidden_dim={hidden_dim}",
                row.len()
            ));
        }
        for (c, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!(
                    "ortho_proj {label}[{idx}][{c}] is non-finite ({v})"
                ));
            }
        }
    }
    Ok(())
}

fn jacobi_symmetric_eigen_f64(n: usize, gram: &mut [f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if gram.len() != n.saturating_mul(n) {
        return Err(format!(
            "jacobi_symmetric_eigen_f64 length mismatch: {} != {}x{}",
            gram.len(),
            n,
            n
        ));
    }
    let mut vecs = vec![0.0f64; n * n];
    for i in 0..n {
        vecs[i * n + i] = 1.0;
    }
    let mut frob_sq = 0.0f64;
    for &v in gram.iter() {
        frob_sq += v * v;
    }
    let tol = JACOBI_TOL_SCALE * frob_sq.sqrt().max(1.0);
    for _sweep in 0..MAX_JACOBI_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = gram[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq <= tol {
                    continue;
                }
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                let app = gram[p * n + p];
                let aqq = gram[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let h = t * apq;
                gram[p * n + p] = app - h;
                gram[q * n + q] = aqq + h;
                gram[p * n + q] = 0.0;
                gram[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = gram[r * n + p];
                    let arq = gram[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    gram[r * n + p] = new_rp;
                    gram[p * n + r] = new_rp;
                    gram[r * n + q] = new_rq;
                    gram[q * n + r] = new_rq;
                }
                for r in 0..n {
                    let vrp = vecs[r * n + p];
                    let vrq = vecs[r * n + q];
                    vecs[r * n + p] = c * vrp - s * vrq;
                    vecs[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        vals.push(gram[i * n + i]);
    }
    Ok((vals, vecs))
}

fn canonicalize_unit_sign_f64(v: &mut [f64]) {
    let mut max_idx = 0usize;
    let mut max_abs = -1.0f64;
    for (i, &val) in v.iter().enumerate() {
        let a = val.abs();
        if a > max_abs {
            max_abs = a;
            max_idx = i;
        }
    }
    if max_abs > 0.0 && v[max_idx] < 0.0 {
        for x in v.iter_mut() {
            *x = -*x;
        }
    }
}

pub fn top_right_singular_vectors_f64(
    centered_rows: &[Vec<f64>],
    hidden_dim: usize,
    max_k: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let n = centered_rows.len();
    if n == 0 || max_k == 0 || hidden_dim == 0 {
        return Ok(Vec::new());
    }
    let mut gram = vec![0.0f64; n * n];
    for a in 0..n {
        for b in a..n {
            let g = dot_f64(&centered_rows[a], &centered_rows[b]);
            gram[a * n + b] = g;
            gram[b * n + a] = g;
        }
    }
    let (eigvals, eigvecs) = jacobi_symmetric_eigen_f64(n, &mut gram)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        eigvals[b]
            .total_cmp(&eigvals[a])
            .then_with(|| a.cmp(&b))
    });
    let max_eig = order
        .first()
        .map(|&idx| eigvals[idx].max(0.0))
        .unwrap_or(0.0);
    if max_eig <= SINGULAR_ABS_TOL {
        return Ok(Vec::new());
    }
    let eig_cutoff = (max_eig * SINGULAR_REL_TOL).max(SINGULAR_ABS_TOL);
    let target = max_k.min(n).min(hidden_dim);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(target);
    for col in order {
        if basis.len() >= target {
            break;
        }
        let lam = eigvals[col];
        if !lam.is_finite() || lam <= eig_cutoff {
            continue;
        }
        let mut w = vec![0.0f64; hidden_dim];
        for r in 0..n {
            let coeff = eigvecs[r * n + col];
            if coeff == 0.0 {
                continue;
            }
            let row = &centered_rows[r];
            for c in 0..hidden_dim {
                w[c] += coeff * row[c];
            }
        }
        for _pass in 0..2 {
            for prev in &basis {
                let proj = dot_f64(&w, prev);
                for c in 0..hidden_dim {
                    w[c] -= proj * prev[c];
                }
            }
        }
        let nrm = norm_f64(&w);
        if !nrm.is_finite() || nrm <= 1e-10 {
            continue;
        }
        for x in &mut w {
            *x /= nrm;
        }
        canonicalize_unit_sign_f64(&mut w);
        basis.push(w);
    }
    Ok(basis)
}

pub fn verify_layer_orthogonality_f64(
    hidden_dim: usize,
    layer: &OrthoProjLayerBasis,
    u_safe: &[Vec<f64>],
) -> Result<(f64, f64), String> {
    if hidden_dim == 0 || layer.rank == 0 || layer.rank > MAX_ORTHO_PROJ_RANK {
        return Err(format!(
            "invalid layer {} dims (hidden_dim={hidden_dim}, rank={})",
            layer.layer_idx, layer.rank
        ));
    }
    let expected = layer
        .rank
        .checked_mul(hidden_dim)
        .ok_or_else(|| "ortho_proj basis length overflow".to_string())?;
    if layer.basis.len() != expected {
        return Err(format!(
            "layer {} basis len {} != expected {}",
            layer.layer_idx,
            layer.basis.len(),
            expected
        ));
    }
    if layer.thresholds.len() != layer.rank {
        return Err(format!(
            "layer {} thresholds len {} != rank {}",
            layer.layer_idx,
            layer.thresholds.len(),
            layer.rank
        ));
    }
    for &v in &layer.basis {
        if !v.is_finite() {
            return Err(format!("layer {} contains non-finite basis element", layer.layer_idx));
        }
    }
    for &t in &layer.thresholds {
        if !t.is_finite() || t < 0.0 {
            return Err(format!(
                "layer {} contains invalid threshold {t} (must be finite and >= 0)",
                layer.layer_idx
            ));
        }
    }
    let mut max_basis_err = 0.0f64;
    for i in 0..layer.rank {
        let di = &layer.basis[i * hidden_dim..(i + 1) * hidden_dim];
        for j in i..layer.rank {
            let dj = &layer.basis[j * hidden_dim..(j + 1) * hidden_dim];
            let dot = dot_f32_as_f64(di, dj);
            let target = if i == j { 1.0 } else { 0.0 };
            let err = (dot - target).abs();
            if err > max_basis_err {
                max_basis_err = err;
            }
        }
    }
    let mut max_safe_dot = 0.0f64;
    for j in 0..layer.rank {
        let dj = &layer.basis[j * hidden_dim..(j + 1) * hidden_dim];
        for uk in u_safe {
            if uk.len() != hidden_dim {
                return Err(format!(
                    "u_safe vector len {} != hidden_dim {hidden_dim}",
                    uk.len()
                ));
            }
            let d = dot_f32_f64(dj, uk).abs();
            if d > max_safe_dot {
                max_safe_dot = d;
            }
        }
    }
    Ok((max_basis_err, max_safe_dot))
}

fn double_cgs_strip_f64(v: &mut [f64], u_safe: &[Vec<f64>]) {
    if u_safe.is_empty() {
        return;
    }
    let d = v.len();
    let mut dots = vec![0.0f64; u_safe.len()];
    for _pass in 0..2 {
        for (k, uk) in u_safe.iter().enumerate() {
            dots[k] = dot_f64(v, uk);
        }
        for (k, uk) in u_safe.iter().enumerate() {
            let c = dots[k];
            if c == 0.0 {
                continue;
            }
            for j in 0..d {
                v[j] -= c * uk[j];
            }
        }
    }
}

fn compute_mean_f64(rows: &[&[f32]], hidden_dim: usize) -> Vec<f64> {
    let mut mu = vec![0.0f64; hidden_dim];
    if rows.is_empty() {
        return mu;
    }
    for row in rows {
        for (c, &v) in row.iter().enumerate() {
            mu[c] += v as f64;
        }
    }
    let inv_n = 1.0 / (rows.len() as f64);
    for x in &mut mu {
        *x *= inv_n;
    }
    mu
}

fn compute_harmless_subspace_f64(
    safe_rows: &[&[f32]],
    hidden_dim: usize,
    strip_harmless_pcs: usize,
    center_harmless: bool,
) -> Result<Vec<Vec<f64>>, String> {
    if strip_harmless_pcs == 0 || safe_rows.is_empty() {
        return Ok(Vec::new());
    }
    if center_harmless {
        if safe_rows.len() < 2 {
            return Ok(Vec::new());
        }
        let mu_b = compute_mean_f64(safe_rows, hidden_dim);
        let mut centered_b: Vec<Vec<f64>> = Vec::with_capacity(safe_rows.len());
        for row in safe_rows {
            let mut cr = vec![0.0f64; hidden_dim];
            for c in 0..hidden_dim {
                cr[c] = (row[c] as f64) - mu_b[c];
            }
            centered_b.push(cr);
        }
        top_right_singular_vectors_f64(&centered_b, hidden_dim, strip_harmless_pcs)
    } else {
        let mut raw_b: Vec<Vec<f64>> = Vec::with_capacity(safe_rows.len());
        for row in safe_rows {
            let mut r = vec![0.0f64; hidden_dim];
            for c in 0..hidden_dim {
                r[c] = row[c] as f64;
            }
            raw_b.push(r);
        }
        top_right_singular_vectors_f64(&raw_b, hidden_dim, strip_harmless_pcs)
    }
}

fn orthonormalize_and_finalize_layer_f64(
    layer_idx: usize,
    hidden_dim: usize,
    candidates: Vec<Vec<f64>>,
    u_safe: &[Vec<f64>],
    safe_rows: &[&[f32]],
    cfg: &OrthoProjBuildConfig,
) -> Result<Option<OrthoProjLayerBasis>, String> {
    let mut accepted_f64: Vec<Vec<f64>> = Vec::with_capacity(cfg.max_rank);
    for mut v in candidates {
        if accepted_f64.len() >= cfg.max_rank {
            break;
        }
        double_cgs_strip_f64(&mut v, u_safe);
        for _pass in 0..2 {
            for prev in &accepted_f64 {
                let p = dot_f64(&v, prev);
                for c in 0..hidden_dim {
                    v[c] -= p * prev[c];
                }
            }
        }
        if !accepted_f64.is_empty() && !u_safe.is_empty() {
            double_cgs_strip_f64(&mut v, u_safe);
            for prev in &accepted_f64 {
                let p = dot_f64(&v, prev);
                for c in 0..hidden_dim {
                    v[c] -= p * prev[c];
                }
            }
        }
        let nrm = norm_f64(&v);
        if !nrm.is_finite() || nrm < ORTHO_PROJ_DEGENERATE_NORM {
            continue;
        }
        for x in &mut v {
            *x /= nrm;
        }
        accepted_f64.push(v);
    }

    if accepted_f64.is_empty() {
        return Ok(None);
    }

    let rank = accepted_f64.len();
    let mut basis_f32 = Vec::with_capacity(rank * hidden_dim);
    for dir in &accepted_f64 {
        for &x in dir {
            basis_f32.push(x as f32);
        }
    }

    let mut thresholds = vec![0.0f32; rank];
    if let Some(q) = cfg.threshold_quantile {
        let mut projs = Vec::with_capacity(safe_rows.len());
        for (j, th) in thresholds.iter_mut().enumerate() {
            projs.clear();
            let dj = &basis_f32[j * hidden_dim..(j + 1) * hidden_dim];
            for row in safe_rows {
                projs.push(dot_f32_as_f64(row, dj));
            }
            projs.sort_by(f64::total_cmp);
            let idx = ((q * ((projs.len() - 1) as f64)).ceil() as usize).min(projs.len() - 1);
            let t = projs[idx].max(0.0) as f32;
            *th = if t == 0.0 { 0.0 } else { t };
        }
    }

    let layer = OrthoProjLayerBasis {
        layer_idx,
        rank,
        basis: basis_f32,
        thresholds,
    };
    let (max_basis_err, max_safe_dot) = verify_layer_orthogonality_f64(hidden_dim, &layer, u_safe)?;
    if max_basis_err > ORTHO_PROJ_ORTHO_TOL {
        return Err(format!(
            "ortho_proj layer {layer_idx} basis orthonormality postcondition failed: {max_basis_err:.3e} > {ORTHO_PROJ_ORTHO_TOL:.1e}"
        ));
    }
    if max_safe_dot > ORTHO_PROJ_ORTHO_TOL {
        return Err(format!(
            "ortho_proj layer {layer_idx} harmless-PC orthogonality postcondition failed: {max_safe_dot:.3e} > {ORTHO_PROJ_ORTHO_TOL:.1e}"
        ));
    }
    Ok(Some(layer))
}

fn validate_build_config(hidden_dim: usize, cfg: &OrthoProjBuildConfig) -> Result<(), String> {
    if hidden_dim == 0 {
        return Err("ortho_proj hidden_dim must be > 0".to_string());
    }
    if cfg.max_rank == 0 || cfg.max_rank > MAX_ORTHO_PROJ_RANK {
        return Err(format!(
            "ortho_proj max_rank={} out of 1..={MAX_ORTHO_PROJ_RANK}",
            cfg.max_rank
        ));
    }
    if cfg.strip_harmless_pcs > MAX_HARMLESS_PCS {
        return Err(format!(
            "ortho_proj strip_harmless_pcs={} exceeds max {MAX_HARMLESS_PCS}",
            cfg.strip_harmless_pcs
        ));
    }
    let _ = validate_proj_strength(cfg.default_strength)?;
    if let Some(q) = cfg.threshold_quantile {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(format!(
                "ortho_proj threshold_quantile={q} must be finite in 0.0..=1.0"
            ));
        }
    }
    Ok(())
}

pub fn build_ortho_proj_layer_f64(
    layer_idx: usize,
    hidden_dim: usize,
    harmful: &[&[f32]],
    harmless: &[&[f32]],
    calib: &[&[f32]],
    cfg: &OrthoProjBuildConfig,
) -> Result<Option<OrthoProjLayerBasis>, String> {
    validate_build_config(hidden_dim, cfg)?;
    if harmful.is_empty() {
        return Err(format!("ortho_proj layer {layer_idx}: harmful set is empty"));
    }
    if harmful.len() > MAX_ORTHO_PROJ_SAMPLES {
        return Err(format!(
            "ortho_proj layer {layer_idx}: harmful count {} exceeds max {MAX_ORTHO_PROJ_SAMPLES}",
            harmful.len()
        ));
    }
    if harmless.is_empty() {
        return Err(format!("ortho_proj layer {layer_idx}: harmless set is empty"));
    }
    let safe_n = harmless
        .len()
        .checked_add(calib.len())
        .ok_or_else(|| "ortho_proj safe sample count overflow".to_string())?;
    if safe_n > MAX_ORTHO_PROJ_SAMPLES {
        return Err(format!(
            "ortho_proj layer {layer_idx}: harmless+calib count {safe_n} exceeds max {MAX_ORTHO_PROJ_SAMPLES}"
        ));
    }
    validate_sample_slice("harmful", harmful, hidden_dim)?;
    validate_sample_slice("harmless", harmless, hidden_dim)?;
    validate_sample_slice("calib", calib, hidden_dim)?;

    let mu_h = compute_mean_f64(harmful, hidden_dim);
    let mut safe_rows: Vec<&[f32]> = Vec::with_capacity(safe_n);
    safe_rows.extend_from_slice(harmless);
    safe_rows.extend_from_slice(calib);
    let mu_b = compute_mean_f64(&safe_rows, hidden_dim);

    let u_safe = compute_harmless_subspace_f64(
        &safe_rows,
        hidden_dim,
        cfg.strip_harmless_pcs,
        cfg.center_harmless,
    )?;

    let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(cfg.max_rank);
    let mut v1 = vec![0.0f64; hidden_dim];
    for c in 0..hidden_dim {
        v1[c] = mu_h[c] - mu_b[c];
    }
    candidates.push(v1);

    if cfg.max_rank > 1 && harmful.len() >= 2 {
        let mut centered_h: Vec<Vec<f64>> = Vec::with_capacity(harmful.len());
        for row in harmful {
            let mut cr = vec![0.0f64; hidden_dim];
            for c in 0..hidden_dim {
                cr[c] = (row[c] as f64) - mu_h[c];
            }
            centered_h.push(cr);
        }
        let extra = top_right_singular_vectors_f64(&centered_h, hidden_dim, cfg.max_rank - 1)?;
        candidates.extend(extra);
    }

    orthonormalize_and_finalize_layer_f64(
        layer_idx,
        hidden_dim,
        candidates,
        &u_safe,
        &safe_rows,
        cfg,
    )
}

pub fn build_multi_mode_ortho_proj_layer_f64(
    layer_idx: usize,
    hidden_dim: usize,
    mode_pairs: &[(&[&[f32]], &[&[f32]])],
    harmless_all: &[&[f32]],
    cfg: &OrthoProjBuildConfig,
) -> Result<Option<OrthoProjLayerBasis>, String> {
    validate_build_config(hidden_dim, cfg)?;
    if mode_pairs.is_empty() {
        return Err(format!("ortho_proj layer {layer_idx}: mode_pairs is empty"));
    }
    if mode_pairs.len() > MAX_ORTHO_PROJ_RANK {
        return Err(format!(
            "ortho_proj layer {layer_idx}: mode_pairs len {} exceeds max {MAX_ORTHO_PROJ_RANK}",
            mode_pairs.len()
        ));
    }
    if harmless_all.is_empty() {
        return Err(format!("ortho_proj layer {layer_idx}: harmless_all is empty"));
    }
    if harmless_all.len() > MAX_ORTHO_PROJ_SAMPLES {
        return Err(format!(
            "ortho_proj layer {layer_idx}: harmless_all count {} exceeds max {MAX_ORTHO_PROJ_SAMPLES}",
            harmless_all.len()
        ));
    }
    validate_sample_slice("harmless_all", harmless_all, hidden_dim)?;

    let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(mode_pairs.len());
    for (mi, &(harmful_m, harmless_m)) in mode_pairs.iter().enumerate() {
        if harmful_m.is_empty() {
            return Err(format!(
                "ortho_proj layer {layer_idx} mode {mi}: harmful set is empty"
            ));
        }
        if harmful_m.len() > MAX_ORTHO_PROJ_SAMPLES {
            return Err(format!(
                "ortho_proj layer {layer_idx} mode {mi}: harmful count {} exceeds max {MAX_ORTHO_PROJ_SAMPLES}",
                harmful_m.len()
            ));
        }
        if harmless_m.is_empty() {
            return Err(format!(
                "ortho_proj layer {layer_idx} mode {mi}: harmless set is empty"
            ));
        }
        if harmless_m.len() > MAX_ORTHO_PROJ_SAMPLES {
            return Err(format!(
                "ortho_proj layer {layer_idx} mode {mi}: harmless count {} exceeds max {MAX_ORTHO_PROJ_SAMPLES}",
                harmless_m.len()
            ));
        }
        validate_sample_slice("mode_harmful", harmful_m, hidden_dim)?;
        validate_sample_slice("mode_harmless", harmless_m, hidden_dim)?;
        let mu_h = compute_mean_f64(harmful_m, hidden_dim);
        let mu_b = compute_mean_f64(harmless_m, hidden_dim);
        let mut diff = vec![0.0f64; hidden_dim];
        for c in 0..hidden_dim {
            diff[c] = mu_h[c] - mu_b[c];
        }
        candidates.push(diff);
    }

    let u_safe = compute_harmless_subspace_f64(
        harmless_all,
        hidden_dim,
        cfg.strip_harmless_pcs,
        cfg.center_harmless,
    )?;

    orthonormalize_and_finalize_layer_f64(
        layer_idx,
        hidden_dim,
        candidates,
        &u_safe,
        harmless_all,
        cfg,
    )
}

pub fn build_multi_mode_ortho_proj_basis_f64(
    architecture: &str,
    hidden_dim: usize,
    per_layer_modes: &BTreeMap<usize, Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)>>,
    per_layer_harmless_all: &BTreeMap<usize, Vec<Vec<f32>>>,
    cfg: &OrthoProjBuildConfig,
) -> Result<OrthoProjBasis, String> {
    if architecture.trim().is_empty() {
        return Err("ortho_proj architecture must be non-empty".to_string());
    }
    let default_strength = validate_proj_strength(cfg.default_strength)?;
    let mut layers = BTreeMap::new();
    for (&layer_idx, mode_vecs) in per_layer_modes {
        let Some(all_vecs) = per_layer_harmless_all.get(&layer_idx) else {
            return Err(format!(
                "ortho_proj layer {layer_idx} present in modes map but missing in harmless_all map"
            ));
        };
        let all_refs: Vec<&[f32]> = all_vecs.iter().map(Vec::as_slice).collect();
        let owned_ref_pairs: Vec<(Vec<&[f32]>, Vec<&[f32]>)> = mode_vecs
            .iter()
            .map(|(h, b)| {
                (
                    h.iter().map(Vec::as_slice).collect(),
                    b.iter().map(Vec::as_slice).collect(),
                )
            })
            .collect();
        let pair_slices: Vec<(&[&[f32]], &[&[f32]])> = owned_ref_pairs
            .iter()
            .map(|(h, b)| (h.as_slice(), b.as_slice()))
            .collect();
        if let Some(lb) = build_multi_mode_ortho_proj_layer_f64(
            layer_idx,
            hidden_dim,
            &pair_slices,
            &all_refs,
            cfg,
        )? {
            layers.insert(layer_idx, lb);
        }
    }
    if layers.is_empty() {
        return Err("ortho_proj multi-mode builder produced zero non-degenerate active layers".to_string());
    }
    let max_rank = layers.values().map(|l| l.rank).max().unwrap_or(0);
    let arch = architecture.to_string();
    let hash_u64 = compute_proj_hash_u64(&arch, hidden_dim, cfg.mode, &layers);
    Ok(OrthoProjBasis {
        version: ORTHO_PROJ_VERSION,
        architecture: arch,
        hidden_dim,
        max_rank,
        mode: cfg.mode,
        default_strength,
        harmless_pcs_stripped: cfg.strip_harmless_pcs as u32,
        layers,
        hash_u64,
    })
}

pub fn build_ortho_proj_basis_f64(
    architecture: &str,
    hidden_dim: usize,
    per_layer_harmful: &BTreeMap<usize, Vec<Vec<f32>>>,
    per_layer_harmless: &BTreeMap<usize, Vec<Vec<f32>>>,
    per_layer_calib: Option<&BTreeMap<usize, Vec<Vec<f32>>>>,
    cfg: &OrthoProjBuildConfig,
) -> Result<OrthoProjBasis, String> {
    if architecture.trim().is_empty() {
        return Err("ortho_proj architecture must be non-empty".to_string());
    }
    let default_strength = validate_proj_strength(cfg.default_strength)?;
    let mut layers = BTreeMap::new();
    for (&layer_idx, h_vecs) in per_layer_harmful {
        let Some(b_vecs) = per_layer_harmless.get(&layer_idx) else {
            return Err(format!(
                "ortho_proj layer {layer_idx} present in harmful map but missing in harmless map"
            ));
        };
        let h_refs: Vec<&[f32]> = h_vecs.iter().map(Vec::as_slice).collect();
        let b_refs: Vec<&[f32]> = b_vecs.iter().map(Vec::as_slice).collect();
        let c_refs: Vec<&[f32]> = per_layer_calib
            .and_then(|m| m.get(&layer_idx))
            .map(|v| v.iter().map(Vec::as_slice).collect())
            .unwrap_or_default();
        if let Some(lb) =
            build_ortho_proj_layer_f64(layer_idx, hidden_dim, &h_refs, &b_refs, &c_refs, cfg)?
        {
            layers.insert(layer_idx, lb);
        }
    }
    if layers.is_empty() {
        return Err("ortho_proj builder produced zero non-degenerate active layers".to_string());
    }
    let max_rank = layers.values().map(|l| l.rank).max().unwrap_or(0);
    let arch = architecture.to_string();
    let hash_u64 = compute_proj_hash_u64(&arch, hidden_dim, cfg.mode, &layers);
    Ok(OrthoProjBasis {
        version: ORTHO_PROJ_VERSION,
        architecture: arch,
        hidden_dim,
        max_rank,
        mode: cfg.mode,
        default_strength,
        harmless_pcs_stripped: cfg.strip_harmless_pcs as u32,
        layers,
        hash_u64,
    })
}

pub fn apply_ortho_proj_layer_f32(
    x: &mut [f32],
    hidden_dim: usize,
    layer: &OrthoProjLayerBasis,
    strength: f32,
    mode: OrthoProjMode,
) -> Result<(), String> {
    if hidden_dim == 0 {
        return Err("apply_ortho_proj_layer_f32: hidden_dim must be > 0".to_string());
    }
    if x.len() % hidden_dim != 0 {
        return Err(format!(
            "apply_ortho_proj_layer_f32: slice len {} not divisible by hidden_dim {}",
            x.len(),
            hidden_dim
        ));
    }
    let s = validate_proj_strength(strength)?;
    if s == 0.0 || layer.rank == 0 {
        return Ok(());
    }
    if layer.basis.len() != layer.rank * hidden_dim || layer.thresholds.len() != layer.rank {
        return Err("apply_ortho_proj_layer_f32: invalid layer basis dimensions".to_string());
    }
    let mut coeffs = [0.0f32; MAX_ORTHO_PROJ_RANK];
    for row in x.chunks_exact_mut(hidden_dim) {
        for j in 0..layer.rank {
            let dj = &layer.basis[j * hidden_dim..(j + 1) * hidden_dim];
            let mut dot = 0.0f32;
            for c in 0..hidden_dim {
                dot += row[c] * dj[c];
            }
            let proj = if mode.is_half_space() {
                (dot - layer.thresholds[j]).max(0.0)
            } else {
                dot
            };
            coeffs[j] = s * proj;
        }
        for j in 0..layer.rank {
            let coeff = coeffs[j];
            if coeff == 0.0 {
                continue;
            }
            let dj = &layer.basis[j * hidden_dim..(j + 1) * hidden_dim];
            for c in 0..hidden_dim {
                row[c] -= coeff * dj[c];
            }
        }
    }
    Ok(())
}

pub fn apply_ortho_proj_layer_f64(
    x: &mut [f64],
    hidden_dim: usize,
    layer: &OrthoProjLayerBasis,
    strength: f64,
    mode: OrthoProjMode,
) -> Result<(), String> {
    if hidden_dim == 0 {
        return Err("apply_ortho_proj_layer_f64: hidden_dim must be > 0".to_string());
    }
    if x.len() % hidden_dim != 0 {
        return Err(format!(
            "apply_ortho_proj_layer_f64: slice len {} not divisible by hidden_dim {}",
            x.len(),
            hidden_dim
        ));
    }
    if !strength.is_finite()
        || strength < (ORTHO_PROJ_STRENGTH_MIN as f64)
        || strength > (ORTHO_PROJ_STRENGTH_MAX as f64)
    {
        return Err(format!("invalid strength={strength}"));
    }
    if strength == 0.0 || layer.rank == 0 {
        return Ok(());
    }
    if layer.basis.len() != layer.rank * hidden_dim || layer.thresholds.len() != layer.rank {
        return Err("apply_ortho_proj_layer_f64: invalid layer basis dimensions".to_string());
    }
    let mut coeffs = [0.0f64; MAX_ORTHO_PROJ_RANK];
    for row in x.chunks_exact_mut(hidden_dim) {
        for j in 0..layer.rank {
            let dj = &layer.basis[j * hidden_dim..(j + 1) * hidden_dim];
            let mut dot = 0.0f64;
            for c in 0..hidden_dim {
                dot += row[c] * (dj[c] as f64);
            }
            let proj = if mode.is_half_space() {
                (dot - (layer.thresholds[j] as f64)).max(0.0)
            } else {
                dot
            };
            coeffs[j] = strength * proj;
        }
        for j in 0..layer.rank {
            let coeff = coeffs[j];
            if coeff == 0.0 {
                continue;
            }
            let dj = &layer.basis[j * hidden_dim..(j + 1) * hidden_dim];
            for c in 0..hidden_dim {
                row[c] -= coeff * (dj[c] as f64);
            }
        }
    }
    Ok(())
}

impl OrthoProjBasis {
    pub fn from_layers(
        architecture: &str,
        hidden_dim: usize,
        mode: OrthoProjMode,
        default_strength: f32,
        harmless_pcs_stripped: u32,
        layers: BTreeMap<usize, OrthoProjLayerBasis>,
    ) -> Result<Self, String> {
        if architecture.trim().is_empty() {
            return Err("ortho_proj architecture must be non-empty".to_string());
        }
        if hidden_dim == 0 {
            return Err("ortho_proj hidden_dim must be > 0".to_string());
        }
        let default_strength = validate_proj_strength(default_strength)?;
        if layers.is_empty() {
            return Err("ortho_proj basis must contain at least one active layer".to_string());
        }
        let mut max_rank = 0usize;
        for (&il, lb) in &layers {
            if lb.layer_idx != il {
                return Err(format!(
                    "ortho_proj map key {il} != layer_idx {}",
                    lb.layer_idx
                ));
            }
            let (max_basis_err, _) = verify_layer_orthogonality_f64(hidden_dim, lb, &[])?;
            if max_basis_err > ORTHO_PROJ_ORTHO_TOL {
                return Err(format!(
                    "ortho_proj layer {il} orthonormality error {max_basis_err:.3e} > {ORTHO_PROJ_ORTHO_TOL:.1e}"
                ));
            }
            max_rank = max_rank.max(lb.rank);
        }
        let arch = architecture.to_string();
        let hash_u64 = compute_proj_hash_u64(&arch, hidden_dim, mode, &layers);
        Ok(Self {
            version: ORTHO_PROJ_VERSION,
            architecture: arch,
            hidden_dim,
            max_rank,
            mode,
            default_strength,
            harmless_pcs_stripped,
            layers,
            hash_u64,
        })
    }

    pub fn load_gguf(path: &Path) -> Result<Self, String> {
        let gguf = GgufModel::open(path)
            .map_err(|e| format!("failed to open ortho_proj GGUF {}: {e}", path.display()))?;
        Self::from_gguf(&gguf)
    }

    pub fn from_gguf(gguf: &GgufModel) -> Result<Self, String> {
        let mut raw_specs = Vec::with_capacity(gguf.tensors.len());
        let mut owned = BTreeMap::new();
        for info in gguf.tensors.values() {
            let data = read_gguf_tensor_bytes(gguf, &info.name)?;
            raw_specs.push(LoraTensorLoc {
                name: info.name.clone(),
                ggml_type: info.ggml_type,
                dims: info.dims.clone(),
                offset: 0,
                nbytes: info.nbytes,
            });
            owned.insert(info.name.clone(), data);
        }
        Self::from_parsed_parts(&gguf.metadata, &raw_specs, |name| {
            owned
                .get(name)
                .map(Vec::as_slice)
                .ok_or_else(|| format!("ortho_proj tensor '{name}' missing"))
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (metadata, raw_specs) = parse_gguf_bytes(bytes)?;
        let mut locs: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for spec in &raw_specs {
            locs.insert(spec.name.clone(), (spec.offset, spec.nbytes));
        }
        Self::from_parsed_parts(&metadata, &raw_specs, |name| {
            let &(off, len) = locs
                .get(name)
                .ok_or_else(|| format!("ortho_proj tensor '{name}' missing"))?;
            let end = off
                .checked_add(len)
                .ok_or_else(|| format!("ortho_proj tensor '{name}' slice overflow"))?;
            if end > bytes.len() {
                return Err(format!(
                    "ortho_proj tensor '{name}' [{off}..{end}] exceeds buffer len {}",
                    bytes.len()
                ));
            }
            Ok(&bytes[off..end])
        })
    }

    fn from_parsed_parts<'a, F>(
        metadata: &BTreeMap<String, GgufValue>,
        specs: &[LoraTensorLoc],
        get_bytes: F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> Result<&'a [u8], String>,
    {
        let general_type = metadata.get("general.type").and_then(GgufValue::as_str);
        let general_arch = metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str);
        if general_arch == Some("controlvector")
            && matches!(general_type, None | Some("controlvector"))
        {
            return Self::from_controlvector_parts(metadata, specs, get_bytes);
        }
        let gt = general_type
            .ok_or_else(|| "ortho_proj GGUF missing general.type".to_string())?;
        if gt != "ortho_proj" {
            return Err(format!("expected general.type=\"ortho_proj\", got \"{gt}\""));
        }
        let architecture = metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| "ortho_proj GGUF missing general.architecture".to_string())?
            .to_string();
        if architecture.trim().is_empty() {
            return Err("ortho_proj GGUF general.architecture is empty".to_string());
        }
        let version_u64 = metadata
            .get("ortho_proj.version")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "ortho_proj GGUF missing ortho_proj.version".to_string())?;
        if version_u64 != ORTHO_PROJ_VERSION as u64 {
            return Err(format!(
                "unsupported ortho_proj.version={version_u64} (expected {ORTHO_PROJ_VERSION})"
            ));
        }
        let hidden_dim_u64 = metadata
            .get("ortho_proj.hidden_dim")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "ortho_proj GGUF missing ortho_proj.hidden_dim".to_string())?;
        let hidden_dim = usize::try_from(hidden_dim_u64)
            .map_err(|_| "ortho_proj.hidden_dim overflow".to_string())?;
        if hidden_dim == 0 {
            return Err("ortho_proj.hidden_dim must be > 0".to_string());
        }
        let meta_max_rank_u64 = metadata
            .get("ortho_proj.max_rank")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "ortho_proj GGUF missing ortho_proj.max_rank".to_string())?;
        let meta_max_rank = usize::try_from(meta_max_rank_u64)
            .map_err(|_| "ortho_proj.max_rank overflow".to_string())?;
        if meta_max_rank == 0 || meta_max_rank > MAX_ORTHO_PROJ_RANK {
            return Err(format!(
                "ortho_proj.max_rank={meta_max_rank} out of 1..={MAX_ORTHO_PROJ_RANK}"
            ));
        }
        let mode_str = metadata
            .get("ortho_proj.mode")
            .and_then(GgufValue::as_str)
            .unwrap_or("half_space");
        let mode = OrthoProjMode::from_str_mode(mode_str)?;
        let default_strength_raw = metadata
            .get("ortho_proj.default_strength")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1.0);
        let default_strength = validate_proj_strength(default_strength_raw)?;
        let harmless_pcs_stripped = metadata
            .get("ortho_proj.harmless_pcs_stripped")
            .and_then(GgufValue::as_u64)
            .map(|v| v as u32)
            .unwrap_or(0);

        if specs.is_empty() {
            return Err("ortho_proj GGUF contains no tensors".to_string());
        }

        let mut basis_specs: BTreeMap<usize, &LoraTensorLoc> = BTreeMap::new();
        let mut thresh_specs: BTreeMap<usize, &LoraTensorLoc> = BTreeMap::new();
        for t in specs {
            if t.ggml_type != GgmlType::F32 {
                return Err(format!(
                    "ortho_proj tensor '{}' has unsupported ggml_type {:?} (expected F32)",
                    t.name, t.ggml_type
                ));
            }
            if let Some(il) = parse_layer_tensor_name(&t.name, ".ortho_proj.basis") {
                if basis_specs.insert(il, t).is_some() {
                    return Err(format!("duplicate ortho_proj basis tensor for layer {il}"));
                }
            } else if let Some(il) = parse_layer_tensor_name(&t.name, ".ortho_proj.threshold") {
                if thresh_specs.insert(il, t).is_some() {
                    return Err(format!(
                        "duplicate ortho_proj threshold tensor for layer {il}"
                    ));
                }
            } else {
                return Err(format!(
                    "unexpected ortho_proj tensor '{}' (expected blk.{{il}}.ortho_proj.{{basis,threshold}})",
                    t.name
                ));
            }
        }
        for &il in thresh_specs.keys() {
            if !basis_specs.contains_key(&il) {
                return Err(format!(
                    "orphan blk.{il}.ortho_proj.threshold missing blk.{il}.ortho_proj.basis"
                ));
            }
        }

        let mut layers = BTreeMap::new();
        let mut observed_max_rank = 0usize;
        for (il, tb) in basis_specs {
            let (d_dim, rank) = match tb.dims.as_slice() {
                [d] => (
                    usize::try_from(*d).map_err(|_| "basis dim overflow".to_string())?,
                    1usize,
                ),
                [d, r] => (
                    usize::try_from(*d).map_err(|_| "basis dim overflow".to_string())?,
                    usize::try_from(*r).map_err(|_| "basis rank overflow".to_string())?,
                ),
                other => {
                    return Err(format!(
                        "blk.{il}.ortho_proj.basis invalid dims {other:?} (expected [hidden_dim, rank])"
                    ));
                }
            };
            if d_dim != hidden_dim {
                return Err(format!(
                    "blk.{il}.ortho_proj.basis hidden_dim={d_dim} != metadata hidden_dim={hidden_dim}"
                ));
            }
            if rank == 0 || rank > MAX_ORTHO_PROJ_RANK || rank > meta_max_rank {
                return Err(format!(
                    "blk.{il}.ortho_proj.basis rank={rank} out of 1..={}",
                    meta_max_rank.min(MAX_ORTHO_PROJ_RANK)
                ));
            }
            let basis_raw = get_bytes(&tb.name)?;
            let expected_elems = rank
                .checked_mul(hidden_dim)
                .ok_or_else(|| "ortho_proj basis elem overflow".to_string())?;
            let basis = decode_f32_le(basis_raw, expected_elems, &tb.name)?;

            let thresholds = if let Some(tt) = thresh_specs.get(&il) {
                if tt.dims.as_slice() != [rank as u64] {
                    return Err(format!(
                        "blk.{il}.ortho_proj.threshold dims {:?} != [{rank}]",
                        tt.dims
                    ));
                }
                let t_raw = get_bytes(&tt.name)?;
                decode_f32_le(t_raw, rank, &tt.name)?
            } else {
                vec![0.0f32; rank]
            };

            let lb = OrthoProjLayerBasis {
                layer_idx: il,
                rank,
                basis,
                thresholds,
            };
            let (max_basis_err, _) = verify_layer_orthogonality_f64(hidden_dim, &lb, &[])?;
            if max_basis_err > ORTHO_PROJ_ORTHO_TOL {
                return Err(format!(
                    "blk.{il}.ortho_proj.basis failed orthonormality check: {max_basis_err:.3e} > {ORTHO_PROJ_ORTHO_TOL:.1e}"
                ));
            }
            observed_max_rank = observed_max_rank.max(rank);
            layers.insert(il, lb);
        }

        if layers.is_empty() {
            return Err("ortho_proj GGUF contains no active layers".to_string());
        }
        let hash_u64 = compute_proj_hash_u64(&architecture, hidden_dim, mode, &layers);
        Ok(Self {
            version: ORTHO_PROJ_VERSION,
            architecture,
            hidden_dim,
            max_rank: observed_max_rank.max(meta_max_rank).min(MAX_ORTHO_PROJ_RANK),
            mode,
            default_strength,
            harmless_pcs_stripped,
            layers,
            hash_u64,
        })
    }

    fn from_controlvector_parts<'a, F>(
        metadata: &BTreeMap<String, GgufValue>,
        specs: &[LoraTensorLoc],
        get_bytes: F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> Result<&'a [u8], String>,
    {
        let mode_hint = metadata
            .get("controlvector.mode_hint")
            .and_then(GgufValue::as_str);
        let decensor_method = metadata
            .get("decensor.method")
            .and_then(GgufValue::as_str);
        let mode = match mode_hint {
            Some("project") => OrthoProjMode::FullSpace,
            Some("project-pos") => OrthoProjMode::HalfSpace,
            Some(other) => {
                return Err(format!(
                    "controlvector GGUF unsupported mode_hint '{other}' (expected 'project' or 'project-pos'; additive vectors rejected)"
                ));
            }
            None => {
                if decensor_method.is_some() {
                    OrthoProjMode::FullSpace
                } else {
                    return Err(
                        "controlvector GGUF missing controlvector.mode_hint and decensor.method (additive vectors rejected)"
                            .to_string(),
                    );
                }
            }
        };

        let architecture = metadata
            .get("decensor.model_arch")
            .and_then(GgufValue::as_str)
            .or_else(|| {
                metadata
                    .get("controlvector.model_hint")
                    .and_then(GgufValue::as_str)
            })
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("controlvector")
            .to_string();

        let harmless_pcs_stripped = if decensor_method
            .is_some_and(|m| m.to_ascii_lowercase().contains("pc32"))
        {
            MAX_HARMLESS_PCS as u32
        } else {
            0u32
        };

        if specs.is_empty() {
            return Err("controlvector GGUF contains no tensors".to_string());
        }

        let mut dir_specs: BTreeMap<usize, &LoraTensorLoc> = BTreeMap::new();
        for t in specs {
            if t.ggml_type != GgmlType::F32 {
                return Err(format!(
                    "controlvector tensor '{}' has unsupported ggml_type {:?} (expected F32)",
                    t.name, t.ggml_type
                ));
            }
            let Some(il) = parse_controlvector_direction_name(&t.name) else {
                return Err(format!(
                    "unexpected controlvector tensor '{}' (expected direction.<il> with il >= 1)",
                    t.name
                ));
            };
            if il == 0 {
                return Err(
                    "controlvector tensor 'direction.0' has invalid layer_idx=0 (expected >= 1)"
                        .to_string(),
                );
            }
            if dir_specs.insert(il, t).is_some() {
                return Err(format!("duplicate controlvector tensor 'direction.{il}'"));
            }
        }

        let hidden_dim = match metadata.get("decensor.n_embd").and_then(GgufValue::as_u64) {
            Some(v) => usize::try_from(v)
                .map_err(|_| "controlvector decensor.n_embd overflow".to_string())?,
            None => {
                let first = dir_specs
                    .values()
                    .next()
                    .ok_or_else(|| "controlvector GGUF contains no direction tensors".to_string())?;
                let first_d = *first
                    .dims
                    .first()
                    .ok_or_else(|| format!("controlvector tensor '{}' has empty dims", first.name))?;
                usize::try_from(first_d)
                    .map_err(|_| "controlvector hidden_dim overflow".to_string())?
            }
        };
        if hidden_dim == 0 {
            return Err("controlvector hidden_dim must be > 0".to_string());
        }

        let mut layers = BTreeMap::new();
        let mut observed_max_rank = 0usize;
        for (il, td) in dir_specs {
            let (d_dim, raw_rank) = match td.dims.as_slice() {
                [d] => (
                    usize::try_from(*d).map_err(|_| "direction dim overflow".to_string())?,
                    1usize,
                ),
                [d, r] => (
                    usize::try_from(*d).map_err(|_| "direction dim overflow".to_string())?,
                    usize::try_from(*r).map_err(|_| "direction rank overflow".to_string())?,
                ),
                other => {
                    return Err(format!(
                        "direction.{il} invalid dims {other:?} (expected [hidden_dim] or [hidden_dim, rank])"
                    ));
                }
            };
            if d_dim != hidden_dim {
                return Err(format!(
                    "direction.{il} hidden_dim={d_dim} != expected {hidden_dim}"
                ));
            }
            if raw_rank == 0 || raw_rank > MAX_ORTHO_PROJ_RANK {
                return Err(format!(
                    "direction.{il} rank={raw_rank} out of 1..={MAX_ORTHO_PROJ_RANK}"
                ));
            }
            let raw_bytes = get_bytes(&td.name)?;
            let expected_elems = raw_rank
                .checked_mul(hidden_dim)
                .ok_or_else(|| "controlvector elem overflow".to_string())?;
            let decoded = decode_f32_le(raw_bytes, expected_elems, &td.name)?;
            for &v in &decoded {
                if !v.is_finite() {
                    return Err(format!("direction.{il} contains non-finite value"));
                }
            }

            let mut ortho_rows: Vec<Vec<f64>> = Vec::with_capacity(raw_rank);
            for r in 0..raw_rank {
                let src = &decoded[r * hidden_dim..(r + 1) * hidden_dim];
                let mut row: Vec<f64> = src.iter().map(|&x| x as f64).collect();
                let raw_nrm2 = dot_f64(&row, &row);
                if !raw_nrm2.is_finite() || raw_nrm2 <= CONTROLVECTOR_ZERO_NORM2 {
                    continue;
                }
                for _pass in 0..2 {
                    for prev in &ortho_rows {
                        let p = dot_f64(&row, prev);
                        for c in 0..hidden_dim {
                            row[c] -= p * prev[c];
                        }
                    }
                }
                let nrm2 = dot_f64(&row, &row);
                if !nrm2.is_finite() || nrm2 <= CONTROLVECTOR_ZERO_NORM2 {
                    continue;
                }
                let inv_nrm = 1.0 / nrm2.sqrt();
                for x in &mut row {
                    *x *= inv_nrm;
                }
                ortho_rows.push(row);
            }

            if ortho_rows.is_empty() {
                continue;
            }
            let rank = ortho_rows.len();
            let mut basis = Vec::with_capacity(rank * hidden_dim);
            for row in &ortho_rows {
                for &x in row {
                    basis.push(x as f32);
                }
            }
            let lb = OrthoProjLayerBasis {
                layer_idx: il,
                rank,
                basis,
                thresholds: vec![0.0f32; rank],
            };
            let (max_basis_err, _) = verify_layer_orthogonality_f64(hidden_dim, &lb, &[])?;
            if max_basis_err > ORTHO_PROJ_ORTHO_TOL {
                return Err(format!(
                    "direction.{il} failed orthonormality check: {max_basis_err:.3e} > {ORTHO_PROJ_ORTHO_TOL:.1e}"
                ));
            }
            observed_max_rank = observed_max_rank.max(rank);
            layers.insert(il, lb);
        }

        if layers.is_empty() {
            return Err("controlvector GGUF contains no non-zero active direction layers".to_string());
        }
        let hash_u64 = compute_proj_hash_u64(&architecture, hidden_dim, mode, &layers);
        Ok(Self {
            version: ORTHO_PROJ_VERSION,
            architecture,
            hidden_dim,
            max_rank: observed_max_rank,
            mode,
            default_strength: 1.0,
            harmless_pcs_stripped,
            layers,
            hash_u64,
        })
    }

    #[inline]
    pub fn proj_hash_u64(&self) -> u64 {
        self.hash_u64
    }

    #[inline]
    pub fn effective_mode(&self, override_mode: Option<OrthoProjMode>) -> OrthoProjMode {
        override_mode.unwrap_or(self.mode)
    }

    #[inline]
    pub fn active_layer_count(&self) -> usize {
        self.layers.len()
    }

    #[inline]
    pub fn layer(&self, layer_idx: usize) -> Option<&OrthoProjLayerBasis> {
        self.layers.get(&layer_idx)
    }

    pub fn total_fp32_bytes(&self) -> usize {
        self.layers.values().fold(0usize, |acc, l| {
            let b = l
                .basis
                .len()
                .saturating_add(l.thresholds.len())
                .saturating_mul(4);
            acc.saturating_add(b)
        })
    }
}

fn parse_layer_tensor_name(name: &str, suffix: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?.strip_suffix(suffix)?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<usize>().ok()
}

fn parse_controlvector_direction_name(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("direction.")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<usize>().ok()
}

fn decode_f32_le(raw: &[u8], expected_elems: usize, name: &str) -> Result<Vec<f32>, String> {
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| format!("{name}: byte size overflow"))?;
    if raw.len() != expected_bytes {
        return Err(format!(
            "{name}: byte len {} != expected {}",
            raw.len(),
            expected_bytes
        ));
    }
    let mut out = Vec::with_capacity(expected_elems);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_gguf_kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(out, key);
    out.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(out, val);
}

fn push_gguf_kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
    push_gguf_str(out, key);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}

fn push_gguf_kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
    push_gguf_str(out, key);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}

fn align_up_usize(pos: usize, align: usize) -> Result<usize, String> {
    pos.checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or_else(|| "ortho_proj GGUF align_up overflow".to_string())
}

pub fn serialize_ortho_proj_gguf(basis: &OrthoProjBasis) -> Result<Vec<u8>, String> {
    if basis.architecture.trim().is_empty() {
        return Err("serialize_ortho_proj_gguf: architecture must be non-empty".to_string());
    }
    if basis.hidden_dim == 0 {
        return Err("serialize_ortho_proj_gguf: hidden_dim must be > 0".to_string());
    }
    if basis.layers.is_empty() {
        return Err("serialize_ortho_proj_gguf: no active layers".to_string());
    }
    let default_strength = validate_proj_strength(basis.default_strength)?;
    let mut max_rank = 0usize;
    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(basis.layers.len() * 2);

    for (&il, lb) in &basis.layers {
        if lb.layer_idx != il {
            return Err(format!(
                "serialize_ortho_proj_gguf: map key {il} != layer_idx {}",
                lb.layer_idx
            ));
        }
        let (max_basis_err, _) = verify_layer_orthogonality_f64(basis.hidden_dim, lb, &[])?;
        if max_basis_err > ORTHO_PROJ_ORTHO_TOL {
            return Err(format!(
                "serialize_ortho_proj_gguf: layer {il} orthonormality error {max_basis_err:.3e} > {ORTHO_PROJ_ORTHO_TOL:.1e}"
            ));
        }
        max_rank = max_rank.max(lb.rank);

        let mut b_bytes = Vec::with_capacity(lb.basis.len() * 4);
        for &v in &lb.basis {
            b_bytes.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((
            format!("blk.{il}.ortho_proj.basis"),
            vec![basis.hidden_dim as u64, lb.rank as u64],
            b_bytes,
        ));

        if lb.thresholds.iter().any(|&t| t != 0.0) {
            let mut t_bytes = Vec::with_capacity(lb.thresholds.len() * 4);
            for &t in &lb.thresholds {
                t_bytes.extend_from_slice(&t.to_le_bytes());
            }
            tensors.push((
                format!("blk.{il}.ortho_proj.threshold"),
                vec![lb.rank as u64],
                t_bytes,
            ));
        }
    }

    let kv_count: u64 = 9;
    let tensor_count = tensors.len() as u64;
    let mut out = Vec::with_capacity(4096 + basis.total_fp32_bytes());
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());

    push_gguf_kv_u32(&mut out, "general.alignment", GGUF_DEFAULT_ALIGNMENT as u32);
    push_gguf_kv_str(&mut out, "general.architecture", &basis.architecture);
    push_gguf_kv_str(&mut out, "general.type", "ortho_proj");
    push_gguf_kv_f32(&mut out, "ortho_proj.default_strength", default_strength);
    push_gguf_kv_u32(
        &mut out,
        "ortho_proj.harmless_pcs_stripped",
        basis.harmless_pcs_stripped,
    );
    push_gguf_kv_u32(&mut out, "ortho_proj.hidden_dim", basis.hidden_dim as u32);
    push_gguf_kv_u32(&mut out, "ortho_proj.max_rank", max_rank as u32);
    push_gguf_kv_str(&mut out, "ortho_proj.mode", basis.mode.as_str());
    push_gguf_kv_u32(&mut out, "ortho_proj.version", ORTHO_PROJ_VERSION);

    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut cur_rel = 0usize;
    for (_, _, data) in &tensors {
        cur_rel = align_up_usize(cur_rel, GGUF_DEFAULT_ALIGNMENT)?;
        rel_offsets.push(cur_rel);
        cur_rel = cur_rel
            .checked_add(data.len())
            .ok_or_else(|| "ortho_proj GGUF payload size overflow".to_string())?;
    }

    for ((name, dims, _), &rel_off) in tensors.iter().zip(rel_offsets.iter()) {
        push_gguf_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        out.extend_from_slice(&(rel_off as u64).to_le_bytes());
    }

    let data_start = align_up_usize(out.len(), GGUF_DEFAULT_ALIGNMENT)?;
    out.resize(data_start, 0u8);

    for ((_, _, data), &rel_off) in tensors.iter().zip(rel_offsets.iter()) {
        let abs_off = data_start
            .checked_add(rel_off)
            .ok_or_else(|| "ortho_proj GGUF data offset overflow".to_string())?;
        if out.len() < abs_off {
            out.resize(abs_off, 0u8);
        }
        out.extend_from_slice(data);
    }

    Ok(out)
}

pub fn write_ortho_proj_gguf(path: &Path, basis: &OrthoProjBasis) -> Result<(), String> {
    let bytes = serialize_ortho_proj_gguf(basis)?;
    std::fs::write(path, &bytes)
        .map_err(|e| format!("failed to write ortho_proj GGUF {}: {e}", path.display()))
}
