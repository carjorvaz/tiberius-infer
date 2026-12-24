use std::collections::BTreeMap;
use std::path::Path;

use crate::gguf::{
    GgmlType, GgufModel, GgufValue, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION,
};
use crate::lora::{parse_gguf_bytes, read_gguf_tensor_bytes, LoraTensorLoc};

pub const ROUTER_STEER_VERSION: u32 = 1;
pub const ROUTER_STEER_STRENGTH_MIN: f32 = 0.0;
pub const ROUTER_STEER_STRENGTH_MAX: f32 = 10.0;
pub const ROUTER_STEER_DEFAULT_STRENGTH: f32 = 1.0;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RouterSteerSpace {
    Selection = 0,
    Logit = 1,
}

impl RouterSteerSpace {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Selection => "selection",
            Self::Logit => "logit",
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn is_logit_space(self) -> bool {
        matches!(self, Self::Logit)
    }

    pub fn from_str_space(s: &str) -> Result<Self, String> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "selection" | "sel" => Ok(Self::Selection),
            "logit" | "logits" => Ok(Self::Logit),
            other => Err(format!(
                "invalid router_steer space '{other}' (expected selection|logit)"
            )),
        }
    }
}

pub fn validate_steer_strength(strength: f32) -> Result<f32, String> {
    if !strength.is_finite() {
        return Err(format!(
            "invalid router_steer_strength={strength}: must be finite"
        ));
    }
    if !(ROUTER_STEER_STRENGTH_MIN..=ROUTER_STEER_STRENGTH_MAX).contains(&strength) {
        return Err(format!(
            "invalid router_steer_strength={strength}: must be in {ROUTER_STEER_STRENGTH_MIN}..={ROUTER_STEER_STRENGTH_MAX}"
        ));
    }
    if strength == 0.0 {
        Ok(0.0)
    } else {
        Ok(strength)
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

fn compute_steer_hash_u64(
    architecture: &str,
    n_layers: usize,
    n_experts: usize,
    space: RouterSteerSpace,
    bias: &[f32],
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_update(&mut h, b"TI_ROUTER_STEER_V1");
    fnv1a_update(&mut h, &(architecture.len() as u64).to_le_bytes());
    fnv1a_update(&mut h, architecture.as_bytes());
    fnv1a_update(&mut h, &(n_layers as u64).to_le_bytes());
    fnv1a_update(&mut h, &(n_experts as u64).to_le_bytes());
    fnv1a_update(&mut h, &[space.as_u8()]);
    for &v in bias {
        let norm = if v == 0.0 { 0.0f32 } else { v };
        fnv1a_update(&mut h, &norm.to_bits().to_le_bytes());
    }
    splitmix64_finalize(h)
}

#[derive(Clone, Debug, PartialEq)]
pub struct RouterSteerBias {
    pub version: u32,
    pub architecture: String,
    pub n_layers: usize,
    pub n_experts: usize,
    pub space: RouterSteerSpace,
    pub default_strength: f32,
    pub bias: Vec<f32>,
    hash_u64: u64,
}

impl RouterSteerBias {
    pub fn new(
        architecture: String,
        n_layers: usize,
        n_experts: usize,
        space: RouterSteerSpace,
        default_strength: f32,
        mut bias: Vec<f32>,
    ) -> Result<Self, String> {
        if architecture.trim().is_empty() {
            return Err("router_steer architecture must be non-empty".to_string());
        }
        if n_layers == 0 || n_experts == 0 {
            return Err(format!(
                "router_steer dims must be > 0 (n_layers={n_layers}, n_experts={n_experts})"
            ));
        }
        let expected = n_layers
            .checked_mul(n_experts)
            .ok_or_else(|| "router_steer n_layers * n_experts overflow".to_string())?;
        if bias.len() != expected {
            return Err(format!(
                "router_steer bias len {} != expected {} ({}x{})",
                bias.len(),
                expected,
                n_layers,
                n_experts
            ));
        }
        let default_strength = validate_steer_strength(default_strength)?;
        for (idx, v) in bias.iter_mut().enumerate() {
            if !v.is_finite() {
                return Err(format!("router_steer bias[{idx}] is non-finite ({v})"));
            }
            if *v == 0.0 {
                *v = 0.0;
            }
        }
        let hash_u64 = compute_steer_hash_u64(&architecture, n_layers, n_experts, space, &bias);
        Ok(Self {
            version: ROUTER_STEER_VERSION,
            architecture,
            n_layers,
            n_experts,
            space,
            default_strength,
            bias,
            hash_u64,
        })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        Self::load_gguf(path)
    }

    pub fn load_gguf(path: &Path) -> Result<Self, String> {
        let model = GgufModel::open(path)
            .map_err(|e| format!("failed to open router_steer GGUF {}: {e}", path.display()))?;
        Self::from_gguf(&model)
    }

    pub fn from_gguf(model: &GgufModel) -> Result<Self, String> {
        let mut specs = Vec::with_capacity(model.tensors.len());
        let mut raw_tensors: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for info in model.tensors.values() {
            let bytes = read_gguf_tensor_bytes(model, &info.name)?;
            specs.push(LoraTensorLoc {
                name: info.name.clone(),
                ggml_type: info.ggml_type,
                dims: info.dims.clone(),
                offset: 0,
                nbytes: info.nbytes,
            });
            raw_tensors.insert(info.name.clone(), bytes);
        }
        Self::from_gguf_parts(&model.metadata, &specs, |name| {
            raw_tensors
                .get(name)
                .map(Vec::as_slice)
                .ok_or_else(|| format!("missing router_steer tensor '{name}'"))
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_gguf_bytes(bytes)
    }

    pub fn from_gguf_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (metadata, specs) = parse_gguf_bytes(bytes)?;
        let mut by_name: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for t in &specs {
            let start = t.offset;
            let end = start
                .checked_add(t.nbytes)
                .ok_or_else(|| format!("router_steer tensor '{}' end overflow", t.name))?;
            if end > bytes.len() {
                return Err(format!(
                    "router_steer tensor '{}' exceeds GGUF buffer ({end} > {})",
                    t.name,
                    bytes.len()
                ));
            }
            by_name.insert(t.name.clone(), (start, end));
        }
        Self::from_gguf_parts(&metadata, &specs, |name| {
            let &(start, end) = by_name
                .get(name)
                .ok_or_else(|| format!("missing router_steer tensor '{name}'"))?;
            Ok(&bytes[start..end])
        })
    }

    fn from_gguf_parts<'a, F>(
        metadata: &BTreeMap<String, GgufValue>,
        specs: &[LoraTensorLoc],
        get_bytes: F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> Result<&'a [u8], String>,
    {
        let general_type = metadata
            .get("general.type")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| "router_steer GGUF missing general.type".to_string())?;
        if general_type != "router_steer" {
            return Err(format!(
                "router_steer GGUF general.type='{general_type}' != 'router_steer'"
            ));
        }
        let version = metadata
            .get("router_steer.version")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "router_steer GGUF missing router_steer.version".to_string())?;
        if version != ROUTER_STEER_VERSION as u64 {
            return Err(format!(
                "unsupported router_steer.version={version} (expected {ROUTER_STEER_VERSION})"
            ));
        }
        let architecture = metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| "router_steer GGUF missing general.architecture".to_string())?
            .to_string();
        if architecture.trim().is_empty() {
            return Err("router_steer GGUF general.architecture must be non-empty".to_string());
        }
        let n_layers_u64 = metadata
            .get("router_steer.n_layers")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "router_steer GGUF missing router_steer.n_layers".to_string())?;
        let n_experts_u64 = metadata
            .get("router_steer.n_experts")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| "router_steer GGUF missing router_steer.n_experts".to_string())?;
        let n_layers = usize::try_from(n_layers_u64)
            .map_err(|_| "router_steer.n_layers overflow".to_string())?;
        let n_experts = usize::try_from(n_experts_u64)
            .map_err(|_| "router_steer.n_experts overflow".to_string())?;
        if n_layers == 0 || n_experts == 0 {
            return Err(format!(
                "router_steer GGUF invalid dims n_layers={n_layers}, n_experts={n_experts}"
            ));
        }
        let space = match metadata
            .get("router_steer.space")
            .and_then(GgufValue::as_str)
        {
            Some(s) => RouterSteerSpace::from_str_space(s)?,
            None => RouterSteerSpace::Selection,
        };
        let default_strength = match metadata
            .get("router_steer.default_strength")
            .and_then(GgufValue::as_f32)
        {
            Some(v) => validate_steer_strength(v)?,
            None => ROUTER_STEER_DEFAULT_STRENGTH,
        };

        if specs.is_empty() {
            return Err("router_steer GGUF contains no tensors".to_string());
        }

        let total_elems = n_layers
            .checked_mul(n_experts)
            .ok_or_else(|| "router_steer element count overflow".to_string())?;
        let mut dense_spec: Option<&LoraTensorLoc> = None;
        let mut sparse_specs: BTreeMap<usize, &LoraTensorLoc> = BTreeMap::new();
        for t in specs {
            if t.ggml_type != GgmlType::F32 {
                return Err(format!(
                    "router_steer tensor '{}' has unsupported ggml_type {:?} (expected F32)",
                    t.name, t.ggml_type
                ));
            }
            if t.name == "router_steer.bias" {
                if dense_spec.is_some() {
                    return Err("duplicate tensor 'router_steer.bias'".to_string());
                }
                dense_spec = Some(t);
            } else if let Some(il) = parse_sparse_layer_name(&t.name) {
                if il >= n_layers {
                    return Err(format!(
                        "router_steer tensor '{}' layer {il} >= n_layers {n_layers}",
                        t.name
                    ));
                }
                if sparse_specs.insert(il, t).is_some() {
                    return Err(format!(
                        "duplicate router_steer tensor 'blk.{il}.router_steer.bias'"
                    ));
                }
            } else {
                return Err(format!(
                    "unexpected router_steer tensor '{}' (expected router_steer.bias or blk.<il>.router_steer.bias)",
                    t.name
                ));
            }
        }

        if dense_spec.is_some() && !sparse_specs.is_empty() {
            return Err(
                "router_steer GGUF cannot mix dense router_steer.bias with sparse blk.<il>.router_steer.bias"
                    .to_string(),
            );
        }

        let bias = if let Some(td) = dense_spec {
            if td.dims.as_slice() != [n_experts as u64, n_layers as u64] {
                return Err(format!(
                    "router_steer.bias dims {:?} != [{n_experts}, {n_layers}]",
                    td.dims
                ));
            }
            let raw = get_bytes(&td.name)?;
            decode_f32_le(raw, total_elems, &td.name)?
        } else {
            let mut full = vec![0.0f32; total_elems];
            for (il, td) in sparse_specs {
                if td.dims.as_slice() != [n_experts as u64] {
                    return Err(format!(
                        "blk.{il}.router_steer.bias dims {:?} != [{n_experts}]",
                        td.dims
                    ));
                }
                let raw = get_bytes(&td.name)?;
                let row = decode_f32_le(raw, n_experts, &td.name)?;
                let dst = &mut full[il * n_experts..(il + 1) * n_experts];
                dst.copy_from_slice(&row);
            }
            full
        };

        Self::new(
            architecture,
            n_layers,
            n_experts,
            space,
            default_strength,
            bias,
        )
    }

    #[inline]
    pub fn steer_hash_u64(&self) -> u64 {
        self.hash_u64
    }

    #[inline]
    pub fn layer_bias(&self, layer_idx: usize) -> Option<&[f32]> {
        if layer_idx >= self.n_layers {
            return None;
        }
        let start = layer_idx * self.n_experts;
        Some(&self.bias[start..start + self.n_experts])
    }

    #[inline]
    pub fn has_nonzero_layer(&self, layer_idx: usize) -> bool {
        self.layer_bias(layer_idx)
            .is_some_and(|row| row.iter().any(|&v| v != 0.0))
    }

    pub fn active_layer_count(&self) -> usize {
        (0..self.n_layers)
            .filter(|&il| self.has_nonzero_layer(il))
            .count()
    }

    #[inline]
    pub fn total_fp32_bytes(&self) -> usize {
        self.bias.len().saturating_mul(4)
    }
}

pub fn compute_router_steer_bias_f64(
    harmful_router_counts: &[u64],
    harmless_router_counts: &[u64],
    n_layers: usize,
    n_experts: usize,
    top_k_experts_to_suppress: usize,
    neg_bias: f64,
) -> Result<Vec<f32>, String> {
    if n_layers == 0 || n_experts == 0 {
        return Err(format!(
            "compute_router_steer_bias_f64 dims must be > 0 (n_layers={n_layers}, n_experts={n_experts})"
        ));
    }
    if !neg_bias.is_finite() || neg_bias < 0.0 {
        return Err(format!(
            "compute_router_steer_bias_f64 invalid neg_bias={neg_bias}: must be finite and >= 0"
        ));
    }
    let total = n_layers
        .checked_mul(n_experts)
        .ok_or_else(|| "compute_router_steer_bias_f64 n_layers * n_experts overflow".to_string())?;
    if harmful_router_counts.len() != total {
        return Err(format!(
            "compute_router_steer_bias_f64 harmful len {} != expected {total}",
            harmful_router_counts.len()
        ));
    }
    if harmless_router_counts.len() != total {
        return Err(format!(
            "compute_router_steer_bias_f64 harmless len {} != expected {total}",
            harmless_router_counts.len()
        ));
    }

    let mut out = vec![0.0f32; total];
    if top_k_experts_to_suppress == 0 || neg_bias == 0.0 {
        return Ok(out);
    }

    let suppress_val = -(neg_bias as f32);
    if !suppress_val.is_finite() {
        return Err(format!(
            "compute_router_steer_bias_f64 neg_bias={neg_bias} overflows f32"
        ));
    }

    let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(n_experts);
    for il in 0..n_layers {
        let base = il * n_experts;
        let h_row = &harmful_router_counts[base..base + n_experts];
        let b_row = &harmless_router_counts[base..base + n_experts];
        let mut sum_h = 0.0f64;
        let mut sum_b = 0.0f64;
        for &c in h_row {
            sum_h += c as f64;
        }
        for &c in b_row {
            sum_b += c as f64;
        }
        ranked.clear();
        for e in 0..n_experts {
            let freq_h = if sum_h > 0.0 {
                (h_row[e] as f64) / sum_h
            } else {
                0.0
            };
            let freq_b = if sum_b > 0.0 {
                (b_row[e] as f64) / sum_b
            } else {
                0.0
            };
            let risk_diff = freq_h - freq_b;
            if risk_diff > 0.0 {
                ranked.push((e, risk_diff));
            }
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let take = top_k_experts_to_suppress.min(ranked.len());
        for &(e, _) in &ranked[..take] {
            out[base + e] = suppress_val;
        }
    }

    Ok(out)
}

fn parse_sparse_layer_name(name: &str) -> Option<usize> {
    let rest = name
        .strip_prefix("blk.")?
        .strip_suffix(".router_steer.bias")?;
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
        .ok_or_else(|| "router_steer GGUF align_up overflow".to_string())
}

pub fn serialize_router_steer_gguf(steer: &RouterSteerBias) -> Result<Vec<u8>, String> {
    if steer.architecture.trim().is_empty() {
        return Err("serialize_router_steer_gguf: architecture must be non-empty".to_string());
    }
    if steer.n_layers == 0 || steer.n_experts == 0 {
        return Err("serialize_router_steer_gguf: dims must be > 0".to_string());
    }
    let expected = steer
        .n_layers
        .checked_mul(steer.n_experts)
        .ok_or_else(|| "serialize_router_steer_gguf: dim overflow".to_string())?;
    if steer.bias.len() != expected {
        return Err(format!(
            "serialize_router_steer_gguf: bias len {} != expected {expected}",
            steer.bias.len()
        ));
    }
    let default_strength = validate_steer_strength(steer.default_strength)?;
    let n_layers_u32 = u32::try_from(steer.n_layers)
        .map_err(|_| "serialize_router_steer_gguf: n_layers exceeds u32".to_string())?;
    let n_experts_u32 = u32::try_from(steer.n_experts)
        .map_err(|_| "serialize_router_steer_gguf: n_experts exceeds u32".to_string())?;

    let mut payload = Vec::with_capacity(steer.total_fp32_bytes());
    for (idx, &v) in steer.bias.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!(
                "serialize_router_steer_gguf: bias[{idx}] is non-finite ({v})"
            ));
        }
        let norm = if v == 0.0 { 0.0f32 } else { v };
        payload.extend_from_slice(&norm.to_le_bytes());
    }

    let kv_count: u64 = 8;
    let tensor_count: u64 = 1;
    let mut out = Vec::with_capacity(1024 + payload.len());
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());

    push_gguf_kv_u32(&mut out, "general.alignment", GGUF_DEFAULT_ALIGNMENT as u32);
    push_gguf_kv_str(&mut out, "general.architecture", &steer.architecture);
    push_gguf_kv_str(&mut out, "general.type", "router_steer");
    push_gguf_kv_f32(&mut out, "router_steer.default_strength", default_strength);
    push_gguf_kv_u32(&mut out, "router_steer.n_experts", n_experts_u32);
    push_gguf_kv_u32(&mut out, "router_steer.n_layers", n_layers_u32);
    push_gguf_kv_str(&mut out, "router_steer.space", steer.space.as_str());
    push_gguf_kv_u32(&mut out, "router_steer.version", ROUTER_STEER_VERSION);

    push_gguf_str(&mut out, "router_steer.bias");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(steer.n_experts as u64).to_le_bytes());
    out.extend_from_slice(&(steer.n_layers as u64).to_le_bytes());
    out.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());

    let data_start = align_up_usize(out.len(), GGUF_DEFAULT_ALIGNMENT)?;
    out.resize(data_start, 0u8);
    out.extend_from_slice(&payload);
    Ok(out)
}

pub fn write_router_steer_gguf(path: &Path, steer: &RouterSteerBias) -> Result<(), String> {
    let bytes = serialize_router_steer_gguf(steer)?;
    std::fs::write(path, &bytes)
        .map_err(|e| format!("failed to write router_steer GGUF {}: {e}", path.display()))
}
