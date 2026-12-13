use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use ti_format::json::{parse_json, JVal};
use ti_format::safetensors::{resolve_shard_path, SafetensorsDtype, SafetensorsModel};
use ti_moe::profile::decode_profile_counts_any_len;

use crate::config::{
    glm53_744b_full_indexer_mask, glm53_flash_kda_mask, Glm53Arch, Glm53Config,
    Glm53WeightFormat, GLM53_744B_ROPE_THETA, GLM53_DEFAULT_LN_EPS, GLM53_DEFAULT_RMS_EPS,
    GLM53_DEFAULT_ROUTED_SCALE, GLM53_FLASH_HC_EPS, GLM53_FLASH_HC_MULT,
    GLM53_FLASH_HC_SINKHORN_ITERS, GLM53_FLASH_KDA_GATE_LOWER_BOUND, GLM53_FLASH_SWIGLU_LIMIT,
};
use crate::exl3_math::decode_safetensors_vec_f32;

pub const TRELLIS_TILE_DIM: usize = 16;
pub const TRELLIS_HADAMARD_DIM: usize = 128;
pub const EXLR8_UNIT_DIM: usize = 128;
pub const EXLR8_PROJ_GATE: usize = 0;
pub const EXLR8_PROJ_UP: usize = 1;
pub const EXLR8_PROJ_DOWN: usize = 2;
pub const TRELLIS_MUL1_MAGIC: u32 = 0x83DC_D12D;
pub const TRELLIS_MCG_MAGIC: u32 = 0xCBAC_1FED;
pub const TRELLIS_PMCGX_MULT2: u32 = 0xBCA1_4C51;
pub const TRELLIS_PMUL1X_MULT1: u32 = 0x1375_5EC1;
pub const TRELLIS_PMUL1X_MULT2: u32 = 0xF8D9_B559;
pub const FP8_BLOCK128_DIM: usize = 128;
pub const INT8_G64_GROUP_SIZE: usize = 64;
pub const MXFP8_GROUP_SIZE: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrellisCodebook {
    Mul1E4m3,
    Mul1F16,
    Mul1F16Exact,
    Mcg,
    McgE4m3,
    ThreeInst,
    Pmul1x,
    Pmul1xF16,
    PmcgX,
    PmcgXF16,
}

impl TrellisCodebook {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "mul1-e4m3" | "mul1_e4m3" | "exlr8-e4m3" | "exlr8-e4m3-v2" | "exlr8-e4m3-v4"
            | "exlr8-v4" | "exlr8-trellis-v4" => Ok(Self::Mul1E4m3),
            "mul1" => Ok(Self::Mul1F16),
            "mul1-f16" | "mul1_f16" => Ok(Self::Mul1F16),
            "mul1-f16-exact" | "mul1_f16_exact" => Ok(Self::Mul1F16Exact),
            "mcg" | "mcg-f16" | "mcg_f16" => Ok(Self::Mcg),
            "mcg_e4m3" | "mcg-e4m3" => Ok(Self::McgE4m3),
            "3inst" | "three-inst" | "three_inst" => Ok(Self::ThreeInst),
            "pmul1x" | "pmul1x-e4m3" | "pmul1x_e4m3" => Ok(Self::Pmul1x),
            "pmul1x-f16" | "pmul1x_f16" => Ok(Self::Pmul1xF16),
            "pmcgx" | "pmcgx-e4m3" | "pmcgx_e4m3" => Ok(Self::PmcgX),
            "pmcgx-f16" | "pmcgx_f16" => Ok(Self::PmcgXF16),
            other => Err(format!("unknown trellis codebook {other:?}")),
        }
    }

    pub fn parse_exlr8_suffix(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "" | "mcg" => Ok(Self::McgE4m3),
            "mcg-f16" => Ok(Self::Mcg),
            "mul1" => Ok(Self::Mul1E4m3),
            "mul1-f16" => Ok(Self::Mul1F16Exact),
            "pmul1x" => Ok(Self::Pmul1x),
            "pmul1x-f16" => Ok(Self::Pmul1xF16),
            "pmcgx" => Ok(Self::PmcgX),
            "pmcgx-f16" => Ok(Self::PmcgXF16),
            other => Self::parse(other),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mul1E4m3 => "mul1-e4m3",
            Self::Mul1F16 => "mul1-f16",
            Self::Mul1F16Exact => "mul1-f16-exact",
            Self::Mcg => "mcg",
            Self::McgE4m3 => "mcg-e4m3",
            Self::ThreeInst => "3inst",
            Self::Pmul1x => "pmul1x",
            Self::Pmul1xF16 => "pmul1x-f16",
            Self::PmcgX => "pmcgx",
            Self::PmcgXF16 => "pmcgx-f16",
        }
    }

    #[inline]
    pub const fn rounds_to_e4m3(self) -> bool {
        matches!(
            self,
            Self::Mul1E4m3 | Self::McgE4m3 | Self::Pmul1x | Self::PmcgX
        )
    }

    #[inline]
    pub const fn is_pair(self) -> bool {
        matches!(
            self,
            Self::Pmul1x | Self::Pmul1xF16 | Self::PmcgX | Self::PmcgXF16
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Exlr8UnitLayout {
    OutMajor,
    InMajor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Exlr8PlacementTier {
    Vram,
    ZoneA,
    OptanePool,
    OptanePmem0,
}

impl Exlr8PlacementTier {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "vram" | "vcache" => Ok(Self::Vram),
            "zone_a" | "zone-a" | "ddr4" => Ok(Self::ZoneA),
            "optane_pool" | "optane-pool" | "optane" | "dax" => Ok(Self::OptanePool),
            "optane_pmem0" | "optane-pmem0" | "pmem0" => Ok(Self::OptanePmem0),
            other => Err(format!("unknown EXLR8 placement tier {other:?}")),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vram => "vram",
            Self::ZoneA => "zone_a",
            Self::OptanePool => "optane_pool",
            Self::OptanePmem0 => "optane_pmem0",
        }
    }
}

pub fn classify_mount_path_str(path_str: &str) -> Exlr8PlacementTier {
    if path_str == "/optane-pool" || path_str.starts_with("/optane-pool/") {
        Exlr8PlacementTier::OptanePool
    } else if path_str == "/optane" || path_str.starts_with("/optane/") {
        Exlr8PlacementTier::OptanePmem0
    } else {
        Exlr8PlacementTier::OptanePool
    }
}

pub fn classify_shard_mount_tier(path: &Path) -> Exlr8PlacementTier {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    classify_mount_path_str(&resolved.to_string_lossy())
}

pub fn safetensors_tensor_tier(st: &SafetensorsModel, key: &str) -> Exlr8PlacementTier {
    let Some(info) = st.tensor_info(key) else {
        return Exlr8PlacementTier::OptanePool;
    };
    let Some(shard) = st.shards.get(info.shard_idx) else {
        return Exlr8PlacementTier::OptanePool;
    };
    classify_mount_path_str(&shard.canonical_path.to_string_lossy())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exl3QuantizationConfig {
    pub quant_method: String,
    pub codebook: Option<TrellisCodebook>,
    pub routed_codebook: Option<TrellisCodebook>,
    pub backbone_format: Option<String>,
}

impl Exl3QuantizationConfig {
    pub fn from_hf_config_json(json_bytes: &[u8]) -> Result<Option<Self>, String> {
        let root = parse_json(json_bytes, true)?;
        let tc = root.get("text_config").unwrap_or(&root);
        let Some(qc) = tc
            .get("quantization_config")
            .or_else(|| root.get("quantization_config"))
        else {
            return Ok(None);
        };
        let JVal::Obj(map) = qc else {
            return Ok(None);
        };
        let quant_method = map
            .get("quant_method")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("")
            .to_string();
        let codebook = match map.get("codebook").and_then(|v| v.as_str().ok()) {
            Some(s) if !s.is_empty() => Some(TrellisCodebook::parse(s)?),
            _ => None,
        };
        let routed_codebook = match map.get("routed_codebook").and_then(|v| v.as_str().ok()) {
            Some(s) if !s.is_empty() => Some(TrellisCodebook::parse(s)?),
            _ => None,
        };
        let backbone_format = map
            .get("backbone_format")
            .and_then(|v| v.as_str().ok())
            .map(ToString::to_string);
        Ok(Some(Self {
            quant_method,
            codebook,
            routed_codebook,
            backbone_format,
        }))
    }

    pub fn from_hf_config_file(path: &Path) -> Result<Option<Self>, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed reading HF config {}: {e}", path.display()))?;
        Self::from_hf_config_json(&bytes)
    }
}

#[inline]
pub const fn is_valid_trellis_bits(bits: u8) -> bool {
    matches!(bits, 1 | 2 | 3 | 4 | 5 | 6 | 8)
}

#[inline]
pub const fn is_valid_trellis_half_bits(half_bits: u8) -> bool {
    (half_bits >= 1 && half_bits <= 12) || half_bits == 16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exlr8ExpertWidth {
    pub gate_bits: u8,
    pub up_bits: u8,
    pub down_bits: u8,
    pub tier: Exlr8PlacementTier,
}

impl Exlr8ExpertWidth {
    pub fn uniform(bits: u8, tier: Exlr8PlacementTier) -> Result<Self, String> {
        if !is_valid_trellis_bits(bits) {
            return Err(format!("unsupported trellis width bits={bits}"));
        }
        Ok(Self {
            gate_bits: bits,
            up_bits: bits,
            down_bits: bits,
            tier,
        })
    }

    pub fn validate(self) -> Result<(), String> {
        if !is_valid_trellis_bits(self.gate_bits)
            || !is_valid_trellis_bits(self.up_bits)
            || !is_valid_trellis_bits(self.down_bits)
        {
            return Err(format!(
                "invalid EXLR8 expert widths gate={} up={} down={}",
                self.gate_bits, self.up_bits, self.down_bits
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn mean_bits(self) -> f64 {
        (self.gate_bits as f64 + self.up_bits as f64 + self.down_bits as f64) / 3.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exlr8MatrixMeta {
    pub name: String,
    pub format: String,
    pub codebook: Option<TrellisCodebook>,
    pub bits: Option<u8>,
    pub weight_key: Option<String>,
    pub suh_key: Option<String>,
    pub svh_key: Option<String>,
    pub scale_key: Option<String>,
    pub shard: Option<String>,
    pub shared_suh: Option<bool>,
    pub group_size: Option<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exlr8ManifestRequires {
    pub trellis: Vec<String>,
    pub stores: Vec<String>,
    pub mixing: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exlr8LayerUnitWidths {
    pub gate_units: Vec<Vec<u8>>,
    pub up_units: Vec<Vec<u8>>,
    pub down_experts: Vec<u8>,
    pub shared_gate_units: Vec<u8>,
    pub shared_up_units: Vec<u8>,
    pub shared_down: u8,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exlr8QhealOverlay {
    pub format: String,
    pub overlay_keys: Vec<String>,
    pub dense_overrides: BTreeMap<String, Vec<u8>>,
    pub vocab_overrides: BTreeMap<String, Vec<u8>>,
    pub expert_overrides: BTreeMap<String, Vec<u8>>,
}

impl Exlr8QhealOverlay {
    pub fn dense_override_bytes(&self, layer: usize, tensor_name: &str) -> Option<&[u8]> {
        let k_pad = format!("L{layer:03}.{tensor_name}");
        if let Some(v) = self.dense_overrides.get(&k_pad) {
            return Some(v.as_slice());
        }
        let k_hf = format!("model.layers.{layer}.{tensor_name}");
        if let Some(v) = self.dense_overrides.get(&k_hf) {
            return Some(v.as_slice());
        }
        self.dense_overrides.get(tensor_name).map(Vec::as_slice)
    }

    pub fn vocab_override_bytes(&self, tensor_name: &str) -> Option<&[u8]> {
        self.vocab_overrides.get(tensor_name).map(Vec::as_slice)
    }

    pub fn expert_override_bytes(
        &self,
        layer: usize,
        shared: bool,
        bits: u8,
        proj: &str,
        field: &str,
    ) -> Option<&[u8]> {
        let key = if shared {
            format!("L{layer:03}.shared.k{bits}.{proj}.{field}")
        } else {
            format!("L{layer:03}.k{bits}.{proj}.{field}")
        };
        self.expert_overrides.get(&key).map(Vec::as_slice)
    }

    pub fn apply_dense_norm_override(
        &self,
        layer: usize,
        tensor_name: &str,
        dtype: SafetensorsDtype,
        out: &mut [f32],
    ) -> Result<bool, String> {
        let Some(raw) = self.dense_override_bytes(layer, tensor_name) else {
            return Ok(false);
        };
        decode_safetensors_vec_f32(raw, dtype, out)?;
        Ok(true)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exlr8V4ReleaseLayout {
    pub model_dir: PathBuf,
    pub vocab_file: Option<PathBuf>,
    pub dense_files: BTreeMap<usize, PathBuf>,
    pub expert_index_files: BTreeMap<usize, PathBuf>,
    pub expert_width_files: BTreeMap<(usize, u8), PathBuf>,
}

impl Exlr8V4ReleaseLayout {
    pub fn discover(model_dir: &Path, extra_dirs: &[PathBuf]) -> Result<Self, String> {
        let mut roots = Vec::with_capacity(1 + extra_dirs.len());
        roots.push(model_dir.to_path_buf());
        for d in extra_dirs {
            if !roots.contains(d) {
                roots.push(d.clone());
            }
        }
        let find_rel = |rel: &str| -> Option<PathBuf> {
            for r in &roots {
                let cand = r.join(rel);
                if cand.is_file() {
                    return Some(cand);
                }
            }
            None
        };
        let vocab_file = find_rel("dense/exlr8-vocab.safetensors")
            .or_else(|| find_rel("exlr8-vocab.safetensors"));
        let mut dense_files = BTreeMap::new();
        let mut expert_index_files = BTreeMap::new();
        let mut expert_width_files = BTreeMap::new();
        for layer in 0..96usize {
            if let Some(p) = find_rel(&format!("dense/exlr8-dense-{layer:03}.safetensors")) {
                dense_files.insert(layer, p);
            }
            if let Some(p) = find_rel(&format!("experts/exlr8-layer-{layer:03}.index.safetensors"))
            {
                expert_index_files.insert(layer, p);
            }
            for k in [1u8, 2, 3, 4, 5, 6] {
                if let Some(p) = find_rel(&format!(
                    "experts/exlr8-layer-{layer:03}.k{k}.safetensors"
                )) {
                    expert_width_files.insert((layer, k), p);
                }
            }
        }
        if vocab_file.is_none() && dense_files.is_empty() && expert_index_files.is_empty() {
            return Err(format!(
                "no exlr8-v4 dense/ or experts/ shards found under {}",
                model_dir.display()
            ));
        }
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            vocab_file,
            dense_files,
            expert_index_files,
            expert_width_files,
        })
    }

    pub fn width_store_tiers(&self) -> BTreeMap<(usize, u8), Exlr8PlacementTier> {
        let mut out = BTreeMap::new();
        for (&key, path) in &self.expert_width_files {
            out.insert(key, classify_shard_mount_tier(path));
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exlr8Manifest {
    pub format_version: String,
    pub profile_name: String,
    pub default_codebook: TrellisCodebook,
    pub default_expert_bits: u8,
    pub shared_suh: bool,
    pub shards: Vec<String>,
    pub matrices: BTreeMap<String, Exlr8MatrixMeta>,
    pub expert_widths: BTreeMap<(usize, usize), Exlr8ExpertWidth>,
    pub unit_widths: BTreeMap<usize, Exlr8LayerUnitWidths>,
    pub requires: Option<Exlr8ManifestRequires>,
}

fn parse_bits_jval(v: &JVal) -> Result<u8, String> {
    match v {
        JVal::Int(n) => {
            let b = u8::try_from(*n).map_err(|_| format!("invalid bit width {n}"))?;
            if !is_valid_trellis_bits(b) {
                return Err(format!("unsupported trellis bit width {b}"));
            }
            Ok(b)
        }
        JVal::Float(f) if f.is_finite() && f.fract() == 0.0 => {
            let n = *f as i64;
            let b = u8::try_from(n).map_err(|_| format!("invalid bit width {n}"))?;
            if !is_valid_trellis_bits(b) {
                return Err(format!("unsupported trellis bit width {b}"));
            }
            Ok(b)
        }
        JVal::Str(s) => {
            let lower = s.to_ascii_lowercase();
            let trimmed = lower.strip_prefix('k').unwrap_or(lower.as_str());
            let b = trimmed
                .parse::<u8>()
                .map_err(|_| format!("invalid trellis width string {s:?}"))?;
            if !is_valid_trellis_bits(b) {
                return Err(format!("unsupported trellis bit width {b} from {s:?}"));
            }
            Ok(b)
        }
        _ => Err("expected integer or k-width string for trellis bits".to_string()),
    }
}

fn jval_bool(v: &JVal) -> Option<bool> {
    match v {
        JVal::Bool(b) => Some(*b),
        JVal::Int(n) => Some(*n != 0),
        _ => None,
    }
}

fn parse_expert_width_entry(v: &JVal, default_bits: u8) -> Result<Exlr8ExpertWidth, String> {
    match v {
        JVal::Obj(map) => {
            let base = if let Some(bv) = map.get("k").or_else(|| map.get("bits")) {
                parse_bits_jval(bv)?
            } else {
                default_bits
            };
            let gu = if let Some(gv) = map.get("gate_up") {
                parse_bits_jval(gv)?
            } else {
                base
            };
            let gate_bits = match map.get("gate").or_else(|| map.get("gate_proj")) {
                Some(gv) => parse_bits_jval(gv)?,
                None => gu,
            };
            let up_bits = match map.get("up").or_else(|| map.get("up_proj")) {
                Some(uv) => parse_bits_jval(uv)?,
                None => gu,
            };
            let down_bits = match map.get("down").or_else(|| map.get("down_proj")) {
                Some(dv) => parse_bits_jval(dv)?,
                None => base,
            };
            let tier = match map.get("tier") {
                Some(tv) => Exlr8PlacementTier::parse(tv.as_str()?)?,
                None => Exlr8PlacementTier::OptanePool,
            };
            let w = Exlr8ExpertWidth {
                gate_bits,
                up_bits,
                down_bits,
                tier,
            };
            w.validate()?;
            Ok(w)
        }
        _ => {
            let b = parse_bits_jval(v)?;
            Exlr8ExpertWidth::uniform(b, Exlr8PlacementTier::OptanePool)
        }
    }
}

fn parse_matrix_meta_obj(name: String, val: &JVal) -> Result<Exlr8MatrixMeta, String> {
    let JVal::Obj(map) = val else {
        return Err(format!("EXLR8 matrix entry {name:?} must be an object"));
    };
    let format = map
        .get("format")
        .or_else(|| map.get("kind"))
        .or_else(|| map.get("quant"))
        .and_then(|v| v.as_str().ok())
        .unwrap_or("trellis")
        .to_string();
    let codebook = match map.get("codebook") {
        Some(cv) => Some(TrellisCodebook::parse(cv.as_str()?)?),
        None => {
            if format.to_ascii_lowercase().contains("e4m3") && format.to_ascii_lowercase().contains("exlr8") {
                Some(TrellisCodebook::Mul1E4m3)
            } else {
                None
            }
        }
    };
    let bits = match map.get("bits").or_else(|| map.get("k")) {
        Some(bv) => Some(parse_bits_jval(bv)?),
        None => None,
    };
    let weight_key = map
        .get("trellis_key")
        .or_else(|| map.get("weight_key"))
        .and_then(|v| v.as_str().ok())
        .map(ToString::to_string);
    let suh_key = map
        .get("suh_key")
        .or_else(|| map.get("suh"))
        .and_then(|v| v.as_str().ok())
        .map(ToString::to_string);
    let svh_key = map
        .get("svh_key")
        .or_else(|| map.get("svh"))
        .and_then(|v| v.as_str().ok())
        .map(ToString::to_string);
    let scale_key = map
        .get("scale_key")
        .or_else(|| map.get("scale_inv_key"))
        .or_else(|| map.get("scales_key"))
        .and_then(|v| v.as_str().ok())
        .map(ToString::to_string);
    let shard = map
        .get("shard")
        .and_then(|v| v.as_str().ok())
        .map(ToString::to_string);
    let shared_suh = map.get("shared_suh").and_then(jval_bool);
    let group_size = match map.get("group_size") {
        Some(gv) => {
            let n = usize::try_from(gv.as_u64()?)
                .map_err(|_| format!("matrix {name}: group_size overflow"))?;
            Some(n)
        }
        None => None,
    };
    Ok(Exlr8MatrixMeta {
        name,
        format,
        codebook,
        bits,
        weight_key,
        suh_key,
        svh_key,
        scale_key,
        shard,
        shared_suh,
        group_size,
    })
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

impl Exlr8Manifest {
    pub fn parse_json(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes, true)?;
        let JVal::Obj(obj) = &root else {
            return Err("EXLR8 manifest root must be a JSON object".to_string());
        };
        let format_version = obj
            .get("format")
            .or_else(|| obj.get("format_version"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("exlr8-e4m3-v4")
            .to_string();
        let profile_name = obj
            .get("profile")
            .or_else(|| obj.get("name"))
            .or_else(|| obj.get("variant"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("default")
            .to_string();
        let default_codebook = match obj.get("codebook").and_then(|v| v.as_str().ok()) {
            Some(s) => TrellisCodebook::parse(s)?,
            None => {
                if format_version.to_ascii_lowercase().contains("e4m3") {
                    TrellisCodebook::Mul1E4m3
                } else {
                    TrellisCodebook::Mul1F16
                }
            }
        };
        let default_expert_bits = match obj
            .get("default_bits")
            .or_else(|| obj.get("default_k"))
            .or_else(|| obj.get("default_expert_bits"))
        {
            Some(v) => parse_bits_jval(v)?,
            None => 4,
        };
        let shared_suh = obj
            .get("shared_suh")
            .and_then(jval_bool)
            .unwrap_or(true);

        let mut shards = Vec::new();
        if let Some(sh_val) = obj.get("shards").or_else(|| obj.get("files")) {
            for item in sh_val.as_arr()? {
                shards.push(item.as_str()?.to_string());
            }
        }

        let mut matrices = BTreeMap::new();
        if let Some(m_val) = obj.get("matrices") {
            match m_val {
                JVal::Obj(m_map) => {
                    for (m_name, mv) in m_map {
                        let meta = parse_matrix_meta_obj(m_name.clone(), mv)?;
                        matrices.insert(m_name.clone(), meta);
                    }
                }
                JVal::Arr(m_arr) => {
                    for mv in m_arr {
                        let m_name = mv.req("name")?.as_str()?.to_string();
                        let meta = parse_matrix_meta_obj(m_name.clone(), mv)?;
                        matrices.insert(m_name, meta);
                    }
                }
                _ => {
                    return Err("EXLR8 manifest 'matrices' must be an object or array".to_string());
                }
            }
        }

        let mut requires = None;
        if let Some(req_val) = obj.get("requires") {
            let JVal::Obj(req_map) = req_val else {
                return Err("EXLR8 manifest 'requires' must be an object".to_string());
            };
            let mut trellis = Vec::new();
            if let Some(tv) = req_map.get("trellis") {
                for item in tv.as_arr()? {
                    trellis.push(item.as_str()?.to_string());
                }
            }
            let mut stores = Vec::new();
            if let Some(sv) = req_map.get("stores") {
                for item in sv.as_arr()? {
                    stores.push(item.as_str()?.to_string());
                }
            }
            let mixing = req_map
                .get("mixing")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("none")
                .to_string();
            requires = Some(Exlr8ManifestRequires {
                trellis,
                stores,
                mixing,
            });
        }

        let mut expert_widths = BTreeMap::new();
        let mut unit_widths = BTreeMap::new();
        if let Some(exp_val) = obj
            .get("experts")
            .or_else(|| obj.get("expert_widths"))
            .or_else(|| obj.get("layers"))
        {
            let JVal::Obj(layer_map) = exp_val else {
                return Err("EXLR8 manifest 'experts'/'layers' must be an object".to_string());
            };
            for (layer_key, lv) in layer_map {
                let layer_idx = layer_key
                    .parse::<usize>()
                    .map_err(|_| format!("invalid EXLR8 layer index {layer_key:?}"))?;
                match lv {
                    JVal::Arr(arr) => {
                        for (eid, ev) in arr.iter().enumerate() {
                            let w = parse_expert_width_entry(ev, default_expert_bits)?;
                            expert_widths.insert((layer_idx, eid), w);
                        }
                    }
                    JVal::Obj(emap) => {
                        if emap.contains_key("gate") && emap.contains_key("up") && emap.contains_key("down") {
                            let parse_2d_u8 = |v: &JVal| -> Result<Vec<Vec<u8>>, String> {
                                let outer = v.as_arr()?;
                                let mut out = Vec::with_capacity(outer.len());
                                for row in outer {
                                    let inner = row.as_arr()?;
                                    let mut r = Vec::with_capacity(inner.len());
                                    for elem in inner {
                                        r.push(parse_bits_jval(elem)?);
                                    }
                                    out.push(r);
                                }
                                Ok(out)
                            };
                            let parse_1d_u8 = |v: &JVal| -> Result<Vec<u8>, String> {
                                let arr = v.as_arr()?;
                                let mut out = Vec::with_capacity(arr.len());
                                for elem in arr {
                                    out.push(parse_bits_jval(elem)?);
                                }
                                Ok(out)
                            };
                            let gate_units = match emap.get("gate") {
                                Some(v) => parse_2d_u8(v)?,
                                None => Vec::new(),
                            };
                            let up_units = match emap.get("up") {
                                Some(v) => parse_2d_u8(v)?,
                                None => Vec::new(),
                            };
                            let down_experts = match emap.get("down") {
                                Some(v) => {
                                    let arr = v.as_arr()?;
                                    let mut out = Vec::with_capacity(arr.len());
                                    for elem in arr {
                                        if let JVal::Arr(inner) = elem {
                                            let mut m = default_expert_bits;
                                            for sub in inner {
                                                let b = parse_bits_jval(sub)?;
                                                m = b.max(m);
                                            }
                                            out.push(m);
                                        } else {
                                            out.push(parse_bits_jval(elem)?);
                                        }
                                    }
                                    out
                                }
                                None => Vec::new(),
                            };
                            let (shared_gate_units, shared_up_units, shared_down) =
                                if let Some(JVal::Obj(smap)) = emap.get("shared") {
                                    let sg = match smap.get("gate") {
                                        Some(v) => parse_1d_u8(v)?,
                                        None => Vec::new(),
                                    };
                                    let su = match smap.get("up") {
                                        Some(v) => parse_1d_u8(v)?,
                                        None => Vec::new(),
                                    };
                                    let sd = match smap.get("down") {
                                        Some(v) => parse_bits_jval(v)?,
                                        None => default_expert_bits,
                                    };
                                    (sg, su, sd)
                                } else {
                                    (Vec::new(), Vec::new(), default_expert_bits)
                                };
                            let n_exp = gate_units
                                .len()
                                .max(up_units.len())
                                .max(down_experts.len());
                            for eid in 0..n_exp {
                                let g_b = gate_units
                                    .get(eid)
                                    .and_then(|u| u.iter().copied().max())
                                    .unwrap_or(default_expert_bits);
                                let u_b = up_units
                                    .get(eid)
                                    .and_then(|u| u.iter().copied().max())
                                    .unwrap_or(default_expert_bits);
                                let d_b = down_experts
                                    .get(eid)
                                    .copied()
                                    .unwrap_or(default_expert_bits);
                                expert_widths.insert(
                                    (layer_idx, eid),
                                    Exlr8ExpertWidth {
                                        gate_bits: g_b,
                                        up_bits: u_b,
                                        down_bits: d_b,
                                        tier: Exlr8PlacementTier::OptanePool,
                                    },
                                );
                            }
                            unit_widths.insert(
                                layer_idx,
                                Exlr8LayerUnitWidths {
                                    gate_units,
                                    up_units,
                                    down_experts,
                                    shared_gate_units,
                                    shared_up_units,
                                    shared_down,
                                },
                            );
                        } else {
                            for (ekey, ev) in emap {
                                let eid = ekey
                                    .parse::<usize>()
                                    .map_err(|_| format!("invalid EXLR8 expert id {ekey:?}"))?;
                                let w = parse_expert_width_entry(ev, default_expert_bits)?;
                                expert_widths.insert((layer_idx, eid), w);
                            }
                        }
                    }
                    _ => {
                        return Err(format!(
                            "EXLR8 layer {layer_idx} expert entries must be array or object"
                        ));
                    }
                }
            }
        }

        Ok(Self {
            format_version,
            profile_name,
            default_codebook,
            default_expert_bits,
            shared_suh,
            shards,
            matrices,
            expert_widths,
            unit_widths,
            requires,
        })
    }

    pub fn from_safetensors_manifest(path: &Path) -> Result<(Self, Exlr8QhealOverlay), String> {
        let st = SafetensorsModel::open(path)
            .map_err(|e| format!("failed opening safetensors manifest {}: {e}", path.display()))?;
        let fmt = st
            .meta("format")
            .ok_or_else(|| format!("{}: missing __metadata__.format", path.display()))?
            .to_string();
        if fmt != "exlr8-v4-manifest" {
            return Err(format!(
                "{}: unsupported manifest safetensors format {fmt:?}",
                path.display()
            ));
        }
        let manifest_json = st
            .meta("manifest")
            .ok_or_else(|| format!("{}: missing __metadata__.manifest JSON", path.display()))?;
        let manifest = Self::parse_json(manifest_json.as_bytes())?;
        let mut overlay = Exlr8QhealOverlay {
            format: fmt,
            ..Exlr8QhealOverlay::default()
        };
        for name in &st.tensor_order {
            if name.starts_with("__pad.") {
                continue;
            }
            let blocked_discrete = name.contains(".trellis")
                || name.ends_with(".q4")
                || name.ends_with(".q8")
                || name.ends_with(".fp8")
                || name.ends_with(".bf16")
                || name.ends_with(".fp32")
                || name.ends_with(".signs.in")
                || name.ends_with(".signs.out")
                || name.ends_with(".record")
                || name.ends_with(".index")
                || name.ends_with(".checksum");
            if blocked_discrete && !name.starts_with("slices.") {
                return Err(format!(
                    "{}: forbidden qheal override of discrete/index tensor {name}",
                    path.display()
                ));
            }
            let bytes = st
                .tensor_bytes(name)
                .ok_or_else(|| format!("{}: tensor {name} not mapped", path.display()))?
                .to_vec();
            overlay.overlay_keys.push(name.clone());
            if let Some(rest) = name.strip_prefix("dense.") {
                overlay.dense_overrides.insert(rest.to_string(), bytes);
            } else if let Some(rest) = name.strip_prefix("vocab.") {
                overlay.vocab_overrides.insert(rest.to_string(), bytes);
            } else if let Some(rest) = name.strip_prefix("experts.") {
                overlay.expert_overrides.insert(rest.to_string(), bytes);
            } else if name.starts_with("extra.") || name.starts_with("slices.") {
                overlay.dense_overrides.insert(name.to_string(), bytes);
            } else {
                return Err(format!(
                    "{}: unknown qheal tensor namespace {name}",
                    path.display()
                ));
            }
        }
        Ok((manifest, overlay))
    }

    pub fn from_file_with_overlay(
        path: &Path,
    ) -> Result<(Self, Option<Exlr8QhealOverlay>), String> {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            let (mf, ov) = Self::from_safetensors_manifest(path)?;
            return Ok((mf, Some(ov)));
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed reading EXLR8 manifest {}: {e}", path.display()))?;
        Ok((Self::parse_json(&bytes)?, None))
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let (mf, _) = Self::from_file_with_overlay(path)?;
        Ok(mf)
    }

    pub fn unit_width_for(
        &self,
        layer: usize,
        shared: bool,
        expert: usize,
        proj: usize,
        unit: usize,
    ) -> u8 {
        if let Some(uw) = self.unit_widths.get(&layer) {
            let from_uw = if shared {
                match proj {
                    EXLR8_PROJ_GATE => uw.shared_gate_units.get(unit).copied(),
                    EXLR8_PROJ_UP => uw.shared_up_units.get(unit).copied(),
                    EXLR8_PROJ_DOWN => Some(uw.shared_down),
                    _ => None,
                }
            } else {
                match proj {
                    EXLR8_PROJ_GATE => uw.gate_units.get(expert).and_then(|v| v.get(unit)).copied(),
                    EXLR8_PROJ_UP => uw.up_units.get(expert).and_then(|v| v.get(unit)).copied(),
                    EXLR8_PROJ_DOWN => uw.down_experts.get(expert).copied(),
                    _ => None,
                }
            };
            if let Some(b) = from_uw {
                if is_valid_trellis_bits(b) {
                    return b;
                }
            }
        }
        let ew = self.expert_width(layer, expert);
        match proj {
            EXLR8_PROJ_GATE => ew.gate_bits,
            EXLR8_PROJ_UP => ew.up_bits,
            EXLR8_PROJ_DOWN => ew.down_bits,
            _ => self.default_expert_bits,
        }
    }

    pub fn required_layer_widths(&self, layer: usize) -> Vec<u8> {
        let mut mask = 0u16;
        if let Some(uw) = self.unit_widths.get(&layer) {
            for row in &uw.gate_units {
                for &b in row {
                    if b < 16 {
                        mask |= 1u16 << b;
                    }
                }
            }
            for row in &uw.up_units {
                for &b in row {
                    if b < 16 {
                        mask |= 1u16 << b;
                    }
                }
            }
            for &b in &uw.down_experts {
                if b < 16 {
                    mask |= 1u16 << b;
                }
            }
            for &b in &uw.shared_gate_units {
                if b < 16 {
                    mask |= 1u16 << b;
                }
            }
            for &b in &uw.shared_up_units {
                if b < 16 {
                    mask |= 1u16 << b;
                }
            }
            if uw.shared_down < 16 {
                mask |= 1u16 << uw.shared_down;
            }
        } else {
            for (&(il, _), ew) in &self.expert_widths {
                if il == layer {
                    for b in [ew.gate_bits, ew.up_bits, ew.down_bits] {
                        if b < 16 {
                            mask |= 1u16 << b;
                        }
                    }
                }
            }
        }
        let mut out = Vec::new();
        for b in 1..=8u8 {
            if (mask & (1u16 << b)) != 0 {
                out.push(b);
            }
        }
        out
    }

    pub fn expert_width(&self, layer: usize, expert: usize) -> Exlr8ExpertWidth {
        self.expert_widths
            .get(&(layer, expert))
            .copied()
            .unwrap_or(Exlr8ExpertWidth {
                gate_bits: self.default_expert_bits,
                up_bits: self.default_expert_bits,
                down_bits: self.default_expert_bits,
                tier: Exlr8PlacementTier::OptanePool,
            })
    }

    pub fn mean_expert_bpw(&self) -> f64 {
        if self.expert_widths.is_empty() {
            return self.default_expert_bits as f64;
        }
        let sum: f64 = self.expert_widths.values().map(|w| w.mean_bits()).sum();
        sum / (self.expert_widths.len() as f64)
    }

    pub fn tier_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for w in self.expert_widths.values() {
            match w.tier {
                Exlr8PlacementTier::Vram => counts[0] += 1,
                Exlr8PlacementTier::ZoneA => counts[1] += 1,
                Exlr8PlacementTier::OptanePool => counts[2] += 1,
                Exlr8PlacementTier::OptanePmem0 => counts[3] += 1,
            }
        }
        counts
    }

    pub fn width_counts(&self) -> [usize; 3] {
        let mut counts = [0usize; 3];
        for w in self.expert_widths.values() {
            for b in [w.gate_bits, w.up_bits, w.down_bits] {
                match b {
                    2 => counts[0] += 1,
                    3 => counts[1] += 1,
                    4 => counts[2] += 1,
                    _ => {}
                }
            }
        }
        counts
    }

    pub fn resolve_shard_paths(
        &self,
        base_dir: &Path,
        extra_dirs: &[PathBuf],
    ) -> io::Result<Vec<PathBuf>> {
        let mut out = Vec::with_capacity(self.shards.len());
        for rel in &self.shards {
            out.push(resolve_shard_path(base_dir, extra_dirs, rel)?);
        }
        Ok(out)
    }

    pub fn to_json_bytes(&self) -> Vec<u8> {
        let mut out = String::new();
        out.push_str("{\"format\":");
        push_json_str(&mut out, &self.format_version);
        out.push_str(",\"profile\":");
        push_json_str(&mut out, &self.profile_name);
        out.push_str(",\"codebook\":");
        push_json_str(&mut out, self.default_codebook.as_str());
        out.push_str(&format!(
            ",\"default_bits\":{},\"shared_suh\":{},\"shards\":[",
            self.default_expert_bits, self.shared_suh
        ));
        for (i, s) in self.shards.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, s);
        }
        out.push_str("],\"matrices\":{");
        for (mi, (m_name, meta)) in self.matrices.iter().enumerate() {
            if mi > 0 {
                out.push(',');
            }
            push_json_str(&mut out, m_name);
            out.push_str(":{\"format\":");
            push_json_str(&mut out, &meta.format);
            if let Some(cb) = meta.codebook {
                out.push_str(",\"codebook\":");
                push_json_str(&mut out, cb.as_str());
            }
            if let Some(b) = meta.bits {
                out.push_str(&format!(",\"bits\":{b}"));
            }
            if let Some(wk) = &meta.weight_key {
                out.push_str(",\"weight_key\":");
                push_json_str(&mut out, wk);
            }
            if let Some(sk) = &meta.suh_key {
                out.push_str(",\"suh_key\":");
                push_json_str(&mut out, sk);
            }
            if let Some(vk) = &meta.svh_key {
                out.push_str(",\"svh_key\":");
                push_json_str(&mut out, vk);
            }
            if let Some(sck) = &meta.scale_key {
                out.push_str(",\"scale_key\":");
                push_json_str(&mut out, sck);
            }
            if let Some(sh) = &meta.shard {
                out.push_str(",\"shard\":");
                push_json_str(&mut out, sh);
            }
            if let Some(ss) = meta.shared_suh {
                out.push_str(&format!(",\"shared_suh\":{ss}"));
            }
            if let Some(gs) = meta.group_size {
                out.push_str(&format!(",\"group_size\":{gs}"));
            }
            out.push('}');
        }
        out.push_str("},\"experts\":{");
        let mut by_layer: BTreeMap<usize, Vec<(usize, Exlr8ExpertWidth)>> = BTreeMap::new();
        for (&(layer, eid), &w) in &self.expert_widths {
            by_layer.entry(layer).or_default().push((eid, w));
        }
        for (li, (layer, entries)) in by_layer.into_iter().enumerate() {
            if li > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"{layer}\":{{"));
            for (ei, (eid, w)) in entries.into_iter().enumerate() {
                if ei > 0 {
                    out.push(',');
                }
                out.push_str(&format!(
                    "\"{eid}\":{{\"gate\":{},\"up\":{},\"down\":{},\"tier\":",
                    w.gate_bits, w.up_bits, w.down_bits
                ));
                push_json_str(&mut out, w.tier.as_str());
                out.push('}');
            }
            out.push('}');
        }
        out.push_str("}}");
        out.into_bytes()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiberiusHxhConfig {
    pub first_moe_layer: usize,
    pub n_moe_layers: usize,
    pub n_experts: usize,
    pub vram_hot_slots: usize,
    pub zone_a_hot_slots: usize,
    pub cold_hessian_k4_pct: u8,
    pub cold_hessian_k2_pct: u8,
    pub include_mtp_layer: Option<usize>,
}

impl TiberiusHxhConfig {
    pub const fn official_744b() -> Self {
        Self {
            first_moe_layer: 3,
            n_moe_layers: 75,
            n_experts: 256,
            vram_hot_slots: 192,
            zone_a_hot_slots: 6_528,
            cold_hessian_k4_pct: 10,
            cold_hessian_k2_pct: 15,
            include_mtp_layer: Some(78),
        }
    }

    pub fn validate(&self) -> Result<usize, String> {
        if self.n_moe_layers == 0 || self.n_experts == 0 {
            return Err("TiberiusHxhConfig n_moe_layers and n_experts must be > 0".to_string());
        }
        let total = self
            .n_moe_layers
            .checked_mul(self.n_experts)
            .ok_or_else(|| "TiberiusHxhConfig expert count overflow".to_string())?;
        if (self.cold_hessian_k4_pct as usize) + (self.cold_hessian_k2_pct as usize) > 100 {
            return Err(format!(
                "cold_hessian_k4_pct ({}) + cold_hessian_k2_pct ({}) > 100",
                self.cold_hessian_k4_pct, self.cold_hessian_k2_pct
            ));
        }
        if let Some(mtp_l) = self.include_mtp_layer {
            let end_moe = self
                .first_moe_layer
                .checked_add(self.n_moe_layers)
                .ok_or_else(|| "TiberiusHxhConfig layer range overflow".to_string())?;
            if mtp_l >= self.first_moe_layer && mtp_l < end_moe {
                return Err(format!(
                    "include_mtp_layer {mtp_l} overlaps MoE layers {}..{end_moe}",
                    self.first_moe_layer
                ));
            }
        }
        Ok(total)
    }
}

pub fn build_tiberius_hxh_manifest(
    cfg: &TiberiusHxhConfig,
    tiexprof_counts: &[u64],
    hessian_scores: &[f64],
) -> Result<Exlr8Manifest, String> {
    let total = cfg.validate()?;
    if tiexprof_counts.len() != total {
        return Err(format!(
            "tiexprof_counts len {} != expected {total} ({} x {})",
            tiexprof_counts.len(),
            cfg.n_moe_layers,
            cfg.n_experts
        ));
    }
    if hessian_scores.len() != total {
        return Err(format!(
            "hessian_scores len {} != expected {total} ({} x {})",
            hessian_scores.len(),
            cfg.n_moe_layers,
            cfg.n_experts
        ));
    }
    for (idx, &h) in hessian_scores.iter().enumerate() {
        if !h.is_finite() {
            return Err(format!("non-finite hessian_scores[{idx}] = {h}"));
        }
    }

    let mut ranked_heat: Vec<(usize, usize, u64, f64)> = Vec::with_capacity(total);
    for ml in 0..cfg.n_moe_layers {
        let layer = cfg.first_moe_layer + ml;
        for eid in 0..cfg.n_experts {
            let idx = ml * cfg.n_experts + eid;
            ranked_heat.push((layer, eid, tiexprof_counts[idx], hessian_scores[idx]));
        }
    }
    ranked_heat.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.3.total_cmp(&a.3))
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let n_vram = cfg.vram_hot_slots.min(total);
    let n_zone_a = cfg.zone_a_hot_slots.min(total - n_vram);
    let n_hot = n_vram + n_zone_a;

    let mut expert_widths = BTreeMap::new();
    for &(layer, eid, _, _) in &ranked_heat[..n_vram] {
        expert_widths.insert(
            (layer, eid),
            Exlr8ExpertWidth {
                gate_bits: 4,
                up_bits: 4,
                down_bits: 4,
                tier: Exlr8PlacementTier::Vram,
            },
        );
    }
    for &(layer, eid, _, _) in &ranked_heat[n_vram..n_hot] {
        expert_widths.insert(
            (layer, eid),
            Exlr8ExpertWidth {
                gate_bits: 4,
                up_bits: 4,
                down_bits: 4,
                tier: Exlr8PlacementTier::ZoneA,
            },
        );
    }

    let mut cold: Vec<(usize, usize, u64, f64)> = ranked_heat[n_hot..].to_vec();
    cold.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    let n_cold = cold.len();
    let n_cold_k4 = (n_cold * (cfg.cold_hessian_k4_pct as usize)) / 100;
    let n_cold_k2 = ((n_cold * (cfg.cold_hessian_k2_pct as usize)) / 100)
        .min(n_cold.saturating_sub(n_cold_k4));
    let k3_end = n_cold.saturating_sub(n_cold_k2);

    for (pos, &(layer, eid, _, _)) in cold.iter().enumerate() {
        let entry = if pos < n_cold_k4 {
            Exlr8ExpertWidth {
                gate_bits: 4,
                up_bits: 4,
                down_bits: 4,
                tier: Exlr8PlacementTier::OptanePool,
            }
        } else if pos < k3_end {
            Exlr8ExpertWidth {
                gate_bits: 3,
                up_bits: 3,
                down_bits: 3,
                tier: Exlr8PlacementTier::OptanePool,
            }
        } else {
            Exlr8ExpertWidth {
                gate_bits: 2,
                up_bits: 2,
                down_bits: 2,
                tier: Exlr8PlacementTier::OptanePmem0,
            }
        };
        expert_widths.insert((layer, eid), entry);
    }

    if let Some(mtp_layer) = cfg.include_mtp_layer {
        for eid in 0..cfg.n_experts {
            expert_widths.insert(
                (mtp_layer, eid),
                Exlr8ExpertWidth {
                    gate_bits: 4,
                    up_bits: 4,
                    down_bits: 4,
                    tier: Exlr8PlacementTier::ZoneA,
                },
            );
        }
    }

    Ok(Exlr8Manifest {
        format_version: "exlr8-e4m3-v4".to_string(),
        profile_name: "tiberius-hxh".to_string(),
        default_codebook: TrellisCodebook::Mul1E4m3,
        default_expert_bits: 3,
        shared_suh: true,
        shards: Vec::new(),
        matrices: BTreeMap::new(),
        expert_widths,
        unit_widths: BTreeMap::new(),
        requires: None,
    })
}

pub fn build_tiberius_hxh_manifest_from_profile_bytes(
    cfg: &TiberiusHxhConfig,
    tiexprof_bytes: &[u8],
    hessian_scores: &[f64],
) -> Result<Exlr8Manifest, String> {
    let total = cfg.validate()?;
    let counts = decode_profile_counts_any_len(tiexprof_bytes, total)
        .ok_or_else(|| format!("invalid TIEXPROF profile bytes for {total} experts"))?;
    build_tiberius_hxh_manifest(cfg, &counts, hessian_scores)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrellisTensorSpec {
    pub name: String,
    pub trellis_key: String,
    pub suh_key: String,
    pub svh_key: String,
    pub suh_dtype: SafetensorsDtype,
    pub svh_dtype: SafetensorsDtype,
    pub codebook: TrellisCodebook,
    pub bits: u8,
    pub in_features: usize,
    pub out_features: usize,
    pub had_k: usize,
    pub had_n: usize,
    pub shared_suh: bool,
    pub trellis_nbytes: usize,
    pub is_dax: bool,
}

impl TrellisTensorSpec {
    #[inline]
    pub const fn tile_bytes(&self) -> usize {
        32 * (self.bits as usize)
    }

    #[inline]
    pub const fn k_tiles(&self) -> usize {
        self.in_features / TRELLIS_TILE_DIM
    }

    #[inline]
    pub const fn n_tiles(&self) -> usize {
        self.out_features / TRELLIS_TILE_DIM
    }

    pub fn validate(&self) -> Result<(), String> {
        if !is_valid_trellis_bits(self.bits) {
            return Err(format!("{}: invalid trellis bits={}", self.name, self.bits));
        }
        if self.in_features == 0 || self.in_features % TRELLIS_TILE_DIM != 0 {
            return Err(format!(
                "{}: in_features={} must be a non-zero multiple of {TRELLIS_TILE_DIM}",
                self.name, self.in_features
            ));
        }
        if self.out_features == 0 || self.out_features % TRELLIS_TILE_DIM != 0 {
            return Err(format!(
                "{}: out_features={} must be a non-zero multiple of {TRELLIS_TILE_DIM}",
                self.name, self.out_features
            ));
        }
        if self.had_k == 0
            || !self.had_k.is_power_of_two()
            || self.in_features % self.had_k != 0
        {
            return Err(format!(
                "{}: invalid had_k={} for in_features={}",
                self.name, self.had_k, self.in_features
            ));
        }
        if self.had_n == 0
            || !self.had_n.is_power_of_two()
            || self.out_features % self.had_n != 0
        {
            return Err(format!(
                "{}: invalid had_n={} for out_features={}",
                self.name, self.had_n, self.out_features
            ));
        }
        let expected = self
            .k_tiles()
            .checked_mul(self.n_tiles())
            .and_then(|t| t.checked_mul(self.tile_bytes()))
            .ok_or_else(|| format!("{}: trellis_nbytes overflow", self.name))?;
        if self.trellis_nbytes != expected {
            return Err(format!(
                "{}: trellis_nbytes={} != expected {expected}",
                self.name, self.trellis_nbytes
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fp8Block128Spec {
    pub name: String,
    pub weight_key: String,
    pub scale_inv_key: String,
    pub scale_dtype: SafetensorsDtype,
    pub out_features: usize,
    pub in_features: usize,
    pub block_n: usize,
    pub block_k: usize,
    pub weight_nbytes: usize,
    pub scale_nbytes: usize,
    pub is_dax: bool,
}

impl Fp8Block128Spec {
    #[inline]
    pub fn scale_rows(&self) -> usize {
        self.out_features.div_ceil(self.block_n)
    }

    #[inline]
    pub fn scale_cols(&self) -> usize {
        self.in_features.div_ceil(self.block_k)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.out_features == 0 || self.in_features == 0 || self.block_n == 0 || self.block_k == 0
        {
            return Err(format!("{}: invalid Fp8Block128 dims", self.name));
        }
        let exp_w = self
            .out_features
            .checked_mul(self.in_features)
            .ok_or_else(|| format!("{}: fp8 weight_nbytes overflow", self.name))?;
        if self.weight_nbytes != exp_w {
            return Err(format!(
                "{}: fp8 weight_nbytes={} != expected {exp_w}",
                self.name, self.weight_nbytes
            ));
        }
        let exp_s = self
            .scale_rows()
            .checked_mul(self.scale_cols())
            .and_then(|n| n.checked_mul(self.scale_dtype.elem_bytes()))
            .ok_or_else(|| format!("{}: fp8 scale_nbytes overflow", self.name))?;
        if self.scale_nbytes != exp_s {
            return Err(format!(
                "{}: fp8 scale_nbytes={} != expected {exp_s}",
                self.name, self.scale_nbytes
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Int8G64Spec {
    pub name: String,
    pub weight_key: String,
    pub scale_key: String,
    pub scale_dtype: SafetensorsDtype,
    pub out_features: usize,
    pub in_features: usize,
    pub group_size: usize,
    pub weight_nbytes: usize,
    pub scale_nbytes: usize,
    pub is_dax: bool,
}

impl Int8G64Spec {
    #[inline]
    pub const fn n_groups(&self) -> usize {
        self.in_features / self.group_size
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.out_features == 0
            || self.in_features == 0
            || self.group_size == 0
            || self.in_features % self.group_size != 0
        {
            return Err(format!(
                "{}: invalid Int8G64 dims out={} in={} group_size={}",
                self.name, self.out_features, self.in_features, self.group_size
            ));
        }
        let exp_w = self
            .out_features
            .checked_mul(self.in_features)
            .ok_or_else(|| format!("{}: int8 weight_nbytes overflow", self.name))?;
        if self.weight_nbytes != exp_w {
            return Err(format!(
                "{}: int8 weight_nbytes={} != expected {exp_w}",
                self.name, self.weight_nbytes
            ));
        }
        let exp_s = self
            .out_features
            .checked_mul(self.n_groups())
            .and_then(|n| n.checked_mul(self.scale_dtype.elem_bytes()))
            .ok_or_else(|| format!("{}: int8 scale_nbytes overflow", self.name))?;
        if self.scale_nbytes != exp_s {
            return Err(format!(
                "{}: int8 scale_nbytes={} != expected {exp_s}",
                self.name, self.scale_nbytes
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxFp8Spec {
    pub name: String,
    pub weight_key: String,
    pub e8m0_key: String,
    pub out_features: usize,
    pub in_features: usize,
    pub group_size: usize,
    pub weight_nbytes: usize,
    pub e8m0_nbytes: usize,
    pub is_dax: bool,
}

impl MxFp8Spec {
    #[inline]
    pub const fn n_groups(&self) -> usize {
        if self.group_size == 0 {
            0
        } else {
            self.in_features / self.group_size
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.out_features == 0 || self.in_features == 0 {
            return Err(format!(
                "MxFp8Spec '{}': zero dim out={} in={}",
                self.name, self.out_features, self.in_features
            ));
        }
        if self.group_size != MXFP8_GROUP_SIZE || self.in_features % self.group_size != 0 {
            return Err(format!(
                "MxFp8Spec '{}': in_features {} not divisible by group_size {}",
                self.name, self.in_features, self.group_size
            ));
        }
        let exp_w = self
            .out_features
            .checked_mul(self.in_features)
            .ok_or_else(|| format!("MxFp8Spec '{}': weight bytes overflow", self.name))?;
        if self.weight_nbytes != exp_w {
            return Err(format!(
                "MxFp8Spec '{}': weight_nbytes {} != expected {exp_w}",
                self.name, self.weight_nbytes
            ));
        }
        let exp_s = self
            .out_features
            .checked_mul(self.n_groups())
            .ok_or_else(|| format!("MxFp8Spec '{}': e8m0 bytes overflow", self.name))?;
        if self.e8m0_nbytes != exp_s {
            return Err(format!(
                "MxFp8Spec '{}': e8m0_nbytes {} != expected {exp_s}",
                self.name, self.e8m0_nbytes
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTensorSpec {
    pub name: String,
    pub key: String,
    pub dtype: SafetensorsDtype,
    pub shape: Vec<u64>,
    pub nbytes: usize,
    pub is_dax: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit128TrellisSpec {
    pub name: String,
    pub trellis_key: String,
    pub suh_key: String,
    pub svh_key: String,
    pub suh_dtype: SafetensorsDtype,
    pub svh_dtype: SafetensorsDtype,
    pub codebook: TrellisCodebook,
    pub bits: u8,
    pub layout: Exlr8UnitLayout,
    pub in_features: usize,
    pub out_features: usize,
    pub n_units: usize,
    pub unit_bytes: usize,
    pub trellis_nbytes: usize,
    pub is_dax: bool,
}

impl Unit128TrellisSpec {
    #[inline]
    pub const fn tile_bytes(&self) -> usize {
        32 * (self.bits as usize)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !is_valid_trellis_bits(self.bits) {
            return Err(format!("{}: invalid unit128 trellis bits={}", self.name, self.bits));
        }
        if self.in_features == 0
            || self.out_features == 0
            || self.in_features % EXLR8_UNIT_DIM != 0
            || self.out_features % EXLR8_UNIT_DIM != 0
        {
            return Err(format!(
                "{}: unit128 dims ({}, {}) must be positive multiples of {EXLR8_UNIT_DIM}",
                self.name, self.in_features, self.out_features
            ));
        }
        let (exp_units, exp_unit_bytes) = match self.layout {
            Exlr8UnitLayout::OutMajor => {
                let nu = self.out_features / EXLR8_UNIT_DIM;
                let ub = (self.in_features / TRELLIS_TILE_DIM)
                    .checked_mul(8)
                    .and_then(|v| v.checked_mul(self.tile_bytes()))
                    .ok_or_else(|| format!("{}: unit_bytes overflow", self.name))?;
                (nu, ub)
            }
            Exlr8UnitLayout::InMajor => {
                let nu = self.in_features / EXLR8_UNIT_DIM;
                let ub = (self.out_features / EXLR8_UNIT_DIM)
                    .checked_mul(64)
                    .and_then(|v| v.checked_mul(self.tile_bytes()))
                    .ok_or_else(|| format!("{}: unit_bytes overflow", self.name))?;
                (nu, ub)
            }
        };
        if self.n_units != exp_units || self.unit_bytes != exp_unit_bytes {
            return Err(format!(
                "{}: unit128 shape [{}, {}] != expected [{exp_units}, {exp_unit_bytes}] ({:?}, bits={})",
                self.name, self.n_units, self.unit_bytes, self.layout, self.bits
            ));
        }
        let exp_total = exp_units
            .checked_mul(exp_unit_bytes)
            .ok_or_else(|| format!("{}: trellis_nbytes overflow", self.name))?;
        if self.trellis_nbytes != exp_total {
            return Err(format!(
                "{}: unit128 trellis_nbytes={} != expected {exp_total}",
                self.name, self.trellis_nbytes
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Glm53MatrixSpec {
    Trellis16x16(TrellisTensorSpec),
    Unit128Trellis(Unit128TrellisSpec),
    Int8G64(Int8G64Spec),
    Fp8E4m3Block128(Fp8Block128Spec),
    MxFp8(MxFp8Spec),
    Dense(DenseTensorSpec),
}

#[derive(Clone, Copy, Debug)]
pub enum Glm53MatrixView<'a> {
    Trellis16x16 {
        trellis: &'a [u8],
        suh: &'a [u8],
        suh_dtype: SafetensorsDtype,
        svh: &'a [u8],
        svh_dtype: SafetensorsDtype,
        codebook: TrellisCodebook,
        bits: u8,
        in_features: usize,
        out_features: usize,
        had_k: usize,
        had_n: usize,
        shared_suh: bool,
        is_dax: bool,
    },
    Unit128Trellis {
        trellis: &'a [u8],
        suh: &'a [u8],
        suh_dtype: SafetensorsDtype,
        svh: &'a [u8],
        svh_dtype: SafetensorsDtype,
        codebook: TrellisCodebook,
        bits: u8,
        layout: Exlr8UnitLayout,
        in_features: usize,
        out_features: usize,
        n_units: usize,
        unit_bytes: usize,
        is_dax: bool,
    },
    Int8G64 {
        weights: &'a [u8],
        scales: &'a [u8],
        scale_dtype: SafetensorsDtype,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        is_dax: bool,
    },
    Fp8E4m3Block128 {
        weights: &'a [u8],
        scale_inv: &'a [u8],
        scale_dtype: SafetensorsDtype,
        in_features: usize,
        out_features: usize,
        block_n: usize,
        block_k: usize,
        is_dax: bool,
    },
    MxFp8 {
        weights: &'a [u8],
        e8m0: &'a [u8],
        in_features: usize,
        out_features: usize,
        group_size: usize,
        is_dax: bool,
    },
    Dense {
        data: &'a [u8],
        dtype: SafetensorsDtype,
        in_features: usize,
        out_features: usize,
        is_dax: bool,
    },
}

impl<'a> Glm53MatrixView<'a> {
    #[inline]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Trellis16x16 { in_features, .. }
            | Self::Unit128Trellis { in_features, .. }
            | Self::Int8G64 { in_features, .. }
            | Self::Fp8E4m3Block128 { in_features, .. }
            | Self::MxFp8 { in_features, .. }
            | Self::Dense { in_features, .. } => *in_features,
        }
    }

    #[inline]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Trellis16x16 { out_features, .. }
            | Self::Unit128Trellis { out_features, .. }
            | Self::Int8G64 { out_features, .. }
            | Self::Fp8E4m3Block128 { out_features, .. }
            | Self::MxFp8 { out_features, .. }
            | Self::Dense { out_features, .. } => *out_features,
        }
    }

    #[inline]
    pub const fn is_dax(&self) -> bool {
        match self {
            Self::Trellis16x16 { is_dax, .. }
            | Self::Unit128Trellis { is_dax, .. }
            | Self::Int8G64 { is_dax, .. }
            | Self::Fp8E4m3Block128 { is_dax, .. }
            | Self::MxFp8 { is_dax, .. }
            | Self::Dense { is_dax, .. } => *is_dax,
        }
    }
}

impl Glm53MatrixSpec {
    #[inline]
    pub fn total_bytes(&self) -> usize {
        match self {
            Self::Trellis16x16(t) => {
                let suh_b = if t.shared_suh {
                    0
                } else {
                    t.in_features * t.suh_dtype.elem_bytes()
                };
                let svh_b = t.out_features * t.svh_dtype.elem_bytes();
                t.trellis_nbytes.saturating_add(suh_b).saturating_add(svh_b)
            }
            Self::Unit128Trellis(t) => {
                let suh_b = t.in_features * t.suh_dtype.elem_bytes();
                let svh_b = t.out_features * t.svh_dtype.elem_bytes();
                t.trellis_nbytes.saturating_add(suh_b).saturating_add(svh_b)
            }
            Self::Int8G64(q) => q.weight_nbytes.saturating_add(q.scale_nbytes),
            Self::Fp8E4m3Block128(f) => f.weight_nbytes.saturating_add(f.scale_nbytes),
            Self::MxFp8(m) => m.weight_nbytes.saturating_add(m.e8m0_nbytes),
            Self::Dense(d) => d.nbytes,
        }
    }

    #[inline]
    pub fn is_dax(&self) -> bool {
        match self {
            Self::Trellis16x16(t) => t.is_dax,
            Self::Unit128Trellis(t) => t.is_dax,
            Self::Int8G64(q) => q.is_dax,
            Self::Fp8E4m3Block128(f) => f.is_dax,
            Self::MxFp8(m) => m.is_dax,
            Self::Dense(d) => d.is_dax,
        }
    }

    #[inline]
    pub fn primary_key(&self) -> &str {
        match self {
            Self::Trellis16x16(t) => &t.trellis_key,
            Self::Unit128Trellis(t) => &t.trellis_key,
            Self::Int8G64(q) => &q.weight_key,
            Self::Fp8E4m3Block128(f) => &f.weight_key,
            Self::MxFp8(m) => &m.weight_key,
            Self::Dense(d) => &d.key,
        }
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        match self {
            Self::Trellis16x16(t) => t.in_features,
            Self::Unit128Trellis(t) => t.in_features,
            Self::Int8G64(q) => q.in_features,
            Self::Fp8E4m3Block128(f) => f.in_features,
            Self::MxFp8(m) => m.in_features,
            Self::Dense(d) => match d.shape.as_slice() {
                [_, k] => *k as usize,
                [k] => *k as usize,
                _ => d.shape.last().copied().unwrap_or(0) as usize,
            },
        }
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        match self {
            Self::Trellis16x16(t) => t.out_features,
            Self::Unit128Trellis(t) => t.out_features,
            Self::Int8G64(q) => q.out_features,
            Self::Fp8E4m3Block128(f) => f.out_features,
            Self::MxFp8(m) => m.out_features,
            Self::Dense(d) => d.shape.first().copied().unwrap_or(0) as usize,
        }
    }

    pub fn resolve_view<'a>(&self, st: &'a SafetensorsModel) -> Result<Glm53MatrixView<'a>, String> {
        match self {
            Self::Trellis16x16(t) => {
                let trellis = st
                    .tensor_bytes(&t.trellis_key)
                    .ok_or_else(|| format!("trellis tensor {} is not mapped", t.trellis_key))?;
                let suh = st
                    .tensor_bytes(&t.suh_key)
                    .ok_or_else(|| format!("suh tensor {} is not mapped", t.suh_key))?;
                let svh = st
                    .tensor_bytes(&t.svh_key)
                    .ok_or_else(|| format!("svh tensor {} is not mapped", t.svh_key))?;
                Ok(Glm53MatrixView::Trellis16x16 {
                    trellis,
                    suh,
                    suh_dtype: t.suh_dtype,
                    svh,
                    svh_dtype: t.svh_dtype,
                    codebook: t.codebook,
                    bits: t.bits,
                    in_features: t.in_features,
                    out_features: t.out_features,
                    had_k: t.had_k,
                    had_n: t.had_n,
                    shared_suh: t.shared_suh,
                    is_dax: t.is_dax,
                })
            }
            Self::Unit128Trellis(t) => {
                let trellis = st
                    .tensor_bytes(&t.trellis_key)
                    .ok_or_else(|| format!("unit128 trellis {} is not mapped", t.trellis_key))?;
                let suh = st
                    .tensor_bytes(&t.suh_key)
                    .ok_or_else(|| format!("unit128 suh {} is not mapped", t.suh_key))?;
                let svh = st
                    .tensor_bytes(&t.svh_key)
                    .ok_or_else(|| format!("unit128 svh {} is not mapped", t.svh_key))?;
                Ok(Glm53MatrixView::Unit128Trellis {
                    trellis,
                    suh,
                    suh_dtype: t.suh_dtype,
                    svh,
                    svh_dtype: t.svh_dtype,
                    codebook: t.codebook,
                    bits: t.bits,
                    layout: t.layout,
                    in_features: t.in_features,
                    out_features: t.out_features,
                    n_units: t.n_units,
                    unit_bytes: t.unit_bytes,
                    is_dax: t.is_dax,
                })
            }
            Self::Int8G64(q) => {
                let weights = st
                    .tensor_bytes(&q.weight_key)
                    .ok_or_else(|| format!("int8 weight {} is not mapped", q.weight_key))?;
                let scales = st
                    .tensor_bytes(&q.scale_key)
                    .ok_or_else(|| format!("int8 scale {} is not mapped", q.scale_key))?;
                Ok(Glm53MatrixView::Int8G64 {
                    weights,
                    scales,
                    scale_dtype: q.scale_dtype,
                    in_features: q.in_features,
                    out_features: q.out_features,
                    group_size: q.group_size,
                    is_dax: q.is_dax,
                })
            }
            Self::Fp8E4m3Block128(f) => {
                let weights = st
                    .tensor_bytes(&f.weight_key)
                    .ok_or_else(|| format!("fp8 weight {} is not mapped", f.weight_key))?;
                let scale_inv = st
                    .tensor_bytes(&f.scale_inv_key)
                    .ok_or_else(|| format!("fp8 scale_inv {} is not mapped", f.scale_inv_key))?;
                Ok(Glm53MatrixView::Fp8E4m3Block128 {
                    weights,
                    scale_inv,
                    scale_dtype: f.scale_dtype,
                    in_features: f.in_features,
                    out_features: f.out_features,
                    block_n: f.block_n,
                    block_k: f.block_k,
                    is_dax: f.is_dax,
                })
            }
            Self::MxFp8(m) => {
                let weights = st
                    .tensor_bytes(&m.weight_key)
                    .ok_or_else(|| format!("mxfp8 weight {} is not mapped", m.weight_key))?;
                let e8m0 = st
                    .tensor_bytes(&m.e8m0_key)
                    .ok_or_else(|| format!("mxfp8 e8m0 {} is not mapped", m.e8m0_key))?;
                Ok(Glm53MatrixView::MxFp8 {
                    weights,
                    e8m0,
                    in_features: m.in_features,
                    out_features: m.out_features,
                    group_size: m.group_size,
                    is_dax: m.is_dax,
                })
            }
            Self::Dense(d) => {
                let data = st
                    .tensor_bytes(&d.key)
                    .ok_or_else(|| format!("dense tensor {} is not mapped", d.key))?;
                Ok(Glm53MatrixView::Dense {
                    data,
                    dtype: d.dtype,
                    in_features: self.in_features(),
                    out_features: self.out_features(),
                    is_dax: d.is_dax,
                })
            }
        }
    }
}

fn jval_opt_usize(obj: &JVal, key: &str) -> Option<usize> {
    obj.get(key)
        .and_then(|v| v.as_u64().ok())
        .and_then(|v| usize::try_from(v).ok())
}

fn jval_req_usize(obj: &JVal, key: &str) -> Result<usize, String> {
    let v = obj.req(key)?.as_u64()?;
    usize::try_from(v).map_err(|_| format!("config.json: '{key}' overflows usize"))
}

fn jval_opt_f32(obj: &JVal, key: &str, default: f32) -> f32 {
    obj.get(key)
        .and_then(|v| v.as_f64().ok())
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn jval_opt_bool(obj: &JVal, key: &str, default: bool) -> bool {
    obj.get(key).and_then(jval_bool).unwrap_or(default)
}

fn infer_hf_arch(root: &JVal, tc: &JVal) -> Result<Glm53Arch, String> {
    if let Some(mt) = tc
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .and_then(|v| v.as_str().ok())
    {
        match mt.to_ascii_lowercase().as_str() {
            "glm_moe_dsa" | "glm4_moe_dsa" | "glm_dsa" | "glm-dsa" | "glm5_moe_dsa" => {
                return Ok(Glm53Arch::GlmDsa);
            }
            "glm5_next" | "glm5-next" | "glm5next" => return Ok(Glm53Arch::Glm5Next),
            _ => {}
        }
    }
    if let Some(arr) = tc
        .get("architectures")
        .or_else(|| root.get("architectures"))
        .and_then(|v| v.as_arr().ok())
    {
        for a in arr {
            if let Ok(s) = a.as_str() {
                let l = s.to_ascii_lowercase();
                if l.contains("glm5next") {
                    return Ok(Glm53Arch::Glm5Next);
                }
                if l.contains("glm") && l.contains("dsa") {
                    return Ok(Glm53Arch::GlmDsa);
                }
            }
        }
    }
    if tc.get("kda_head_dim").is_some() || tc.get("hc_mult").is_some() {
        Ok(Glm53Arch::Glm5Next)
    } else if tc.get("index_n_heads").is_some() || tc.get("q_lora_rank").is_some() {
        Ok(Glm53Arch::GlmDsa)
    } else {
        Err("config.json: unable to determine GLM-5.3 architecture".to_string())
    }
}

impl Glm53Config {
    pub fn from_hf_config_json(json_bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(json_bytes, true)?;
        let tc = root.get("text_config").unwrap_or(&root);
        let arch = infer_hf_arch(&root, tc)?;

        let n_layer = jval_req_usize(tc, "num_hidden_layers")?;
        let n_layer_nextn = jval_opt_usize(tc, "num_nextn_predict_layers").unwrap_or(0);
        let block_count = n_layer
            .checked_add(n_layer_nextn)
            .ok_or_else(|| "config.json: block_count overflow".to_string())?;
        let n_embd = jval_req_usize(tc, "hidden_size")?;
        let vocab_size = jval_opt_usize(tc, "vocab_size").unwrap_or(154_880);
        let context_length = jval_opt_usize(tc, "max_position_embeddings").unwrap_or(1_048_576);
        let n_head = jval_req_usize(tc, "num_attention_heads")?;

        let n_head_kv_per_layer = match arch {
            Glm53Arch::Glm5Next => {
                let mut v: Vec<usize> = glm53_flash_kda_mask(n_layer)
                    .into_iter()
                    .map(|k| if k { 0 } else { 1 })
                    .collect();
                v.resize(block_count, 1);
                v
            }
            Glm53Arch::GlmDsa => vec![1; block_count],
        };

        let q_lora_rank = jval_req_usize(tc, "q_lora_rank")?;
        let kv_lora_rank = jval_req_usize(tc, "kv_lora_rank")?;
        let qk_rope_head_dim = jval_opt_usize(tc, "qk_rope_head_dim").unwrap_or(
            if arch == Glm53Arch::Glm5Next { 0 } else { 64 },
        );
        let qk_nope_head_dim = jval_opt_usize(tc, "qk_nope_head_dim").unwrap_or(
            if arch == Glm53Arch::Glm5Next { 256 } else { 192 },
        );
        let v_head_dim = jval_opt_usize(tc, "v_head_dim").unwrap_or(256);

        let rms_eps = jval_opt_f32(tc, "rms_norm_eps", GLM53_DEFAULT_RMS_EPS);
        let ln_eps = jval_opt_f32(tc, "layer_norm_eps", GLM53_DEFAULT_LN_EPS);
        let rope_freq_base = tc
            .get("rope_theta")
            .and_then(|v| v.as_f64().ok())
            .or_else(|| {
                tc.get("rope_parameters")
                    .and_then(|rp| rp.get("rope_theta"))
                    .and_then(|v| v.as_f64().ok())
            })
            .map(|v| v as f32)
            .unwrap_or(if arch == Glm53Arch::GlmDsa {
                GLM53_744B_ROPE_THETA
            } else {
                0.0
            });

        let (kda_head_dim, ssm_conv_kernel, kda_gate_lower_bound) = match arch {
            Glm53Arch::Glm5Next => (
                jval_opt_usize(tc, "kda_head_dim").unwrap_or(128),
                jval_opt_usize(tc, "ssm_conv_kernel").unwrap_or(4),
                jval_opt_f32(tc, "kda_gate_lower_bound", GLM53_FLASH_KDA_GATE_LOWER_BOUND),
            ),
            Glm53Arch::GlmDsa => (0, 0, f32::NEG_INFINITY),
        };

        let indexer_n_head = jval_opt_usize(tc, "index_n_heads").unwrap_or(32);
        let indexer_head_dim = jval_opt_usize(tc, "index_head_dim").unwrap_or(128);
        let indexer_top_k = jval_opt_usize(tc, "index_topk").unwrap_or(2048);
        let (indexer_kpool, indexer_kpool_select_tail) = match arch {
            Glm53Arch::Glm5Next => (
                jval_opt_usize(tc, "index_kpool").unwrap_or(4),
                jval_opt_bool(tc, "index_kpool_select_tail", true),
            ),
            Glm53Arch::GlmDsa => (1, false),
        };

        let indexer_is_full = if let Some(freq) = jval_opt_usize(tc, "index_topk_freq") {
            let offset = jval_opt_usize(tc, "index_skip_topk_offset").unwrap_or(3);
            if freq <= 1 {
                vec![true; n_layer]
            } else {
                (0..n_layer)
                    .map(|il| il < offset || ((il - offset + 1) % freq == 0))
                    .collect()
            }
        } else if arch == Glm53Arch::GlmDsa && context_length >= 1_048_576 {
            glm53_744b_full_indexer_mask(n_layer)
        } else {
            vec![true; n_layer]
        };

        let (hc_mult, hc_sinkhorn_iters, hc_eps) = match arch {
            Glm53Arch::Glm5Next => (
                jval_opt_usize(tc, "hc_mult").unwrap_or(GLM53_FLASH_HC_MULT),
                jval_opt_usize(tc, "hc_sinkhorn_iters").unwrap_or(GLM53_FLASH_HC_SINKHORN_ITERS),
                jval_opt_f32(tc, "hc_eps", GLM53_FLASH_HC_EPS),
            ),
            Glm53Arch::GlmDsa => (0, 0, 0.0),
        };

        let first_k_dense_replace = jval_opt_usize(tc, "first_k_dense_replace").unwrap_or(3);
        let dense_intermediate_size = jval_opt_usize(tc, "intermediate_size").unwrap_or(12_288);
        let n_expert = jval_opt_usize(tc, "n_routed_experts").unwrap_or(
            if arch == Glm53Arch::Glm5Next { 288 } else { 256 },
        );
        let n_expert_used = jval_opt_usize(tc, "num_experts_per_tok").unwrap_or(8);
        let n_expert_shared = jval_opt_usize(tc, "n_shared_experts").unwrap_or(1);
        let n_ff_exp = jval_opt_usize(tc, "moe_intermediate_size").unwrap_or(2048);
        let routed_scaling_factor =
            jval_opt_f32(tc, "routed_scaling_factor", GLM53_DEFAULT_ROUTED_SCALE);
        let norm_topk_prob = jval_opt_bool(tc, "norm_topk_prob", true);
        let default_clamp = if arch == Glm53Arch::Glm5Next {
            jval_opt_f32(tc, "swiglu_limit", GLM53_FLASH_SWIGLU_LIMIT)
        } else {
            0.0
        };

        let cfg = Self {
            arch,
            n_layer,
            n_layer_nextn,
            n_embd,
            vocab_size,
            context_length,
            n_head,
            n_head_kv_per_layer,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            rms_eps,
            ln_eps,
            rope_freq_base,
            kda_head_dim,
            ssm_conv_kernel,
            kda_gate_lower_bound,
            indexer_n_head,
            indexer_head_dim,
            indexer_top_k,
            indexer_kpool,
            indexer_kpool_select_tail,
            indexer_is_full,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            first_k_dense_replace,
            dense_intermediate_size,
            n_expert,
            n_expert_used,
            n_expert_shared,
            n_ff_exp,
            routed_scaling_factor,
            norm_topk_prob,
            swiglu_clamp_exp: vec![default_clamp; block_count],
            swiglu_clamp_shexp: vec![default_clamp; block_count],
            tokenizer_pre: "glm4".to_string(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_hf_config_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed reading HF config {}: {e}", path.display()))?;
        Self::from_hf_config_json(&bytes)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3IndexerTensors {
    pub k_norm_weight: DenseTensorSpec,
    pub k_norm_bias: DenseTensorSpec,
    pub proj: Glm53MatrixSpec,
    pub attn_k: Glm53MatrixSpec,
    pub attn_q_b: Glm53MatrixSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Exl3KvBProj {
    Unified(Glm53MatrixSpec),
    Split {
        k_b: Glm53MatrixSpec,
        v_b: Glm53MatrixSpec,
    },
}

impl Exl3KvBProj {
    pub fn total_bytes(&self) -> usize {
        match self {
            Self::Unified(m) => m.total_bytes(),
            Self::Split { k_b, v_b } => k_b.total_bytes().saturating_add(v_b.total_bytes()),
        }
    }

    fn count_tensors(&self) -> (usize, usize) {
        match self {
            Self::Unified(m) => (usize::from(m.is_dax()), 1),
            Self::Split { k_b, v_b } => (usize::from(k_b.is_dax()) + usize::from(v_b.is_dax()), 2),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3MlaAttnTensors {
    pub q_a_proj: Glm53MatrixSpec,
    pub q_a_layernorm: DenseTensorSpec,
    pub q_b_proj: Glm53MatrixSpec,
    pub kv_a_proj_with_mqa: Glm53MatrixSpec,
    pub kv_a_layernorm: DenseTensorSpec,
    pub kv_b_proj: Exl3KvBProj,
    pub o_proj: Glm53MatrixSpec,
    pub indexer: Option<Exl3IndexerTensors>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3ExpertTensors {
    pub expert_id: usize,
    pub tier: Exlr8PlacementTier,
    pub gate_proj: Glm53MatrixSpec,
    pub up_proj: Glm53MatrixSpec,
    pub down_proj: Glm53MatrixSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Exl3LayerMlpTensors {
    Dense {
        gate_proj: Glm53MatrixSpec,
        up_proj: Glm53MatrixSpec,
        down_proj: Glm53MatrixSpec,
    },
    SparseMoE {
        router: Glm53MatrixSpec,
        router_bias: Option<DenseTensorSpec>,
        shared_gate: Glm53MatrixSpec,
        shared_up: Glm53MatrixSpec,
        shared_down: Glm53MatrixSpec,
        shared_layer_suh: Option<DenseTensorSpec>,
        lowrank_a: Option<DenseTensorSpec>,
        lowrank_b: Option<DenseTensorSpec>,
        experts: Vec<Exl3ExpertTensors>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3LayerTensors {
    pub layer: usize,
    pub input_layernorm: DenseTensorSpec,
    pub post_attention_layernorm: DenseTensorSpec,
    pub attn: Exl3MlaAttnTensors,
    pub mlp: Exl3LayerMlpTensors,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3MtpTensors {
    pub block_id: usize,
    pub eh_proj: Glm53MatrixSpec,
    pub enorm: DenseTensorSpec,
    pub hnorm: DenseTensorSpec,
    pub embed_tokens: Option<Glm53MatrixSpec>,
    pub shared_head_norm: Option<DenseTensorSpec>,
    pub shared_head_head: Option<Glm53MatrixSpec>,
    pub layer: Exl3LayerTensors,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3ModelMap {
    pub format: Glm53WeightFormat,
    pub token_embd: Glm53MatrixSpec,
    pub output_norm: DenseTensorSpec,
    pub output: Glm53MatrixSpec,
    pub layers: Vec<Exl3LayerTensors>,
    pub mtp: Option<Exl3MtpTensors>,
    pub total_dense_bytes: usize,
    pub total_routed_bytes: usize,
    pub total_mtp_bytes: usize,
    pub dax_tensor_count: usize,
    pub total_tensor_count: usize,
}

#[inline]
fn select_hadamard_dim(dim: usize) -> usize {
    let mut h = TRELLIS_HADAMARD_DIM;
    while h > TRELLIS_TILE_DIM && dim % h != 0 {
        h /= 2;
    }
    if dim % h == 0 {
        h
    } else {
        TRELLIS_TILE_DIM
    }
}

fn check_marker_u32(st: &SafetensorsModel, key: &str, expected: u32) -> Result<bool, String> {
    let Some(info) = st.tensor_info(key) else {
        return Ok(false);
    };
    if let Some(bytes) = st.tensor_bytes(key) {
        if bytes.len() == 4
            && matches!(info.dtype, SafetensorsDtype::I32 | SafetensorsDtype::U32)
        {
            let v = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if v != expected {
                return Err(format!(
                    "trellis marker {key} has magic 0x{v:08X} != expected 0x{expected:08X}"
                ));
            }
        }
    }
    Ok(true)
}

fn dense_spec_opt(st: &SafetensorsModel, key: &str) -> Option<DenseTensorSpec> {
    let info = st.tensor_info(key)?;
    Some(DenseTensorSpec {
        name: key.to_string(),
        key: key.to_string(),
        dtype: info.dtype,
        shape: info.shape.clone(),
        nbytes: info.nbytes,
        is_dax: st.tensor_is_dax(key),
    })
}

fn dense_spec_req(st: &SafetensorsModel, key: &str) -> Result<DenseTensorSpec, String> {
    dense_spec_opt(st, key).ok_or_else(|| format!("missing safetensors tensor {key}"))
}

fn dense_spec_opt_any(st: &SafetensorsModel, keys: &[&str]) -> Option<DenseTensorSpec> {
    for &k in keys {
        if let Some(s) = dense_spec_opt(st, k) {
            return Some(s);
        }
    }
    None
}

fn lookup_safetensors_matrix_side(st: &SafetensorsModel, prefix: &str) -> Option<Exlr8UnitLayout> {
    let raw = st.meta("matrices")?;
    let val = parse_json(raw.as_bytes(), true).ok()?;
    let JVal::Obj(map) = &val else {
        return None;
    };
    let leaf = prefix.rsplit('.').next().unwrap_or(prefix);
    let entry = map.get(prefix).or_else(|| map.get(leaf))?;
    let side = entry.get("side")?.as_str().ok()?;
    match side.to_ascii_lowercase().as_str() {
        "out" | "out_major" | "grouped" => Some(Exlr8UnitLayout::OutMajor),
        "in" | "in_major" | "item128" => Some(Exlr8UnitLayout::InMajor),
        _ => None,
    }
}

fn resolve_unit128_trellis_spec(
    st: &SafetensorsModel,
    prefix: &str,
    trellis_key: &str,
    width_prefix: &str,
    manifest: Option<&Exlr8Manifest>,
    meta: Option<&Exlr8MatrixMeta>,
    shared_suh_fallback: Option<&str>,
) -> Result<Unit128TrellisSpec, String> {
    let tinfo = st
        .tensor_info(trellis_key)
        .ok_or_else(|| format!("missing unit128 trellis tensor {trellis_key}"))?;
    if tinfo.dtype != SafetensorsDtype::U8 || tinfo.shape.len() != 2 {
        return Err(format!(
            "{trellis_key}: expected 2D U8 [n_units, unit_bytes], got {:?} {:?}",
            tinfo.dtype, tinfo.shape
        ));
    }
    let n_units = usize::try_from(tinfo.shape[0])
        .map_err(|_| format!("{trellis_key}: n_units overflow"))?;
    let unit_bytes = usize::try_from(tinfo.shape[1])
        .map_err(|_| format!("{trellis_key}: unit_bytes overflow"))?;
    if n_units == 0 || unit_bytes == 0 {
        return Err(format!("{trellis_key}: empty unit128 trellis tensor"));
    }

    let suh_key = if let Some(sk) = meta.and_then(|m| m.suh_key.as_ref()) {
        sk.clone()
    } else {
        let w_suh = format!("{width_prefix}.suh");
        let p_suh = format!("{prefix}.suh");
        if st.tensor_info(&w_suh).is_some() {
            w_suh
        } else if st.tensor_info(&p_suh).is_some() {
            p_suh
        } else if let Some(fb) = shared_suh_fallback {
            if st.tensor_info(fb).is_some() {
                fb.to_string()
            } else {
                return Err(format!(
                    "{prefix}: missing unit128 .suh (tried {w_suh}, {p_suh}, {fb})"
                ));
            }
        } else {
            return Err(format!(
                "{prefix}: missing unit128 .suh (tried {w_suh}, {p_suh})"
            ));
        }
    };
    let svh_key = if let Some(vk) = meta.and_then(|m| m.svh_key.as_ref()) {
        vk.clone()
    } else {
        let w_svh = format!("{width_prefix}.svh");
        let p_svh = format!("{prefix}.svh");
        if st.tensor_info(&w_svh).is_some() {
            w_svh
        } else if st.tensor_info(&p_svh).is_some() {
            p_svh
        } else {
            return Err(format!(
                "{prefix}: missing unit128 .svh (tried {w_svh}, {p_svh})"
            ));
        }
    };
    let suh_info = st
        .tensor_info(&suh_key)
        .ok_or_else(|| format!("{prefix}: unit128 suh {suh_key} missing"))?;
    let svh_info = st
        .tensor_info(&svh_key)
        .ok_or_else(|| format!("{prefix}: unit128 svh {svh_key} missing"))?;
    let in_features = usize::try_from(
        suh_info
            .nelems()
            .ok_or_else(|| format!("{suh_key}: nelems overflow"))?,
    )
    .map_err(|_| format!("{suh_key}: in_features overflow"))?;
    let out_features = usize::try_from(
        svh_info
            .nelems()
            .ok_or_else(|| format!("{svh_key}: nelems overflow"))?,
    )
    .map_err(|_| format!("{svh_key}: out_features overflow"))?;

    let meta_side = lookup_safetensors_matrix_side(st, prefix);
    let out_bits_opt = if out_features == n_units.saturating_mul(EXLR8_UNIT_DIM)
        && in_features % TRELLIS_TILE_DIM == 0
    {
        let denom = (in_features / TRELLIS_TILE_DIM)
            .saturating_mul(8)
            .saturating_mul(32);
        if denom > 0 && unit_bytes % denom == 0 {
            u8::try_from(unit_bytes / denom)
                .ok()
                .filter(|&b| is_valid_trellis_bits(b))
        } else {
            None
        }
    } else {
        None
    };
    let in_bits_opt = if in_features == n_units.saturating_mul(EXLR8_UNIT_DIM)
        && out_features % EXLR8_UNIT_DIM == 0
    {
        let denom = (out_features / EXLR8_UNIT_DIM)
            .saturating_mul(64)
            .saturating_mul(32);
        if denom > 0 && unit_bytes % denom == 0 {
            u8::try_from(unit_bytes / denom)
                .ok()
                .filter(|&b| is_valid_trellis_bits(b))
        } else {
            None
        }
    } else {
        None
    };

    let (layout, bits) = match meta_side {
        Some(Exlr8UnitLayout::OutMajor) => (
            Exlr8UnitLayout::OutMajor,
            out_bits_opt.ok_or_else(|| {
                format!("{trellis_key}: metadata side=out incompatible with shape [{n_units}, {unit_bytes}] in={in_features} out={out_features}")
            })?,
        ),
        Some(Exlr8UnitLayout::InMajor) => (
            Exlr8UnitLayout::InMajor,
            in_bits_opt.ok_or_else(|| {
                format!("{trellis_key}: metadata side=in incompatible with shape [{n_units}, {unit_bytes}] in={in_features} out={out_features}")
            })?,
        ),
        None => match (out_bits_opt, in_bits_opt) {
            (Some(b), None) => (Exlr8UnitLayout::OutMajor, b),
            (None, Some(b)) => (Exlr8UnitLayout::InMajor, b),
            (Some(bo), Some(bi)) => {
                if prefix.ends_with("o_proj") || prefix.ends_with("down_proj") {
                    (Exlr8UnitLayout::InMajor, bi)
                } else {
                    (Exlr8UnitLayout::OutMajor, bo)
                }
            }
            (None, None) => {
                return Err(format!(
                    "{trellis_key}: cannot infer unit128 layout/bits from shape [{n_units}, {unit_bytes}] in={in_features} out={out_features}"
                ));
            }
        },
    };

    let suffix_cb = trellis_key
        .rsplit_once(".trellis.")
        .and_then(|(_, suf)| TrellisCodebook::parse_exlr8_suffix(suf).ok());
    let is_exlr8_fmt = st
        .meta("format")
        .is_some_and(|f| f.to_ascii_lowercase().starts_with("exlr8-v"));
    let codebook = if let Some(cb) = meta.and_then(|m| m.codebook) {
        cb
    } else if let Some(cb) = suffix_cb {
        cb
    } else if is_exlr8_fmt {
        TrellisCodebook::McgE4m3
    } else if let Some(mf) = manifest {
        mf.default_codebook
    } else {
        TrellisCodebook::McgE4m3
    };

    let spec = Unit128TrellisSpec {
        name: prefix.to_string(),
        trellis_key: trellis_key.to_string(),
        suh_key,
        svh_key,
        suh_dtype: suh_info.dtype,
        svh_dtype: svh_info.dtype,
        codebook,
        bits,
        layout,
        in_features,
        out_features,
        n_units,
        unit_bytes,
        trellis_nbytes: tinfo.nbytes,
        is_dax: st.tensor_is_dax(trellis_key),
    };
    spec.validate()?;
    Ok(spec)
}

#[allow(clippy::too_many_arguments)]
fn resolve_any_trellis_spec(
    st: &SafetensorsModel,
    prefix: &str,
    trellis_key: &str,
    width_prefix: &str,
    manifest: Option<&Exlr8Manifest>,
    meta: Option<&Exlr8MatrixMeta>,
    shared_suh_fallback: Option<&str>,
    quant_cfg: Option<&Exl3QuantizationConfig>,
    is_routed: bool,
) -> Result<Glm53MatrixSpec, String> {
    let tinfo = st
        .tensor_info(trellis_key)
        .ok_or_else(|| format!("missing trellis tensor {trellis_key}"))?;
    if tinfo.dtype == SafetensorsDtype::U8 && tinfo.shape.len() == 2 {
        return Ok(Glm53MatrixSpec::Unit128Trellis(
            resolve_unit128_trellis_spec(
                st,
                prefix,
                trellis_key,
                width_prefix,
                manifest,
                meta,
                shared_suh_fallback,
            )?,
        ));
    }
    Ok(Glm53MatrixSpec::Trellis16x16(resolve_trellis_spec(
        st,
        prefix,
        trellis_key,
        width_prefix,
        manifest,
        meta,
        shared_suh_fallback,
        quant_cfg,
        is_routed,
    )?))
}

#[allow(clippy::too_many_arguments)]
fn resolve_trellis_spec(
    st: &SafetensorsModel,
    prefix: &str,
    trellis_key: &str,
    width_prefix: &str,
    manifest: Option<&Exlr8Manifest>,
    meta: Option<&Exlr8MatrixMeta>,
    shared_suh_fallback: Option<&str>,
    quant_cfg: Option<&Exl3QuantizationConfig>,
    is_routed: bool,
) -> Result<TrellisTensorSpec, String> {
    let tinfo = st
        .tensor_info(trellis_key)
        .ok_or_else(|| format!("missing trellis tensor {trellis_key}"))?;
    if !matches!(tinfo.dtype, SafetensorsDtype::I16 | SafetensorsDtype::U16) {
        return Err(format!(
            "{trellis_key}: expected I16/U16 dtype, got {:?}",
            tinfo.dtype
        ));
    }
    if tinfo.shape.len() != 3 {
        return Err(format!(
            "{trellis_key}: expected 3D shape [K/16, N/16, 16*bits], got {:?}",
            tinfo.shape
        ));
    }
    let k_tiles = usize::try_from(tinfo.shape[0])
        .map_err(|_| format!("{trellis_key}: k_tiles overflow"))?;
    let n_tiles = usize::try_from(tinfo.shape[1])
        .map_err(|_| format!("{trellis_key}: n_tiles overflow"))?;
    let packed_u16 = usize::try_from(tinfo.shape[2])
        .map_err(|_| format!("{trellis_key}: packed tile dim overflow"))?;
    if packed_u16 == 0 || packed_u16 % TRELLIS_TILE_DIM != 0 {
        return Err(format!(
            "{trellis_key}: packed tile dim {packed_u16} not divisible by {TRELLIS_TILE_DIM}"
        ));
    }
    let bits = u8::try_from(packed_u16 / TRELLIS_TILE_DIM)
        .map_err(|_| format!("{trellis_key}: trellis bits overflow"))?;
    if !is_valid_trellis_bits(bits) {
        return Err(format!("{trellis_key}: unsupported trellis bits={bits}"));
    }
    let in_features = k_tiles
        .checked_mul(TRELLIS_TILE_DIM)
        .ok_or_else(|| format!("{trellis_key}: in_features overflow"))?;
    let out_features = n_tiles
        .checked_mul(TRELLIS_TILE_DIM)
        .ok_or_else(|| format!("{trellis_key}: out_features overflow"))?;

    let (suh_key, shared_suh) = if let Some(sk) = meta.and_then(|m| m.suh_key.as_ref()) {
        let shared = meta
            .and_then(|m| m.shared_suh)
            .unwrap_or_else(|| manifest.is_some_and(|mf| mf.shared_suh));
        (sk.clone(), shared)
    } else {
        let w_suh = format!("{width_prefix}.suh");
        let p_suh = format!("{prefix}.suh");
        if st.tensor_info(&w_suh).is_some() {
            (w_suh, false)
        } else if st.tensor_info(&p_suh).is_some() {
            (p_suh, false)
        } else if let Some(fb) = shared_suh_fallback {
            if st.tensor_info(fb).is_some() {
                (fb.to_string(), true)
            } else {
                return Err(format!(
                    "{prefix}: missing .suh tensor (tried {w_suh}, {p_suh}, {fb})"
                ));
            }
        } else {
            return Err(format!("{prefix}: missing .suh tensor (tried {w_suh}, {p_suh})"));
        }
    };

    let svh_key = if let Some(vk) = meta.and_then(|m| m.svh_key.as_ref()) {
        vk.clone()
    } else {
        let w_svh = format!("{width_prefix}.svh");
        let p_svh = format!("{prefix}.svh");
        if st.tensor_info(&w_svh).is_some() {
            w_svh
        } else if st.tensor_info(&p_svh).is_some() {
            p_svh
        } else {
            return Err(format!("{prefix}: missing .svh tensor (tried {w_svh}, {p_svh})"));
        }
    };

    let suh_info = st
        .tensor_info(&suh_key)
        .ok_or_else(|| format!("{prefix}: suh tensor {suh_key} not found"))?;
    let svh_info = st
        .tensor_info(&svh_key)
        .ok_or_else(|| format!("{prefix}: svh tensor {svh_key} not found"))?;
    if suh_info.nelems() != Some(in_features as u64) {
        return Err(format!(
            "{suh_key}: nelems {:?} != in_features {in_features}",
            suh_info.nelems()
        ));
    }
    if svh_info.nelems() != Some(out_features as u64) {
        return Err(format!(
            "{svh_key}: nelems {:?} != out_features {out_features}",
            svh_info.nelems()
        ));
    }

    let has_mul1 = check_marker_u32(st, &format!("{width_prefix}.mul1"), TRELLIS_MUL1_MAGIC)?
        || check_marker_u32(st, &format!("{prefix}.mul1"), TRELLIS_MUL1_MAGIC)?;
    let has_mcg = check_marker_u32(st, &format!("{width_prefix}.mcg"), TRELLIS_MCG_MAGIC)?
        || check_marker_u32(st, &format!("{prefix}.mcg"), TRELLIS_MCG_MAGIC)?;

    let suffix_cb = trellis_key
        .rsplit_once(".trellis.")
        .and_then(|(_, suf)| TrellisCodebook::parse_exlr8_suffix(suf).ok());

    let qcfg_cb = quant_cfg.and_then(|q| {
        if is_routed {
            q.routed_codebook.or(q.codebook)
        } else {
            q.codebook
        }
    });

    let codebook = if let Some(cb) = meta.and_then(|m| m.codebook) {
        cb
    } else if let Some(cb) = suffix_cb {
        cb
    } else if has_mcg {
        if let Some(cb) = qcfg_cb {
            cb
        } else if manifest.is_some_and(|mf| mf.default_codebook == TrellisCodebook::McgE4m3) {
            TrellisCodebook::McgE4m3
        } else {
            TrellisCodebook::Mcg
        }
    } else if has_mul1 {
        if let Some(cb) = qcfg_cb {
            cb
        } else if manifest.is_some_and(|mf| mf.default_codebook == TrellisCodebook::Mul1E4m3) {
            TrellisCodebook::Mul1E4m3
        } else {
            TrellisCodebook::Mul1F16
        }
    } else if let Some(cb) = qcfg_cb {
        cb
    } else if let Some(mf) = manifest {
        mf.default_codebook
    } else {
        TrellisCodebook::ThreeInst
    };

    let spec = TrellisTensorSpec {
        name: prefix.to_string(),
        trellis_key: trellis_key.to_string(),
        suh_key,
        svh_key,
        suh_dtype: suh_info.dtype,
        svh_dtype: svh_info.dtype,
        codebook,
        bits,
        in_features,
        out_features,
        had_k: select_hadamard_dim(in_features),
        had_n: select_hadamard_dim(out_features),
        shared_suh,
        trellis_nbytes: tinfo.nbytes,
        is_dax: st.tensor_is_dax(trellis_key),
    };
    spec.validate()?;
    Ok(spec)
}

fn resolve_fp8_spec(
    st: &SafetensorsModel,
    prefix: &str,
    weight_key: &str,
    scale_inv_key: &str,
) -> Result<Fp8Block128Spec, String> {
    let winfo = st
        .tensor_info(weight_key)
        .ok_or_else(|| format!("missing FP8 weight {weight_key}"))?;
    let sinfo = st
        .tensor_info(scale_inv_key)
        .ok_or_else(|| format!("missing FP8 scale_inv {scale_inv_key}"))?;
    if !matches!(winfo.dtype, SafetensorsDtype::F8E4M3 | SafetensorsDtype::U8) {
        return Err(format!(
            "{weight_key}: expected F8_E4M3/U8 dtype, got {:?}",
            winfo.dtype
        ));
    }
    if winfo.shape.len() != 2 {
        return Err(format!(
            "{weight_key}: expected 2D FP8 weight shape [N, K], got {:?}",
            winfo.shape
        ));
    }
    let out_features = usize::try_from(winfo.shape[0])
        .map_err(|_| format!("{weight_key}: out_features overflow"))?;
    let in_features = usize::try_from(winfo.shape[1])
        .map_err(|_| format!("{weight_key}: in_features overflow"))?;
    let spec = Fp8Block128Spec {
        name: prefix.to_string(),
        weight_key: weight_key.to_string(),
        scale_inv_key: scale_inv_key.to_string(),
        scale_dtype: sinfo.dtype,
        out_features,
        in_features,
        block_n: FP8_BLOCK128_DIM,
        block_k: FP8_BLOCK128_DIM,
        weight_nbytes: winfo.nbytes,
        scale_nbytes: sinfo.nbytes,
        is_dax: st.tensor_is_dax(weight_key),
    };
    spec.validate()?;
    Ok(spec)
}

fn resolve_int8_g64_spec(
    st: &SafetensorsModel,
    prefix: &str,
    weight_key: &str,
    scale_key: &str,
    group_size: usize,
) -> Result<Int8G64Spec, String> {
    let winfo = st
        .tensor_info(weight_key)
        .ok_or_else(|| format!("missing Int8G64 weight {weight_key}"))?;
    let sinfo = st
        .tensor_info(scale_key)
        .ok_or_else(|| format!("missing Int8G64 scales {scale_key}"))?;
    if winfo.dtype != SafetensorsDtype::I8 {
        return Err(format!(
            "{weight_key}: expected I8 dtype, got {:?}",
            winfo.dtype
        ));
    }
    if winfo.shape.len() != 2 {
        return Err(format!(
            "{weight_key}: expected 2D Int8G64 weight shape [N, K], got {:?}",
            winfo.shape
        ));
    }
    let out_features = usize::try_from(winfo.shape[0])
        .map_err(|_| format!("{weight_key}: out_features overflow"))?;
    let in_features = usize::try_from(winfo.shape[1])
        .map_err(|_| format!("{weight_key}: in_features overflow"))?;
    let spec = Int8G64Spec {
        name: prefix.to_string(),
        weight_key: weight_key.to_string(),
        scale_key: scale_key.to_string(),
        scale_dtype: sinfo.dtype,
        out_features,
        in_features,
        group_size,
        weight_nbytes: winfo.nbytes,
        scale_nbytes: sinfo.nbytes,
        is_dax: st.tensor_is_dax(weight_key),
    };
    spec.validate()?;
    Ok(spec)
}

fn resolve_mxfp8_spec(
    st: &SafetensorsModel,
    prefix: &str,
    weight_key: &str,
    e8m0_key: &str,
) -> Result<MxFp8Spec, String> {
    let winfo = st
        .tensor_info(weight_key)
        .ok_or_else(|| format!("missing MXFP8 weight {weight_key}"))?;
    let sinfo = st
        .tensor_info(e8m0_key)
        .ok_or_else(|| format!("missing MXFP8 e8m0 {e8m0_key}"))?;
    if !matches!(winfo.dtype, SafetensorsDtype::F8E4M3 | SafetensorsDtype::U8) {
        return Err(format!(
            "{weight_key}: expected F8_E4M3/U8 dtype for MXFP8, got {:?}",
            winfo.dtype
        ));
    }
    if sinfo.dtype != SafetensorsDtype::U8 {
        return Err(format!(
            "{e8m0_key}: expected U8 dtype for MXFP8 e8m0 scales, got {:?}",
            sinfo.dtype
        ));
    }
    if winfo.shape.len() != 2 {
        return Err(format!(
            "{weight_key}: expected 2D MXFP8 weight shape [N, K], got {:?}",
            winfo.shape
        ));
    }
    let out_features = usize::try_from(winfo.shape[0])
        .map_err(|_| format!("{weight_key}: out_features overflow"))?;
    let in_features = usize::try_from(winfo.shape[1])
        .map_err(|_| format!("{weight_key}: in_features overflow"))?;
    let spec = MxFp8Spec {
        name: prefix.to_string(),
        weight_key: weight_key.to_string(),
        e8m0_key: e8m0_key.to_string(),
        out_features,
        in_features,
        group_size: MXFP8_GROUP_SIZE,
        weight_nbytes: winfo.nbytes,
        e8m0_nbytes: sinfo.nbytes,
        is_dax: st.tensor_is_dax(weight_key),
    };
    spec.validate()?;
    Ok(spec)
}

fn find_scale_key(st: &SafetensorsModel, prefix: &str, meta: Option<&Exlr8MatrixMeta>) -> Option<String> {
    if let Some(sk) = meta.and_then(|m| m.scale_key.as_ref()) {
        if st.tensor_info(sk).is_some() {
            return Some(sk.clone());
        }
    }
    for suffix in ["s8", "scales", "weight_scale", "scale", "weight_scale_inv"] {
        let cand = format!("{prefix}.{suffix}");
        if st.tensor_info(&cand).is_some() {
            return Some(cand);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn inspect_matrix_any_cfg(
    st: &SafetensorsModel,
    prefixes: &[&str],
    manifest: Option<&Exlr8Manifest>,
    shared_suh_fallback: Option<&str>,
    width_hint: Option<u8>,
    quant_cfg: Option<&Exl3QuantizationConfig>,
    is_routed: bool,
) -> Result<Glm53MatrixSpec, String> {
    let mut last_err = String::new();
    for &p in prefixes {
        match Exl3ModelMap::inspect_matrix_with_quant_cfg(
            st,
            p,
            manifest,
            shared_suh_fallback,
            width_hint,
            quant_cfg,
            is_routed,
        ) {
            Ok(spec) => return Ok(spec),
            Err(e) => last_err = e,
        }
    }
    Err(format!(
        "missing matrix for candidates {prefixes:?}: {last_err}"
    ))
}

impl Exl3ModelMap {
    pub fn inspect_matrix(
        st: &SafetensorsModel,
        prefix: &str,
        manifest: Option<&Exlr8Manifest>,
        shared_suh_fallback: Option<&str>,
        width_hint: Option<u8>,
    ) -> Result<Glm53MatrixSpec, String> {
        Self::inspect_matrix_with_quant_cfg(
            st,
            prefix,
            manifest,
            shared_suh_fallback,
            width_hint,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inspect_matrix_with_quant_cfg(
        st: &SafetensorsModel,
        prefix: &str,
        manifest: Option<&Exlr8Manifest>,
        shared_suh_fallback: Option<&str>,
        width_hint: Option<u8>,
        quant_cfg: Option<&Exl3QuantizationConfig>,
        is_routed: bool,
    ) -> Result<Glm53MatrixSpec, String> {
        let meta = manifest.and_then(|mf| {
            mf.matrices.get(prefix).or_else(|| {
                width_hint.and_then(|b| mf.matrices.get(&format!("{prefix}.k{b}")))
            })
        });
        let eff_bits = meta.and_then(|m| m.bits).or(width_hint);

        if let Some(m) = meta {
            if let Some(wk) = &m.weight_key {
                if wk.ends_with(".trellis") || m.format.to_ascii_lowercase().contains("trellis")
                    || m.format.to_ascii_lowercase().contains("exlr8")
                {
                    let wp = wk.strip_suffix(".trellis").unwrap_or(prefix);
                    return resolve_any_trellis_spec(
                        st,
                        prefix,
                        wk,
                        wp,
                        manifest,
                        Some(m),
                        shared_suh_fallback,
                        quant_cfg,
                        is_routed,
                    );
                }
                if let Some(info) = st.tensor_info(wk) {
                    if info.dtype == SafetensorsDtype::F8E4M3 {
                        let sk = m
                            .scale_key
                            .clone()
                            .unwrap_or_else(|| format!("{prefix}.weight_scale_inv"));
                        return Ok(Glm53MatrixSpec::Fp8E4m3Block128(resolve_fp8_spec(
                            st, prefix, wk, &sk,
                        )?));
                    }
                    if info.dtype == SafetensorsDtype::I8 {
                        let sk = find_scale_key(st, prefix, Some(m))
                            .ok_or_else(|| format!("{prefix}: missing Int8G64 scale tensor"))?;
                        let gs = m.group_size.unwrap_or(INT8_G64_GROUP_SIZE);
                        return Ok(Glm53MatrixSpec::Int8G64(resolve_int8_g64_spec(
                            st, prefix, wk, &sk, gs,
                        )?));
                    }
                }
            }
        }

        if let Some(b) = eff_bits {
            let wp = format!("{prefix}.k{b}");
            let tk = format!("{wp}.trellis");
            if st.tensor_info(&tk).is_some() {
                return resolve_any_trellis_spec(
                    st,
                    prefix,
                    &tk,
                    &wp,
                    manifest,
                    meta,
                    shared_suh_fallback,
                    quant_cfg,
                    is_routed,
                );
            }
        }

        for cb_suf in [
            "mul1",
            "mul1-f16",
            "pmul1x",
            "pmul1x-f16",
            "pmcgx",
            "pmcgx-f16",
            "mcg-f16",
        ] {
            let suff_key = format!("{prefix}.trellis.{cb_suf}");
            if st.tensor_info(&suff_key).is_some() {
                return resolve_any_trellis_spec(
                    st,
                    prefix,
                    &suff_key,
                    prefix,
                    manifest,
                    meta,
                    shared_suh_fallback,
                    quant_cfg,
                    is_routed,
                );
            }
        }

        let plain_trellis = format!("{prefix}.trellis");
        if st.tensor_info(&plain_trellis).is_some() {
            return resolve_any_trellis_spec(
                st,
                prefix,
                &plain_trellis,
                prefix,
                manifest,
                meta,
                shared_suh_fallback,
                quant_cfg,
                is_routed,
            );
        }

        let q8_key = format!("{prefix}.q8");
        let s8_key = format!("{prefix}.s8");
        if st.tensor_info(&q8_key).is_some() && st.tensor_info(&s8_key).is_some() {
            let gs = meta.and_then(|m| m.group_size).unwrap_or(INT8_G64_GROUP_SIZE);
            return Ok(Glm53MatrixSpec::Int8G64(resolve_int8_g64_spec(
                st, prefix, &q8_key, &s8_key, gs,
            )?));
        }

        let fp8_key = format!("{prefix}.fp8");
        let e8m0_key = format!("{prefix}.e8m0");
        let fp8_scale_key = format!("{prefix}.scale");
        if st.tensor_info(&fp8_key).is_some() && st.tensor_info(&e8m0_key).is_some() {
            return Ok(Glm53MatrixSpec::MxFp8(resolve_mxfp8_spec(
                st, prefix, &fp8_key, &e8m0_key,
            )?));
        }
        if st.tensor_info(&fp8_key).is_some() && st.tensor_info(&fp8_scale_key).is_some() {
            return Ok(Glm53MatrixSpec::Fp8E4m3Block128(resolve_fp8_spec(
                st,
                prefix,
                &fp8_key,
                &fp8_scale_key,
            )?));
        }

        let weight_key = format!("{prefix}.weight");
        let qweight_key = format!("{prefix}.qweight");
        let bf16_key = format!("{prefix}.bf16");
        let fp32_key = format!("{prefix}.fp32");
        let cand_w = if st.tensor_info(&weight_key).is_some() {
            Some(weight_key.as_str())
        } else if st.tensor_info(&qweight_key).is_some() {
            Some(qweight_key.as_str())
        } else if st.tensor_info(&bf16_key).is_some() {
            Some(bf16_key.as_str())
        } else if st.tensor_info(&fp32_key).is_some() {
            Some(fp32_key.as_str())
        } else if st.tensor_info(prefix).is_some() {
            Some(prefix)
        } else {
            None
        };

        if let Some(wk) = cand_w {
            let info = st
                .tensor_info(wk)
                .ok_or_else(|| format!("tensor {wk} vanished"))?;
            match info.dtype {
                SafetensorsDtype::F8E4M3 => {
                    let sk = meta
                        .and_then(|m| m.scale_key.clone())
                        .unwrap_or_else(|| format!("{prefix}.weight_scale_inv"));
                    return Ok(Glm53MatrixSpec::Fp8E4m3Block128(resolve_fp8_spec(
                        st, prefix, wk, &sk,
                    )?));
                }
                SafetensorsDtype::I8 => {
                    let sk = find_scale_key(st, prefix, meta)
                        .ok_or_else(|| format!("{prefix}: missing Int8G64 scale tensor"))?;
                    let gs = meta.and_then(|m| m.group_size).unwrap_or(INT8_G64_GROUP_SIZE);
                    return Ok(Glm53MatrixSpec::Int8G64(resolve_int8_g64_spec(
                        st, prefix, wk, &sk, gs,
                    )?));
                }
                SafetensorsDtype::F32 | SafetensorsDtype::F16 | SafetensorsDtype::BF16 => {
                    return Ok(Glm53MatrixSpec::Dense(DenseTensorSpec {
                        name: prefix.to_string(),
                        key: wk.to_string(),
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        nbytes: info.nbytes,
                        is_dax: st.tensor_is_dax(wk),
                    }));
                }
                other => {
                    return Err(format!(
                        "{wk}: unsupported matrix weight dtype {other:?}"
                    ));
                }
            }
        }

        Err(format!("matrix {prefix} not found in safetensors model"))
    }

    pub fn resolve_matrix<'a>(
        st: &'a SafetensorsModel,
        spec: &Glm53MatrixSpec,
    ) -> Result<Glm53MatrixView<'a>, String> {
        spec.resolve_view(st)
    }

    pub fn from_safetensors(
        st: &SafetensorsModel,
        cfg: &Glm53Config,
        manifest: Option<&Exlr8Manifest>,
    ) -> Result<Self, String> {
        Self::from_safetensors_with_quant_cfg(st, cfg, manifest, None)
    }

    pub fn from_safetensors_with_quant_cfg(
        st: &SafetensorsModel,
        cfg: &Glm53Config,
        manifest: Option<&Exlr8Manifest>,
        quant_cfg: Option<&Exl3QuantizationConfig>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        if cfg.arch != Glm53Arch::GlmDsa {
            return Err(format!(
                "Exl3ModelMap targets glm-dsa (744B), got {:?}",
                cfg.arch
            ));
        }

        let format = if manifest.is_some() {
            Glm53WeightFormat::Exlr8
        } else {
            Glm53WeightFormat::Exl3Safetensors
        };

        let token_embd = Self::inspect_matrix_with_quant_cfg(
            st,
            "model.embed_tokens",
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let output_norm = dense_spec_req(st, "model.norm.weight")?;
        let output = Self::inspect_matrix_with_quant_cfg(
            st,
            "lm_head",
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )
        .unwrap_or_else(|_| token_embd.clone());

        let mut total_dense_bytes = token_embd
            .total_bytes()
            .saturating_add(output_norm.nbytes)
            .saturating_add(if output != token_embd {
                output.total_bytes()
            } else {
                0
            });
        let mut total_routed_bytes = 0usize;
        let mut dax_tensor_count = usize::from(token_embd.is_dax())
            + usize::from(output_norm.is_dax)
            + usize::from(output.is_dax());
        let mut total_tensor_count = 3usize;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let (lt, db, rb, dc, tc) = map_exl3_layer(st, cfg, manifest, quant_cfg, il, false)?;
            total_dense_bytes = total_dense_bytes.saturating_add(db);
            total_routed_bytes = total_routed_bytes.saturating_add(rb);
            dax_tensor_count += dc;
            total_tensor_count += tc;
            layers.push(lt);
        }

        let mut total_mtp_bytes = 0usize;
        let mtp = if cfg.has_mtp() {
            let bid = cfg.n_layer;
            let lp = format!("model.layers.{bid}");
            let eh_proj = Self::inspect_matrix_with_quant_cfg(
                st,
                &format!("{lp}.eh_proj"),
                manifest,
                None,
                None,
                quant_cfg,
                false,
            )?;
            let enorm = dense_spec_req(st, &format!("{lp}.enorm.weight"))?;
            let hnorm = dense_spec_req(st, &format!("{lp}.hnorm.weight"))?;
            let embed_tokens = Self::inspect_matrix_with_quant_cfg(
                st,
                &format!("{lp}.embed_tokens"),
                manifest,
                None,
                None,
                quant_cfg,
                false,
            )
            .ok();
            let shared_head_norm = dense_spec_opt_any(
                st,
                &[
                    &format!("{lp}.shared_head.norm.weight"),
                    &format!("{lp}.shared_head_norm.weight"),
                ],
            );
            let shared_head_head = Self::inspect_matrix_with_quant_cfg(
                st,
                &format!("{lp}.shared_head.head"),
                manifest,
                None,
                None,
                quant_cfg,
                false,
            )
            .ok();
            let (layer, db, rb, dc, tc) = map_exl3_layer(st, cfg, manifest, quant_cfg, bid, true)?;

            total_mtp_bytes = eh_proj
                .total_bytes()
                .saturating_add(enorm.nbytes)
                .saturating_add(hnorm.nbytes)
                .saturating_add(embed_tokens.as_ref().map_or(0, Glm53MatrixSpec::total_bytes))
                .saturating_add(shared_head_norm.as_ref().map_or(0, |d| d.nbytes))
                .saturating_add(shared_head_head.as_ref().map_or(0, Glm53MatrixSpec::total_bytes))
                .saturating_add(db)
                .saturating_add(rb);
            dax_tensor_count += usize::from(eh_proj.is_dax())
                + usize::from(enorm.is_dax)
                + usize::from(hnorm.is_dax)
                + embed_tokens.as_ref().map_or(0, |m| usize::from(m.is_dax()))
                + shared_head_norm.as_ref().map_or(0, |d| usize::from(d.is_dax))
                + shared_head_head.as_ref().map_or(0, |m| usize::from(m.is_dax()))
                + dc;
            total_tensor_count += 3
                + usize::from(embed_tokens.is_some())
                + usize::from(shared_head_norm.is_some())
                + usize::from(shared_head_head.is_some())
                + tc;

            Some(Exl3MtpTensors {
                block_id: bid,
                eh_proj,
                enorm,
                hnorm,
                embed_tokens,
                shared_head_norm,
                shared_head_head,
                layer,
            })
        } else {
            None
        };

        Ok(Self {
            format,
            token_embd,
            output_norm,
            output,
            layers,
            mtp,
            total_dense_bytes,
            total_routed_bytes,
            total_mtp_bytes,
            dax_tensor_count,
            total_tensor_count,
        })
    }
}

fn map_exl3_layer(
    st: &SafetensorsModel,
    cfg: &Glm53Config,
    manifest: Option<&Exlr8Manifest>,
    quant_cfg: Option<&Exl3QuantizationConfig>,
    il: usize,
    is_mtp: bool,
) -> Result<(Exl3LayerTensors, usize, usize, usize, usize), String> {
    let lp = format!("model.layers.{il}");
    let input_layernorm = dense_spec_req(st, &format!("{lp}.input_layernorm.weight"))?;
    let post_attention_layernorm =
        dense_spec_req(st, &format!("{lp}.post_attention_layernorm.weight"))?;

    let mut dense_bytes = input_layernorm.nbytes.saturating_add(post_attention_layernorm.nbytes);
    let mut routed_bytes = 0usize;
    let mut dax_cnt =
        usize::from(input_layernorm.is_dax) + usize::from(post_attention_layernorm.is_dax);
    let mut total_cnt = 2usize;

    let ap = format!("{lp}.self_attn");
    let q_a_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
        st,
        &format!("{ap}.q_a_proj"),
        manifest,
        None,
        None,
        quant_cfg,
        false,
    )?;
    let q_a_layernorm = dense_spec_req(st, &format!("{ap}.q_a_layernorm.weight"))?;
    let q_b_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
        st,
        &format!("{ap}.q_b_proj"),
        manifest,
        None,
        None,
        quant_cfg,
        false,
    )?;
    let kv_a_proj_with_mqa = Exl3ModelMap::inspect_matrix_with_quant_cfg(
        st,
        &format!("{ap}.kv_a_proj_with_mqa"),
        manifest,
        None,
        None,
        quant_cfg,
        false,
    )?;
    let kv_a_layernorm = dense_spec_req(st, &format!("{ap}.kv_a_layernorm.weight"))?;
    let kv_b_proj = match Exl3ModelMap::inspect_matrix_with_quant_cfg(
        st,
        &format!("{ap}.kv_b_proj"),
        manifest,
        None,
        None,
        quant_cfg,
        false,
    ) {
        Ok(m) => Exl3KvBProj::Unified(m),
        Err(_) => {
            let k_b = Exl3ModelMap::inspect_matrix_with_quant_cfg(
                st,
                &format!("{ap}.k_b_proj"),
                manifest,
                None,
                None,
                quant_cfg,
                false,
            )?;
            let v_b = Exl3ModelMap::inspect_matrix_with_quant_cfg(
                st,
                &format!("{ap}.v_b_proj"),
                manifest,
                None,
                None,
                quant_cfg,
                false,
            )?;
            Exl3KvBProj::Split { k_b, v_b }
        }
    };
    let o_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
        st,
        &format!("{ap}.o_proj"),
        manifest,
        None,
        None,
        quant_cfg,
        false,
    )?;

    let (kvb_dax, kvb_cnt) = kv_b_proj.count_tensors();
    dense_bytes = dense_bytes
        .saturating_add(q_a_proj.total_bytes())
        .saturating_add(q_a_layernorm.nbytes)
        .saturating_add(q_b_proj.total_bytes())
        .saturating_add(kv_a_proj_with_mqa.total_bytes())
        .saturating_add(kv_a_layernorm.nbytes)
        .saturating_add(kv_b_proj.total_bytes())
        .saturating_add(o_proj.total_bytes());
    dax_cnt += usize::from(q_a_proj.is_dax())
        + usize::from(q_a_layernorm.is_dax)
        + usize::from(q_b_proj.is_dax())
        + usize::from(kv_a_proj_with_mqa.is_dax())
        + usize::from(kv_a_layernorm.is_dax)
        + kvb_dax
        + usize::from(o_proj.is_dax());
    total_cnt += 6 + kvb_cnt;

    let ip = format!("{ap}.indexer");
    let has_opt_idx = st.tensor_info(&format!("{ip}.k_norm.weight")).is_some();
    let need_indexer = !is_mtp && cfg.is_indexer_full(il);
    let indexer = if need_indexer || has_opt_idx {
        let k_norm_weight = dense_spec_req(st, &format!("{ip}.k_norm.weight"))?;
        let k_norm_bias = dense_spec_req(st, &format!("{ip}.k_norm.bias"))?;
        let proj = inspect_matrix_any_cfg(
            st,
            &[&format!("{ip}.weights_proj"), &format!("{ip}.proj")],
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let attn_k = inspect_matrix_any_cfg(
            st,
            &[&format!("{ip}.wk"), &format!("{ip}.k_proj")],
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let attn_q_b = inspect_matrix_any_cfg(
            st,
            &[&format!("{ip}.wq_b"), &format!("{ip}.q_b_proj")],
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        dense_bytes = dense_bytes
            .saturating_add(k_norm_weight.nbytes)
            .saturating_add(k_norm_bias.nbytes)
            .saturating_add(proj.total_bytes())
            .saturating_add(attn_k.total_bytes())
            .saturating_add(attn_q_b.total_bytes());
        dax_cnt += usize::from(k_norm_weight.is_dax)
            + usize::from(k_norm_bias.is_dax)
            + usize::from(proj.is_dax())
            + usize::from(attn_k.is_dax())
            + usize::from(attn_q_b.is_dax());
        total_cnt += 5;
        Some(Exl3IndexerTensors {
            k_norm_weight,
            k_norm_bias,
            proj,
            attn_k,
            attn_q_b,
        })
    } else {
        None
    };

    let attn = Exl3MlaAttnTensors {
        q_a_proj,
        q_a_layernorm,
        q_b_proj,
        kv_a_proj_with_mqa,
        kv_a_layernorm,
        kv_b_proj,
        o_proj,
        indexer,
    };

    let mp = format!("{lp}.mlp");
    let mlp = if !is_mtp && cfg.is_dense_layer(il) {
        let gate_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
            st,
            &format!("{mp}.gate_proj"),
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let up_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
            st,
            &format!("{mp}.up_proj"),
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let down_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
            st,
            &format!("{mp}.down_proj"),
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        dense_bytes = dense_bytes
            .saturating_add(gate_proj.total_bytes())
            .saturating_add(up_proj.total_bytes())
            .saturating_add(down_proj.total_bytes());
        dax_cnt += usize::from(gate_proj.is_dax())
            + usize::from(up_proj.is_dax())
            + usize::from(down_proj.is_dax());
        total_cnt += 3;
        Exl3LayerMlpTensors::Dense {
            gate_proj,
            up_proj,
            down_proj,
        }
    } else {
        let router = Exl3ModelMap::inspect_matrix_with_quant_cfg(
            st,
            &format!("{mp}.gate"),
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let router_bias = dense_spec_opt_any(
            st,
            &[
                &format!("{mp}.gate.e_score_correction_bias"),
                &format!("{mp}.e_score_correction_bias"),
            ],
        );
        let shared_gate = Exl3ModelMap::inspect_matrix_with_quant_cfg(
            st,
            &format!("{mp}.shared_experts.gate_proj"),
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let shared_up = Exl3ModelMap::inspect_matrix_with_quant_cfg(
            st,
            &format!("{mp}.shared_experts.up_proj"),
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let shared_down = Exl3ModelMap::inspect_matrix_with_quant_cfg(
            st,
            &format!("{mp}.shared_experts.down_proj"),
            manifest,
            None,
            None,
            quant_cfg,
            false,
        )?;
        let shared_layer_suh = dense_spec_opt_any(
            st,
            &[
                &format!("{mp}.experts.suh"),
                &format!("{mp}.experts.gate_up.suh"),
            ],
        );
        let lowrank_a = dense_spec_opt_any(
            st,
            &[&format!("{mp}.lowrank_a"), &format!("{mp}.lowrank_a.weight")],
        );
        let lowrank_b = dense_spec_opt_any(
            st,
            &[&format!("{mp}.lowrank_b"), &format!("{mp}.lowrank_b.weight")],
        );
        let shared_suh_key_ref = shared_layer_suh.as_ref().map(|d| d.key.as_str());

        dense_bytes = dense_bytes
            .saturating_add(router.total_bytes())
            .saturating_add(router_bias.as_ref().map_or(0, |d| d.nbytes))
            .saturating_add(shared_gate.total_bytes())
            .saturating_add(shared_up.total_bytes())
            .saturating_add(shared_down.total_bytes())
            .saturating_add(shared_layer_suh.as_ref().map_or(0, |d| d.nbytes))
            .saturating_add(lowrank_a.as_ref().map_or(0, |d| d.nbytes))
            .saturating_add(lowrank_b.as_ref().map_or(0, |d| d.nbytes));
        dax_cnt += usize::from(router.is_dax())
            + router_bias.as_ref().map_or(0, |d| usize::from(d.is_dax))
            + usize::from(shared_gate.is_dax())
            + usize::from(shared_up.is_dax())
            + usize::from(shared_down.is_dax())
            + shared_layer_suh.as_ref().map_or(0, |d| usize::from(d.is_dax))
            + lowrank_a.as_ref().map_or(0, |d| usize::from(d.is_dax))
            + lowrank_b.as_ref().map_or(0, |d| usize::from(d.is_dax));
        total_cnt += 4
            + usize::from(router_bias.is_some())
            + usize::from(shared_layer_suh.is_some())
            + usize::from(lowrank_a.is_some())
            + usize::from(lowrank_b.is_some());

        let mut experts = Vec::with_capacity(cfg.n_expert);
        for eid in 0..cfg.n_expert {
            let ew = manifest
                .map(|mf| mf.expert_width(il, eid))
                .unwrap_or(Exlr8ExpertWidth {
                    gate_bits: 4,
                    up_bits: 4,
                    down_bits: 4,
                    tier: Exlr8PlacementTier::OptanePool,
                });
            let g_hint = manifest.map(|_| ew.gate_bits);
            let u_hint = manifest.map(|_| ew.up_bits);
            let d_hint = manifest.map(|_| ew.down_bits);
            let ep = format!("{mp}.experts.{eid}");
            let gate_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
                st,
                &format!("{ep}.gate_proj"),
                manifest,
                shared_suh_key_ref,
                g_hint,
                quant_cfg,
                true,
            )?;
            let up_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
                st,
                &format!("{ep}.up_proj"),
                manifest,
                shared_suh_key_ref,
                u_hint,
                quant_cfg,
                true,
            )?;
            let down_proj = Exl3ModelMap::inspect_matrix_with_quant_cfg(
                st,
                &format!("{ep}.down_proj"),
                manifest,
                None,
                d_hint,
                quant_cfg,
                true,
            )?;
            let tier = match ew.tier {
                Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => ew.tier,
                Exlr8PlacementTier::OptanePool | Exlr8PlacementTier::OptanePmem0 => {
                    safetensors_tensor_tier(st, gate_proj.primary_key())
                }
            };
            routed_bytes = routed_bytes
                .saturating_add(gate_proj.total_bytes())
                .saturating_add(up_proj.total_bytes())
                .saturating_add(down_proj.total_bytes());
            dax_cnt += usize::from(gate_proj.is_dax())
                + usize::from(up_proj.is_dax())
                + usize::from(down_proj.is_dax());
            total_cnt += 3;
            experts.push(Exl3ExpertTensors {
                expert_id: eid,
                tier,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        Exl3LayerMlpTensors::SparseMoE {
            router,
            router_bias,
            shared_gate,
            shared_up,
            shared_down,
            shared_layer_suh,
            lowrank_a,
            lowrank_b,
            experts,
        }
    };

    Ok((
        Exl3LayerTensors {
            layer: il,
            input_layernorm,
            post_attention_layernorm,
            attn,
            mlp,
        },
        dense_bytes,
        routed_bytes,
        dax_cnt,
        total_cnt,
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exlr8V4VocabTensors {
    pub embed_tokens: Glm53MatrixSpec,
    pub lm_head: Glm53MatrixSpec,
    pub norm_weight: DenseTensorSpec,
}

impl Exlr8V4VocabTensors {
    pub fn from_safetensors(
        st: &SafetensorsModel,
        manifest: Option<&Exlr8Manifest>,
    ) -> Result<Self, String> {
        let embed_tokens = inspect_matrix_any_cfg(
            st,
            &["embed_tokens", "model.embed_tokens"],
            manifest,
            None,
            None,
            None,
            false,
        )?;
        let lm_head = inspect_matrix_any_cfg(
            st,
            &["lm_head", "output"],
            manifest,
            None,
            None,
            None,
            false,
        )
        .unwrap_or_else(|_| embed_tokens.clone());
        let norm_weight = dense_spec_opt_any(st, &["norm.weight", "model.norm.weight"])
            .ok_or_else(|| "exlr8-vocab missing norm.weight".to_string())?;
        Ok(Self {
            embed_tokens,
            lm_head,
            norm_weight,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exlr8V4DenseLayerMap {
    pub layer: usize,
    pub is_mtp: bool,
    pub input_layernorm: DenseTensorSpec,
    pub post_attention_layernorm: DenseTensorSpec,
    pub attn: Exl3MlaAttnTensors,
    pub dense_mlp: Option<(Glm53MatrixSpec, Glm53MatrixSpec, Glm53MatrixSpec)>,
    pub router: Option<Glm53MatrixSpec>,
    pub router_bias: Option<DenseTensorSpec>,
    pub mtp_eh_proj: Option<Glm53MatrixSpec>,
    pub mtp_enorm: Option<DenseTensorSpec>,
    pub mtp_hnorm: Option<DenseTensorSpec>,
    pub mtp_shared_head_norm: Option<DenseTensorSpec>,
}

impl Exlr8V4DenseLayerMap {
    pub fn from_safetensors(
        st: &SafetensorsModel,
        cfg: &Glm53Config,
        manifest: Option<&Exlr8Manifest>,
        layer: usize,
        is_mtp: bool,
    ) -> Result<Self, String> {
        let input_layernorm = dense_spec_req(st, "input_layernorm.weight")?;
        let post_attention_layernorm = dense_spec_req(st, "post_attention_layernorm.weight")?;

        let q_a_proj = inspect_matrix_any_cfg(
            st,
            &["self_attn.q_a_proj", "q_a_proj"],
            manifest,
            None,
            None,
            None,
            false,
        )?;
        let q_a_layernorm = dense_spec_opt_any(
            st,
            &["self_attn.q_a_layernorm.weight", "q_a_layernorm.weight"],
        )
        .ok_or_else(|| format!("exlr8-dense-{layer:03}: missing q_a_layernorm.weight"))?;
        let q_b_proj = inspect_matrix_any_cfg(
            st,
            &["self_attn.q_b_proj", "q_b_proj"],
            manifest,
            None,
            None,
            None,
            false,
        )?;
        let kv_a_proj_with_mqa = inspect_matrix_any_cfg(
            st,
            &["self_attn.kv_a_proj_with_mqa", "kv_a_proj_with_mqa"],
            manifest,
            None,
            None,
            None,
            false,
        )?;
        let kv_a_layernorm = dense_spec_opt_any(
            st,
            &["self_attn.kv_a_layernorm.weight", "kv_a_layernorm.weight"],
        )
        .ok_or_else(|| format!("exlr8-dense-{layer:03}: missing kv_a_layernorm.weight"))?;
        let kv_b_proj = match inspect_matrix_any_cfg(
            st,
            &["self_attn.kv_b_proj", "kv_b_proj"],
            manifest,
            None,
            None,
            None,
            false,
        ) {
            Ok(m) => Exl3KvBProj::Unified(m),
            Err(_) => {
                let k_b = inspect_matrix_any_cfg(
                    st,
                    &["self_attn.k_b_proj", "k_b_proj"],
                    manifest,
                    None,
                    None,
                    None,
                    false,
                )?;
                let v_b = inspect_matrix_any_cfg(
                    st,
                    &["self_attn.v_b_proj", "v_b_proj"],
                    manifest,
                    None,
                    None,
                    None,
                    false,
                )?;
                Exl3KvBProj::Split { k_b, v_b }
            }
        };
        let o_proj = inspect_matrix_any_cfg(
            st,
            &["self_attn.o_proj", "o_proj"],
            manifest,
            None,
            None,
            None,
            false,
        )?;

        let has_idx = st.tensor_info("self_attn.indexer.k_norm.weight").is_some()
            || st.tensor_info("indexer.k_norm.weight").is_some();
        let need_idx = !is_mtp && cfg.is_indexer_full(layer);
        let indexer = if need_idx || has_idx {
            let k_norm_weight = dense_spec_opt_any(
                st,
                &[
                    "self_attn.indexer.k_norm.weight",
                    "indexer.k_norm.weight",
                ],
            )
            .ok_or_else(|| format!("exlr8-dense-{layer:03}: missing indexer.k_norm.weight"))?;
            let k_norm_bias = dense_spec_opt_any(
                st,
                &["self_attn.indexer.k_norm.bias", "indexer.k_norm.bias"],
            )
            .ok_or_else(|| format!("exlr8-dense-{layer:03}: missing indexer.k_norm.bias"))?;
            let proj = inspect_matrix_any_cfg(
                st,
                &[
                    "self_attn.indexer.weights_proj",
                    "indexer.weights_proj",
                    "self_attn.indexer.proj",
                    "indexer.proj",
                ],
                manifest,
                None,
                None,
                None,
                false,
            )?;
            let attn_k = inspect_matrix_any_cfg(
                st,
                &[
                    "self_attn.indexer.wk",
                    "indexer.wk",
                    "self_attn.indexer.k_proj",
                    "indexer.k_proj",
                ],
                manifest,
                None,
                None,
                None,
                false,
            )?;
            let attn_q_b = inspect_matrix_any_cfg(
                st,
                &[
                    "self_attn.indexer.wq_b",
                    "indexer.wq_b",
                    "self_attn.indexer.q_b_proj",
                    "indexer.q_b_proj",
                ],
                manifest,
                None,
                None,
                None,
                false,
            )?;
            Some(Exl3IndexerTensors {
                k_norm_weight,
                k_norm_bias,
                proj,
                attn_k,
                attn_q_b,
            })
        } else {
            None
        };

        let attn = Exl3MlaAttnTensors {
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            o_proj,
            indexer,
        };

        let dense_mlp = if !is_mtp && cfg.is_dense_layer(layer) {
            let g = inspect_matrix_any_cfg(
                st,
                &["mlp.gate_proj", "gate_proj"],
                manifest,
                None,
                None,
                None,
                false,
            )?;
            let u = inspect_matrix_any_cfg(
                st,
                &["mlp.up_proj", "up_proj"],
                manifest,
                None,
                None,
                None,
                false,
            )?;
            let d = inspect_matrix_any_cfg(
                st,
                &["mlp.down_proj", "down_proj"],
                manifest,
                None,
                None,
                None,
                false,
            )?;
            Some((g, u, d))
        } else {
            None
        };

        let router = if dense_mlp.is_none() {
            inspect_matrix_any_cfg(st, &["mlp.gate", "gate"], manifest, None, None, None, false)
                .ok()
        } else {
            None
        };
        let router_bias = dense_spec_opt_any(
            st,
            &[
                "mlp.gate.e_score_correction_bias",
                "mlp.e_score_correction_bias",
                "gate.e_score_correction_bias",
            ],
        );

        let (mtp_eh_proj, mtp_enorm, mtp_hnorm, mtp_shared_head_norm) = if is_mtp {
            let eh = inspect_matrix_any_cfg(
                st,
                &["eh_proj", "mtp.eh_proj"],
                manifest,
                None,
                None,
                None,
                false,
            )?;
            let en = dense_spec_req(st, "enorm.weight")?;
            let hn = dense_spec_req(st, "hnorm.weight")?;
            let shn =
                dense_spec_opt_any(st, &["shared_head.norm.weight", "shared_head_norm.weight"]);
            (Some(eh), Some(en), Some(hn), shn)
        } else {
            (None, None, None, None)
        };

        Ok(Self {
            layer,
            is_mtp,
            input_layernorm,
            post_attention_layernorm,
            attn,
            dense_mlp,
            router,
            router_bias,
            mtp_eh_proj,
            mtp_enorm,
            mtp_hnorm,
            mtp_shared_head_norm,
        })
    }
}

fn detect_store_proj_codebook(
    st: &SafetensorsModel,
    shared: bool,
    proj_name: &str,
) -> Option<TrellisCodebook> {
    let base = if shared {
        format!("shared.trellis.{proj_name}")
    } else {
        format!("trellis.{proj_name}")
    };
    let dot_prefix = format!("{base}.");
    for key in &st.tensor_order {
        if key.starts_with("__pad.") {
            continue;
        }
        if key == &base {
            return Some(TrellisCodebook::McgE4m3);
        }
        if let Some(suf) = key.strip_prefix(&dot_prefix) {
            if let Ok(cb) = TrellisCodebook::parse_exlr8_suffix(suf) {
                return Some(cb);
            }
        }
    }
    None
}

pub struct Exlr8V4WidthStore {
    pub layer: usize,
    pub bits: u8,
    pub path: PathBuf,
    pub tier: Exlr8PlacementTier,
    pub is_dax: bool,
    pub model: SafetensorsModel,
    pub gate_codebook: TrellisCodebook,
    pub up_codebook: TrellisCodebook,
    pub down_codebook: TrellisCodebook,
    pub shared_gate_codebook: Option<TrellisCodebook>,
    pub shared_up_codebook: Option<TrellisCodebook>,
    pub shared_down_codebook: Option<TrellisCodebook>,
}

impl Exlr8V4WidthStore {
    pub fn open(layer: usize, bits: u8, path: &Path) -> Result<Self, String> {
        if !is_valid_trellis_bits(bits) {
            return Err(format!(
                "exlr8 width store {}: invalid bits={bits}",
                path.display()
            ));
        }
        let model = SafetensorsModel::open(path)
            .map_err(|e| format!("failed opening exlr8 width store {}: {e}", path.display()))?;
        let shard = model
            .shards
            .first()
            .ok_or_else(|| format!("exlr8 width store {} has no shard", path.display()))?;
        let tier = classify_mount_path_str(&shard.canonical_path.to_string_lossy());
        let is_dax = shard.is_dax();
        let gate_codebook = detect_store_proj_codebook(&model, false, "gate")
            .unwrap_or(TrellisCodebook::Mul1E4m3);
        let up_codebook =
            detect_store_proj_codebook(&model, false, "up").unwrap_or(gate_codebook);
        let down_codebook =
            detect_store_proj_codebook(&model, false, "down").unwrap_or(gate_codebook);
        let shared_gate_codebook = detect_store_proj_codebook(&model, true, "gate");
        let shared_up_codebook = detect_store_proj_codebook(&model, true, "up");
        let shared_down_codebook = detect_store_proj_codebook(&model, true, "down");
        Ok(Self {
            layer,
            bits,
            path: path.to_path_buf(),
            tier,
            is_dax,
            model,
            gate_codebook,
            up_codebook,
            down_codebook,
            shared_gate_codebook,
            shared_up_codebook,
            shared_down_codebook,
        })
    }

    pub fn codebook_for(&self, shared: bool, proj: usize) -> Result<TrellisCodebook, String> {
        if shared {
            let cb = match proj {
                EXLR8_PROJ_GATE => self.shared_gate_codebook.unwrap_or(self.gate_codebook),
                EXLR8_PROJ_UP => self.shared_up_codebook.unwrap_or(self.up_codebook),
                EXLR8_PROJ_DOWN => self.shared_down_codebook.unwrap_or(self.down_codebook),
                other => {
                    return Err(format!(
                        "exlr8 width store L{} k{}: invalid proj {other}",
                        self.layer, self.bits
                    ));
                }
            };
            return Ok(cb);
        }
        match proj {
            EXLR8_PROJ_GATE => Ok(self.gate_codebook),
            EXLR8_PROJ_UP => Ok(self.up_codebook),
            EXLR8_PROJ_DOWN => Ok(self.down_codebook),
            other => Err(format!(
                "exlr8 width store L{} k{}: invalid proj {other}",
                self.layer, self.bits
            )),
        }
    }

    pub fn slice_abs(&self, abs_file_offset: u64, byte_len: usize) -> Result<&[u8], String> {
        let shard = self
            .model
            .shards
            .first()
            .ok_or_else(|| format!("exlr8 width store L{} k{} missing shard", self.layer, self.bits))?;
        let mmap = shard.mmap().ok_or_else(|| {
            format!(
                "exlr8 width store {} is not mmap-backed (cannot zero-copy slice)",
                self.path.display()
            )
        })?;
        mmap.slice(abs_file_offset, byte_len)
    }
}

pub struct Exlr8V4ExpertIndex {
    pub layer: usize,
    pub path: PathBuf,
    pub model: SafetensorsModel,
    pub n_experts: usize,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub n_units: usize,
    pub n_blocks_in: usize,
    pub available_routed_bits: Vec<u8>,
    pub available_shared_bits: Vec<u8>,
}

impl Exlr8V4ExpertIndex {
    pub fn open(layer: usize, path: &Path) -> Result<Self, String> {
        let model = SafetensorsModel::open(path)
            .map_err(|e| format!("failed opening exlr8 index {}: {e}", path.display()))?;
        let sin_info = model
            .tensor_info("signs.in")
            .ok_or_else(|| format!("{}: missing signs.in", path.display()))?;
        let sout_info = model
            .tensor_info("signs.out")
            .ok_or_else(|| format!("{}: missing signs.out", path.display()))?;
        if sin_info.dtype != SafetensorsDtype::I8 || sout_info.dtype != SafetensorsDtype::I8 {
            return Err(format!(
                "{}: signs.in/signs.out must be I8, got {:?}/{:?}",
                path.display(),
                sin_info.dtype,
                sout_info.dtype
            ));
        }
        let hidden_dim = usize::try_from(
            sin_info
                .nelems()
                .ok_or_else(|| format!("{}: signs.in nelems overflow", path.display()))?,
        )
        .map_err(|_| format!("{}: hidden_dim overflow", path.display()))?;
        if hidden_dim == 0
            || hidden_dim % EXLR8_UNIT_DIM != 0
            || sout_info.nelems() != Some(hidden_dim as u64)
        {
            return Err(format!(
                "{}: invalid signs dims hidden_dim={hidden_dim} sout={:?}",
                path.display(),
                sout_info.shape
            ));
        }
        let n_blocks_in = hidden_dim / EXLR8_UNIT_DIM;

        let mut available_routed_bits = Vec::new();
        let mut available_shared_bits = Vec::new();
        let mut n_experts = 0usize;
        let mut n_units = 0usize;

        for b in [1u8, 2, 3, 4, 5, 6] {
            let rkey = format!("k{b}.index");
            if let Some(info) = model.tensor_info(&rkey) {
                if info.dtype != SafetensorsDtype::I64
                    || info.shape.len() != 4
                    || info.shape[1] != 3
                    || info.shape[3] != 2
                {
                    return Err(format!(
                        "{}: {rkey} expected I64 [n_exp, 3, n_units, 2], got {:?} {:?}",
                        path.display(),
                        info.dtype,
                        info.shape
                    ));
                }
                let ne = usize::try_from(info.shape[0])
                    .map_err(|_| format!("{}: {rkey} n_experts overflow", path.display()))?;
                let nu = usize::try_from(info.shape[2])
                    .map_err(|_| format!("{}: {rkey} n_units overflow", path.display()))?;
                if ne == 0 || nu == 0 {
                    return Err(format!("{}: {rkey} empty shape {:?}", path.display(), info.shape));
                }
                if n_experts == 0 {
                    n_experts = ne;
                    n_units = nu;
                } else if n_experts != ne || n_units != nu {
                    return Err(format!(
                        "{}: {rkey} dims ({ne}, {nu}) != ({n_experts}, {n_units})",
                        path.display()
                    ));
                }
                available_routed_bits.push(b);
            }
            let skey = format!("shared.k{b}.index");
            if let Some(info) = model.tensor_info(&skey) {
                if info.dtype != SafetensorsDtype::I64
                    || info.shape.len() != 4
                    || info.shape[0] != 1
                    || info.shape[1] != 3
                    || info.shape[3] != 2
                {
                    return Err(format!(
                        "{}: {skey} expected I64 [1, 3, n_units, 2], got {:?} {:?}",
                        path.display(),
                        info.dtype,
                        info.shape
                    ));
                }
                let nu = usize::try_from(info.shape[2])
                    .map_err(|_| format!("{}: {skey} n_units overflow", path.display()))?;
                if n_units == 0 {
                    n_units = nu;
                } else if n_units != nu {
                    return Err(format!(
                        "{}: {skey} n_units {nu} != {n_units}",
                        path.display()
                    ));
                }
                available_shared_bits.push(b);
            }
        }
        if available_routed_bits.is_empty() && available_shared_bits.is_empty() {
            return Err(format!(
                "{}: no k*.index or shared.k*.index tensors found",
                path.display()
            ));
        }
        let inter_dim = n_units
            .checked_mul(EXLR8_UNIT_DIM)
            .ok_or_else(|| format!("{}: inter_dim overflow", path.display()))?;

        Ok(Self {
            layer,
            path: path.to_path_buf(),
            model,
            n_experts,
            hidden_dim,
            inter_dim,
            n_units,
            n_blocks_in,
            available_routed_bits,
            available_shared_bits,
        })
    }

    pub fn signs_in_raw(&self) -> Result<&[u8], String> {
        self.model
            .tensor_bytes("signs.in")
            .ok_or_else(|| format!("exlr8 index L{}: signs.in not mapped", self.layer))
    }

    pub fn signs_out_raw(&self) -> Result<&[u8], String> {
        self.model
            .tensor_bytes("signs.out")
            .ok_or_else(|| format!("exlr8 index L{}: signs.out not mapped", self.layer))
    }

    pub fn unit_file_span(
        &self,
        shared: bool,
        bits: u8,
        expert: usize,
        proj: usize,
        unit: usize,
    ) -> Result<(u64, usize), String> {
        let max_exp = if shared { 1 } else { self.n_experts };
        if expert >= max_exp || proj >= 3 || unit >= self.n_units {
            return Err(format!(
                "exlr8 index L{} out of bounds shared={shared} e={expert}/{max_exp} proj={proj}/3 unit={unit}/{}",
                self.layer, self.n_units
            ));
        }
        let key = if shared {
            format!("shared.k{bits}.index")
        } else {
            format!("k{bits}.index")
        };
        let bytes = self
            .model
            .tensor_bytes(&key)
            .ok_or_else(|| format!("exlr8 index L{}: missing {key}", self.layer))?;
        let slot = ((expert * 3 + proj) * self.n_units + unit) * 2;
        let off_byte = slot * 8;
        if off_byte + 16 > bytes.len() {
            return Err(format!(
                "exlr8 index L{} {key} byte offset {} out of range {}",
                self.layer,
                off_byte + 16,
                bytes.len()
            ));
        }
        let abs_off_i64 = i64::from_le_bytes([
            bytes[off_byte],
            bytes[off_byte + 1],
            bytes[off_byte + 2],
            bytes[off_byte + 3],
            bytes[off_byte + 4],
            bytes[off_byte + 5],
            bytes[off_byte + 6],
            bytes[off_byte + 7],
        ]);
        let byte_len_i64 = i64::from_le_bytes([
            bytes[off_byte + 8],
            bytes[off_byte + 9],
            bytes[off_byte + 10],
            bytes[off_byte + 11],
            bytes[off_byte + 12],
            bytes[off_byte + 13],
            bytes[off_byte + 14],
            bytes[off_byte + 15],
        ]);
        let abs_off = u64::try_from(abs_off_i64).map_err(|_| {
            format!(
                "exlr8 index L{} {key}: negative abs_file_offset {abs_off_i64}",
                self.layer
            )
        })?;
        let byte_len = usize::try_from(byte_len_i64).map_err(|_| {
            format!(
                "exlr8 index L{} {key}: negative byte_len {byte_len_i64}",
                self.layer
            )
        })?;
        Ok((abs_off, byte_len))
    }

    fn scale_tensor_raw<'a>(
        &'a self,
        shared: bool,
        bits: u8,
        proj_name: &str,
        field: &str,
        qheal: Option<&'a Exlr8QhealOverlay>,
    ) -> Result<(&'a [u8], SafetensorsDtype), String> {
        let key = if shared {
            format!("shared.k{bits}.{proj_name}.{field}")
        } else {
            format!("k{bits}.{proj_name}.{field}")
        };
        let info = self
            .model
            .tensor_info(&key)
            .ok_or_else(|| format!("exlr8 index L{}: missing scale tensor {key}", self.layer))?;
        if let Some(ov) = qheal {
            if let Some(ov_bytes) = ov.expert_override_bytes(self.layer, shared, bits, proj_name, field) {
                if ov_bytes.len() != info.nbytes {
                    return Err(format!(
                        "exlr8 qheal override L{} {key} len {} != base {}",
                        self.layer,
                        ov_bytes.len(),
                        info.nbytes
                    ));
                }
                return Ok((ov_bytes, info.dtype));
            }
        }
        let raw = self
            .model
            .tensor_bytes(&key)
            .ok_or_else(|| format!("exlr8 index L{}: tensor {key} not mapped", self.layer))?;
        Ok((raw, info.dtype))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_gate_up_su_block_f32(
        &self,
        shared: bool,
        bits: u8,
        is_up: bool,
        expert: usize,
        qheal: Option<&Exlr8QhealOverlay>,
        out: &mut [f32],
    ) -> Result<(), String> {
        let max_exp = if shared { 1 } else { self.n_experts };
        if expert >= max_exp || out.len() != self.n_blocks_in {
            return Err(format!(
                "decode_gate_up_su_block_f32 L{} shape mismatch e={expert}/{max_exp} out={}/{}",
                self.layer,
                out.len(),
                self.n_blocks_in
            ));
        }
        let proj_name = if is_up { "up" } else { "gate" };
        let (raw, dtype) = self.scale_tensor_raw(shared, bits, proj_name, "su_block", qheal)?;
        let row_bytes = self.n_blocks_in * dtype.elem_bytes();
        let start = expert * row_bytes;
        let end = start + row_bytes;
        if end > raw.len() {
            return Err(format!(
                "decode_gate_up_su_block_f32 L{} range {start}..{end} > {}",
                self.layer,
                raw.len()
            ));
        }
        decode_safetensors_vec_f32(&raw[start..end], dtype, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_gate_up_svh_f32(
        &self,
        shared: bool,
        bits: u8,
        is_up: bool,
        expert: usize,
        qheal: Option<&Exlr8QhealOverlay>,
        out: &mut [f32],
    ) -> Result<(), String> {
        let max_exp = if shared { 1 } else { self.n_experts };
        if expert >= max_exp || out.len() != self.inter_dim {
            return Err(format!(
                "decode_gate_up_svh_f32 L{} shape mismatch e={expert}/{max_exp} out={}/{}",
                self.layer,
                out.len(),
                self.inter_dim
            ));
        }
        let proj_name = if is_up { "up" } else { "gate" };
        let (raw, dtype) = self.scale_tensor_raw(shared, bits, proj_name, "svh", qheal)?;
        let row_bytes = self.inter_dim * dtype.elem_bytes();
        let start = expert * row_bytes;
        let end = start + row_bytes;
        if end > raw.len() {
            return Err(format!(
                "decode_gate_up_svh_f32 L{} range {start}..{end} > {}",
                self.layer,
                raw.len()
            ));
        }
        decode_safetensors_vec_f32(&raw[start..end], dtype, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_gate_up_svh_unit_f32(
        &self,
        shared: bool,
        bits: u8,
        is_up: bool,
        expert: usize,
        unit: usize,
        qheal: Option<&Exlr8QhealOverlay>,
        out_128: &mut [f32],
    ) -> Result<(), String> {
        let max_exp = if shared { 1 } else { self.n_experts };
        if expert >= max_exp || unit >= self.n_units || out_128.len() != EXLR8_UNIT_DIM {
            return Err(format!(
                "decode_gate_up_svh_unit_f32 L{} shape mismatch e={expert}/{max_exp} unit={unit}/{} out={}",
                self.layer,
                self.n_units,
                out_128.len()
            ));
        }
        let proj_name = if is_up { "up" } else { "gate" };
        let (raw, dtype) = self.scale_tensor_raw(shared, bits, proj_name, "svh", qheal)?;
        let elem_b = dtype.elem_bytes();
        let row_bytes = self.inter_dim * elem_b;
        let unit_b = EXLR8_UNIT_DIM * elem_b;
        let start = expert * row_bytes + unit * unit_b;
        let end = start + unit_b;
        if end > raw.len() {
            return Err(format!(
                "decode_gate_up_svh_unit_f32 L{} range {start}..{end} > {}",
                self.layer,
                raw.len()
            ));
        }
        decode_safetensors_vec_f32(&raw[start..end], dtype, out_128)
    }

    pub fn decode_down_suh_f32(
        &self,
        shared: bool,
        bits: u8,
        expert: usize,
        qheal: Option<&Exlr8QhealOverlay>,
        out: &mut [f32],
    ) -> Result<(), String> {
        let max_exp = if shared { 1 } else { self.n_experts };
        if expert >= max_exp || out.len() != self.inter_dim {
            return Err(format!(
                "decode_down_suh_f32 L{} shape mismatch e={expert}/{max_exp} out={}/{}",
                self.layer,
                out.len(),
                self.inter_dim
            ));
        }
        let (raw, dtype) = self.scale_tensor_raw(shared, bits, "down", "suh", qheal)?;
        let row_bytes = self.inter_dim * dtype.elem_bytes();
        let start = expert * row_bytes;
        let end = start + row_bytes;
        if end > raw.len() {
            return Err(format!(
                "decode_down_suh_f32 L{} range {start}..{end} > {}",
                self.layer,
                raw.len()
            ));
        }
        decode_safetensors_vec_f32(&raw[start..end], dtype, out)
    }

    pub fn decode_down_sv_block_f32(
        &self,
        shared: bool,
        bits: u8,
        expert: usize,
        qheal: Option<&Exlr8QhealOverlay>,
        out: &mut [f32],
    ) -> Result<(), String> {
        let max_exp = if shared { 1 } else { self.n_experts };
        if expert >= max_exp || out.len() != self.n_blocks_in {
            return Err(format!(
                "decode_down_sv_block_f32 L{} shape mismatch e={expert}/{max_exp} out={}/{}",
                self.layer,
                out.len(),
                self.n_blocks_in
            ));
        }
        let (raw, dtype) = self.scale_tensor_raw(shared, bits, "down", "sv_block", qheal)?;
        let row_bytes = self.n_blocks_in * dtype.elem_bytes();
        let start = expert * row_bytes;
        let end = start + row_bytes;
        if end > raw.len() {
            return Err(format!(
                "decode_down_sv_block_f32 L{} range {start}..{end} > {}",
                self.layer,
                raw.len()
            ));
        }
        decode_safetensors_vec_f32(&raw[start..end], dtype, out)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Exlr8V4UnitBinding<'a> {
    pub bytes: &'a [u8],
    pub bits: u8,
    pub codebook: TrellisCodebook,
    pub tier: Exlr8PlacementTier,
    pub is_dax: bool,
}

pub struct Exlr8V4OpenedRelease {
    pub layout: Exlr8V4ReleaseLayout,
    pub cfg: Glm53Config,
    pub manifest: Exlr8Manifest,
    pub qheal: Option<Exlr8QhealOverlay>,
    pub vocab_model: Option<SafetensorsModel>,
    pub vocab_tensors: Option<Exlr8V4VocabTensors>,
    pub dense_models: BTreeMap<usize, SafetensorsModel>,
    pub dense_layers: BTreeMap<usize, Exlr8V4DenseLayerMap>,
    pub expert_indices: BTreeMap<usize, Exlr8V4ExpertIndex>,
    pub width_stores: BTreeMap<(usize, u8), Exlr8V4WidthStore>,
}

impl Exlr8V4OpenedRelease {
    pub fn open(
        model_dir: &Path,
        extra_dirs: &[PathBuf],
        manifest_path: &Path,
        cfg_override: Option<Glm53Config>,
    ) -> Result<Self, String> {
        let cfg = match cfg_override {
            Some(c) => {
                c.validate()?;
                c
            }
            None => Glm53Config::from_hf_config_file(&model_dir.join("config.json"))?,
        };
        let (manifest, qheal) = Exlr8Manifest::from_file_with_overlay(manifest_path)?;
        let layout = Exlr8V4ReleaseLayout::discover(model_dir, extra_dirs)?;

        let (vocab_model, vocab_tensors) = match &layout.vocab_file {
            Some(vp) => {
                let st = SafetensorsModel::open(vp)
                    .map_err(|e| format!("failed opening exlr8 vocab {}: {e}", vp.display()))?;
                let vt = Exlr8V4VocabTensors::from_safetensors(&st, Some(&manifest))?;
                (Some(st), Some(vt))
            }
            None => (None, None),
        };

        let mut dense_models = BTreeMap::new();
        let mut dense_layers = BTreeMap::new();
        for (&layer, path) in &layout.dense_files {
            let is_mtp = layer >= cfg.n_layer;
            let st = SafetensorsModel::open(path)
                .map_err(|e| format!("failed opening exlr8 dense {}: {e}", path.display()))?;
            let dm = Exlr8V4DenseLayerMap::from_safetensors(
                &st,
                &cfg,
                Some(&manifest),
                layer,
                is_mtp,
            )?;
            dense_models.insert(layer, st);
            dense_layers.insert(layer, dm);
        }

        let mut expert_indices = BTreeMap::new();
        for (&layer, path) in &layout.expert_index_files {
            let idx = Exlr8V4ExpertIndex::open(layer, path)?;
            expert_indices.insert(layer, idx);
        }

        let mut width_stores = BTreeMap::new();
        for (&(layer, bits), path) in &layout.expert_width_files {
            let store = Exlr8V4WidthStore::open(layer, bits, path)?;
            width_stores.insert((layer, bits), store);
        }

        for (&layer, _) in &expert_indices {
            for req_bits in manifest.required_layer_widths(layer) {
                if !width_stores.contains_key(&(layer, req_bits)) {
                    return Err(format!(
                        "exlr8 release missing required width store experts/exlr8-layer-{layer:03}.k{req_bits}.safetensors"
                    ));
                }
            }
        }

        Ok(Self {
            layout,
            cfg,
            manifest,
            qheal,
            vocab_model,
            vocab_tensors,
            dense_models,
            dense_layers,
            expert_indices,
            width_stores,
        })
    }

    #[inline]
    pub fn dense_layer_model(&self, layer: usize) -> Option<&SafetensorsModel> {
        self.dense_models.get(&layer)
    }

    #[inline]
    pub fn dense_layer_map(&self, layer: usize) -> Option<&Exlr8V4DenseLayerMap> {
        self.dense_layers.get(&layer)
    }

    #[inline]
    pub fn expert_index(&self, layer: usize) -> Option<&Exlr8V4ExpertIndex> {
        self.expert_indices.get(&layer)
    }

    pub fn decode_dense_norm_f32(
        &self,
        layer: usize,
        spec: &DenseTensorSpec,
        out: &mut [f32],
    ) -> Result<(), String> {
        if let Some(ref ov) = self.qheal {
            if ov.apply_dense_norm_override(layer, &spec.key, spec.dtype, out)? {
                return Ok(());
            }
        }
        let st = self
            .dense_models
            .get(&layer)
            .ok_or_else(|| format!("exlr8 dense model missing for layer {layer}"))?;
        let raw = st
            .tensor_bytes(&spec.key)
            .ok_or_else(|| format!("exlr8 dense L{layer} tensor {} not mapped", spec.key))?;
        decode_safetensors_vec_f32(raw, spec.dtype, out)
    }

    pub fn decode_vocab_norm_f32(&self, out: &mut [f32]) -> Result<(), String> {
        let vt = self
            .vocab_tensors
            .as_ref()
            .ok_or_else(|| "exlr8 release has no vocab shard".to_string())?;
        if let Some(ref ov) = self.qheal {
            if let Some(raw) = ov.vocab_override_bytes(&vt.norm_weight.key) {
                return decode_safetensors_vec_f32(raw, vt.norm_weight.dtype, out);
            }
        }
        let st = self
            .vocab_model
            .as_ref()
            .ok_or_else(|| "exlr8 release has no vocab model".to_string())?;
        let raw = st
            .tensor_bytes(&vt.norm_weight.key)
            .ok_or_else(|| format!("exlr8 vocab {} not mapped", vt.norm_weight.key))?;
        decode_safetensors_vec_f32(raw, vt.norm_weight.dtype, out)
    }

    pub fn resolve_expert_unit(
        &self,
        layer: usize,
        shared: bool,
        expert: usize,
        proj: usize,
        unit: usize,
    ) -> Result<Exlr8V4UnitBinding<'_>, String> {
        let idx = self
            .expert_indices
            .get(&layer)
            .ok_or_else(|| format!("exlr8 expert index missing for layer {layer}"))?;
        let bits = self.manifest.unit_width_for(layer, shared, expert, proj, unit);
        let (abs_off, byte_len) = idx.unit_file_span(shared, bits, expert, proj, unit)?;
        let store = self
            .width_stores
            .get(&(layer, bits))
            .ok_or_else(|| format!("exlr8 width store missing for L{layer} k{bits}"))?;
        let bytes = store.slice_abs(abs_off, byte_len)?;
        let codebook = store.codebook_for(shared, proj)?;
        Ok(Exlr8V4UnitBinding {
            bytes,
            bits,
            codebook,
            tier: store.tier,
            is_dax: store.is_dax,
        })
    }

    pub fn fill_expert_units<'a>(
        &'a self,
        layer: usize,
        shared: bool,
        expert: usize,
        proj: usize,
        out: &mut Vec<Exlr8V4UnitBinding<'a>>,
    ) -> Result<(), String> {
        let idx = self
            .expert_indices
            .get(&layer)
            .ok_or_else(|| format!("exlr8 expert index missing for layer {layer}"))?;
        out.clear();
        for u in 0..idx.n_units {
            out.push(self.resolve_expert_unit(layer, shared, expert, proj, u)?);
        }
        Ok(())
    }

    pub fn expert_primary_tier(&self, layer: usize, expert: usize) -> Exlr8PlacementTier {
        let down_bits = self
            .manifest
            .unit_width_for(layer, false, expert, EXLR8_PROJ_DOWN, 0);
        if let Some(store) = self.width_stores.get(&(layer, down_bits)) {
            return store.tier;
        }
        let gate_bits = self
            .manifest
            .unit_width_for(layer, false, expert, EXLR8_PROJ_GATE, 0);
        if let Some(store) = self.width_stores.get(&(layer, gate_bits)) {
            return store.tier;
        }
        Exlr8PlacementTier::OptanePool
    }

    pub fn store_tier_counts(&self) -> (usize, usize) {
        let mut pool = 0usize;
        let mut pmem0 = 0usize;
        for store in self.width_stores.values() {
            match store.tier {
                Exlr8PlacementTier::OptanePmem0 => pmem0 += 1,
                _ => pool += 1,
            }
        }
        (pool, pmem0)
    }
}
