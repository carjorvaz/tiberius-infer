use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::gguf::{
    GgmlType, GgufArray, GgufModel, GgufValue, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION,
};

pub const MAX_LORA_RANK: usize = 256;
pub const MAX_LORA_SCALE: f32 = 2.0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraTensorLoc {
    pub name: String,
    pub ggml_type: GgmlType,
    pub dims: Vec<u64>,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraPairSpec {
    pub base_name: String,
    pub lora_a_name: String,
    pub lora_b_name: String,
    pub a_type: GgmlType,
    pub b_type: GgmlType,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub n_experts: usize,
    pub is_3d_experts: bool,
    pub a_nbytes: usize,
    pub b_nbytes: usize,
}

enum LoraBacking {
    Gguf(GgufModel),
    OwnedBytes {
        buf: Vec<u8>,
        locs: BTreeMap<String, (usize, usize)>,
    },
    OwnedMap(BTreeMap<String, Vec<u8>>),
}

pub struct LoraAdapter {
    backing: LoraBacking,
    adapter_type: String,
    architecture: Option<String>,
    name: Option<String>,
    alpha: Option<f32>,
    pairs: BTreeMap<String, LoraPairSpec>,
    hash_u64: u64,
}

impl LoraAdapter {
    pub fn open(path: &Path) -> Result<Self, String> {
        let gguf = GgufModel::open(path)
            .map_err(|e| format!("failed to open LoRA GGUF {}: {e}", path.display()))?;
        Self::from_gguf_owned(gguf)
    }

    pub fn from_gguf_owned(gguf: GgufModel) -> Result<Self, String> {
        let (adapter_type, architecture, name, alpha) = parse_lora_meta(&gguf.metadata)?;
        let mut raw_specs = Vec::with_capacity(gguf.tensors.len());
        for info in gguf.tensors.values() {
            raw_specs.push(LoraTensorLoc {
                name: info.name.clone(),
                ggml_type: info.ggml_type,
                dims: info.dims.clone(),
                offset: info.file_offset,
                nbytes: info.nbytes,
            });
        }
        let pairs = build_pairs(&raw_specs)?;
        let backing = LoraBacking::Gguf(gguf);
        let hash_u64 = compute_adapter_hash(
            architecture.as_deref(),
            alpha,
            &pairs,
            |tname| backing_tensor_bytes_copy(&backing, tname),
        )?;
        Ok(Self {
            backing,
            adapter_type,
            architecture,
            name,
            alpha,
            pairs,
            hash_u64,
        })
    }

    pub fn from_gguf(gguf: &GgufModel) -> Result<Self, String> {
        let (adapter_type, architecture, name, alpha) = parse_lora_meta(&gguf.metadata)?;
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
        let pairs = build_pairs(&raw_specs)?;
        let backing = LoraBacking::OwnedMap(owned);
        let hash_u64 = compute_adapter_hash(
            architecture.as_deref(),
            alpha,
            &pairs,
            |tname| backing_tensor_bytes_copy(&backing, tname),
        )?;
        Ok(Self {
            backing,
            adapter_type,
            architecture,
            name,
            alpha,
            pairs,
            hash_u64,
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (metadata, raw_specs) = parse_gguf_bytes(bytes)?;
        let (adapter_type, architecture, name, alpha) = parse_lora_meta(&metadata)?;
        let pairs = build_pairs(&raw_specs)?;
        let mut locs = BTreeMap::new();
        for spec in &raw_specs {
            locs.insert(spec.name.clone(), (spec.offset, spec.nbytes));
        }
        let backing = LoraBacking::OwnedBytes {
            buf: bytes.to_vec(),
            locs,
        };
        let hash_u64 = compute_adapter_hash(
            architecture.as_deref(),
            alpha,
            &pairs,
            |tname| backing_tensor_bytes_copy(&backing, tname),
        )?;
        Ok(Self {
            backing,
            adapter_type,
            architecture,
            name,
            alpha,
            pairs,
            hash_u64,
        })
    }

    #[inline]
    pub fn adapter_type(&self) -> &str {
        &self.adapter_type
    }

    #[inline]
    pub fn architecture(&self) -> Option<&str> {
        self.architecture.as_deref()
    }

    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    #[inline]
    pub fn alpha(&self) -> Option<f32> {
        self.alpha
    }

    #[inline]
    pub fn pairs(&self) -> &BTreeMap<String, LoraPairSpec> {
        &self.pairs
    }

    #[inline]
    pub fn pair(&self, base_name: &str) -> Option<&LoraPairSpec> {
        self.pairs.get(base_name)
    }

    #[inline]
    pub fn adapter_hash_u64(&self) -> u64 {
        self.hash_u64
    }

    #[inline]
    pub fn effective_base_scale(&self, rank: usize) -> f32 {
        match self.alpha {
            Some(a) if rank > 0 => a / (rank as f32),
            _ => 1.0,
        }
    }

    pub fn num_2d_pairs(&self) -> usize {
        self.pairs.values().filter(|p| !p.is_3d_experts).count()
    }

    pub fn num_3d_pairs(&self) -> usize {
        self.pairs.values().filter(|p| p.is_3d_experts).count()
    }

    pub fn max_rank_2d(&self) -> usize {
        self.pairs
            .values()
            .filter(|p| !p.is_3d_experts)
            .map(|p| p.rank)
            .max()
            .unwrap_or(0)
    }

    pub fn total_2d_fp32_bytes(&self) -> usize {
        self.pairs
            .values()
            .filter(|p| !p.is_3d_experts)
            .fold(0usize, |acc, p| {
                let elems = p
                    .rank
                    .saturating_mul(p.in_dim.saturating_add(p.out_dim));
                acc.saturating_add(elems.saturating_mul(4))
            })
    }

    pub fn load_pair_f32(&self, base_name: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
        let spec = self
            .pairs
            .get(base_name)
            .ok_or_else(|| format!("LoRA pair '{base_name}' not found"))?;
        if spec.is_3d_experts {
            return Err(format!(
                "LoRA pair '{base_name}' is 3D routed experts (n_experts={}); use load_pair_expert_f32",
                spec.n_experts
            ));
        }
        let a_raw = backing_tensor_bytes_copy(&self.backing, &spec.lora_a_name)?;
        let b_raw = backing_tensor_bytes_copy(&self.backing, &spec.lora_b_name)?;

        let a_elems = spec
            .rank
            .checked_mul(spec.in_dim)
            .ok_or_else(|| format!("LoRA '{base_name}' A elem overflow"))?;
        let b_elems = spec
            .rank
            .checked_mul(spec.out_dim)
            .ok_or_else(|| format!("LoRA '{base_name}' B elem overflow"))?;

        let a_row_major = decode_floats(spec.a_type, &a_raw, a_elems)?;
        let b_row_major = decode_floats(spec.b_type, &b_raw, b_elems)?;

        let base_scale = self.effective_base_scale(spec.rank);
        let mut b_transposed_scaled = vec![0.0f32; b_elems];
        for o in 0..spec.out_dim {
            let src_row = o * spec.rank;
            for k in 0..spec.rank {
                b_transposed_scaled[k * spec.out_dim + o] = base_scale * b_row_major[src_row + k];
            }
        }
        Ok((a_row_major, b_transposed_scaled))
    }

    pub fn load_pair_expert_f32(
        &self,
        base_name: &str,
        expert_idx: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let spec = self
            .pairs
            .get(base_name)
            .ok_or_else(|| format!("LoRA pair '{base_name}' not found"))?;
        if !spec.is_3d_experts {
            if expert_idx == 0 {
                return self.load_pair_f32(base_name);
            }
            return Err(format!(
                "LoRA pair '{base_name}' is 2D, invalid expert_idx={expert_idx}"
            ));
        }
        if expert_idx >= spec.n_experts {
            return Err(format!(
                "LoRA pair '{base_name}' expert_idx={expert_idx} >= n_experts={}",
                spec.n_experts
            ));
        }
        let a_raw = backing_tensor_bytes_copy(&self.backing, &spec.lora_a_name)?;
        let b_raw = backing_tensor_bytes_copy(&self.backing, &spec.lora_b_name)?;

        let a_elems = spec
            .rank
            .checked_mul(spec.in_dim)
            .ok_or_else(|| format!("LoRA '{base_name}' A slice overflow"))?;
        let b_elems = spec
            .rank
            .checked_mul(spec.out_dim)
            .ok_or_else(|| format!("LoRA '{base_name}' B slice overflow"))?;
        let a_slice_bytes = spec
            .a_type
            .nbytes(a_elems)
            .map_err(|e| format!("LoRA '{base_name}' A nbytes: {e}"))?;
        let b_slice_bytes = spec
            .b_type
            .nbytes(b_elems)
            .map_err(|e| format!("LoRA '{base_name}' B nbytes: {e}"))?;

        let a_off = expert_idx
            .checked_mul(a_slice_bytes)
            .ok_or_else(|| "LoRA A expert offset overflow".to_string())?;
        let b_off = expert_idx
            .checked_mul(b_slice_bytes)
            .ok_or_else(|| "LoRA B expert offset overflow".to_string())?;
        if a_off + a_slice_bytes > a_raw.len() || b_off + b_slice_bytes > b_raw.len() {
            return Err(format!(
                "LoRA '{base_name}' expert {expert_idx} slice out of bounds"
            ));
        }

        let a_row_major = decode_floats(spec.a_type, &a_raw[a_off..a_off + a_slice_bytes], a_elems)?;
        let b_row_major = decode_floats(spec.b_type, &b_raw[b_off..b_off + b_slice_bytes], b_elems)?;

        let base_scale = self.effective_base_scale(spec.rank);
        let mut b_transposed_scaled = vec![0.0f32; b_elems];
        for o in 0..spec.out_dim {
            let src_row = o * spec.rank;
            for k in 0..spec.rank {
                b_transposed_scaled[k * spec.out_dim + o] = base_scale * b_row_major[src_row + k];
            }
        }
        Ok((a_row_major, b_transposed_scaled))
    }
}

pub fn validate_lora_scale(scale: f32) -> Result<f32, String> {
    if !scale.is_finite() {
        return Err(format!("invalid lora_scale={scale}: must be finite"));
    }
    if !(0.0..=MAX_LORA_SCALE).contains(&scale) {
        return Err(format!(
            "invalid lora_scale={scale}: must be in 0.0..={MAX_LORA_SCALE}"
        ));
    }
    if scale == 0.0 {
        Ok(0.0)
    } else {
        Ok(scale)
    }
}

#[inline]
pub fn adapter_cache_key(adapter_hash: u64, scale: f32) -> u64 {
    if !scale.is_finite() || scale == 0.0 {
        return 0;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in b"TI_LORA_KEY_V1" {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for b in adapter_hash.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for b in scale.to_bits().to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut z = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if z == 0 { 1 } else { z }
}

fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn compute_adapter_hash<F>(
    arch: Option<&str>,
    alpha: Option<f32>,
    pairs: &BTreeMap<String, LoraPairSpec>,
    mut get_bytes: F,
) -> Result<u64, String>
where
    F: FnMut(&str) -> Result<Vec<u8>, String>,
{
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_update(&mut h, b"TI_LORA_ADAPTER_V1");
    match arch {
        Some(s) => {
            fnv1a_update(&mut h, &[1]);
            fnv1a_update(&mut h, &(s.len() as u64).to_le_bytes());
            fnv1a_update(&mut h, s.as_bytes());
        }
        None => fnv1a_update(&mut h, &[0]),
    }
    match alpha {
        Some(a) => {
            fnv1a_update(&mut h, &[1]);
            fnv1a_update(&mut h, &a.to_bits().to_le_bytes());
        }
        None => fnv1a_update(&mut h, &[0]),
    }
    fnv1a_update(&mut h, &(pairs.len() as u64).to_le_bytes());
    for (base, spec) in pairs {
        fnv1a_update(&mut h, &(base.len() as u64).to_le_bytes());
        fnv1a_update(&mut h, base.as_bytes());
        fnv1a_update(&mut h, &(spec.in_dim as u64).to_le_bytes());
        fnv1a_update(&mut h, &(spec.out_dim as u64).to_le_bytes());
        fnv1a_update(&mut h, &(spec.rank as u64).to_le_bytes());
        fnv1a_update(&mut h, &(spec.n_experts as u64).to_le_bytes());
        fnv1a_update(&mut h, &(spec.a_type as u32).to_le_bytes());
        fnv1a_update(&mut h, &(spec.b_type as u32).to_le_bytes());
        fnv1a_update(&mut h, &(spec.a_nbytes as u64).to_le_bytes());
        fnv1a_update(&mut h, &(spec.b_nbytes as u64).to_le_bytes());
        if !spec.is_3d_experts {
            let a_data = get_bytes(&spec.lora_a_name)?;
            let b_data = get_bytes(&spec.lora_b_name)?;
            let a_head = a_data.len().min(64);
            let b_head = b_data.len().min(64);
            fnv1a_update(&mut h, &a_data[..a_head]);
            fnv1a_update(&mut h, &a_data[a_data.len() - a_head..]);
            fnv1a_update(&mut h, &b_data[..b_head]);
            fnv1a_update(&mut h, &b_data[b_data.len() - b_head..]);
        }
    }
    if h == 0 {
        h = 1;
    }
    Ok(h)
}

fn parse_alpha_val(v: &GgufValue) -> Option<f32> {
    if let Some(f) = v.as_f32() {
        return Some(f);
    }
    if let Some(u) = v.as_u64() {
        return Some(u as f32);
    }
    if let Some(i) = v.as_i32() {
        return Some(i as f32);
    }
    None
}

fn parse_lora_meta(
    metadata: &BTreeMap<String, GgufValue>,
) -> Result<(String, Option<String>, Option<String>, Option<f32>), String> {
    if let Some(gt) = metadata.get("general.type").and_then(GgufValue::as_str) {
        if gt != "adapter" {
            return Err(format!("expected general.type=\"adapter\", got \"{gt}\""));
        }
    }
    let adapter_type = metadata
        .get("adapter.type")
        .and_then(GgufValue::as_str)
        .or_else(|| {
            metadata
                .get("general.adapter.type")
                .and_then(GgufValue::as_str)
        })
        .ok_or_else(|| "LoRA GGUF missing adapter.type (or general.adapter.type)".to_string())?
        .to_string();
    if adapter_type != "lora" {
        return Err(format!(
            "expected adapter.type=\"lora\", got \"{adapter_type}\""
        ));
    }
    let architecture = metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .map(str::to_string);
    let name = metadata
        .get("general.name")
        .and_then(GgufValue::as_str)
        .map(str::to_string);

    let alpha_raw = metadata
        .get("adapter.lora.alpha")
        .or_else(|| metadata.get("adapter.lora_alpha"));
    let alpha = match alpha_raw {
        Some(v) => {
            let a = parse_alpha_val(v)
                .ok_or_else(|| format!("LoRA alpha KV has unsupported type: {v:?}"))?;
            if !a.is_finite() || a <= 0.0 {
                return Err(format!("invalid LoRA alpha={a}: must be finite and > 0"));
            }
            Some(a)
        }
        None => None,
    };
    Ok((adapter_type, architecture, name, alpha))
}

fn trim_lora_dims(dims: &[u64]) -> Vec<u64> {
    let mut end = dims.len();
    while end > 2 && dims[end - 1] == 1 {
        end -= 1;
    }
    dims[..end].to_vec()
}

fn is_supported_lora_dtype(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

fn build_pairs(tensors: &[LoraTensorLoc]) -> Result<BTreeMap<String, LoraPairSpec>, String> {
    if tensors.is_empty() {
        return Err("LoRA GGUF contains no tensors".to_string());
    }
    let mut a_map: BTreeMap<String, &LoraTensorLoc> = BTreeMap::new();
    let mut b_map: BTreeMap<String, &LoraTensorLoc> = BTreeMap::new();
    for t in tensors {
        if !is_supported_lora_dtype(t.ggml_type) {
            return Err(format!(
                "LoRA tensor '{}' has unsupported ggml_type {:?} (expected F32/F16/BF16)",
                t.name, t.ggml_type
            ));
        }
        if let Some(base) = t.name.strip_suffix(".lora_a") {
            if base.is_empty() {
                return Err("LoRA tensor has empty base name for .lora_a".to_string());
            }
            if a_map.insert(base.to_string(), t).is_some() {
                return Err(format!("duplicate LoRA tensor '{base}.lora_a'"));
            }
        } else if let Some(base) = t.name.strip_suffix(".lora_b") {
            if base.is_empty() {
                return Err("LoRA tensor has empty base name for .lora_b".to_string());
            }
            if b_map.insert(base.to_string(), t).is_some() {
                return Err(format!("duplicate LoRA tensor '{base}.lora_b'"));
            }
        } else {
            return Err(format!(
                "unexpected non-LoRA tensor '{}' (expected *.lora_a or *.lora_b)",
                t.name
            ));
        }
    }

    for base in a_map.keys() {
        if !b_map.contains_key(base) {
            return Err(format!("orphan LoRA tensor '{base}.lora_a' missing .lora_b"));
        }
    }
    for base in b_map.keys() {
        if !a_map.contains_key(base) {
            return Err(format!("orphan LoRA tensor '{base}.lora_b' missing .lora_a"));
        }
    }

    let mut pairs = BTreeMap::new();
    for (base, ta) in a_map {
        let tb = b_map
            .get(&base)
            .ok_or_else(|| format!("missing .lora_b for '{base}'"))?;
        let da = trim_lora_dims(&ta.dims);
        let db = trim_lora_dims(&tb.dims);
        if da.len() != db.len() || (da.len() != 2 && da.len() != 3) {
            return Err(format!(
                "LoRA pair '{base}' invalid dims A={:?} (trimmed {:?}) B={:?} (trimmed {:?})",
                ta.dims, da, tb.dims, db
            ));
        }
        let in_dim = usize::try_from(da[0])
            .map_err(|_| format!("LoRA '{base}' in_dim overflow"))?;
        let a_rank = usize::try_from(da[1])
            .map_err(|_| format!("LoRA '{base}' A rank overflow"))?;
        let b_rank = usize::try_from(db[0])
            .map_err(|_| format!("LoRA '{base}' B rank overflow"))?;
        let out_dim = usize::try_from(db[1])
            .map_err(|_| format!("LoRA '{base}' out_dim overflow"))?;
        if in_dim == 0 || out_dim == 0 {
            return Err(format!(
                "LoRA '{base}' zero dim: in_dim={in_dim} out_dim={out_dim}"
            ));
        }
        if a_rank == 0 || b_rank == 0 {
            return Err(format!(
                "LoRA '{base}' rank must be > 0 (a_rank={a_rank}, b_rank={b_rank})"
            ));
        }
        if a_rank != b_rank {
            return Err(format!(
                "LoRA '{base}' rank mismatch: A rank={a_rank} != B rank={b_rank}"
            ));
        }
        if a_rank > MAX_LORA_RANK {
            return Err(format!(
                "LoRA '{base}' rank={a_rank} exceeds max supported {MAX_LORA_RANK}"
            ));
        }
        let (n_experts, is_3d_experts) = if da.len() == 3 {
            let ea = usize::try_from(da[2])
                .map_err(|_| format!("LoRA '{base}' A n_experts overflow"))?;
            let eb = usize::try_from(db[2])
                .map_err(|_| format!("LoRA '{base}' B n_experts overflow"))?;
            if ea == 0 || ea != eb {
                return Err(format!(
                    "LoRA '{base}' expert count mismatch: A={ea} B={eb}"
                ));
            }
            (ea, true)
        } else {
            (1, false)
        };

        pairs.insert(
            base.clone(),
            LoraPairSpec {
                base_name: base,
                lora_a_name: ta.name.clone(),
                lora_b_name: tb.name.clone(),
                a_type: ta.ggml_type,
                b_type: tb.ggml_type,
                in_dim,
                out_dim,
                rank: a_rank,
                n_experts,
                is_3d_experts,
                a_nbytes: ta.nbytes,
                b_nbytes: tb.nbytes,
            },
        );
    }
    Ok(pairs)
}

pub(crate) fn read_gguf_tensor_bytes(gguf: &GgufModel, name: &str) -> Result<Vec<u8>, String> {
    if let Some(slice) = gguf.tensor_bytes(name) {
        return Ok(slice.to_vec());
    }
    let (file, offset, nbytes) = gguf
        .tensor_file_loc(name)
        .ok_or_else(|| format!("LoRA tensor '{name}' missing from GGUF"))?;
    let mut f = file
        .try_clone()
        .map_err(|e| format!("failed to clone GGUF handle for '{name}': {e}"))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("failed to seek LoRA tensor '{name}': {e}"))?;
    let mut buf = vec![0u8; nbytes];
    f.read_exact(&mut buf)
        .map_err(|e| format!("failed to read LoRA tensor '{name}': {e}"))?;
    Ok(buf)
}

fn backing_tensor_bytes_copy(backing: &LoraBacking, name: &str) -> Result<Vec<u8>, String> {
    match backing {
        LoraBacking::Gguf(g) => read_gguf_tensor_bytes(g, name),
        LoraBacking::OwnedBytes { buf, locs } => {
            let &(off, len) = locs
                .get(name)
                .ok_or_else(|| format!("LoRA tensor '{name}' missing from byte buffer"))?;
            let end = off
                .checked_add(len)
                .ok_or_else(|| format!("LoRA tensor '{name}' slice overflow"))?;
            if end > buf.len() {
                return Err(format!(
                    "LoRA tensor '{name}' [{off}..{end}] exceeds buffer len {}",
                    buf.len()
                ));
            }
            Ok(buf[off..end].to_vec())
        }
        LoraBacking::OwnedMap(map) => map
            .get(name)
            .cloned()
            .ok_or_else(|| format!("LoRA tensor '{name}' missing from map")),
    }
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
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

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn decode_floats(ty: GgmlType, raw: &[u8], expected_elems: usize) -> Result<Vec<f32>, String> {
    let expected_bytes = ty
        .nbytes(expected_elems)
        .map_err(|e| format!("LoRA decode nbytes error: {e}"))?;
    if raw.len() != expected_bytes {
        return Err(format!(
            "LoRA decode bytes {} != expected {}",
            raw.len(),
            expected_bytes
        ));
    }
    let mut out = Vec::with_capacity(expected_elems);
    match ty {
        GgmlType::F32 => {
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        GgmlType::F16 => {
            for c in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        }
        GgmlType::BF16 => {
            for c in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        }
        other => {
            return Err(format!("unsupported LoRA decode dtype {other:?}"));
        }
    }
    Ok(out)
}

struct MemCursor<'a> {
    buf: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> MemCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            depth: 0,
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF buffer cursor overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "GGUF unexpected EOF at {} (need {n}, len {})",
                self.pos,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16, String> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i64(&mut self) -> Result<i64, String> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn str(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.u64()?)
            .map_err(|_| "GGUF string length overflow".to_string())?;
        let b = self.take(len)?;
        String::from_utf8(b.to_vec()).map_err(|_| "GGUF invalid UTF-8 string".to_string())
    }

    fn value(&mut self, vty: u32) -> Result<GgufValue, String> {
        if self.depth >= 32 {
            return Err("GGUF nested value depth exceeded".to_string());
        }
        self.depth += 1;
        let res = match vty {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.u8()? as i8)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::String(self.str()?)),
            9 => self.array(),
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            _ => Err(format!("unknown GGUF value type {vty}")),
        };
        self.depth -= 1;
        res
    }

    fn array(&mut self) -> Result<GgufValue, String> {
        let ety = self.u32()?;
        let n = usize::try_from(self.u64()?)
            .map_err(|_| "GGUF array length overflow".to_string())?;
        let arr = match ety {
            0 => GgufArray::U8(self.take(n)?.to_vec()),
            1 => GgufArray::I8(self.take(n)?.iter().map(|&b| b as i8).collect()),
            2 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.u16()?);
                }
                GgufArray::U16(v)
            }
            3 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.i16()?);
                }
                GgufArray::I16(v)
            }
            4 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.u32()?);
                }
                GgufArray::U32(v)
            }
            5 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.i32()?);
                }
                GgufArray::I32(v)
            }
            6 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.f32()?);
                }
                GgufArray::F32(v)
            }
            7 => GgufArray::Bool(self.take(n)?.iter().map(|&b| b != 0).collect()),
            8 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.str()?);
                }
                GgufArray::String(v)
            }
            9 => {
                let mut v = Vec::with_capacity(n.min(1024));
                for _ in 0..n {
                    v.push(self.value(9)?);
                }
                GgufArray::Nested(v)
            }
            10 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.u64()?);
                }
                GgufArray::U64(v)
            }
            11 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.i64()?);
                }
                GgufArray::I64(v)
            }
            12 => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.f64()?);
                }
                GgufArray::F64(v)
            }
            _ => return Err(format!("unknown GGUF array elem type {ety}")),
        };
        Ok(GgufValue::Array(arr))
    }
}

fn align_up(pos: usize, align: usize) -> Result<usize, String> {
    if align == 0 || !align.is_power_of_two() {
        return Err(format!("invalid GGUF alignment {align}"));
    }
    if align == 1 {
        Ok(pos)
    } else {
        pos.checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or_else(|| "GGUF align_up overflow".to_string())
    }
}

pub(crate) fn parse_gguf_bytes(buf: &[u8]) -> Result<(BTreeMap<String, GgufValue>, Vec<LoraTensorLoc>), String> {
    let mut cur = MemCursor::new(buf);
    if cur.take(4)? != GGUF_MAGIC {
        return Err("invalid GGUF magic".to_string());
    }
    let version = cur.u32()?;
    if version != GGUF_VERSION {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let tensor_count = usize::try_from(cur.u64()?)
        .map_err(|_| "GGUF tensor_count overflow".to_string())?;
    let kv_count = usize::try_from(cur.u64()?)
        .map_err(|_| "GGUF kv_count overflow".to_string())?;

    let mut metadata = BTreeMap::new();
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..kv_count {
        let key = cur.str()?;
        let vty = cur.u32()?;
        let val = cur.value(vty)?;
        if key == "general.alignment" {
            if let Some(a) = val.as_u64() {
                let parsed = usize::try_from(a)
                    .map_err(|_| "general.alignment overflow".to_string())?;
                if parsed == 0 || !parsed.is_power_of_two() {
                    return Err(format!("invalid general.alignment {parsed}"));
                }
                alignment = parsed;
            }
        }
        metadata.insert(key, val);
    }

    let mut raw = Vec::with_capacity(tensor_count.min(4096));
    for _ in 0..tensor_count {
        let name = cur.str()?;
        let n_dims = cur.u32()? as usize;
        if n_dims > 16 {
            return Err(format!("tensor '{name}' n_dims={n_dims} > 16"));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(cur.u64()?);
        }
        let ggml_type = GgmlType::from_u32(cur.u32()?)
            .map_err(|e| format!("tensor '{name}' type error: {e}"))?;
        let rel_off = usize::try_from(cur.u64()?)
            .map_err(|_| format!("tensor '{name}' offset overflow"))?;
        let nelems = dims.iter().try_fold(1usize, |acc, &d| {
            let du = usize::try_from(d)
                .map_err(|_| format!("tensor '{name}' dim overflow"))?;
            acc.checked_mul(du)
                .ok_or_else(|| format!("tensor '{name}' nelems overflow"))
        })?;
        let nbytes = ggml_type
            .nbytes(nelems)
            .map_err(|e| format!("tensor '{name}' nbytes error: {e}"))?;
        raw.push((name, dims, ggml_type, rel_off, nbytes));
    }

    let data_start = if tensor_count == 0 {
        cur.pos
    } else {
        align_up(cur.pos, alignment)?
    };
    if data_start > buf.len() {
        return Err(format!(
            "GGUF data_start={data_start} exceeds buffer len {}",
            buf.len()
        ));
    }

    let mut seen = BTreeMap::new();
    let mut specs = Vec::with_capacity(raw.len());
    for (name, dims, ggml_type, rel_off, nbytes) in raw {
        let offset = data_start
            .checked_add(rel_off)
            .ok_or_else(|| format!("tensor '{name}' offset overflow"))?;
        let end = offset
            .checked_add(nbytes)
            .ok_or_else(|| format!("tensor '{name}' end overflow"))?;
        if end > buf.len() {
            return Err(format!(
                "tensor '{name}' [{offset}..{end}] exceeds buffer len {}",
                buf.len()
            ));
        }
        if seen.insert(name.clone(), ()).is_some() {
            return Err(format!("duplicate GGUF tensor '{name}'"));
        }
        specs.push(LoraTensorLoc {
            name,
            ggml_type,
            dims,
            offset,
            nbytes,
        });
    }
    Ok((metadata, specs))
}
