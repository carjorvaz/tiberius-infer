use std::fmt;

pub const CASSETTE_MAGIC: [u8; 8] = *b"TICASST1";
pub const CASSETTE_LEGACY_MAGIC: [u8; 8] = *b"QWEN4PT1";
pub const CASSETTE_VERSION: u32 = 1;
pub const CASSETTE_HEADER_BYTES: usize = 36;
pub const CASSETTE_LEGACY_HEADER_BYTES: usize = 32;
pub const CASSETTE_RECORD_BYTES: usize = 12;
pub const CASSETTE_LEGACY_RECORD_BYTES: usize = 4;

pub const MAX_CASSETTE_EDITS: usize = 1024;
pub const MAX_CASSETTE_LAYERS: usize = 256;
pub const MAX_CASSETTE_EXPERTS: usize = 4096;
pub const MAX_CASSETTE_NAME_LEN: usize = 64;
pub const MAX_LOADED_CASSETTES: usize = 16;

pub const CASSETTE_BETA_MIN: f32 = -10_000.0;
pub const CASSETTE_BETA_MAX: f32 = 10_000.0;
pub const CASSETTE_DEFAULT_BETA: f32 = -1.0;
pub const CASSETTE_DISABLE_BETA: f32 = -10_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CassetteFormat {
    Ticasst1,
    Qwen4pt1,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CassetteEdit {
    pub layer: u16,
    pub slot: u16,
    pub quant_tag: u32,
    pub bias_scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CassetteHeader {
    pub format: CassetteFormat,
    pub version: u32,
    pub n_edits: u32,
    pub layout_digest: [u8; 16],
    pub flags: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CassetteError {
    TruncatedHeader { got: usize, min: usize },
    BadMagic([u8; 8]),
    UnsupportedVersion(u32),
    EmptyEditTable,
    TooManyEdits { got: usize, max: usize },
    TruncatedTable { got: usize, expected: usize },
    NonFiniteBiasScale { layer: u16, slot: u16 },
    DuplicateSlot { layer: u16, slot: u16 },
    LayerOutOfBounds { layer: u16, n_layers: usize },
    ExpertOutOfBounds { layer: u16, slot: u16, n_experts: usize },
    LayoutDigestMismatch { expected: [u8; 16], got: [u8; 16] },
    StackCollision { layer: u16, slot: u16 },
    InvalidBeta(f32),
    InvalidName,
    InvalidDimensions { n_layers: usize, n_experts: usize },
    TooManyCassettes { max: usize },
}

impl fmt::Display for CassetteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { got, min } => {
                write!(f, "cassette header truncated: got {got} bytes, need at least {min}")
            }
            Self::BadMagic(m) => write!(f, "invalid cassette magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported cassette version {v}"),
            Self::EmptyEditTable => write!(f, "cassette edit table is empty"),
            Self::TooManyEdits { got, max } => {
                write!(f, "cassette edit count {got} exceeds max {max}")
            }
            Self::TruncatedTable { got, expected } => {
                write!(f, "cassette edit table truncated: got {got} bytes, need {expected}")
            }
            Self::NonFiniteBiasScale { layer, slot } => {
                write!(f, "cassette bias_scale is non-finite at layer={layer} slot={slot}")
            }
            Self::DuplicateSlot { layer, slot } => {
                write!(f, "duplicate cassette edit at layer={layer} slot={slot}")
            }
            Self::LayerOutOfBounds { layer, n_layers } => {
                write!(f, "cassette layer {layer} out of bounds for n_layers={n_layers}")
            }
            Self::ExpertOutOfBounds { layer, slot, n_experts } => {
                write!(
                    f,
                    "cassette slot {slot} at layer={layer} out of bounds for n_experts={n_experts}"
                )
            }
            Self::LayoutDigestMismatch { .. } => write!(f, "cassette layout_digest mismatch"),
            Self::StackCollision { layer, slot } => {
                write!(f, "stacked cassette collision at layer={layer} slot={slot}")
            }
            Self::InvalidBeta(b) => {
                write!(
                    f,
                    "cassette beta {b} must be finite and within {CASSETTE_BETA_MIN}..={CASSETTE_BETA_MAX}"
                )
            }
            Self::InvalidName => {
                write!(
                    f,
                    "cassette name must be 1..={MAX_CASSETTE_NAME_LEN} ASCII [A-Za-z0-9._-] chars"
                )
            }
            Self::InvalidDimensions { n_layers, n_experts } => {
                write!(
                    f,
                    "cassette dimensions out of bounds: n_layers={n_layers} (1..={MAX_CASSETTE_LAYERS}), n_experts={n_experts} (1..={MAX_CASSETTE_EXPERTS})"
                )
            }
            Self::TooManyCassettes { max } => {
                write!(f, "too many cassettes loaded (max {max})")
            }
        }
    }
}

impl std::error::Error for CassetteError {}

#[inline]
pub fn validate_cassette_beta(beta: f32) -> Result<f32, CassetteError> {
    if !beta.is_finite() || !(CASSETTE_BETA_MIN..=CASSETTE_BETA_MAX).contains(&beta) {
        return Err(CassetteError::InvalidBeta(beta));
    }
    Ok(if beta == 0.0 { 0.0 } else { beta })
}

pub fn validate_cassette_name(name: &str) -> Result<&str, CassetteError> {
    if name.is_empty() || name.len() > MAX_CASSETTE_NAME_LEN {
        return Err(CassetteError::InvalidName);
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(CassetteError::InvalidName);
    }
    Ok(name)
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let sl = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([sl[0], sl[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let sl = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

#[derive(Clone, Debug, PartialEq)]
pub struct CassetteFile {
    pub header: CassetteHeader,
    pub edits: Vec<CassetteEdit>,
    pub payload_offset: usize,
    pub digest_hash64: u64,
}

impl CassetteFile {
    pub fn parse(bytes: &[u8]) -> Result<Self, CassetteError> {
        if bytes.len() < 8 {
            return Err(CassetteError::TruncatedHeader {
                got: bytes.len(),
                min: CASSETTE_LEGACY_HEADER_BYTES,
            });
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        let (format, hdr_bytes, rec_bytes) = if magic == CASSETTE_MAGIC {
            (
                CassetteFormat::Ticasst1,
                CASSETTE_HEADER_BYTES,
                CASSETTE_RECORD_BYTES,
            )
        } else if magic == CASSETTE_LEGACY_MAGIC {
            (
                CassetteFormat::Qwen4pt1,
                CASSETTE_LEGACY_HEADER_BYTES,
                CASSETTE_LEGACY_RECORD_BYTES,
            )
        } else {
            return Err(CassetteError::BadMagic(magic));
        };
        if bytes.len() < hdr_bytes {
            return Err(CassetteError::TruncatedHeader {
                got: bytes.len(),
                min: hdr_bytes,
            });
        }
        let version = read_u32_le(bytes, 8).ok_or(CassetteError::TruncatedHeader {
            got: bytes.len(),
            min: hdr_bytes,
        })?;
        if version != CASSETTE_VERSION {
            return Err(CassetteError::UnsupportedVersion(version));
        }
        let n_edits_u32 = read_u32_le(bytes, 12).ok_or(CassetteError::TruncatedHeader {
            got: bytes.len(),
            min: hdr_bytes,
        })?;
        let n_edits = n_edits_u32 as usize;
        if n_edits == 0 {
            return Err(CassetteError::EmptyEditTable);
        }
        if n_edits > MAX_CASSETTE_EDITS {
            return Err(CassetteError::TooManyEdits {
                got: n_edits,
                max: MAX_CASSETTE_EDITS,
            });
        }
        let mut layout_digest = [0u8; 16];
        layout_digest.copy_from_slice(&bytes[16..32]);
        let flags = if format == CassetteFormat::Ticasst1 {
            read_u32_le(bytes, 32).ok_or(CassetteError::TruncatedHeader {
                got: bytes.len(),
                min: hdr_bytes,
            })?
        } else {
            0u32
        };

        let table_bytes = n_edits
            .checked_mul(rec_bytes)
            .ok_or(CassetteError::TooManyEdits {
                got: n_edits,
                max: MAX_CASSETTE_EDITS,
            })?;
        let payload_offset = hdr_bytes
            .checked_add(table_bytes)
            .ok_or(CassetteError::TooManyEdits {
                got: n_edits,
                max: MAX_CASSETTE_EDITS,
            })?;
        if bytes.len() < payload_offset {
            return Err(CassetteError::TruncatedTable {
                got: bytes.len(),
                expected: payload_offset,
            });
        }

        let mut edits = Vec::with_capacity(n_edits);
        for idx in 0..n_edits {
            let off = hdr_bytes + idx * rec_bytes;
            let layer = read_u16_le(bytes, off).ok_or(CassetteError::TruncatedTable {
                got: bytes.len(),
                expected: payload_offset,
            })?;
            let slot = read_u16_le(bytes, off + 2).ok_or(CassetteError::TruncatedTable {
                got: bytes.len(),
                expected: payload_offset,
            })?;
            let (quant_tag, bias_scale) = if format == CassetteFormat::Ticasst1 {
                let qt = read_u32_le(bytes, off + 4).ok_or(CassetteError::TruncatedTable {
                    got: bytes.len(),
                    expected: payload_offset,
                })?;
                let bs_bits = read_u32_le(bytes, off + 8).ok_or(CassetteError::TruncatedTable {
                    got: bytes.len(),
                    expected: payload_offset,
                })?;
                let bs = f32::from_bits(bs_bits);
                if !bs.is_finite() {
                    return Err(CassetteError::NonFiniteBiasScale { layer, slot });
                }
                (qt, bs)
            } else {
                (0u32, 1.0f32)
            };
            edits.push(CassetteEdit {
                layer,
                slot,
                quant_tag,
                bias_scale,
            });
        }

        edits.sort_by_key(|e| (e.layer, e.slot));
        for w in edits.windows(2) {
            if w[0].layer == w[1].layer && w[0].slot == w[1].slot {
                return Err(CassetteError::DuplicateSlot {
                    layer: w[0].layer,
                    slot: w[0].slot,
                });
            }
        }

        let digest_hash64 = fnv1a_64_cassette(&layout_digest, flags, &edits);
        Ok(Self {
            header: CassetteHeader {
                format,
                version,
                n_edits: n_edits_u32,
                layout_digest,
                flags,
            },
            edits,
            payload_offset,
            digest_hash64,
        })
    }

    pub fn parse_and_validate(
        bytes: &[u8],
        expected_digest: Option<[u8; 16]>,
        n_layers: usize,
        n_experts: usize,
    ) -> Result<Self, CassetteError> {
        validate_dimensions(n_layers, n_experts)?;
        let parsed = Self::parse(bytes)?;
        if let Some(exp) = expected_digest {
            if parsed.header.layout_digest != exp {
                return Err(CassetteError::LayoutDigestMismatch {
                    expected: exp,
                    got: parsed.header.layout_digest,
                });
            }
        }
        for e in &parsed.edits {
            if (e.layer as usize) >= n_layers {
                return Err(CassetteError::LayerOutOfBounds {
                    layer: e.layer,
                    n_layers,
                });
            }
            if (e.slot as usize) >= n_experts {
                return Err(CassetteError::ExpertOutOfBounds {
                    layer: e.layer,
                    slot: e.slot,
                    n_experts,
                });
            }
        }
        Ok(parsed)
    }

    pub fn encode_ticasst1(
        layout_digest: [u8; 16],
        flags: u32,
        edits: &[CassetteEdit],
        payload: &[u8],
    ) -> Result<Vec<u8>, CassetteError> {
        if edits.is_empty() {
            return Err(CassetteError::EmptyEditTable);
        }
        if edits.len() > MAX_CASSETTE_EDITS {
            return Err(CassetteError::TooManyEdits {
                got: edits.len(),
                max: MAX_CASSETTE_EDITS,
            });
        }
        let mut sorted = edits.to_vec();
        for e in &sorted {
            if !e.bias_scale.is_finite() {
                return Err(CassetteError::NonFiniteBiasScale {
                    layer: e.layer,
                    slot: e.slot,
                });
            }
        }
        sorted.sort_by_key(|e| (e.layer, e.slot));
        for w in sorted.windows(2) {
            if w[0].layer == w[1].layer && w[0].slot == w[1].slot {
                return Err(CassetteError::DuplicateSlot {
                    layer: w[0].layer,
                    slot: w[0].slot,
                });
            }
        }
        let total = CASSETTE_HEADER_BYTES
            .saturating_add(sorted.len().saturating_mul(CASSETTE_RECORD_BYTES))
            .saturating_add(payload.len());
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&CASSETTE_MAGIC);
        out.extend_from_slice(&CASSETTE_VERSION.to_le_bytes());
        out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
        out.extend_from_slice(&layout_digest);
        out.extend_from_slice(&flags.to_le_bytes());
        for e in &sorted {
            out.extend_from_slice(&e.layer.to_le_bytes());
            out.extend_from_slice(&e.slot.to_le_bytes());
            out.extend_from_slice(&e.quant_tag.to_le_bytes());
            out.extend_from_slice(&e.bias_scale.to_bits().to_le_bytes());
        }
        out.extend_from_slice(payload);
        Ok(out)
    }
}

#[inline]
fn validate_dimensions(n_layers: usize, n_experts: usize) -> Result<(), CassetteError> {
    if n_layers == 0
        || n_layers > MAX_CASSETTE_LAYERS
        || n_experts == 0
        || n_experts > MAX_CASSETTE_EXPERTS
    {
        return Err(CassetteError::InvalidDimensions { n_layers, n_experts });
    }
    Ok(())
}

fn fnv1a_64_cassette(layout_digest: &[u8; 16], flags: u32, edits: &[CassetteEdit]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |acc: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *acc ^= u64::from(b);
            *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&mut h, &CASSETTE_MAGIC);
    mix(&mut h, layout_digest);
    mix(&mut h, &flags.to_le_bytes());
    for e in edits {
        mix(&mut h, &e.layer.to_le_bytes());
        mix(&mut h, &e.slot.to_le_bytes());
        mix(&mut h, &e.quant_tag.to_le_bytes());
        let bits = if e.bias_scale == 0.0 {
            0u32
        } else {
            e.bias_scale.to_bits()
        };
        mix(&mut h, &bits.to_le_bytes());
    }
    if h == 0 {
        1
    } else {
        h
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CassetteBiasTable {
    n_layers: usize,
    n_experts: usize,
    edits: Vec<CassetteEdit>,
    layer_ranges: Vec<(usize, usize)>,
    hash64: u64,
}

impl CassetteBiasTable {
    pub fn empty() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.edits.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.edits.len()
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    #[inline]
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    #[inline]
    pub fn hash64(&self) -> u64 {
        self.hash64
    }

    pub fn from_cassettes(
        cassettes: &[CassetteFile],
        n_layers: usize,
        n_experts: usize,
    ) -> Result<Self, CassetteError> {
        validate_dimensions(n_layers, n_experts)?;
        if cassettes.len() > MAX_LOADED_CASSETTES {
            return Err(CassetteError::TooManyCassettes {
                max: MAX_LOADED_CASSETTES,
            });
        }
        if cassettes.is_empty() {
            return Ok(Self {
                n_layers,
                n_experts,
                edits: Vec::new(),
                layer_ranges: vec![(0, 0); n_layers],
                hash64: 0,
            });
        }
        let total_edits: usize = cassettes.iter().map(|c| c.edits.len()).sum();
        if total_edits > MAX_CASSETTE_EDITS {
            return Err(CassetteError::TooManyEdits {
                got: total_edits,
                max: MAX_CASSETTE_EDITS,
            });
        }
        let mut combined = Vec::with_capacity(total_edits);
        for (c_idx, c) in cassettes.iter().enumerate() {
            for e in &c.edits {
                if (e.layer as usize) >= n_layers {
                    return Err(CassetteError::LayerOutOfBounds {
                        layer: e.layer,
                        n_layers,
                    });
                }
                if (e.slot as usize) >= n_experts {
                    return Err(CassetteError::ExpertOutOfBounds {
                        layer: e.layer,
                        slot: e.slot,
                        n_experts,
                    });
                }
                if !e.bias_scale.is_finite() {
                    return Err(CassetteError::NonFiniteBiasScale {
                        layer: e.layer,
                        slot: e.slot,
                    });
                }
                combined.push((c_idx, *e));
            }
        }
        combined.sort_by_key(|(c_idx, e)| (e.layer, e.slot, *c_idx));
        for w in combined.windows(2) {
            if w[0].1.layer == w[1].1.layer && w[0].1.slot == w[1].1.slot {
                if w[0].0 != w[1].0 {
                    return Err(CassetteError::StackCollision {
                        layer: w[0].1.layer,
                        slot: w[0].1.slot,
                    });
                }
                return Err(CassetteError::DuplicateSlot {
                    layer: w[0].1.layer,
                    slot: w[0].1.slot,
                });
            }
        }
        let edits: Vec<CassetteEdit> = combined.into_iter().map(|(_, e)| e).collect();
        let mut layer_ranges = vec![(0usize, 0usize); n_layers];
        let mut cur = 0usize;
        for (layer, range) in layer_ranges.iter_mut().enumerate() {
            let start = cur;
            while cur < edits.len() && (edits[cur].layer as usize) == layer {
                cur += 1;
            }
            *range = (start, cur);
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for c in cassettes {
            for b in c.digest_hash64.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        if h == 0 {
            h = 1;
        }
        Ok(Self {
            n_layers,
            n_experts,
            edits,
            layer_ranges,
            hash64: h,
        })
    }

    #[inline]
    pub fn layer_edits(&self, layer: usize) -> &[CassetteEdit] {
        let Some(&(start, end)) = self.layer_ranges.get(layer) else {
            return &[];
        };
        &self.edits[start..end]
    }

    #[inline]
    pub fn has_layer_edits(&self, layer: usize) -> bool {
        !self.layer_edits(layer).is_empty()
    }

    pub fn bias_for(&self, layer: usize, slot: usize, beta: f32) -> f32 {
        if self.edits.is_empty() || beta == 0.0 || !beta.is_finite() || slot > u16::MAX as usize {
            return 0.0;
        }
        let edits = self.layer_edits(layer);
        if edits.is_empty() {
            return 0.0;
        }
        let target = slot as u16;
        match edits.binary_search_by_key(&target, |e| e.slot) {
            Ok(idx) => {
                let prod = edits[idx].bias_scale * beta;
                if prod.is_finite() {
                    prod.clamp(CASSETTE_BETA_MIN, CASSETTE_BETA_MAX)
                } else if prod.is_sign_negative() {
                    CASSETTE_BETA_MIN
                } else {
                    CASSETTE_BETA_MAX
                }
            }
            Err(_) => 0.0,
        }
    }

    pub fn apply_router_biases(&self, layer: usize, logits: &mut [f32], beta: f32) -> usize {
        if self.edits.is_empty() || beta == 0.0 || !beta.is_finite() {
            return 0;
        }
        let edits = self.layer_edits(layer);
        if edits.is_empty() {
            return 0;
        }
        let mut modified = 0usize;
        for e in edits {
            let slot = e.slot as usize;
            if let Some(dst) = logits.get_mut(slot) {
                let prod = e.bias_scale * beta;
                let delta = if prod.is_finite() {
                    prod.clamp(CASSETTE_BETA_MIN, CASSETTE_BETA_MAX)
                } else if prod.is_sign_negative() {
                    CASSETTE_BETA_MIN
                } else {
                    CASSETTE_BETA_MAX
                };
                *dst += delta;
                modified += 1;
            }
        }
        modified
    }

    pub fn build_layer_unit_bias_vec(&self, layer: usize) -> Option<Vec<f32>> {
        let edits = self.layer_edits(layer);
        if edits.is_empty() || self.n_experts == 0 {
            return None;
        }
        let mut out = vec![0.0f32; self.n_experts];
        for e in edits {
            if let Some(dst) = out.get_mut(e.slot as usize) {
                *dst = e.bias_scale;
            }
        }
        Some(out)
    }

    pub fn build_layer_bias_vec(&self, layer: usize, beta: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_experts];
        let _ = self.apply_router_biases(layer, &mut out, beta);
        out
    }
}

#[inline]
pub fn mix_cassette_cache_key(base_adapter_key: u64, cassette_hash: u64, beta: f32) -> u64 {
    if cassette_hash == 0 || beta == 0.0 || !beta.is_finite() {
        return base_adapter_key;
    }
    let mut h = base_adapter_key ^ 0x9e37_79b9_7f4a_7c15;
    for b in cassette_hash.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let beta_bits = if beta == 0.0 { 0u32 } else { beta.to_bits() };
    for b in beta_bits.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if h == 0 {
        1
    } else {
        h
    }
}
