use std::path::Path;

pub const GDP_STATE_MAGIC: [u8; 8] = *b"TIGDPST1";
pub const GDP_STATE_VERSION: u32 = 1;
pub const GDP_STATE_HEADER_BYTES: usize = 92;
pub const GDP_STATE_FLAG_HAS_MQA_KV: u32 = 1 << 0;
pub const GDP_STATE_FLAG_HAS_LAST_H: u32 = 1 << 1;
pub const GDP_STATE_FLAG_IS_DELTA_STEER: u32 = 1 << 2;
pub const GDP_STEER_BETA_MIN: f32 = -4.0;
pub const GDP_STEER_BETA_MAX: f32 = 4.0;
pub const GDP_STEER_MAX_LAYERS: usize = 128;
pub const GDP_STATE_MAX_PREFIX_TOKENS: usize = 1_048_576;
pub const GDP_STATE_MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdpStateGeometry {
    pub n_gdp_layers: u32,
    pub n_heads: u32,
    pub k_dim: u32,
    pub v_dim: u32,
    pub d_conv: u32,
    pub conv_channels: u32,
    pub hidden_dim: u32,
    pub n_mqa_layers: u32,
    pub mqa_k_row_bytes: u32,
    pub mqa_v_row_bytes: u32,
    pub mqa_idx_row_bytes: u32,
    pub kv_quant_tag: u32,
}

impl GdpStateGeometry {
    pub fn validate(&self) -> Result<(), String> {
        let nl = self.n_gdp_layers as usize;
        if nl == 0 || nl > GDP_STEER_MAX_LAYERS {
            return Err(format!(
                "GdpStateGeometry n_gdp_layers {nl} must be in 1..={GDP_STEER_MAX_LAYERS}"
            ));
        }
        if self.n_heads == 0
            || self.k_dim == 0
            || self.v_dim == 0
            || self.d_conv < 2
            || self.conv_channels == 0
            || self.hidden_dim == 0
        {
            return Err(format!(
                "GdpStateGeometry has zero/invalid dims: h={} k={} v={} d_conv={} ch={} hidden={}",
                self.n_heads,
                self.k_dim,
                self.v_dim,
                self.d_conv,
                self.conv_channels,
                self.hidden_dim
            ));
        }
        let _ = self.conv_len_per_layer()?;
        let _ = self.s_len_per_layer()?;
        let _ = self.gdp_payload_bytes()?;
        Ok(())
    }

    pub fn conv_len_per_layer(&self) -> Result<usize, String> {
        let hist = (self.d_conv as usize)
            .checked_sub(1)
            .ok_or_else(|| "GdpStateGeometry d_conv < 1".to_string())?;
        hist.checked_mul(self.conv_channels as usize)
            .ok_or_else(|| "GdpStateGeometry conv_len overflow".to_string())
    }

    pub fn s_len_per_layer(&self) -> Result<usize, String> {
        (self.n_heads as usize)
            .checked_mul(self.v_dim as usize)
            .and_then(|x| x.checked_mul(self.k_dim as usize))
            .ok_or_else(|| "GdpStateGeometry s_len overflow".to_string())
    }

    pub fn gdp_payload_bytes(&self) -> Result<usize, String> {
        let conv_b = self
            .conv_len_per_layer()?
            .checked_mul(4)
            .ok_or_else(|| "GdpStateGeometry conv bytes overflow".to_string())?;
        let s_b = self
            .s_len_per_layer()?
            .checked_mul(4)
            .ok_or_else(|| "GdpStateGeometry s bytes overflow".to_string())?;
        let per_layer = conv_b
            .checked_add(s_b)
            .ok_or_else(|| "GdpStateGeometry per_layer bytes overflow".to_string())?;
        per_layer
            .checked_mul(self.n_gdp_layers as usize)
            .ok_or_else(|| "GdpStateGeometry total gdp bytes overflow".to_string())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompiledGdpPrompt {
    pub geometry: GdpStateGeometry,
    pub flags: u32,
    pub adapter_key: u64,
    pub config_hash64: u64,
    pub prefix_tokens: Vec<i32>,
    pub conv_states: Vec<Vec<f32>>,
    pub s_states: Vec<Vec<f32>>,
    pub last_h_final: Vec<f32>,
    pub mqa_k: Vec<Vec<u8>>,
    pub mqa_v: Vec<Vec<u8>>,
    pub mqa_idx_k: Vec<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GdpSteerStats {
    pub layers_injected: usize,
    pub elements_injected: usize,
    pub delta_l2_norm: f64,
    pub effective_beta: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GdpStateDelta {
    pub geometry: GdpStateGeometry,
    pub config_hash64: u64,
    pub include_conv: bool,
    pub delta_conv: Vec<Vec<f32>>,
    pub delta_s: Vec<Vec<f32>>,
    pub layer_weights: Vec<f32>,
}

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let sl = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("truncated TIGDPST1 u32 at offset {off}"))?;
    Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    let sl = bytes
        .get(off..off + 8)
        .ok_or_else(|| format!("truncated TIGDPST1 u64 at offset {off}"))?;
    Ok(u64::from_le_bytes([
        sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7],
    ]))
}

fn read_f32_vec(bytes: &[u8], off: &mut usize, count: usize, label: &str) -> Result<Vec<f32>, String> {
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| format!("TIGDPST1 {label} byte count overflow"))?;
    let end = off
        .checked_add(nbytes)
        .ok_or_else(|| format!("TIGDPST1 {label} offset overflow"))?;
    let sl = bytes
        .get(*off..end)
        .ok_or_else(|| format!("truncated TIGDPST1 {label}: need {end}, got {}", bytes.len()))?;
    let mut out = Vec::with_capacity(count);
    for chunk in sl.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(format!("non-finite f32 in TIGDPST1 {label}"));
        }
        out.push(v);
    }
    *off = end;
    Ok(out)
}

fn write_f32_slice(dst: &mut Vec<u8>, src: &[f32], label: &str) -> Result<(), String> {
    for &v in src {
        if !v.is_finite() {
            return Err(format!("non-finite f32 while encoding {label}"));
        }
        dst.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

#[inline]
pub fn validate_gdp_steer_beta(beta: f32) -> Result<f32, String> {
    if !beta.is_finite() || !(GDP_STEER_BETA_MIN..=GDP_STEER_BETA_MAX).contains(&beta) {
        return Err(format!(
            "gdp steer beta {beta} must be finite and within {GDP_STEER_BETA_MIN}..={GDP_STEER_BETA_MAX}"
        ));
    }
    Ok(if beta == 0.0 { 0.0 } else { beta })
}

impl CompiledGdpPrompt {
    pub fn has_mqa_kv(&self) -> bool {
        (self.flags & GDP_STATE_FLAG_HAS_MQA_KV) != 0
    }

    pub fn has_last_h_final(&self) -> bool {
        (self.flags & GDP_STATE_FLAG_HAS_LAST_H) != 0
    }

    pub fn total_state_bytes(&self) -> usize {
        let mut total = self.prefix_tokens.len().saturating_mul(4);
        for v in &self.conv_states {
            total = total.saturating_add(v.len().saturating_mul(4));
        }
        for v in &self.s_states {
            total = total.saturating_add(v.len().saturating_mul(4));
        }
        total = total.saturating_add(self.last_h_final.len().saturating_mul(4));
        for v in &self.mqa_k {
            total = total.saturating_add(v.len());
        }
        for v in &self.mqa_v {
            total = total.saturating_add(v.len());
        }
        for v in &self.mqa_idx_k {
            total = total.saturating_add(v.len());
        }
        total
    }

    pub fn validate(&self) -> Result<(), String> {
        self.geometry.validate()?;
        if (self.flags & GDP_STATE_FLAG_IS_DELTA_STEER) != 0 {
            return Err("CompiledGdpPrompt must not set GDP_STATE_FLAG_IS_DELTA_STEER".to_string());
        }
        if self.prefix_tokens.len() > GDP_STATE_MAX_PREFIX_TOKENS {
            return Err(format!(
                "CompiledGdpPrompt prefix_tokens {} > max {GDP_STATE_MAX_PREFIX_TOKENS}",
                self.prefix_tokens.len()
            ));
        }
        let nl = self.geometry.n_gdp_layers as usize;
        let conv_len = self.geometry.conv_len_per_layer()?;
        let s_len = self.geometry.s_len_per_layer()?;
        if self.conv_states.len() != nl || self.s_states.len() != nl {
            return Err(format!(
                "CompiledGdpPrompt layer len mismatch: conv={} s={} expected={nl}",
                self.conv_states.len(),
                self.s_states.len()
            ));
        }
        for il in 0..nl {
            if self.conv_states[il].len() != conv_len {
                return Err(format!(
                    "CompiledGdpPrompt conv_states[{il}] len {} != {conv_len}",
                    self.conv_states[il].len()
                ));
            }
            if self.s_states[il].len() != s_len {
                return Err(format!(
                    "CompiledGdpPrompt s_states[{il}] len {} != {s_len}",
                    self.s_states[il].len()
                ));
            }
            if self.conv_states[il].iter().any(|v| !v.is_finite())
                || self.s_states[il].iter().any(|v| !v.is_finite())
            {
                return Err(format!("CompiledGdpPrompt non-finite float at layer {il}"));
            }
        }
        if self.has_last_h_final() {
            if self.last_h_final.len() != self.geometry.hidden_dim as usize {
                return Err(format!(
                    "CompiledGdpPrompt last_h_final len {} != hidden_dim {}",
                    self.last_h_final.len(),
                    self.geometry.hidden_dim
                ));
            }
            if self.last_h_final.iter().any(|v| !v.is_finite()) {
                return Err("CompiledGdpPrompt non-finite last_h_final".to_string());
            }
        } else if !self.last_h_final.is_empty() {
            return Err("CompiledGdpPrompt has_last_h flag clear but last_h_final non-empty".to_string());
        }
        if self.has_mqa_kv() {
            let nm = self.geometry.n_mqa_layers as usize;
            let k_b = self
                .prefix_tokens
                .len()
                .checked_mul(self.geometry.mqa_k_row_bytes as usize)
                .ok_or_else(|| "mqa_k byte overflow".to_string())?;
            let v_b = self
                .prefix_tokens
                .len()
                .checked_mul(self.geometry.mqa_v_row_bytes as usize)
                .ok_or_else(|| "mqa_v byte overflow".to_string())?;
            let i_b = self
                .prefix_tokens
                .len()
                .checked_mul(self.geometry.mqa_idx_row_bytes as usize)
                .ok_or_else(|| "mqa_idx_k byte overflow".to_string())?;
            if self.mqa_k.len() != nm || self.mqa_v.len() != nm || self.mqa_idx_k.len() != nm {
                return Err(format!(
                    "CompiledGdpPrompt mqa layer counts ({},{},{}) != {nm}",
                    self.mqa_k.len(),
                    self.mqa_v.len(),
                    self.mqa_idx_k.len()
                ));
            }
            for il in 0..nm {
                if self.mqa_k[il].len() != k_b
                    || self.mqa_v[il].len() != v_b
                    || self.mqa_idx_k[il].len() != i_b
                {
                    return Err(format!(
                        "CompiledGdpPrompt mqa layer {il} byte len mismatch"
                    ));
                }
            }
        } else if !self.mqa_k.is_empty() || !self.mqa_v.is_empty() || !self.mqa_idx_k.is_empty() {
            return Err("CompiledGdpPrompt has_mqa_kv flag clear but MQA buffers non-empty".to_string());
        }
        let total = self.total_state_bytes();
        if total > GDP_STATE_MAX_PAYLOAD_BYTES {
            return Err(format!(
                "CompiledGdpPrompt payload {total} > max {GDP_STATE_MAX_PAYLOAD_BYTES}"
            ));
        }
        Ok(())
    }

    pub fn encode_bytes(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let mut payload = Vec::with_capacity(self.total_state_bytes());
        for &tok in &self.prefix_tokens {
            payload.extend_from_slice(&tok.to_le_bytes());
        }
        for il in 0..self.geometry.n_gdp_layers as usize {
            write_f32_slice(&mut payload, &self.conv_states[il], "conv_states")?;
            write_f32_slice(&mut payload, &self.s_states[il], "s_states")?;
        }
        if self.has_last_h_final() {
            write_f32_slice(&mut payload, &self.last_h_final, "last_h_final")?;
        }
        if self.has_mqa_kv() {
            for il in 0..self.geometry.n_mqa_layers as usize {
                payload.extend_from_slice(&self.mqa_k[il]);
                payload.extend_from_slice(&self.mqa_v[il]);
                payload.extend_from_slice(&self.mqa_idx_k[il]);
            }
        }
        let checksum = fnv1a64(&payload);
        let mut out = Vec::with_capacity(GDP_STATE_HEADER_BYTES + payload.len());
        out.extend_from_slice(&GDP_STATE_MAGIC);
        out.extend_from_slice(&GDP_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.geometry.n_gdp_layers.to_le_bytes());
        out.extend_from_slice(&self.geometry.n_heads.to_le_bytes());
        out.extend_from_slice(&self.geometry.k_dim.to_le_bytes());
        out.extend_from_slice(&self.geometry.v_dim.to_le_bytes());
        out.extend_from_slice(&self.geometry.d_conv.to_le_bytes());
        out.extend_from_slice(&self.geometry.conv_channels.to_le_bytes());
        out.extend_from_slice(&self.geometry.hidden_dim.to_le_bytes());
        out.extend_from_slice(&self.geometry.n_mqa_layers.to_le_bytes());
        out.extend_from_slice(&self.geometry.mqa_k_row_bytes.to_le_bytes());
        out.extend_from_slice(&self.geometry.mqa_v_row_bytes.to_le_bytes());
        out.extend_from_slice(&self.geometry.mqa_idx_row_bytes.to_le_bytes());
        out.extend_from_slice(&self.geometry.kv_quant_tag.to_le_bytes());
        out.extend_from_slice(&(self.prefix_tokens.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.adapter_key.to_le_bytes());
        out.extend_from_slice(&self.config_hash64.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < GDP_STATE_HEADER_BYTES {
            return Err(format!(
                "TIGDPST1 file truncated: got {} bytes, need >= {GDP_STATE_HEADER_BYTES}",
                bytes.len()
            ));
        }
        if bytes[0..8] != GDP_STATE_MAGIC {
            return Err("invalid TIGDPST1 magic".to_string());
        }
        let ver = read_u32_le(bytes, 8)?;
        if ver != GDP_STATE_VERSION {
            return Err(format!("unsupported TIGDPST1 version {ver}"));
        }
        let flags = read_u32_le(bytes, 12)?;
        if (flags & GDP_STATE_FLAG_IS_DELTA_STEER) != 0 {
            return Err("TIGDPST1 payload is a GdpStateDelta, not a CompiledGdpPrompt".to_string());
        }
        let geometry = GdpStateGeometry {
            n_gdp_layers: read_u32_le(bytes, 16)?,
            n_heads: read_u32_le(bytes, 20)?,
            k_dim: read_u32_le(bytes, 24)?,
            v_dim: read_u32_le(bytes, 28)?,
            d_conv: read_u32_le(bytes, 32)?,
            conv_channels: read_u32_le(bytes, 36)?,
            hidden_dim: read_u32_le(bytes, 40)?,
            n_mqa_layers: read_u32_le(bytes, 44)?,
            mqa_k_row_bytes: read_u32_le(bytes, 48)?,
            mqa_v_row_bytes: read_u32_le(bytes, 52)?,
            mqa_idx_row_bytes: read_u32_le(bytes, 56)?,
            kv_quant_tag: read_u32_le(bytes, 60)?,
        };
        geometry.validate()?;
        let prefix_len = read_u32_le(bytes, 64)? as usize;
        if prefix_len > GDP_STATE_MAX_PREFIX_TOKENS {
            return Err(format!(
                "TIGDPST1 prefix_len {prefix_len} > max {GDP_STATE_MAX_PREFIX_TOKENS}"
            ));
        }
        let adapter_key = read_u64_le(bytes, 68)?;
        let config_hash64 = read_u64_le(bytes, 76)?;
        let stored_checksum = read_u64_le(bytes, 84)?;
        let payload = &bytes[GDP_STATE_HEADER_BYTES..];
        if payload.len() > GDP_STATE_MAX_PAYLOAD_BYTES {
            return Err(format!(
                "TIGDPST1 payload {} > max {GDP_STATE_MAX_PAYLOAD_BYTES}",
                payload.len()
            ));
        }
        let actual_checksum = fnv1a64(payload);
        if actual_checksum != stored_checksum {
            return Err(format!(
                "TIGDPST1 checksum mismatch: stored={stored_checksum:#018x} actual={actual_checksum:#018x}"
            ));
        }
        let mut off = 0usize;
        let tok_bytes = prefix_len
            .checked_mul(4)
            .ok_or_else(|| "TIGDPST1 prefix_tokens byte overflow".to_string())?;
        let tok_slice = payload
            .get(off..off + tok_bytes)
            .ok_or_else(|| "TIGDPST1 truncated prefix_tokens".to_string())?;
        let mut prefix_tokens = Vec::with_capacity(prefix_len);
        for chunk in tok_slice.chunks_exact(4) {
            prefix_tokens.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        off += tok_bytes;

        let nl = geometry.n_gdp_layers as usize;
        let conv_len = geometry.conv_len_per_layer()?;
        let s_len = geometry.s_len_per_layer()?;
        let mut conv_states = Vec::with_capacity(nl);
        let mut s_states = Vec::with_capacity(nl);
        for _ in 0..nl {
            conv_states.push(read_f32_vec(payload, &mut off, conv_len, "conv_states")?);
            s_states.push(read_f32_vec(payload, &mut off, s_len, "s_states")?);
        }
        let last_h_final = if (flags & GDP_STATE_FLAG_HAS_LAST_H) != 0 {
            read_f32_vec(payload, &mut off, geometry.hidden_dim as usize, "last_h_final")?
        } else {
            Vec::new()
        };
        let mut mqa_k = Vec::new();
        let mut mqa_v = Vec::new();
        let mut mqa_idx_k = Vec::new();
        if (flags & GDP_STATE_FLAG_HAS_MQA_KV) != 0 {
            let nm = geometry.n_mqa_layers as usize;
            let k_b = prefix_len
                .checked_mul(geometry.mqa_k_row_bytes as usize)
                .ok_or_else(|| "TIGDPST1 mqa_k byte overflow".to_string())?;
            let v_b = prefix_len
                .checked_mul(geometry.mqa_v_row_bytes as usize)
                .ok_or_else(|| "TIGDPST1 mqa_v byte overflow".to_string())?;
            let i_b = prefix_len
                .checked_mul(geometry.mqa_idx_row_bytes as usize)
                .ok_or_else(|| "TIGDPST1 mqa_idx_k byte overflow".to_string())?;
            mqa_k.reserve(nm);
            mqa_v.reserve(nm);
            mqa_idx_k.reserve(nm);
            for _ in 0..nm {
                let ke = off.checked_add(k_b).ok_or_else(|| "TIGDPST1 mqa_k offset overflow".to_string())?;
                let ks = payload.get(off..ke).ok_or_else(|| "TIGDPST1 truncated mqa_k".to_string())?;
                mqa_k.push(ks.to_vec());
                off = ke;
                let ve = off.checked_add(v_b).ok_or_else(|| "TIGDPST1 mqa_v offset overflow".to_string())?;
                let vs = payload.get(off..ve).ok_or_else(|| "TIGDPST1 truncated mqa_v".to_string())?;
                mqa_v.push(vs.to_vec());
                off = ve;
                let ie = off.checked_add(i_b).ok_or_else(|| "TIGDPST1 mqa_idx_k offset overflow".to_string())?;
                let is = payload.get(off..ie).ok_or_else(|| "TIGDPST1 truncated mqa_idx_k".to_string())?;
                mqa_idx_k.push(is.to_vec());
                off = ie;
            }
        }
        if off != payload.len() {
            return Err(format!(
                "TIGDPST1 trailing bytes: consumed {off} != payload len {}",
                payload.len()
            ));
        }
        let out = Self {
            geometry,
            flags,
            adapter_key,
            config_hash64,
            prefix_tokens,
            conv_states,
            s_states,
            last_h_final,
            mqa_k,
            mqa_v,
            mqa_idx_k,
        };
        out.validate()?;
        Ok(out)
    }

    pub fn save_to_path(&self, path: &Path) -> Result<usize, String> {
        let bytes = self.encode_bytes()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
            }
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
        Ok(bytes.len())
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::decode_bytes(&bytes)
    }
}

impl GdpStateDelta {
    pub fn from_contrast(
        target: &CompiledGdpPrompt,
        base: &CompiledGdpPrompt,
        include_conv: bool,
        max_layer_l2: Option<f32>,
    ) -> Result<Self, String> {
        target.validate()?;
        base.validate()?;
        if target.geometry != base.geometry {
            return Err("GdpStateDelta::from_contrast geometry mismatch".to_string());
        }
        if target.config_hash64 != base.config_hash64 {
            return Err(format!(
                "GdpStateDelta::from_contrast config_hash mismatch: {:#018x} != {:#018x}",
                target.config_hash64, base.config_hash64
            ));
        }
        if let Some(cap) = max_layer_l2 {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(format!("GdpStateDelta max_layer_l2 {cap} must be finite > 0"));
            }
        }
        let nl = target.geometry.n_gdp_layers as usize;
        let conv_len = target.geometry.conv_len_per_layer()?;
        let s_len = target.geometry.s_len_per_layer()?;
        let mut delta_conv = Vec::with_capacity(if include_conv { nl } else { 0 });
        let mut delta_s = Vec::with_capacity(nl);
        for il in 0..nl {
            let mut ds = Vec::with_capacity(s_len);
            let mut sq = 0.0f64;
            for i in 0..s_len {
                let d = target.s_states[il][i] - base.s_states[il][i];
                if !d.is_finite() {
                    return Err(format!("GdpStateDelta non-finite delta_s at layer {il} idx {i}"));
                }
                sq += (d as f64) * (d as f64);
                ds.push(d);
            }
            if let Some(cap) = max_layer_l2 {
                let norm = sq.sqrt();
                if norm > cap as f64 && norm > 0.0 {
                    let scale = ((cap as f64) / norm) as f32;
                    for v in &mut ds {
                        *v *= scale;
                    }
                }
            }
            delta_s.push(ds);
            if include_conv {
                let mut dc = Vec::with_capacity(conv_len);
                for i in 0..conv_len {
                    let d = target.conv_states[il][i] - base.conv_states[il][i];
                    if !d.is_finite() {
                        return Err(format!(
                            "GdpStateDelta non-finite delta_conv at layer {il} idx {i}"
                        ));
                    }
                    dc.push(d);
                }
                delta_conv.push(dc);
            }
        }
        Ok(Self {
            geometry: target.geometry,
            config_hash64: target.config_hash64,
            include_conv,
            delta_conv,
            delta_s,
            layer_weights: vec![1.0f32; nl],
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        self.geometry.validate()?;
        let nl = self.geometry.n_gdp_layers as usize;
        let conv_len = self.geometry.conv_len_per_layer()?;
        let s_len = self.geometry.s_len_per_layer()?;
        if self.delta_s.len() != nl || self.layer_weights.len() != nl {
            return Err(format!(
                "GdpStateDelta layer count mismatch: delta_s={} weights={} expected={nl}",
                self.delta_s.len(),
                self.layer_weights.len()
            ));
        }
        if self.include_conv {
            if self.delta_conv.len() != nl {
                return Err(format!(
                    "GdpStateDelta delta_conv len {} != {nl}",
                    self.delta_conv.len()
                ));
            }
        } else if !self.delta_conv.is_empty() {
            return Err("GdpStateDelta include_conv=false but delta_conv non-empty".to_string());
        }
        for il in 0..nl {
            if !self.layer_weights[il].is_finite() {
                return Err(format!("GdpStateDelta non-finite layer_weights[{il}]"));
            }
            if self.delta_s[il].len() != s_len
                || self.delta_s[il].iter().any(|v| !v.is_finite())
            {
                return Err(format!("GdpStateDelta invalid delta_s[{il}]"));
            }
            if self.include_conv
                && (self.delta_conv[il].len() != conv_len
                    || self.delta_conv[il].iter().any(|v| !v.is_finite()))
            {
                return Err(format!("GdpStateDelta invalid delta_conv[{il}]"));
            }
        }
        Ok(())
    }

    pub fn layer_l2_norms(&self) -> Vec<f64> {
        self.delta_s
            .iter()
            .map(|row| row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt())
            .collect()
    }

    pub fn apply_layer_s_in_place(
        &self,
        layer: usize,
        dst_s: &mut [f32],
        beta: f32,
    ) -> Result<f64, String> {
        let b = validate_gdp_steer_beta(beta)?;
        let src = self
            .delta_s
            .get(layer)
            .ok_or_else(|| format!("GdpStateDelta layer {layer} out of bounds"))?;
        if dst_s.len() != src.len() {
            return Err(format!(
                "GdpStateDelta layer {layer} dst_s len {} != {}",
                dst_s.len(),
                src.len()
            ));
        }
        let w = self.layer_weights.get(layer).copied().unwrap_or(1.0);
        if !w.is_finite() {
            return Err(format!("GdpStateDelta non-finite weight at layer {layer}"));
        }
        let scale = b * w;
        if scale == 0.0 {
            return Ok(0.0);
        }
        let mut sq = 0.0f64;
        for (dst, &d) in dst_s.iter_mut().zip(src.iter()) {
            let add = scale * d;
            *dst += add;
            sq += (add as f64) * (add as f64);
        }
        Ok(sq.sqrt())
    }

    pub fn apply_in_place(
        &self,
        dst_conv: &mut [Vec<f32>],
        dst_s: &mut [Vec<f32>],
        beta: f32,
    ) -> Result<GdpSteerStats, String> {
        self.validate()?;
        let b = validate_gdp_steer_beta(beta)?;
        let nl = self.geometry.n_gdp_layers as usize;
        if dst_s.len() != nl || (self.include_conv && dst_conv.len() != nl) {
            return Err(format!(
                "GdpStateDelta::apply_in_place layer len mismatch: dst_s={} dst_conv={} expected={nl}",
                dst_s.len(),
                dst_conv.len()
            ));
        }
        if b == 0.0 {
            return Ok(GdpSteerStats {
                layers_injected: 0,
                elements_injected: 0,
                delta_l2_norm: 0.0,
                effective_beta: 0.0,
            });
        }
        let mut total_sq = 0.0f64;
        let mut layers_injected = 0usize;
        let mut elements_injected = 0usize;
        for il in 0..nl {
            let scale = b * self.layer_weights[il];
            if scale == 0.0 {
                continue;
            }
            let src_s = &self.delta_s[il];
            let dst_row_s = &mut dst_s[il];
            if dst_row_s.len() != src_s.len() {
                return Err(format!(
                    "GdpStateDelta dst_s[{il}] len {} != {}",
                    dst_row_s.len(),
                    src_s.len()
                ));
            }
            for (dst, &d) in dst_row_s.iter_mut().zip(src_s.iter()) {
                let add = scale * d;
                *dst += add;
                total_sq += (add as f64) * (add as f64);
            }
            elements_injected = elements_injected.saturating_add(src_s.len());
            if self.include_conv {
                let src_c = &self.delta_conv[il];
                let dst_row_c = &mut dst_conv[il];
                if dst_row_c.len() != src_c.len() {
                    return Err(format!(
                        "GdpStateDelta dst_conv[{il}] len {} != {}",
                        dst_row_c.len(),
                        src_c.len()
                    ));
                }
                for (dst, &d) in dst_row_c.iter_mut().zip(src_c.iter()) {
                    let add = scale * d;
                    *dst += add;
                    total_sq += (add as f64) * (add as f64);
                }
                elements_injected = elements_injected.saturating_add(src_c.len());
            }
            layers_injected += 1;
        }
        Ok(GdpSteerStats {
            layers_injected,
            elements_injected,
            delta_l2_norm: total_sq.sqrt(),
            effective_beta: b,
        })
    }

    pub fn encode_bytes(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let nl = self.geometry.n_gdp_layers as usize;
        let conv_flag = if self.include_conv { 1u32 } else { 0u32 };
        let flags = GDP_STATE_FLAG_IS_DELTA_STEER | (conv_flag << 8);
        let mut payload = Vec::new();
        write_f32_slice(&mut payload, &self.layer_weights, "layer_weights")?;
        for il in 0..nl {
            if self.include_conv {
                write_f32_slice(&mut payload, &self.delta_conv[il], "delta_conv")?;
            }
            write_f32_slice(&mut payload, &self.delta_s[il], "delta_s")?;
        }
        let checksum = fnv1a64(&payload);
        let mut out = Vec::with_capacity(GDP_STATE_HEADER_BYTES + payload.len());
        out.extend_from_slice(&GDP_STATE_MAGIC);
        out.extend_from_slice(&GDP_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&self.geometry.n_gdp_layers.to_le_bytes());
        out.extend_from_slice(&self.geometry.n_heads.to_le_bytes());
        out.extend_from_slice(&self.geometry.k_dim.to_le_bytes());
        out.extend_from_slice(&self.geometry.v_dim.to_le_bytes());
        out.extend_from_slice(&self.geometry.d_conv.to_le_bytes());
        out.extend_from_slice(&self.geometry.conv_channels.to_le_bytes());
        out.extend_from_slice(&self.geometry.hidden_dim.to_le_bytes());
        out.extend_from_slice(&self.geometry.n_mqa_layers.to_le_bytes());
        out.extend_from_slice(&self.geometry.mqa_k_row_bytes.to_le_bytes());
        out.extend_from_slice(&self.geometry.mqa_v_row_bytes.to_le_bytes());
        out.extend_from_slice(&self.geometry.mqa_idx_row_bytes.to_le_bytes());
        out.extend_from_slice(&self.geometry.kv_quant_tag.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&self.config_hash64.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < GDP_STATE_HEADER_BYTES {
            return Err(format!(
                "TIGDPST1 delta truncated: got {} bytes, need >= {GDP_STATE_HEADER_BYTES}",
                bytes.len()
            ));
        }
        if bytes[0..8] != GDP_STATE_MAGIC {
            return Err("invalid TIGDPST1 magic".to_string());
        }
        let ver = read_u32_le(bytes, 8)?;
        if ver != GDP_STATE_VERSION {
            return Err(format!("unsupported TIGDPST1 version {ver}"));
        }
        let flags = read_u32_le(bytes, 12)?;
        if (flags & GDP_STATE_FLAG_IS_DELTA_STEER) == 0 {
            return Err("TIGDPST1 payload is not a GdpStateDelta".to_string());
        }
        let include_conv = ((flags >> 8) & 1) != 0;
        let geometry = GdpStateGeometry {
            n_gdp_layers: read_u32_le(bytes, 16)?,
            n_heads: read_u32_le(bytes, 20)?,
            k_dim: read_u32_le(bytes, 24)?,
            v_dim: read_u32_le(bytes, 28)?,
            d_conv: read_u32_le(bytes, 32)?,
            conv_channels: read_u32_le(bytes, 36)?,
            hidden_dim: read_u32_le(bytes, 40)?,
            n_mqa_layers: read_u32_le(bytes, 44)?,
            mqa_k_row_bytes: read_u32_le(bytes, 48)?,
            mqa_v_row_bytes: read_u32_le(bytes, 52)?,
            mqa_idx_row_bytes: read_u32_le(bytes, 56)?,
            kv_quant_tag: read_u32_le(bytes, 60)?,
        };
        geometry.validate()?;
        let config_hash64 = read_u64_le(bytes, 76)?;
        let stored_checksum = read_u64_le(bytes, 84)?;
        let payload = &bytes[GDP_STATE_HEADER_BYTES..];
        let actual_checksum = fnv1a64(payload);
        if actual_checksum != stored_checksum {
            return Err(format!(
                "TIGDPST1 delta checksum mismatch: stored={stored_checksum:#018x} actual={actual_checksum:#018x}"
            ));
        }
        let nl = geometry.n_gdp_layers as usize;
        let conv_len = geometry.conv_len_per_layer()?;
        let s_len = geometry.s_len_per_layer()?;
        let mut off = 0usize;
        let layer_weights = read_f32_vec(payload, &mut off, nl, "layer_weights")?;
        let mut delta_conv = Vec::with_capacity(if include_conv { nl } else { 0 });
        let mut delta_s = Vec::with_capacity(nl);
        for _ in 0..nl {
            if include_conv {
                delta_conv.push(read_f32_vec(payload, &mut off, conv_len, "delta_conv")?);
            }
            delta_s.push(read_f32_vec(payload, &mut off, s_len, "delta_s")?);
        }
        if off != payload.len() {
            return Err(format!(
                "TIGDPST1 delta trailing bytes: consumed {off} != payload len {}",
                payload.len()
            ));
        }
        let out = Self {
            geometry,
            config_hash64,
            include_conv,
            delta_conv,
            delta_s,
            layer_weights,
        };
        out.validate()?;
        Ok(out)
    }

    pub fn save_to_path(&self, path: &Path) -> Result<usize, String> {
        let bytes = self.encode_bytes()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
            }
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
        Ok(bytes.len())
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::decode_bytes(&bytes)
    }
}
