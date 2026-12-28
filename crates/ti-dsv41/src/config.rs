use std::io;
use std::path::PathBuf;
use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};
use ti_format::router_steer::{validate_steer_strength, ROUTER_STEER_DEFAULT_STRENGTH};
use ti_format::sha256::Sha256;

use ti_moe::dax_throttle::DaxCachePriorConfig;
use ti_moe::thermal::{
    parse_thermal_poll_interval_ms_for, DEFAULT_THERMAL_POLL_INTERVAL_MS,
    MAX_THERMAL_POLL_INTERVAL_MS, MIN_THERMAL_POLL_INTERVAL_MS,
};

use crate::cpu_iq::repack_r4::{
    DEFAULT_R4_DAX_CAP_MIB, DEFAULT_R4_MAX_MIB, DEFAULT_R4_MAX_REPACK_NT, DEFAULT_R4_MIN_HITS,
    DEFAULT_R4_ZONE_A_RESERVE_MIB,
};
use crate::quants::{bf16_to_f32, dequantize_row_q8_0, f16_to_f32};
use crate::vcache::{VcacheMode, DEFAULT_MIN_SLOTS_PER_LAYER, DSV41_VRAM_HARD_CAP_BYTES};

pub const DSV41_NON_BOS_GUARD_BIAS_PENALTY: f32 = -10_000.0;
pub const DSV41_NON_BOS_GUARD_PAIRS: [(usize, usize); 22] = [
    (15, 355),
    (16, 3),
    (18, 147),
    (20, 180),
    (21, 320),
    (22, 121),
    (23, 268),
    (24, 339),
    (25, 244),
    (26, 170),
    (27, 223),
    (28, 7),
    (29, 18),
    (29, 243),
    (30, 50),
    (31, 370),
    (33, 332),
    (34, 344),
    (35, 282),
    (35, 316),
    (35, 364),
    (37, 290),
];
pub const DSV41_1214_NON_BOS_GUARD_KNOWN_SHA256S: &[[u8; 32]] = &[];

#[inline]
pub fn dsv41_is_non_bos_guarded_pair(layer_idx: usize, expert_id: usize) -> bool {
    DSV41_NON_BOS_GUARD_PAIRS
        .binary_search(&(layer_idx, expert_id))
        .is_ok()
}

#[inline]
pub fn dsv41_layer_has_non_bos_guard(layer_idx: usize) -> bool {
    DSV41_NON_BOS_GUARD_PAIRS
        .iter()
        .any(|&(il, _)| il == layer_idx)
}

pub fn build_non_bos_guarded_bias(layer_idx: usize, orig_bias: &[f32]) -> Option<Vec<f32>> {
    if !dsv41_layer_has_non_bos_guard(layer_idx) {
        return None;
    }
    let mut guarded = orig_bias.to_vec();
    let mut any_applied = false;
    for &(il, eid) in &DSV41_NON_BOS_GUARD_PAIRS {
        if il == layer_idx && eid < guarded.len() {
            guarded[eid] = DSV41_NON_BOS_GUARD_BIAS_PENALTY;
            any_applied = true;
        }
    }
    if any_applied {
        Some(guarded)
    } else {
        None
    }
}

pub fn dsv41_non_bos_guard_split_runs(positions: &[i32]) -> Vec<(usize, usize, bool)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < positions.len() {
        let non_bos = positions[i] != 0;
        let mut j = i + 1;
        while j < positions.len() && (positions[j] != 0) == non_bos {
            j += 1;
        }
        runs.push((i, j - i, non_bos));
        i = j;
    }
    runs
}

#[inline]
fn canonical_bf16_bits(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

pub fn compute_dsv41_non_bos_guard_gate_row_sha256(
    layer_rows: &[(usize, usize, &[f32])],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"ti-dsv41-non-bos-guard-v1");
    for &(il, eid, row) in layer_rows {
        h.update(&(il as u32).to_le_bytes());
        h.update(&(eid as u32).to_le_bytes());
        h.update(&(row.len() as u32).to_le_bytes());
        for &v in row {
            h.update(&canonical_bf16_bits(v).to_le_bytes());
        }
    }
    h.finalize()
}

pub fn compute_dsv41_non_bos_guard_gguf_sha256(
    model: &GgufModel,
    cfg: &Dsv41Config,
) -> Result<[u8; 32], String> {
    if cfg.block_count != 40 || cfg.n_expert != 384 || cfg.n_embd == 0 {
        return Err(format!(
            "dsv41 non_bos_guard shape mismatch: layers={} experts={} embd={}",
            cfg.block_count, cfg.n_expert, cfg.n_embd
        ));
    }
    let d = cfg.n_embd;
    let mut h = Sha256::new();
    h.update(b"ti-dsv41-non-bos-guard-v1");
    let mut row_f32 = vec![0.0f32; d];
    for &(il, eid) in &DSV41_NON_BOS_GUARD_PAIRS {
        let tname = format!("blk.{il}.ffn_gate_inp.weight");
        let info = model
            .tensor_info(&tname)
            .ok_or_else(|| format!("missing tensor {tname} for non_bos_guard hash"))?;
        let raw = model
            .tensor_bytes(&tname)
            .ok_or_else(|| format!("tensor {tname} not mmap-backed for non_bos_guard hash"))?;
        let rb = info
            .ggml_type
            .nbytes(d)
            .map_err(|e| format!("{tname} row_bytes: {e}"))?;
        let start = eid
            .checked_mul(rb)
            .ok_or_else(|| format!("{tname} row offset overflow"))?;
        let end = start
            .checked_add(rb)
            .ok_or_else(|| format!("{tname} row end overflow"))?;
        if end > raw.len() {
            return Err(format!(
                "{tname} expert {eid} out of bounds (end={end} > len={})",
                raw.len()
            ));
        }
        let slice = &raw[start..end];
        match info.ggml_type {
            GgmlType::F32 => {
                for j in 0..d {
                    row_f32[j] = f32::from_le_bytes([
                        slice[4 * j],
                        slice[4 * j + 1],
                        slice[4 * j + 2],
                        slice[4 * j + 3],
                    ]);
                }
            }
            GgmlType::BF16 => {
                for j in 0..d {
                    row_f32[j] =
                        bf16_to_f32(u16::from_le_bytes([slice[2 * j], slice[2 * j + 1]]));
                }
            }
            GgmlType::F16 => {
                for j in 0..d {
                    row_f32[j] = f16_to_f32(u16::from_le_bytes([slice[2 * j], slice[2 * j + 1]]));
                }
            }
            GgmlType::Q8_0 => {
                dequantize_row_q8_0(slice, &mut row_f32);
            }
            other => {
                return Err(format!(
                    "{tname} unsupported dtype {other:?} for non_bos_guard hash"
                ));
            }
        }
        h.update(&(il as u32).to_le_bytes());
        h.update(&(eid as u32).to_le_bytes());
        h.update(&(d as u32).to_le_bytes());
        for &v in &row_f32 {
            h.update(&canonical_bf16_bits(v).to_le_bytes());
        }
    }
    Ok(h.finalize())
}

pub fn parse_sha256_hex(raw: &str) -> Result<[u8; 32], String> {
    let s = raw.trim().strip_prefix("0x").unwrap_or(raw.trim());
    if s.len() != 64 {
        return Err(format!(
            "invalid SHA-256 hex length {} (expected 64 hex chars)",
            s.len()
        ));
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])
            .ok_or_else(|| format!("invalid hex char at offset {}", 2 * i))?;
        let lo = hex_nibble(bytes[2 * i + 1])
            .ok_or_else(|| format!("invalid hex char at offset {}", 2 * i + 1))?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41NonBosGuardPolicy {
    pub enabled: bool,
    pub expected_sha256: Option<[u8; 32]>,
}

impl Dsv41NonBosGuardPolicy {
    #[inline]
    pub fn is_checkpoint_authorized(self, computed_sha256: [u8; 32]) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(exp) = self.expected_sha256 {
            return computed_sha256 == exp;
        }
        DSV41_1214_NON_BOS_GUARD_KNOWN_SHA256S.contains(&computed_sha256)
    }
}

pub const DSV41_VRAM_HARD_CAP_MIN_MIB: usize = 16_384;
pub const DSV41_VRAM_HARD_CAP_MAX_MIB: usize = 21_350;
pub const DEFAULT_OPTANE_MAX_GB_S: f32 = 10.5;
pub const HARD_OPTANE_MAX_GB_S: f32 = 11.0;
pub const DEFAULT_PMEM0_WEIGHT: f32 = 3.5;
pub const DEFAULT_PREFILL_SPAN_TOKENS: usize = 16_384;
pub const MIN_PREFILL_SPAN_TOKENS: usize = 4_096;
pub const MAX_PREFILL_SPAN_TOKENS: usize = 32_768;
pub const DEFAULT_VCACHE_HYSTERESIS: f32 = 1.25;
pub const MIN_VCACHE_HYSTERESIS: f32 = 1.0;
pub const MAX_VCACHE_HYSTERESIS: f32 = 4.0;
pub const DEFAULT_VCACHE_WARMUP_STEPS: u64 = 64;
pub const MAX_VCACHE_WARMUP_STEPS: u64 = 65_536;
pub const DEFAULT_VCACHE_WARMUP_HYSTERESIS: f32 = 1.15;
pub const DEFAULT_VCACHE_WARMUP_MAX_SWAPS: usize = 4;

#[derive(Clone, Debug)]
pub struct Dsv41Config {
    pub block_count: usize,
    pub n_embd: usize,
    pub context_length: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub n_rot: usize,
    pub n_lora_q: usize,
    pub o_lora_rank: usize,
    pub o_group_count: usize,
    pub sliding_window: usize,

    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub expert_gating_func: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,

    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub rope_orig_ctx: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub rms_eps: f32,

    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<u32>,
    pub compress_rope_freq_base: f32,
    pub kv_src: Vec<i32>,
    pub topk_src: Vec<i32>,
    pub cand_src: i32,
    pub cand_topk_blocks: usize,
    pub cand_block_size: usize,

    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,

    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_n_heads: usize,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    pub engram_pad_token_id: usize,
    pub engram_token_map: Vec<i32>,
}

fn req<'a>(m: &'a GgufModel, k: &str) -> io::Result<&'a GgufValue> {
    m.meta(k).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing GGUF KV {k}"))
    })
}

fn req_usize(m: &GgufModel, k: &str) -> io::Result<usize> {
    req(m, k)?
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad int KV {k}")))
}

fn req_f32(m: &GgufModel, k: &str) -> io::Result<f32> {
    req(m, k)?
        .as_f32()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad f32 KV {k}")))
}

fn val_u32_vec(v: &GgufValue) -> Option<Vec<u32>> {
    match v {
        GgufValue::Array(GgufArray::U32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufValue::Array(GgufArray::U64(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        _ => None,
    }
}

fn val_u64_vec(v: &GgufValue) -> Option<Vec<u64>> {
    match v {
        GgufValue::Array(GgufArray::U64(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        _ => None,
    }
}

fn val_i32_vec(v: &GgufValue) -> Option<Vec<i32>> {
    match v {
        GgufValue::Array(GgufArray::I32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as i32).collect()),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.iter().map(|&x| x as i32).collect()),
        _ => None,
    }
}

impl Dsv41Config {
    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let arch = req(m, "general.architecture")?
            .as_str()
            .unwrap_or_default();
        if arch != "deepseek41" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected general.architecture=deepseek41, got {arch}"),
            ));
        }

        let block_count = req_usize(m, "deepseek41.block_count")?;
        if block_count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "deepseek41.block_count must be > 0",
            ));
        }
        let rope_orig_ctx = req_usize(m, "deepseek41.rope.scaling.original_context_length")?;
        let context_length = req_usize(m, "deepseek41.context_length")?;
        let rope_factor = req_f32(m, "deepseek41.rope.scaling.factor")?;
        let rope_freq_scale = if rope_factor > 0.0 { 1.0 / rope_factor } else { 1.0 };

        let compress_ratios = val_u32_vec(req(m, "deepseek41.attention.compress_ratios")?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad compress_ratios"))?;
        if compress_ratios.len() < block_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "compress_ratios len {} < block_count {block_count}",
                    compress_ratios.len()
                ),
            ));
        }
        let kv_src_arr = val_u32_vec(req(m, "deepseek41.attention.kv_source_layers")?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad kv_source_layers"))?;
        let idx_src_arr = val_u32_vec(req(m, "deepseek41.attention.indexer.source_layers")?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad indexer.source_layers"))?;

        let mut kv_src = vec![-1i32; block_count];
        let mut topk_src = vec![-1i32; block_count];
        let mut last_kv = -1i32;
        let mut last_idx = -1i32;
        for il in 0..block_count {
            let ratio = compress_ratios[il];
            if kv_src_arr.contains(&(il as u32)) {
                last_kv = il as i32;
            }
            if idx_src_arr.contains(&(il as u32)) {
                last_idx = il as i32;
            }
            if ratio == 0 {
                continue;
            }
            if ratio > 2
                || last_kv < 0
                || last_idx < last_kv
                || compress_ratios[last_kv as usize] != ratio
                || compress_ratios[last_idx as usize] != ratio
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid dsv41 kv/indexer source mapping at layer {il}"),
                ));
            }
            kv_src[il] = last_kv;
            topk_src[il] = last_idx;
        }

        let ple_layers: Vec<usize> = m
            .meta("deepseek41.ple.layers")
            .and_then(val_u32_vec)
            .unwrap_or_default()
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let ple_ngram_size = m
            .meta("deepseek41.ple.ngram_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ple_heads_per_ngram = m
            .meta("deepseek41.ple.heads_per_ngram")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ple_head_dim = m
            .meta("deepseek41.embedding_length_per_layer_input")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ple_n_heads = if ple_ngram_size > 1 {
            (ple_ngram_size - 1) * ple_heads_per_ngram
        } else {
            0
        };

        let ple_layer_multipliers = m
            .meta("deepseek41.ple.layer_multipliers")
            .and_then(val_u64_vec)
            .unwrap_or_default();
        let ple_head_offsets = m
            .meta("deepseek41.ple.head_offsets")
            .and_then(val_u32_vec)
            .unwrap_or_default();
        let ple_head_vocab_sizes = m
            .meta("deepseek41.ple.head_vocab_sizes")
            .and_then(val_u32_vec)
            .unwrap_or_default();
        let engram_pad_token_id = m
            .meta("deepseek41.engram.pad_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let engram_token_map = m
            .meta("deepseek41.engram.token_map")
            .and_then(val_i32_vec)
            .unwrap_or_default();

        let n_embd = req_usize(m, "deepseek41.embedding_length")?;
        let n_expert = req_usize(m, "deepseek41.expert_count")?;
        let n_expert_used = req_usize(m, "deepseek41.expert_used_count")?;
        if n_embd == 0 || n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid dsv41 dimensions: n_embd={n_embd} n_expert={n_expert} n_expert_used={n_expert_used}"
                ),
            ));
        }

        Ok(Self {
            block_count,
            n_embd,
            context_length,
            n_head: req_usize(m, "deepseek41.attention.head_count")?,
            n_head_kv: req_usize(m, "deepseek41.attention.head_count_kv")?,
            n_embd_head_k: req_usize(m, "deepseek41.attention.key_length")?,
            n_embd_head_v: req_usize(m, "deepseek41.attention.value_length")?,
            n_rot: req_usize(m, "deepseek41.rope.dimension_count")?,
            n_lora_q: req_usize(m, "deepseek41.attention.q_lora_rank")?,
            o_lora_rank: req_usize(m, "deepseek41.attention.output_lora_rank")?,
            o_group_count: req_usize(m, "deepseek41.attention.output_group_count")?,
            sliding_window: req_usize(m, "deepseek41.attention.sliding_window")?,

            n_expert,
            n_expert_used,
            n_expert_shared: req_usize(m, "deepseek41.expert_shared_count")?,
            n_ff_exp: req_usize(m, "deepseek41.expert_feed_forward_length")?,
            expert_gating_func: req(m, "deepseek41.expert_gating_func")?
                .as_u32()
                .unwrap_or(4),
            expert_weights_scale: req_f32(m, "deepseek41.expert_weights_scale")?,
            expert_weights_norm: req(m, "deepseek41.expert_weights_norm")?
                .as_bool()
                .unwrap_or(true),
            swiglu_clamp_exp: req(m, "deepseek41.swiglu_clamp_exp")?
                .as_f32_slice()
                .unwrap_or(&[])
                .to_vec(),
            swiglu_clamp_shexp: req(m, "deepseek41.swiglu_clamp_shexp")?
                .as_f32_slice()
                .unwrap_or(&[])
                .to_vec(),

            rope_freq_base: req_f32(m, "deepseek41.rope.freq_base")?,
            rope_freq_scale,
            rope_orig_ctx,
            yarn_beta_fast: req_f32(m, "deepseek41.rope.scaling.yarn_beta_fast")?,
            yarn_beta_slow: req_f32(m, "deepseek41.rope.scaling.yarn_beta_slow")?,
            rms_eps: req_f32(m, "deepseek41.attention.layer_norm_rms_epsilon")?,

            indexer_head_count: req_usize(m, "deepseek41.attention.indexer.head_count")?,
            indexer_key_length: req_usize(m, "deepseek41.attention.indexer.key_length")?,
            indexer_top_k: req_usize(m, "deepseek41.attention.indexer.top_k")?,
            compress_ratios,
            compress_rope_freq_base: req_f32(m, "deepseek41.attention.compress_rope_freq_base")?,
            kv_src,
            topk_src,
            cand_src: m
                .meta("deepseek41.attention.indexer.candidate_source_layer")
                .and_then(|v| v.as_i32())
                .unwrap_or(-1),
            cand_topk_blocks: m
                .meta("deepseek41.attention.indexer.candidate_top_k_blocks")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            cand_block_size: m
                .meta("deepseek41.attention.indexer.candidate_block_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,

            hc_mult: req_usize(m, "deepseek41.hyper_connection.count")?,
            hc_sinkhorn_iters: req_usize(m, "deepseek41.hyper_connection.sinkhorn_iterations")?,
            hc_eps: req_f32(m, "deepseek41.hyper_connection.epsilon")?,

            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_n_heads,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            engram_pad_token_id,
            engram_token_map,
        })
    }

    #[inline]
    pub fn engram_index(&self, layer: usize) -> Option<usize> {
        self.ple_layers.iter().position(|&l| l == layer)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumaNode0Policy {
    Off,
    Preferred,
    Bind,
}

impl NumaNode0Policy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" => Some(Self::Off),
            "preferred" | "prefer" => Some(Self::Preferred),
            "1" | "true" | "on" | "bind" => Some(Self::Bind),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Preferred => "preferred",
            Self::Bind => "bind",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingStoragePolicy {
    Auto,
    Dax,
    PageCache,
}

impl BackingStoragePolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "dax" | "fsdax" | "optane" => Some(Self::Dax),
            "page_cache" | "pagecache" | "zfs" | "data" => Some(Self::PageCache),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dax => "dax",
            Self::PageCache => "page_cache",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv41CachePriorMode {
    Auto,
    Off,
    Force2Of2,
}

impl Dsv41CachePriorMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Force2Of2 => "2/2",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" | "0" | "false" | "none" => Ok(Self::Off),
            "2/2" | "2" | "on" | "force" | "1" | "true" => Ok(Self::Force2Of2),
            other => Err(format!(
                "invalid TI_DSV41_CACHE_PRIOR value {other:?} (expected auto|off|2/2)"
            )),
        }
    }

    #[inline]
    pub const fn to_dax_cache_prior_config(self) -> DaxCachePriorConfig {
        match self {
            Self::Auto => DaxCachePriorConfig {
                enabled: true,
                trigger_temp_c: ti_moe::dax_throttle::DEFAULT_CACHE_PRIOR_TEMP_C,
                resume_temp_c: ti_moe::dax_throttle::DEFAULT_CACHE_PRIOR_RESUME_TEMP_C,
                protected_top_k: ti_moe::dax_throttle::DEFAULT_CACHE_PRIOR_PROTECTED_K,
                bonus_bps: ti_moe::dax_throttle::DEFAULT_CACHE_PRIOR_BONUS_BPS,
                skip_layers: ti_moe::dax_throttle::DEFAULT_CACHE_PRIOR_SKIP_LAYERS,
                force_active: false,
            },
            Self::Off => DaxCachePriorConfig::disabled(),
            Self::Force2Of2 => DaxCachePriorConfig::forced_2x(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dsv41RuntimeConfig {
    pub deterministic: bool,
    pub cpu_threads: usize,
    pub dspark_cpu_threads: usize,
    pub vram_cache_mib: Option<usize>,
    pub expert_profile_path: Option<PathBuf>,
    pub record_profile_path: Option<PathBuf>,
    pub profile_phases: bool,
    pub gpu_breakdown: bool,
    pub debug_stats: bool,
    pub prefill_profile: bool,
    pub use_cuda_graphs: bool,
    pub use_trunk_q8_1: bool,
    pub use_f32_splitk: bool,
    pub prefill_pcie_frac: f32,
    pub decode_pcie_min: usize,
    pub decode_mt_pcie_frac: f32,
    pub decode_mt_pcie_min_mult: usize,
    pub opt_moe6: u8,
    pub opt_mt: bool,
    pub opt_trunk: bool,
    pub opt_attn: bool,
    pub opt_engram: bool,
    pub opt_r2_moe6: bool,
    pub opt_r2_q5k: bool,
    pub opt_r2_hc: bool,
    pub opt_r2_attn: u8,
    pub opt_r2_q80: bool,
    pub opt_gpu_soa: bool,
    pub fused_cpu_m1: bool,
    pub cpu_gather: Option<bool>,
    pub backing_storage: BackingStoragePolicy,
    pub cpu_r4: bool,
    pub r4_eager: bool,
    pub r4_max_mib: usize,
    pub r4_max_mib_explicit: bool,
    pub r4_dax_cap_mib: usize,
    pub r4_zone_a_reserve_mib: usize,
    pub r4_dspark_reserve_mib: Option<usize>,
    pub r4_min_hits: u32,
    pub r4_max_repack_nt: usize,
    pub r4_stats: bool,
    pub r4_async: bool,
    pub r4_iq1m_nolut: bool,
    pub r4_iq1m_nolut_max_experts: usize,
    pub r4_prewarm_mib: usize,
    pub r4_prewarm_ms: u64,
    pub r4_prewarm_ms_explicit: bool,
    pub r4_bg_prewarm_mib: usize,
    pub r4_evict_min_age_epochs: u64,
    pub r4_evict_cooldown_epochs: u64,
    pub r4_cold_window_epochs: Option<u64>,
    pub r4_cold_step_cap: Option<u32>,
    pub r4_evict_pagecache: bool,
    pub pmem0_weight: f32,
    pub optane_max_gb_s: f32,
    pub numa_node0: NumaNode0Policy,
    pub vram_cap_mib: Option<usize>,
    pub vcache_mode: VcacheMode,
    pub vcache_floor: usize,
    pub vcache_max_swaps: usize,
    pub vcache_admit_min_score: f32,
    pub vcache_hysteresis: f32,
    pub vcache_warmup_steps: u64,
    pub vcache_ema_decay_override: Option<f32>,
    pub vcache_pin_dma: bool,
    pub vcache_pin_mib: Option<usize>,
    pub vcache_pin_hot_frac: f32,
    pub vcache_r4_dma: bool,
    pub vcache_r4_pin_mib: usize,
    pub prefill_hot_promote: bool,
    pub dspark_gguf: Option<PathBuf>,
    pub dspark_prune_vocab: usize,
    pub dspark_shortlist_path: Option<PathBuf>,
    pub dspark_q2k_r4: bool,
    pub dspark_q8_soa: bool,
    pub dspark_graphs: bool,
    pub dspark_profile: bool,
    pub dspark_prefault: bool,
    pub dspark_woa_f16: bool,
    pub dspark_lazy_head_thresh: f32,
    pub spec_mode_wants_dspark: bool,
    pub arena_excl: bool,
    pub layer_major_prefill: bool,
    pub prefill_span_tokens: Option<usize>,
    pub thermal_pacing: bool,
    pub thermal_poll_ms: u64,
    pub cache_prior: Dsv41CachePriorMode,
    pub engram_gguf: Option<PathBuf>,
    pub hugetlb_1g: bool,
    pub router_steer_path: Option<PathBuf>,
    pub router_steer_strength: f32,
    pub pf20_d2d: bool,
    pub ddio_mailbox: bool,
    pub hist1024_sampling: bool,
    pub non_bos_guard: bool,
    pub non_bos_guard_sha256: Option<[u8; 32]>,
    pub enable_ptxgen: bool,
    pub ced_exact_tail_shed: bool,
    pub yoco_prefill_keep: usize,
    pub yoco_snapshot_split: bool,
    pub short_followup_graph: bool,
    pub greedy_argmax_4b: bool,
}

impl Default for Dsv41RuntimeConfig {
    fn default() -> Self {
        Self {
            deterministic: false,
            cpu_threads: 12,
            dspark_cpu_threads: 12,
            vram_cache_mib: None,
            expert_profile_path: None,
            record_profile_path: None,
            profile_phases: false,
            gpu_breakdown: false,
            debug_stats: false,
            prefill_profile: false,
            use_cuda_graphs: true,
            use_trunk_q8_1: true,
            use_f32_splitk: true,
            prefill_pcie_frac: 0.40,
            decode_pcie_min: usize::MAX,
            decode_mt_pcie_frac: 0.0,
            decode_mt_pcie_min_mult: 1,
            opt_moe6: 1,
            opt_mt: true,
            opt_trunk: true,
            opt_attn: true,
            opt_engram: true,
            opt_r2_moe6: true,
            opt_r2_q5k: true,
            opt_r2_hc: true,
            opt_r2_attn: 2,
            opt_r2_q80: true,
            opt_gpu_soa: true,
            fused_cpu_m1: true,
            cpu_gather: None,
            backing_storage: BackingStoragePolicy::Auto,
            cpu_r4: true,
            r4_eager: false,
            r4_max_mib: DEFAULT_R4_MAX_MIB,
            r4_max_mib_explicit: false,
            r4_dax_cap_mib: DEFAULT_R4_DAX_CAP_MIB,
            r4_zone_a_reserve_mib: DEFAULT_R4_ZONE_A_RESERVE_MIB,
            r4_dspark_reserve_mib: None,
            r4_min_hits: DEFAULT_R4_MIN_HITS,
            r4_max_repack_nt: DEFAULT_R4_MAX_REPACK_NT,
            r4_stats: false,
            r4_async: true,
            r4_iq1m_nolut: false,
            r4_iq1m_nolut_max_experts: 0,
            r4_prewarm_mib: 0,
            r4_prewarm_ms: 2000,
            r4_prewarm_ms_explicit: false,
            r4_bg_prewarm_mib: 0,
            r4_evict_min_age_epochs: 16_000,
            r4_evict_cooldown_epochs: 200,
            r4_cold_window_epochs: None,
            r4_cold_step_cap: None,
            r4_evict_pagecache: false,
            pmem0_weight: DEFAULT_PMEM0_WEIGHT,
            optane_max_gb_s: DEFAULT_OPTANE_MAX_GB_S,
            numa_node0: NumaNode0Policy::Bind,
            vram_cap_mib: None,
            vcache_mode: VcacheMode::Global,
            vcache_floor: DEFAULT_MIN_SLOTS_PER_LAYER,
            vcache_max_swaps: 2,
            vcache_admit_min_score: 1.5,
            vcache_hysteresis: DEFAULT_VCACHE_HYSTERESIS,
            vcache_warmup_steps: DEFAULT_VCACHE_WARMUP_STEPS,
            vcache_ema_decay_override: None,
            vcache_pin_dma: false,
            vcache_pin_mib: None,
            vcache_pin_hot_frac: 0.0,
            vcache_r4_dma: false,
            vcache_r4_pin_mib: 0,
            prefill_hot_promote: false,
            dspark_gguf: None,
            dspark_prune_vocab: 0,
            dspark_shortlist_path: None,
            dspark_q2k_r4: true,
            dspark_q8_soa: true,
            dspark_graphs: true,
            dspark_profile: false,
            dspark_prefault: true,
            dspark_woa_f16: false,
            dspark_lazy_head_thresh: 0.42,
            spec_mode_wants_dspark: true,
            arena_excl: true,
            layer_major_prefill: false,
            prefill_span_tokens: None,
            thermal_pacing: true,
            thermal_poll_ms: DEFAULT_THERMAL_POLL_INTERVAL_MS,
            cache_prior: Dsv41CachePriorMode::Auto,
            engram_gguf: None,
            hugetlb_1g: false,
            router_steer_path: None,
            router_steer_strength: ROUTER_STEER_DEFAULT_STRENGTH,
            pf20_d2d: false,
            ddio_mailbox: false,
            hist1024_sampling: false,
            non_bos_guard: false,
            non_bos_guard_sha256: None,
            enable_ptxgen: false,
            ced_exact_tail_shed: true,
            yoco_prefill_keep: 0,
            yoco_snapshot_split: false,
            short_followup_graph: true,
            greedy_argmax_4b: true,
        }
    }
}

fn parse_env_bool(name: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        other => Err(format!("invalid boolean for {name}: {other:?}")),
    }
}

fn parse_env_usize(name: &str, raw: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|e| format!("invalid usize for {name}: {raw:?} ({e})"))
}

fn parse_env_u32(name: &str, raw: &str) -> Result<u32, String> {
    raw.trim()
        .parse::<u32>()
        .map_err(|e| format!("invalid u32 for {name}: {raw:?} ({e})"))
}

fn parse_env_u64(name: &str, raw: &str) -> Result<u64, String> {
    raw.trim()
        .parse::<u64>()
        .map_err(|e| format!("invalid u64 for {name}: {raw:?} ({e})"))
}

fn parse_env_u8(name: &str, raw: &str) -> Result<u8, String> {
    raw.trim()
        .parse::<u8>()
        .map_err(|e| format!("invalid u8 for {name}: {raw:?} ({e})"))
}

fn parse_env_f32(name: &str, raw: &str) -> Result<f32, String> {
    let v = raw
        .trim()
        .parse::<f32>()
        .map_err(|e| format!("invalid f32 for {name}: {raw:?} ({e})"))?;
    if !v.is_finite() {
        return Err(format!("non-finite f32 for {name}: {raw:?}"));
    }
    Ok(v)
}

impl Dsv41RuntimeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(|k| std::env::var(k).ok())
    }

    pub fn from_env_or_default() -> Self {
        Self::from_env().unwrap_or_default()
    }

    pub fn parse_from<F>(mut get: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut get_ne = |k: &str| -> Option<String> {
            get(k).and_then(|v| {
                let t = v.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            })
        };

        let mut cfg = Self::default();

        if let Some(v) = get_ne("TI_DSV41_DETERMINISTIC") {
            cfg.deterministic = parse_env_bool("TI_DSV41_DETERMINISTIC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_THREADS") {
            cfg.cpu_threads = parse_env_usize("TI_DSV41_THREADS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_CPU_THREADS") {
            cfg.dspark_cpu_threads = parse_env_usize("TI_DSV41_CPU_THREADS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_MIB") {
            cfg.vram_cache_mib = Some(parse_env_usize("TI_DSV41_VCACHE_MIB", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_EXPERT_PROFILE") {
            cfg.expert_profile_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_DSV41_RECORD_EXPERT_PROFILE")
            .or_else(|| get_ne("TI_DSV41_EXPERT_PROFILE_SAVE"))
        {
            cfg.record_profile_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_DSV41_PROFILE") {
            cfg.profile_phases = parse_env_bool("TI_DSV41_PROFILE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_GPU_BREAKDOWN") {
            cfg.gpu_breakdown = parse_env_bool("TI_DSV41_GPU_BREAKDOWN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DEBUG_STATS") {
            cfg.debug_stats = parse_env_bool("TI_DSV41_DEBUG_STATS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_PREFILL_PROFILE") {
            cfg.prefill_profile = parse_env_bool("TI_DSV41_PREFILL_PROFILE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_CUDA_GRAPHS") {
            cfg.use_cuda_graphs = parse_env_bool("TI_DSV41_CUDA_GRAPHS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_TRUNK_Q8_1") {
            cfg.use_trunk_q8_1 = parse_env_bool("TI_DSV41_TRUNK_Q8_1", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_F32_SPLITK") {
            cfg.use_f32_splitk = parse_env_bool("TI_DSV41_F32_SPLITK", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_PREFILL_PCIE_FRAC") {
            cfg.prefill_pcie_frac = parse_env_f32("TI_DSV41_PREFILL_PCIE_FRAC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DECODE_PCIE_MIN") {
            cfg.decode_pcie_min = parse_env_usize("TI_DSV41_DECODE_PCIE_MIN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DECODE_MT_PCIE_FRAC") {
            cfg.decode_mt_pcie_frac = parse_env_f32("TI_DSV41_DECODE_MT_PCIE_FRAC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DECODE_MT_PCIE_MIN_MULT") {
            cfg.decode_mt_pcie_min_mult = parse_env_usize("TI_DSV41_DECODE_MT_PCIE_MIN_MULT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_MOE6") {
            cfg.opt_moe6 = parse_env_u8("TI_DSV41_OPT_MOE6", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_MT") {
            cfg.opt_mt = parse_env_bool("TI_DSV41_OPT_MT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_TRUNK") {
            cfg.opt_trunk = parse_env_bool("TI_DSV41_OPT_TRUNK", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_ATTN") {
            cfg.opt_attn = parse_env_bool("TI_DSV41_OPT_ATTN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_ENGRAM") {
            cfg.opt_engram = parse_env_bool("TI_DSV41_OPT_ENGRAM", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_MOE6") {
            cfg.opt_r2_moe6 = parse_env_bool("TI_DSV41_R2_MOE6", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_Q5K") {
            cfg.opt_r2_q5k = parse_env_bool("TI_DSV41_R2_Q5K", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_HC") {
            cfg.opt_r2_hc = parse_env_bool("TI_DSV41_R2_HC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_ATTN") {
            cfg.opt_r2_attn = parse_env_u8("TI_DSV41_R2_ATTN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_Q80") {
            cfg.opt_r2_q80 = parse_env_bool("TI_DSV41_R2_Q80", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_GPU_SOA") {
            cfg.opt_gpu_soa = parse_env_bool("TI_DSV41_OPT_GPU_SOA", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_FUSED_CPU_M1") {
            cfg.fused_cpu_m1 = parse_env_bool("TI_DSV41_FUSED_CPU_M1", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_CPU_GATHER") {
            cfg.cpu_gather = Some(parse_env_bool("TI_DSV41_CPU_GATHER", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_BACKING_STORAGE") {
            cfg.backing_storage = BackingStoragePolicy::parse(&v)
                .ok_or_else(|| format!("invalid TI_DSV41_BACKING_STORAGE: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_DSV41_CPU_R4") {
            cfg.cpu_r4 = parse_env_bool("TI_DSV41_CPU_R4", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_EAGER") {
            cfg.r4_eager = parse_env_bool("TI_DSV41_R4_EAGER", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_MAX_MIB") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.r4_max_mib = DEFAULT_R4_MAX_MIB;
                cfg.r4_max_mib_explicit = false;
            } else {
                cfg.r4_max_mib = parse_env_usize("TI_DSV41_R4_MAX_MIB", &v)?;
                cfg.r4_max_mib_explicit = true;
            }
        }
        if let Some(v) = get_ne("TI_DSV41_R4_DAX_CAP_MIB") {
            cfg.r4_dax_cap_mib = parse_env_usize("TI_DSV41_R4_DAX_CAP_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_ZONE_A_RESERVE_MIB") {
            cfg.r4_zone_a_reserve_mib = parse_env_usize("TI_DSV41_R4_ZONE_A_RESERVE_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_DSPARK_RESERVE_MIB") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.r4_dspark_reserve_mib = None;
            } else {
                cfg.r4_dspark_reserve_mib =
                    Some(parse_env_usize("TI_DSV41_R4_DSPARK_RESERVE_MIB", &v)?);
            }
        }
        if let Some(v) = get_ne("TI_DSV41_R4_MIN_HITS") {
            cfg.r4_min_hits = parse_env_u32("TI_DSV41_R4_MIN_HITS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_MAX_REPACK_NT") {
            cfg.r4_max_repack_nt = parse_env_usize("TI_DSV41_R4_MAX_REPACK_NT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_STATS") {
            cfg.r4_stats = parse_env_bool("TI_DSV41_R4_STATS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_ASYNC") {
            cfg.r4_async = parse_env_bool("TI_DSV41_R4_ASYNC", &v)?;
        } else {
            cfg.r4_async = !cfg.deterministic;
        }
        let mut r4_iq1m_nolut_explicit = false;
        if let Some(v) = get_ne("TI_DSV41_R4_IQ1M_NOLUT") {
            cfg.r4_iq1m_nolut = parse_env_bool("TI_DSV41_R4_IQ1M_NOLUT", &v)?;
            r4_iq1m_nolut_explicit = true;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS") {
            cfg.r4_iq1m_nolut_max_experts =
                parse_env_usize("TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS", &v)?;
            if cfg.r4_iq1m_nolut_max_experts > 0 && !r4_iq1m_nolut_explicit {
                cfg.r4_iq1m_nolut = true;
            }
        }
        if let Some(v) = get_ne("TI_DSV41_R4_PREWARM_MIB") {
            cfg.r4_prewarm_mib = parse_env_usize("TI_DSV41_R4_PREWARM_MIB", &v)?;
        } else if cfg.deterministic {
            cfg.r4_prewarm_mib = 0;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_PREWARM_MS") {
            cfg.r4_prewarm_ms = parse_env_u64("TI_DSV41_R4_PREWARM_MS", &v)?;
            cfg.r4_prewarm_ms_explicit = true;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_BG_PREWARM_MIB") {
            cfg.r4_bg_prewarm_mib = parse_env_usize("TI_DSV41_R4_BG_PREWARM_MIB", &v)?;
        } else if cfg.deterministic {
            cfg.r4_bg_prewarm_mib = 0;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_EVICT_MIN_AGE_EPOCHS") {
            cfg.r4_evict_min_age_epochs =
                parse_env_u64("TI_DSV41_R4_EVICT_MIN_AGE_EPOCHS", &v)?;
        } else if let Some(v) = get_ne("TI_DSV41_R4_EVICT_AGE") {
            cfg.r4_evict_min_age_epochs = parse_env_u64("TI_DSV41_R4_EVICT_AGE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_EVICT_COOLDOWN") {
            cfg.r4_evict_cooldown_epochs = parse_env_u64("TI_DSV41_R4_EVICT_COOLDOWN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_COLD_WINDOW") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.r4_cold_window_epochs = None;
            } else {
                cfg.r4_cold_window_epochs = Some(parse_env_u64("TI_DSV41_R4_COLD_WINDOW", &v)?);
            }
        }
        if let Some(v) = get_ne("TI_DSV41_R4_COLD_STEP_CAP") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.r4_cold_step_cap = None;
            } else {
                cfg.r4_cold_step_cap = Some(parse_env_u32("TI_DSV41_R4_COLD_STEP_CAP", &v)?);
            }
        }
        if let Some(v) = get_ne("TI_DSV41_R4_EVICT_PAGECACHE") {
            cfg.r4_evict_pagecache = parse_env_bool("TI_DSV41_R4_EVICT_PAGECACHE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_PMEM0_WEIGHT") {
            cfg.pmem0_weight = parse_env_f32("TI_DSV41_PMEM0_WEIGHT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPTANE_MAX_GB_S") {
            cfg.optane_max_gb_s = parse_env_f32("TI_DSV41_OPTANE_MAX_GB_S", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_NUMA_NODE0") {
            cfg.numa_node0 = NumaNode0Policy::parse(&v)
                .ok_or_else(|| format!("invalid TI_DSV41_NUMA_NODE0: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_DSV41_VRAM_CAP_MIB") {
            cfg.vram_cap_mib = Some(parse_env_usize("TI_DSV41_VRAM_CAP_MIB", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_MODE") {
            cfg.vcache_mode = VcacheMode::parse(&v)
                .ok_or_else(|| format!("invalid TI_DSV41_VCACHE_MODE: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_FLOOR") {
            cfg.vcache_floor = parse_env_usize("TI_DSV41_VCACHE_FLOOR", &v)?;
        }
        cfg.vcache_max_swaps = match get_ne("TI_DSV41_VCACHE_MAX_SWAPS") {
            Some(v) => parse_env_usize("TI_DSV41_VCACHE_MAX_SWAPS", &v)?,
            None => match cfg.vcache_mode {
                VcacheMode::Global => 2,
                VcacheMode::Uniform => 1,
            },
        };
        cfg.vcache_admit_min_score = match get_ne("TI_DSV41_VCACHE_ADMIT_MIN") {
            Some(v) => parse_env_f32("TI_DSV41_VCACHE_ADMIT_MIN", &v)?,
            None => match cfg.vcache_mode {
                VcacheMode::Global => 1.5,
                VcacheMode::Uniform => 0.0,
            },
        };
        if let Some(v) = get_ne("TI_DSV41_VCACHE_HYSTERESIS") {
            cfg.vcache_hysteresis = parse_env_f32("TI_DSV41_VCACHE_HYSTERESIS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_WARMUP_STEPS") {
            cfg.vcache_warmup_steps = parse_env_u64("TI_DSV41_VCACHE_WARMUP_STEPS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_EMA_DECAY") {
            cfg.vcache_ema_decay_override = Some(parse_env_f32("TI_DSV41_VCACHE_EMA_DECAY", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_PIN_DMA") {
            cfg.vcache_pin_dma = parse_env_bool("TI_DSV41_VCACHE_PIN_DMA", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_PIN_MIB") {
            cfg.vcache_pin_mib = Some(parse_env_usize("TI_DSV41_VCACHE_PIN_MIB", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_PIN_HOT_FRAC") {
            cfg.vcache_pin_hot_frac = parse_env_f32("TI_DSV41_VCACHE_PIN_HOT_FRAC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_R4_DMA") {
            cfg.vcache_r4_dma = parse_env_bool("TI_DSV41_VCACHE_R4_DMA", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_R4_PIN_MIB") {
            cfg.vcache_r4_pin_mib = parse_env_usize("TI_DSV41_VCACHE_R4_PIN_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_PREFILL_HOT_PROMOTE") {
            cfg.prefill_hot_promote = parse_env_bool("TI_DSV41_PREFILL_HOT_PROMOTE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_GGUF") {
            cfg.dspark_gguf = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_PRUNE_VOCAB") {
            cfg.dspark_prune_vocab = parse_env_usize("TI_DSV41_DSPARK_PRUNE_VOCAB", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DRAFT_SHORTLIST") {
            cfg.dspark_shortlist_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_Q2K_R4") {
            cfg.dspark_q2k_r4 = parse_env_bool("TI_DSV41_DSPARK_Q2K_R4", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_Q8_SOA") {
            cfg.dspark_q8_soa = parse_env_bool("TI_DSV41_DSPARK_Q8_SOA", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_GRAPHS") {
            cfg.dspark_graphs = parse_env_bool("TI_DSV41_DSPARK_GRAPHS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_PROFILE") {
            cfg.dspark_profile = parse_env_bool("TI_DSV41_DSPARK_PROFILE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_PREFAULT") {
            cfg.dspark_prefault = parse_env_bool("TI_DSV41_DSPARK_PREFAULT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_WOA_F16") {
            cfg.dspark_woa_f16 = parse_env_bool("TI_DSV41_DSPARK_WOA_F16", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_LAZY_HEAD_THRESH") {
            cfg.dspark_lazy_head_thresh = parse_env_f32("TI_DSV41_DSPARK_LAZY_HEAD_THRESH", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_SPEC_MODE") {
            cfg.spec_mode_wants_dspark =
                matches!(v.to_ascii_lowercase().as_str(), "dspark" | "hybrid");
        }
        if let Some(v) = get_ne("TI_DSV41_ARENA_EXCL") {
            cfg.arena_excl = parse_env_bool("TI_DSV41_ARENA_EXCL", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_LAYER_MAJOR_PREFILL") {
            cfg.layer_major_prefill = parse_env_bool("TI_DSV41_LAYER_MAJOR_PREFILL", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_PREFILL_SPAN_TOKENS") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.prefill_span_tokens = None;
            } else {
                cfg.prefill_span_tokens =
                    Some(parse_env_usize("TI_DSV41_PREFILL_SPAN_TOKENS", &v)?);
            }
        }
        if let Some(v) = get_ne("TI_DSV41_THERMAL_PACING") {
            cfg.thermal_pacing = parse_env_bool("TI_DSV41_THERMAL_PACING", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_THERMAL_POLL_MS") {
            cfg.thermal_poll_ms =
                parse_thermal_poll_interval_ms_for("TI_DSV41_THERMAL_POLL_MS", Some(&v))?;
        }
        if let Some(v) = get_ne("TI_DSV41_CACHE_PRIOR") {
            cfg.cache_prior = Dsv41CachePriorMode::parse(&v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_ENGRAM_GGUF") {
            cfg.engram_gguf = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_HUGETLB_1G") {
            cfg.hugetlb_1g = parse_env_bool("TI_HUGETLB_1G", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_ROUTER_STEER") {
            cfg.router_steer_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_DSV41_ROUTER_STEER_STRENGTH") {
            cfg.router_steer_strength = parse_env_f32("TI_DSV41_ROUTER_STEER_STRENGTH", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_PF20_D2D") {
            cfg.pf20_d2d = parse_env_bool("TI_DSV41_PF20_D2D", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DDIO_MAILBOX") {
            cfg.ddio_mailbox = parse_env_bool("TI_DSV41_DDIO_MAILBOX", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_HIST1024") {
            cfg.hist1024_sampling = parse_env_bool("TI_DSV41_HIST1024", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_NON_BOS_GUARD") {
            cfg.non_bos_guard = parse_env_bool("TI_DSV41_NON_BOS_GUARD", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_NON_BOS_GUARD_SHA256") {
            cfg.non_bos_guard_sha256 = Some(parse_sha256_hex(&v)?);
        }
        if let Some(v) = get_ne("TI_PTXGEN") {
            cfg.enable_ptxgen = parse_env_bool("TI_PTXGEN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_CED_EXACT_SHED") {
            cfg.ced_exact_tail_shed = parse_env_bool("TI_DSV41_CED_EXACT_SHED", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_YOCO_KEEP") {
            cfg.yoco_prefill_keep = parse_env_usize("TI_DSV41_YOCO_KEEP", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_YOCO_SNAP_SPLIT") {
            cfg.yoco_snapshot_split = parse_env_bool("TI_DSV41_YOCO_SNAP_SPLIT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_SHORT_FOLLOWUP_GRAPH") {
            cfg.short_followup_graph = parse_env_bool("TI_DSV41_SHORT_FOLLOWUP_GRAPH", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_GREEDY_ARGMAX_4B") {
            cfg.greedy_argmax_4b = parse_env_bool("TI_DSV41_GREEDY_ARGMAX_4B", &v)?;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.cpu_threads == 0 || self.cpu_threads > 64 {
            return Err(format!(
                "TI_DSV41_THREADS ({}) must be in 1..=64",
                self.cpu_threads
            ));
        }
        if self.dspark_cpu_threads == 0 || self.dspark_cpu_threads > 64 {
            return Err(format!(
                "TI_DSV41_CPU_THREADS ({}) must be in 1..=64",
                self.dspark_cpu_threads
            ));
        }
        if !self.prefill_pcie_frac.is_finite() || !(0.0..=1.0).contains(&self.prefill_pcie_frac) {
            return Err(format!(
                "TI_DSV41_PREFILL_PCIE_FRAC ({}) must be in 0.0..=1.0",
                self.prefill_pcie_frac
            ));
        }
        if !self.decode_mt_pcie_frac.is_finite() || !(0.0..=1.0).contains(&self.decode_mt_pcie_frac) {
            return Err(format!(
                "TI_DSV41_DECODE_MT_PCIE_FRAC ({}) must be in 0.0..=1.0",
                self.decode_mt_pcie_frac
            ));
        }
        if self.decode_mt_pcie_min_mult == 0 || self.decode_mt_pcie_min_mult > 8 {
            return Err(format!(
                "TI_DSV41_DECODE_MT_PCIE_MIN_MULT ({}) must be in 1..=8",
                self.decode_mt_pcie_min_mult
            ));
        }
        if !self.pmem0_weight.is_finite() || !(0.5..=100.0).contains(&self.pmem0_weight) {
            return Err(format!(
                "TI_DSV41_PMEM0_WEIGHT ({}) must be in 0.5..=100.0",
                self.pmem0_weight
            ));
        }
        if !self.optane_max_gb_s.is_finite()
            || !(1.0..=HARD_OPTANE_MAX_GB_S).contains(&self.optane_max_gb_s)
        {
            return Err(format!(
                "TI_DSV41_OPTANE_MAX_GB_S ({}) must be in 1.0..={HARD_OPTANE_MAX_GB_S}",
                self.optane_max_gb_s
            ));
        }
        if let Some(vcap) = self.vram_cap_mib {
            if !(DSV41_VRAM_HARD_CAP_MIN_MIB..=DSV41_VRAM_HARD_CAP_MAX_MIB).contains(&vcap) {
                return Err(format!(
                    "TI_DSV41_VRAM_CAP_MIB ({vcap}) must be in {DSV41_VRAM_HARD_CAP_MIN_MIB}..={DSV41_VRAM_HARD_CAP_MAX_MIB}"
                ));
            }
        }
        if self.r4_dax_cap_mib > 256 * 1024 {
            return Err(format!(
                "TI_DSV41_R4_DAX_CAP_MIB ({}) must be <= 262144",
                self.r4_dax_cap_mib
            ));
        }
        if self.vcache_r4_pin_mib > 256 * 1024 {
            return Err(format!(
                "TI_DSV41_VCACHE_R4_PIN_MIB ({}) must be <= 262144",
                self.vcache_r4_pin_mib
            ));
        }
        if !self.vcache_pin_hot_frac.is_finite() || !(0.0..=1.0).contains(&self.vcache_pin_hot_frac) {
            return Err(format!(
                "TI_DSV41_VCACHE_PIN_HOT_FRAC ({}) must be in 0.0..=1.0",
                self.vcache_pin_hot_frac
            ));
        }
        if self.r4_zone_a_reserve_mib < 1024 || self.r4_zone_a_reserve_mib > 128 * 1024 {
            return Err(format!(
                "TI_DSV41_R4_ZONE_A_RESERVE_MIB ({}) must be in 1024..=131072",
                self.r4_zone_a_reserve_mib
            ));
        }
        if let Some(dres) = self.r4_dspark_reserve_mib {
            if dres > 64 * 1024 {
                return Err(format!(
                    "TI_DSV41_R4_DSPARK_RESERVE_MIB ({dres}) must be <= 65536"
                ));
            }
        }
        if self.r4_min_hits == 0 {
            return Err("TI_DSV41_R4_MIN_HITS must be >= 1".to_string());
        }
        if self.r4_evict_min_age_epochs == 0 {
            return Err("TI_DSV41_R4_EVICT_AGE must be >= 1".to_string());
        }
        if let Some(cap) = self.r4_cold_step_cap {
            if cap > 64 {
                return Err(format!(
                    "TI_DSV41_R4_COLD_STEP_CAP ({cap}) must be <= 64"
                ));
            }
        }
        if self.vcache_max_swaps > 6 {
            return Err(format!(
                "TI_DSV41_VCACHE_MAX_SWAPS ({}) must be in 0..=6",
                self.vcache_max_swaps
            ));
        }
        if !self.vcache_admit_min_score.is_finite() || self.vcache_admit_min_score < 0.0 {
            return Err(format!(
                "TI_DSV41_VCACHE_ADMIT_MIN ({}) must be finite and >= 0.0",
                self.vcache_admit_min_score
            ));
        }
        if !self.vcache_hysteresis.is_finite()
            || !(MIN_VCACHE_HYSTERESIS..=MAX_VCACHE_HYSTERESIS).contains(&self.vcache_hysteresis)
        {
            return Err(format!(
                "TI_DSV41_VCACHE_HYSTERESIS ({}) must be in {MIN_VCACHE_HYSTERESIS}..={MAX_VCACHE_HYSTERESIS}",
                self.vcache_hysteresis
            ));
        }
        if self.vcache_warmup_steps > MAX_VCACHE_WARMUP_STEPS {
            return Err(format!(
                "TI_DSV41_VCACHE_WARMUP_STEPS ({}) must be <= {MAX_VCACHE_WARMUP_STEPS}",
                self.vcache_warmup_steps
            ));
        }
        if let Some(d) = self.vcache_ema_decay_override {
            if !d.is_finite() || d <= 0.5 || d > 0.9999 {
                return Err(format!(
                    "TI_DSV41_VCACHE_EMA_DECAY ({d}) must be in (0.5, 0.9999]"
                ));
            }
        }
        if !self.dspark_lazy_head_thresh.is_finite()
            || !(0.0..=2.0).contains(&self.dspark_lazy_head_thresh)
        {
            return Err(format!(
                "TI_DSV41_DSPARK_LAZY_HEAD_THRESH ({}) must be in 0.0..=2.0",
                self.dspark_lazy_head_thresh
            ));
        }
        if let Some(span) = self.prefill_span_tokens {
            if !(MIN_PREFILL_SPAN_TOKENS..=MAX_PREFILL_SPAN_TOKENS).contains(&span) {
                return Err(format!(
                    "TI_DSV41_PREFILL_SPAN_TOKENS ({span}) must be in {MIN_PREFILL_SPAN_TOKENS}..={MAX_PREFILL_SPAN_TOKENS}"
                ));
            }
        }
        if !(MIN_THERMAL_POLL_INTERVAL_MS..=MAX_THERMAL_POLL_INTERVAL_MS)
            .contains(&self.thermal_poll_ms)
        {
            return Err(format!(
                "TI_DSV41_THERMAL_POLL_MS ({}) must be in {MIN_THERMAL_POLL_INTERVAL_MS}..={MAX_THERMAL_POLL_INTERVAL_MS}",
                self.thermal_poll_ms
            ));
        }
        validate_steer_strength(self.router_steer_strength)?;
        if self.yoco_prefill_keep != 0 && self.yoco_prefill_keep < DSV41_YOCO_MIN_KEEP {
            return Err(format!(
                "TI_DSV41_YOCO_KEEP ({}) must be 0 (off) or >= {DSV41_YOCO_MIN_KEEP}",
                self.yoco_prefill_keep
            ));
        }
        Ok(())
    }

    #[inline]
    pub const fn effective_arena_excl(&self, effective_dax: bool) -> bool {
        self.arena_excl && effective_dax
    }

    #[inline]
    pub const fn effective_prefill_span_tokens(&self, avail_ram_mib: usize) -> usize {
        match self.prefill_span_tokens {
            Some(span) => span,
            None => {
                if avail_ram_mib >= 6_144 {
                    DEFAULT_PREFILL_SPAN_TOKENS
                } else if avail_ram_mib >= 3_072 {
                    8_192
                } else {
                    MIN_PREFILL_SPAN_TOKENS
                }
            }
        }
    }

    #[inline]
    pub const fn effective_cache_prior_config(&self) -> DaxCachePriorConfig {
        if self.deterministic {
            DaxCachePriorConfig::disabled()
        } else {
            self.cache_prior.to_dax_cache_prior_config()
        }
    }

    pub fn effective_vcache_pin_mib(&self) -> Option<usize> {
        self.vcache_pin_mib.or(if self.vcache_pin_dma {
            Some(64 * 1024)
        } else {
            None
        })
    }

    pub fn effective_vram_hard_cap_bytes(&self) -> usize {
        self.vram_cap_mib
            .map(|mib| mib.min(DSV41_VRAM_HARD_CAP_MAX_MIB).saturating_mul(1024 * 1024))
            .unwrap_or(DSV41_VRAM_HARD_CAP_BYTES)
    }

    #[inline]
    pub const fn non_bos_guard_policy(&self) -> Dsv41NonBosGuardPolicy {
        Dsv41NonBosGuardPolicy {
            enabled: self.non_bos_guard,
            expected_sha256: self.non_bos_guard_sha256,
        }
    }

    #[inline]
    pub const fn short_followup_policy(&self) -> Dsv41ShortFollowupPolicy {
        Dsv41ShortFollowupPolicy {
            enabled: self.short_followup_graph,
            max_followup_tokens: DSV41_SHORT_FOLLOWUP_MAX_TOKENS,
            max_graph_m: DSV41_SHORT_FOLLOWUP_MAX_M,
        }
    }
}

pub const DSV41_YOCO_SPLIT_LAYER: usize = 20;
pub const DSV41_YOCO_MIN_KEEP: usize = 128;
pub const DSV41_YOCO_DEFAULT_KEEP: usize = 140;
pub const DSV41_SHORT_FOLLOWUP_MAX_M: usize = 8;
pub const DSV41_SHORT_FOLLOWUP_MAX_TOKENS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv41YocoMode {
    Disabled,
    CedExactTailShed,
    YocoCompactKeep { keep: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41YocoPlan {
    pub mode: Dsv41YocoMode,
    pub split_layer: usize,
    pub call_start_pos: usize,
    pub total_end_pos: usize,
    pub consumer_valid_start: usize,
    pub final_live_out: usize,
    pub swa_window: usize,
}

#[inline]
pub const fn ced_layer_live_in(
    layer: usize,
    n_layers: usize,
    total_tokens: usize,
    swa_window: usize,
    final_live_out: usize,
) -> usize {
    if layer < DSV41_YOCO_SPLIT_LAYER || layer >= n_layers || swa_window == 0 {
        return total_tokens;
    }
    let base_out = if final_live_out == 0 { 1 } else { final_live_out };
    let steps = n_layers - layer;
    let need = base_out.saturating_add(steps.saturating_mul(swa_window.saturating_sub(1)));
    if need < total_tokens {
        need
    } else {
        total_tokens
    }
}

#[inline]
pub const fn ced_layer_live_out(
    layer: usize,
    n_layers: usize,
    total_tokens: usize,
    swa_window: usize,
    final_live_out: usize,
) -> usize {
    if layer < DSV41_YOCO_SPLIT_LAYER || layer >= n_layers || swa_window == 0 {
        return total_tokens;
    }
    let base_out = if final_live_out == 0 { 1 } else { final_live_out };
    let steps = (n_layers - 1) - layer;
    let need = base_out.saturating_add(steps.saturating_mul(swa_window.saturating_sub(1)));
    if need < total_tokens {
        need
    } else {
        total_tokens
    }
}

#[inline]
pub const fn clamp_raw_valid_start(
    cur_pos: usize,
    swa_window: usize,
    raw_valid_start: usize,
) -> (usize, usize) {
    let swa_lo = cur_pos.saturating_sub(swa_window.saturating_sub(1));
    let lo = if raw_valid_start > swa_lo {
        raw_valid_start
    } else {
        swa_lo
    };
    let end_excl = cur_pos.saturating_add(1);
    let raw_start = if lo < end_excl { lo } else { end_excl };
    let n_raw = end_excl.saturating_sub(raw_start);
    (raw_start, n_raw)
}

#[allow(clippy::too_many_arguments)]
pub fn plan_dsv41_yoco_prefill(
    call_start_pos: usize,
    total_prompt_tokens: usize,
    n_layers: usize,
    swa_window: usize,
    ced_exact_tail_shed: bool,
    yoco_prefill_keep: usize,
    all_logits: bool,
    spec_mode: bool,
    dspark_capture_keep: usize,
) -> Result<Dsv41YocoPlan, String> {
    if swa_window == 0 {
        return Err("plan_dsv41_yoco_prefill: swa_window must be >= 1".to_string());
    }
    if yoco_prefill_keep != 0 && yoco_prefill_keep < swa_window {
        return Err(format!(
            "plan_dsv41_yoco_prefill: keep ({yoco_prefill_keep}) < swa_window ({swa_window})"
        ));
    }
    let total_end_pos = call_start_pos.saturating_add(total_prompt_tokens);
    let final_live_out = dspark_capture_keep.max(1).min(total_prompt_tokens.max(1));
    if all_logits
        || spec_mode
        || total_prompt_tokens == 0
        || n_layers <= DSV41_YOCO_SPLIT_LAYER
    {
        return Ok(Dsv41YocoPlan {
            mode: Dsv41YocoMode::Disabled,
            split_layer: DSV41_YOCO_SPLIT_LAYER,
            call_start_pos,
            total_end_pos,
            consumer_valid_start: 0,
            final_live_out,
            swa_window,
        });
    }
    if yoco_prefill_keep >= swa_window {
        if total_prompt_tokens > yoco_prefill_keep {
            let consumer_valid_start =
                call_start_pos.max(total_end_pos.saturating_sub(yoco_prefill_keep));
            return Ok(Dsv41YocoPlan {
                mode: Dsv41YocoMode::YocoCompactKeep {
                    keep: yoco_prefill_keep,
                },
                split_layer: DSV41_YOCO_SPLIT_LAYER,
                call_start_pos,
                total_end_pos,
                consumer_valid_start,
                final_live_out,
                swa_window,
            });
        }
        return Ok(Dsv41YocoPlan {
            mode: Dsv41YocoMode::Disabled,
            split_layer: DSV41_YOCO_SPLIT_LAYER,
            call_start_pos,
            total_end_pos,
            consumer_valid_start: 0,
            final_live_out,
            swa_window,
        });
    }
    if ced_exact_tail_shed {
        let live_in_20 = ced_layer_live_in(
            DSV41_YOCO_SPLIT_LAYER,
            n_layers,
            total_prompt_tokens,
            swa_window,
            final_live_out,
        );
        let consumer_valid_start = call_start_pos.max(total_end_pos.saturating_sub(live_in_20));
        if consumer_valid_start > call_start_pos || live_in_20 < total_prompt_tokens || total_prompt_tokens > swa_window {
            return Ok(Dsv41YocoPlan {
                mode: Dsv41YocoMode::CedExactTailShed,
                split_layer: DSV41_YOCO_SPLIT_LAYER,
                call_start_pos,
                total_end_pos,
                consumer_valid_start,
                final_live_out,
                swa_window,
            });
        }
    }
    Ok(Dsv41YocoPlan {
        mode: Dsv41YocoMode::Disabled,
        split_layer: DSV41_YOCO_SPLIT_LAYER,
        call_start_pos,
        total_end_pos,
        consumer_valid_start: 0,
        final_live_out,
        swa_window,
    })
}

impl Dsv41YocoPlan {
    #[inline]
    pub const fn is_active(&self) -> bool {
        !matches!(self.mode, Dsv41YocoMode::Disabled)
    }

    #[inline]
    pub const fn is_yoco_compact(&self) -> bool {
        matches!(self.mode, Dsv41YocoMode::YocoCompactKeep { .. })
    }

    #[inline]
    pub fn span_consumer_slice(&self, span_start: usize, span_len: usize) -> Option<(usize, usize)> {
        if span_len == 0 {
            return None;
        }
        if !self.is_active() {
            return Some((0, span_len));
        }
        let span_end = span_start.saturating_add(span_len);
        let cons_start = span_start.max(self.consumer_valid_start);
        if cons_start >= span_end {
            None
        } else {
            Some((cons_start - span_start, span_end - cons_start))
        }
    }

    #[inline]
    pub fn layer_required_start(&self, layer: usize, n_layers: usize) -> usize {
        if layer < self.split_layer || layer >= n_layers {
            return self.call_start_pos;
        }
        match self.mode {
            Dsv41YocoMode::Disabled => self.call_start_pos,
            Dsv41YocoMode::YocoCompactKeep { .. } => self.consumer_valid_start,
            Dsv41YocoMode::CedExactTailShed => {
                let total_prompt = self.total_end_pos.saturating_sub(self.call_start_pos);
                let live_in = ced_layer_live_in(
                    layer,
                    n_layers,
                    total_prompt,
                    self.swa_window,
                    self.final_live_out,
                );
                self.call_start_pos
                    .max(self.total_end_pos.saturating_sub(live_in))
            }
        }
    }

    #[inline]
    pub fn layer_active_slice(
        &self,
        layer: usize,
        n_layers: usize,
        cur_start: usize,
        cur_len: usize,
    ) -> Option<(usize, usize)> {
        if cur_len == 0 {
            return None;
        }
        if !self.is_active() || layer < self.split_layer {
            return Some((0, cur_len));
        }
        let cur_end = cur_start.saturating_add(cur_len);
        let req_start = self.layer_required_start(layer, n_layers);
        let keep_start = cur_start.max(req_start);
        if keep_start >= cur_end {
            None
        } else {
            Some((keep_start - cur_start, cur_end - keep_start))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41ShortFollowupPolicy {
    pub enabled: bool,
    pub max_followup_tokens: usize,
    pub max_graph_m: usize,
}

impl Default for Dsv41ShortFollowupPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            max_followup_tokens: DSV41_SHORT_FOLLOWUP_MAX_TOKENS,
            max_graph_m: DSV41_SHORT_FOLLOWUP_MAX_M,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan_short_followup_chunks(
    policy: Dsv41ShortFollowupPolicy,
    start_pos: usize,
    n_tokens: usize,
    use_cuda_graphs: bool,
    opt_mt: bool,
    all_logits: bool,
    spec_mode: bool,
    has_bos_guard: bool,
) -> Option<Vec<(usize, usize)>> {
    if !policy.enabled
        || !use_cuda_graphs
        || !opt_mt
        || all_logits
        || spec_mode
        || has_bos_guard
        || start_pos == 0
        || n_tokens == 0
        || policy.max_graph_m == 0
        || n_tokens > policy.max_followup_tokens
    {
        return None;
    }
    let step = policy.max_graph_m.min(DSV41_SHORT_FOLLOWUP_MAX_M);
    let mut chunks = Vec::with_capacity(n_tokens.div_ceil(step));
    let mut off = 0usize;
    while off < n_tokens {
        let take = (n_tokens - off).min(step);
        chunks.push((off, take));
        off += take;
    }
    Some(chunks)
}
