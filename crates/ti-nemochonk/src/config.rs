use std::collections::BTreeSet;
use std::io;
use std::path::PathBuf;

use ti_engram::graft::{
    DEFAULT_ENGRAM_ALPHA, DEFAULT_ENGRAM_CACHE_SLOTS, DEFAULT_ENGRAM_SHUFFLE_SEED,
    DEFAULT_ENGRAM_STREAM_MASK, DEFAULT_ENGRAM_TAU, DEFAULT_ENGRAM_WINDOW, MAX_ENGRAM_CACHE_SLOTS,
    MAX_ENGRAM_WINDOW,
};
use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};
use ti_format::ortho_proj::{validate_engram_alpha, validate_engram_tau};
use ti_format::router_steer::{validate_steer_strength, ROUTER_STEER_DEFAULT_STRENGTH};
use ti_moe::dax_throttle::{
    DaxThrottleConfig, DEFAULT_DAX_MAX_READ_MB_PER_S, DEFAULT_DAX_THROTTLE_TEMP_C,
};
use ti_moe::gguf_config::{
    align_2mib, align_up, env_nonempty, opt_bool, opt_f32, opt_u32, opt_usize, parse_env_bool,
    parse_env_f32, parse_env_i32, parse_env_u32, parse_env_u64, parse_env_u8, parse_env_usize,
    req_str, req_usize, val_usize_vec, GgufMetaSource, GgufMetaVal, CUDA_SLAB_BYTES,
};
use ti_moe::vcache_policy::VcacheMode;

pub const NEMOCHONK_CUDA_SLAB_BYTES: usize = CUDA_SLAB_BYTES;
pub const NEMOCHONK_VRAM_HARD_CAP_MIB: usize = 21_504;
pub const NEMOCHONK_SYS_RAM_HARD_CAP_MIB: usize = 145 * 1024;
pub const NEMOCHONK_ZONE_A_CAP_MIB: usize = 127 * 1024;
pub const NEMOCHONK_DEFAULT_ZONE_A_RESERVE_MIB: usize = 16_384;
pub const NEMOCHONK_MIN_ZONE_A_RESERVE_MIB: usize = 4_096;
pub const NEMOCHONK_MAX_ZONE_A_RESERVE_MIB: usize = 32_768;
pub const NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB: usize = 1024;
pub const NEMOCHONK_FLASH_OPTANE_MAX_MB_S: u32 = 11_000;

pub const NEMOCHONK_DEFAULT_RMS_EPS: f32 = 1e-5;
pub const NEMOCHONK_DEFAULT_LN_EPS: f32 = 1e-6;
pub const NEMOCHONK_DEFAULT_L2_EPS: f32 = 1e-6;
pub const NEMOCHONK_DEFAULT_ROPE_FREQ_BASE: f32 = 10_000.0;
pub const NEMOCHONK_NUM_HOUSEHOLDER: usize = 3;
pub const NEMOCHONK_CONV_KERNEL: usize = 4;
pub const NEMOCHONK_GDP_STATE_SIZE: usize = 128;
pub const NEMOCHONK_GDP_V_HEAD_DIM: usize = 64;
pub const NEMOCHONK_WIDE_STREAMS: usize = 3;
pub const NEMOCHONK_RELU2_TANH_CLAMP: f32 = 16.0;
pub const NEMOCHONK_DEFAULT_ROUTED_SCALE: f32 = 3.16;
pub const NEMOCHONK_ROUTER_NORM_EPS: f32 = 6.103_515_625e-5;
pub const NEMOCHONK_MTP_MAX_DEPTH: usize = 3;
pub const NEMOCHONK_FLASH_DECAY_MIN: f32 = -20.0;

pub const NEMOCHONK_NANO_RAW_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
pub const NEMOCHONK_FLASH_RAW_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkVariant {
    Nano95B,
    Flash422B,
    Custom,
}

impl NemoChonkVariant {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nano95B => "nemochonk-nano-95b-a7b",
            Self::Flash422B => "nemochonk-flash-422b-a24b",
            Self::Custom => "nemochonk-custom",
        }
    }

    #[inline]
    pub const fn default_track(self, with_mtp: bool) -> NemoChonkTrack {
        match (self, with_mtp) {
            (Self::Flash422B, false) => NemoChonkTrack::FlashMxfp4,
            (Self::Flash422B, true) => NemoChonkTrack::FlashMxfp4Mtp,
            (_, false) => NemoChonkTrack::NanoMxfp4,
            (_, true) => NemoChonkTrack::NanoMxfp4Mtp,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkTrack {
    NanoMxfp4,
    NanoMxfp4Mtp,
    FlashMxfp4,
    FlashMxfp4Mtp,
}

impl NemoChonkTrack {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NanoMxfp4 => "nemochonk-nano-mxfp4",
            Self::NanoMxfp4Mtp => "nemochonk-nano-mxfp4-mtp",
            Self::FlashMxfp4 => "nemochonk-flash-mxfp4",
            Self::FlashMxfp4Mtp => "nemochonk-flash-mxfp4-mtp",
        }
    }

    #[inline]
    pub const fn uses_mtp(self) -> bool {
        matches!(self, Self::NanoMxfp4Mtp | Self::FlashMxfp4Mtp)
    }

    #[inline]
    pub const fn allows_optane_dax(self) -> bool {
        matches!(self, Self::FlashMxfp4 | Self::FlashMxfp4Mtp)
    }

    #[inline]
    pub const fn max_optane_read_mb_s(self) -> u32 {
        match self {
            Self::NanoMxfp4 | Self::NanoMxfp4Mtp => 0,
            Self::FlashMxfp4 | Self::FlashMxfp4Mtp => NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nemochonk-nano-mxfp4" | "nano-mxfp4" | "nano" => Ok(Self::NanoMxfp4),
            "nemochonk-nano-mxfp4-mtp" | "nano-mxfp4-mtp" | "nano-mtp" => Ok(Self::NanoMxfp4Mtp),
            "nemochonk-flash-mxfp4" | "flash-mxfp4" | "flash" => Ok(Self::FlashMxfp4),
            "nemochonk-flash-mxfp4-mtp" | "flash-mxfp4-mtp" | "flash-mtp" => {
                Ok(Self::FlashMxfp4Mtp)
            }
            other => Err(format!("invalid NemoChonk track {other:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkMixerKind {
    GatedDeltaProduct,
    SparseMqaDsa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkFfnKind {
    None,
    Dense { intermediate: usize },
    LatentMoE { expert_ff: usize, shortcut: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkBlockRole {
    Trunk { wide_streams: usize },
    Mtp { mtp_index: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkBlockSpec {
    pub layer: usize,
    pub role: NemoChonkBlockRole,
    pub mixer: NemoChonkMixerKind,
    pub ffn: NemoChonkFfnKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterBiasSpace {
    Score,
    Logit,
}

impl RouterBiasSpace {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Score => "score",
            Self::Logit => "logit",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "score" => Ok(Self::Score),
            "logit" => Ok(Self::Logit),
            other => Err(format!(
                "invalid nemochonk.router_bias_space {other:?} (expected \"score\" or \"logit\")"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertGatingFunc {
    Sigmoid,
}

impl ExpertGatingFunc {
    pub fn from_gguf_u32(v: u32) -> Result<Self, String> {
        match v {
            2 => Ok(Self::Sigmoid),
            other => Err(format!(
                "unsupported nemochonk.expert_gating_func {other} (expected 2 = SIGMOID)"
            )),
        }
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Sigmoid => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkTrunkQuant {
    Bf16,
    Q8_0,
    Q4K,
}

impl NemoChonkTrunkQuant {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8",
            Self::Q4K => "q4k",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "f16" | "native" | "none" => Ok(Self::Bf16),
            "q8" | "q8_0" => Ok(Self::Q8_0),
            "q4k" | "q4_k" | "q4" => Ok(Self::Q4K),
            other => Err(format!(
                "invalid TI_NEMOCHONK_TRUNK_QUANT value {other:?} (expected bf16|q8|q4k)"
            )),
        }
    }

    #[inline]
    pub const fn is_q8(self) -> bool {
        matches!(self, Self::Q8_0)
    }

    #[inline]
    pub const fn is_q4k(self) -> bool {
        matches!(self, Self::Q4K)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkCachePriorMode {
    Auto,
    Off,
    Force2Of2,
}

impl NemoChonkCachePriorMode {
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
            "2/2" | "2" | "on" | "force" => Ok(Self::Force2Of2),
            other => Err(format!(
                "invalid TI_NEMOCHONK_CACHE_PRIOR value {other:?} (expected auto|off|2/2)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkKvQuant {
    F16,
    Q8_0,
    Int8,
}

impl NemoChonkKvQuant {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" => Ok(Self::Q8_0),
            "int8" | "q8" => Ok(Self::Int8),
            other => Err(format!("invalid TI_NEMOCHONK_KV_QUANT value {other:?}")),
        }
    }

    #[inline]
    pub const fn row_bytes(self, dim: usize) -> usize {
        match self {
            Self::F16 => dim.saturating_mul(2),
            Self::Q8_0 => (align_up(dim, 32) / 32).saturating_mul(34),
            Self::Int8 => dim.saturating_add(4),
        }
    }
}

pub fn parse_hybrid_layer_pattern(
    pattern: &str,
    dense_ff: usize,
    expert_ff: usize,
    wide_streams: usize,
) -> Result<Vec<NemoChonkBlockSpec>, String> {
    if pattern.is_empty() {
        return Err("hybrid_layer_pattern must be non-empty".to_string());
    }
    if wide_streams == 0 {
        return Err("wide_streams must be > 0".to_string());
    }
    let bytes = pattern.as_bytes();
    let mut i = 0usize;
    let mut blocks = Vec::new();
    while i < bytes.len() {
        let mixer = match bytes[i] {
            b'M' => NemoChonkMixerKind::GatedDeltaProduct,
            b'*' => NemoChonkMixerKind::SparseMqaDsa,
            other => {
                return Err(format!(
                    "invalid mixer token {:?} at pattern offset {i} (expected 'M' or '*')",
                    other as char
                ));
            }
        };
        i += 1;
        let ffn = if i < bytes.len() {
            match bytes[i] {
                b'-' => {
                    if dense_ff == 0 {
                        return Err("dense_ff must be > 0 when '-' appears in pattern".to_string());
                    }
                    i += 1;
                    NemoChonkFfnKind::Dense {
                        intermediate: dense_ff,
                    }
                }
                b'E' => {
                    if expert_ff == 0 {
                        return Err(
                            "expert_ff must be > 0 when 'E' appears in pattern".to_string()
                        );
                    }
                    i += 1;
                    NemoChonkFfnKind::LatentMoE {
                        expert_ff,
                        shortcut: true,
                    }
                }
                b'M' | b'*' => NemoChonkFfnKind::None,
                other => {
                    return Err(format!(
                        "invalid sublayer token {:?} at pattern offset {i}",
                        other as char
                    ));
                }
            }
        } else {
            NemoChonkFfnKind::None
        };
        blocks.push(NemoChonkBlockSpec {
            layer: blocks.len(),
            role: NemoChonkBlockRole::Trunk { wide_streams },
            mixer,
            ffn,
        });
    }
    Ok(blocks)
}

#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkConfig {
    pub n_layer: usize,
    pub n_layer_nextn: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_head: usize,
    pub n_head_kv_per_layer: Vec<usize>,
    pub head_dim: usize,
    pub value_head_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub indexer_n_head: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub ssm_num_householder: usize,
    pub ssm_decay_min: f32,
    pub wide_stream_count: usize,
    pub feed_forward_length: Vec<usize>,
    pub expert_feed_forward_length: Vec<usize>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub moe_latent_size: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub expert_gating_func: ExpertGatingFunc,
    pub router_bias_space: RouterBiasSpace,
    pub mtp_has_shortcut: bool,
    pub relu2_tanh_clamp: f32,
    pub tokenizer_pre: String,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub unk_token_id: u32,
    pub pad_token_id: u32,
}

struct GgufModelMetaAdapter<'a>(&'a GgufModel);

impl GgufMetaSource for GgufModelMetaAdapter<'_> {
    fn meta_val<'a>(&'a self, key: &str) -> Option<GgufMetaVal<'a>> {
        let v = self.0.meta(key)?;
        Some(match v {
            GgufValue::Bool(x) => GgufMetaVal::Bool(*x),
            GgufValue::U8(x) => GgufMetaVal::U8(*x),
            GgufValue::I8(x) => GgufMetaVal::I8(*x),
            GgufValue::U16(x) => GgufMetaVal::U16(*x),
            GgufValue::I16(x) => GgufMetaVal::I16(*x),
            GgufValue::U32(x) => GgufMetaVal::U32(*x),
            GgufValue::I32(x) => GgufMetaVal::I32(*x),
            GgufValue::U64(x) => GgufMetaVal::U64(*x),
            GgufValue::I64(x) => GgufMetaVal::I64(*x),
            GgufValue::F32(x) => GgufMetaVal::F32(*x),
            GgufValue::F64(x) => GgufMetaVal::F64(*x),
            GgufValue::String(s) => GgufMetaVal::Str(s.as_str()),
            GgufValue::Array(GgufArray::Bool(a)) => GgufMetaVal::BoolArray(a.as_slice()),
            GgufValue::Array(GgufArray::U8(a)) => GgufMetaVal::U8Array(a.as_slice()),
            GgufValue::Array(GgufArray::U32(a)) => GgufMetaVal::U32Array(a.as_slice()),
            GgufValue::Array(GgufArray::I32(a)) => GgufMetaVal::I32Array(a.as_slice()),
            GgufValue::Array(GgufArray::U64(a)) => GgufMetaVal::U64Array(a.as_slice()),
            GgufValue::Array(GgufArray::I64(a)) => GgufMetaVal::I64Array(a.as_slice()),
            GgufValue::Array(GgufArray::F32(a)) => GgufMetaVal::F32Array(a.as_slice()),
            GgufValue::Array(GgufArray::F64(a)) => GgufMetaVal::F64Array(a.as_slice()),
            GgufValue::Array(GgufArray::String(a)) => GgufMetaVal::StrArray(a.as_slice()),
            _ => GgufMetaVal::Other,
        })
    }
}

fn expand_layer_array(
    raw: Option<Vec<usize>>,
    block_count: usize,
    key: &str,
) -> io::Result<Vec<usize>> {
    let vals = raw.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing or invalid integer array KV {key}"),
        )
    })?;
    if vals.len() == block_count {
        Ok(vals)
    } else if vals.len() == 1 {
        Ok(vec![vals[0]; block_count])
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{key} len {} != block_count {block_count}", vals.len()),
        ))
    }
}

fn build_arrays_from_pattern(
    pattern: &str,
    dense_ff: usize,
    expert_ff: usize,
    with_mtp: bool,
) -> (usize, usize, Vec<usize>, Vec<usize>, Vec<usize>) {
    let parsed = match parse_hybrid_layer_pattern(pattern, dense_ff, expert_ff, NEMOCHONK_WIDE_STREAMS)
    {
        Ok(v) => v,
        Err(_) => Vec::new(),
    };
    let n_layer = parsed.len();
    let n_layer_nextn = usize::from(with_mtp);
    let block_count = n_layer + n_layer_nextn;
    let mut kv = Vec::with_capacity(block_count);
    let mut ff = Vec::with_capacity(block_count);
    let mut exp_ff = Vec::with_capacity(block_count);
    for blk in &parsed {
        kv.push(match blk.mixer {
            NemoChonkMixerKind::GatedDeltaProduct => 0,
            NemoChonkMixerKind::SparseMqaDsa => 1,
        });
        match blk.ffn {
            NemoChonkFfnKind::None => {
                ff.push(0);
                exp_ff.push(0);
            }
            NemoChonkFfnKind::Dense { intermediate } => {
                ff.push(intermediate);
                exp_ff.push(0);
            }
            NemoChonkFfnKind::LatentMoE { expert_ff: e, .. } => {
                ff.push(0);
                exp_ff.push(e);
            }
        }
    }
    if with_mtp {
        kv.push(1);
        ff.push(0);
        exp_ff.push(expert_ff);
    }
    (n_layer, n_layer_nextn, kv, ff, exp_ff)
}

impl NemoChonkConfig {
    pub fn official_nano_95b() -> Self {
        let (n_layer, n_layer_nextn, n_head_kv_per_layer, feed_forward_length, expert_feed_forward_length) =
            build_arrays_from_pattern(NEMOCHONK_NANO_RAW_PATTERN, 12_288, 4096, true);
        Self {
            n_layer,
            n_layer_nextn,
            n_embd: 3072,
            vocab_size: 262_144,
            context_length: 1_048_576,
            n_head: 16,
            n_head_kv_per_layer,
            head_dim: 256,
            value_head_dim: 256,
            rope_freq_base: NEMOCHONK_DEFAULT_ROPE_FREQ_BASE,
            rms_eps: NEMOCHONK_DEFAULT_RMS_EPS,
            ln_eps: NEMOCHONK_DEFAULT_LN_EPS,
            indexer_n_head: 4,
            indexer_head_dim: 128,
            indexer_top_k: 2048,
            ssm_conv_kernel: NEMOCHONK_CONV_KERNEL,
            ssm_group_count: 24,
            ssm_state_size: NEMOCHONK_GDP_STATE_SIZE,
            ssm_time_step_rank: 24,
            ssm_inner_size: 1536,
            ssm_num_householder: NEMOCHONK_NUM_HOUSEHOLDER,
            ssm_decay_min: 0.0,
            wide_stream_count: NEMOCHONK_WIDE_STREAMS,
            feed_forward_length,
            expert_feed_forward_length,
            n_expert: 512,
            n_expert_used: 10,
            n_expert_shared: 1,
            moe_latent_size: 768,
            routed_scaling_factor: NEMOCHONK_DEFAULT_ROUTED_SCALE,
            norm_topk_prob: true,
            expert_gating_func: ExpertGatingFunc::Sigmoid,
            router_bias_space: RouterBiasSpace::Score,
            mtp_has_shortcut: true,
            relu2_tanh_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
            tokenizer_pre: "tekken-num3".to_string(),
            bos_token_id: 1,
            eos_token_id: 2,
            unk_token_id: 0,
            pad_token_id: 11,
        }
    }

    pub fn official_flash_422b() -> Self {
        let (n_layer, n_layer_nextn, n_head_kv_per_layer, feed_forward_length, expert_feed_forward_length) =
            build_arrays_from_pattern(NEMOCHONK_FLASH_RAW_PATTERN, 22_528, 7168, true);
        Self {
            n_layer,
            n_layer_nextn,
            n_embd: 5632,
            vocab_size: 262_144,
            context_length: 1_048_576,
            n_head: 32,
            n_head_kv_per_layer,
            head_dim: 256,
            value_head_dim: 256,
            rope_freq_base: NEMOCHONK_DEFAULT_ROPE_FREQ_BASE,
            rms_eps: NEMOCHONK_DEFAULT_RMS_EPS,
            ln_eps: NEMOCHONK_DEFAULT_LN_EPS,
            indexer_n_head: 8,
            indexer_head_dim: 128,
            indexer_top_k: 2048,
            ssm_conv_kernel: NEMOCHONK_CONV_KERNEL,
            ssm_group_count: 40,
            ssm_state_size: NEMOCHONK_GDP_STATE_SIZE,
            ssm_time_step_rank: 40,
            ssm_inner_size: 2560,
            ssm_num_householder: NEMOCHONK_NUM_HOUSEHOLDER,
            ssm_decay_min: NEMOCHONK_FLASH_DECAY_MIN,
            wide_stream_count: NEMOCHONK_WIDE_STREAMS,
            feed_forward_length,
            expert_feed_forward_length,
            n_expert: 512,
            n_expert_used: 10,
            n_expert_shared: 1,
            moe_latent_size: 1536,
            routed_scaling_factor: NEMOCHONK_DEFAULT_ROUTED_SCALE,
            norm_topk_prob: true,
            expert_gating_func: ExpertGatingFunc::Sigmoid,
            router_bias_space: RouterBiasSpace::Logit,
            mtp_has_shortcut: false,
            relu2_tanh_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
            tokenizer_pre: "tekken-num3".to_string(),
            bos_token_id: 1,
            eos_token_id: 2,
            unk_token_id: 0,
            pad_token_id: 11,
        }
    }

    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let fallback_vocab = m
            .tensor_info("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .and_then(|v| usize::try_from(v).ok());
        let adapter = GgufModelMetaAdapter(m);
        let block_count = req_usize(&adapter, "nemochonk.block_count")?;
        let n_layer_nextn = opt_usize(&adapter, "nemochonk.nextn_predict_layers", 0);
        let mtp_has_shortcut = if n_layer_nextn > 0 && block_count > n_layer_nextn {
            let mtp_idx = block_count - n_layer_nextn;
            Some(
                m.tensor_info(&format!("blk.{mtp_idx}.ffn_pre_exp_norm.weight"))
                    .is_some(),
            )
        } else {
            Some(false)
        };
        Self::from_meta_source(&adapter, fallback_vocab, mtp_has_shortcut)
    }

    pub fn from_meta_source<M: GgufMetaSource + ?Sized>(
        m: &M,
        fallback_vocab: Option<usize>,
        mtp_has_shortcut_override: Option<bool>,
    ) -> io::Result<Self> {
        let arch = req_str(m, "general.architecture")?;
        if arch != "nemochonk" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected general.architecture=nemochonk, got {arch:?}"),
            ));
        }

        let block_count = req_usize(m, "nemochonk.block_count")?;
        let n_layer_nextn = opt_usize(m, "nemochonk.nextn_predict_layers", 0);
        if block_count <= n_layer_nextn {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("nemochonk.block_count {block_count} <= nextn_predict_layers {n_layer_nextn}"),
            ));
        }
        let n_layer = block_count - n_layer_nextn;
        let n_embd = req_usize(m, "nemochonk.embedding_length")?;
        let context_length = req_usize(m, "nemochonk.context_length")?;
        let n_head = req_usize(m, "nemochonk.attention.head_count")?;

        let vocab_from_tok = m
            .meta_val("tokenizer.ggml.tokens")
            .and_then(GgufMetaVal::as_str_slice)
            .map(|s| s.len());
        let vocab_size = opt_usize(
            m,
            "nemochonk.vocab_size",
            fallback_vocab.or(vocab_from_tok).unwrap_or(0),
        );

        let n_head_kv_per_layer = expand_layer_array(
            m.meta_val("nemochonk.attention.head_count_kv")
                .and_then(val_usize_vec),
            block_count,
            "nemochonk.attention.head_count_kv",
        )?;
        let feed_forward_length = expand_layer_array(
            m.meta_val("nemochonk.feed_forward_length")
                .and_then(val_usize_vec),
            block_count,
            "nemochonk.feed_forward_length",
        )?;
        let expert_feed_forward_length = match m.meta_val("nemochonk.expert_feed_forward_length") {
            Some(v) => expand_layer_array(
                val_usize_vec(v),
                block_count,
                "nemochonk.expert_feed_forward_length",
            )?,
            None => vec![0; block_count],
        };

        let head_dim = opt_usize(m, "nemochonk.attention.key_length", 256);
        let value_head_dim = opt_usize(m, "nemochonk.attention.value_length", head_dim);
        let rope_freq_base = opt_f32(m, "nemochonk.rope.freq_base", NEMOCHONK_DEFAULT_ROPE_FREQ_BASE);
        let rms_eps = opt_f32(
            m,
            "nemochonk.attention.layer_norm_rms_epsilon",
            NEMOCHONK_DEFAULT_RMS_EPS,
        );
        let ln_eps = opt_f32(
            m,
            "nemochonk.attention.layer_norm_epsilon",
            NEMOCHONK_DEFAULT_LN_EPS,
        );

        let indexer_n_head = opt_usize(m, "nemochonk.attention.indexer.head_count", 4);
        let indexer_head_dim = opt_usize(m, "nemochonk.attention.indexer.key_length", 128);
        let indexer_top_k = opt_usize(m, "nemochonk.attention.indexer.top_k", 2048);

        let ssm_conv_kernel = opt_usize(m, "nemochonk.ssm.conv_kernel", NEMOCHONK_CONV_KERNEL);
        let ssm_group_count = opt_usize(m, "nemochonk.ssm.group_count", 24);
        let ssm_state_size = opt_usize(m, "nemochonk.ssm.state_size", NEMOCHONK_GDP_STATE_SIZE);
        let ssm_time_step_rank = opt_usize(m, "nemochonk.ssm.time_step_rank", ssm_group_count);
        let ssm_inner_size = opt_usize(
            m,
            "nemochonk.ssm.inner_size",
            ssm_group_count.saturating_mul(NEMOCHONK_GDP_V_HEAD_DIM),
        );
        let ssm_decay_min = opt_f32(m, "nemochonk.ssm.decay_min", 0.0);
        let wide_stream_count = opt_usize(m, "nemochonk.hyper_connection.count", NEMOCHONK_WIDE_STREAMS);

        let n_expert = opt_usize(m, "nemochonk.expert_count", 0);
        let n_expert_used = opt_usize(m, "nemochonk.expert_used_count", 0);
        let n_expert_shared = opt_usize(m, "nemochonk.expert_shared_count", 1);
        let moe_latent_size = opt_usize(m, "nemochonk.moe_latent_size", 0);
        let routed_scaling_factor = opt_f32(
            m,
            "nemochonk.expert_weights_scale",
            NEMOCHONK_DEFAULT_ROUTED_SCALE,
        );
        let norm_topk_prob = opt_bool(m, "nemochonk.expert_weights_norm", true);
        let gating_raw = opt_u32(
            m,
            "nemochonk.expert_gating_func",
            ExpertGatingFunc::Sigmoid.as_u32(),
        );
        let expert_gating_func = ExpertGatingFunc::from_gguf_u32(gating_raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let bias_raw = m
            .meta_val("nemochonk.router_bias_space")
            .and_then(GgufMetaVal::as_str)
            .unwrap_or("score");
        let router_bias_space = RouterBiasSpace::parse(bias_raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let mtp_has_shortcut = mtp_has_shortcut_override
            .unwrap_or(n_layer_nextn > 0 && router_bias_space == RouterBiasSpace::Score);

        let tokenizer_pre = m
            .meta_val("tokenizer.ggml.pre")
            .and_then(GgufMetaVal::as_str)
            .unwrap_or("tekken-num3")
            .to_string();
        let bos_token_id = opt_u32(m, "tokenizer.ggml.bos_token_id", 1);
        let eos_token_id = opt_u32(m, "tokenizer.ggml.eos_token_id", 2);
        let unk_token_id = opt_u32(m, "tokenizer.ggml.unknown_token_id", 0);
        let pad_token_id = opt_u32(m, "tokenizer.ggml.padding_token_id", 11);

        let cfg = Self {
            n_layer,
            n_layer_nextn,
            n_embd,
            vocab_size,
            context_length,
            n_head,
            n_head_kv_per_layer,
            head_dim,
            value_head_dim,
            rope_freq_base,
            rms_eps,
            ln_eps,
            indexer_n_head,
            indexer_head_dim,
            indexer_top_k,
            ssm_conv_kernel,
            ssm_group_count,
            ssm_state_size,
            ssm_time_step_rank,
            ssm_inner_size,
            ssm_num_householder: NEMOCHONK_NUM_HOUSEHOLDER,
            ssm_decay_min,
            wide_stream_count,
            feed_forward_length,
            expert_feed_forward_length,
            n_expert,
            n_expert_used,
            n_expert_shared,
            moe_latent_size,
            routed_scaling_factor,
            norm_topk_prob,
            expert_gating_func,
            router_bias_space,
            mtp_has_shortcut,
            relu2_tanh_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
            tokenizer_pre,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            pad_token_id,
        };
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_layer == 0 {
            return Err("nemochonk n_layer must be > 0".to_string());
        }
        if self.n_layer_nextn > 1 {
            return Err(format!(
                "nemochonk supports n_layer_nextn in 0..=1, got {}",
                self.n_layer_nextn
            ));
        }
        let total = self.block_count();
        if self.n_embd == 0
            || self.vocab_size == 0
            || self.context_length == 0
            || self.n_head == 0
            || self.head_dim == 0
            || self.value_head_dim == 0
        {
            return Err(format!(
                "invalid nemochonk core dims: n_embd={} vocab={} ctx={} n_head={} hd={} vhd={}",
                self.n_embd,
                self.vocab_size,
                self.context_length,
                self.n_head,
                self.head_dim,
                self.value_head_dim
            ));
        }
        if self.wide_stream_count == 0 {
            return Err("nemochonk wide_stream_count must be > 0".to_string());
        }
        if self.n_head_kv_per_layer.len() != total {
            return Err(format!(
                "n_head_kv_per_layer len {} != block_count {total}",
                self.n_head_kv_per_layer.len()
            ));
        }
        if self.feed_forward_length.len() != total {
            return Err(format!(
                "feed_forward_length len {} != block_count {total}",
                self.feed_forward_length.len()
            ));
        }
        if self.expert_feed_forward_length.len() != total {
            return Err(format!(
                "expert_feed_forward_length len {} != block_count {total}",
                self.expert_feed_forward_length.len()
            ));
        }

        let mut any_gdp = false;
        let mut any_mqa = false;
        let mut any_moe = false;
        for il in 0..total {
            let kv = self.n_head_kv_per_layer[il];
            let dense_ff = self.feed_forward_length[il];
            let exp_ff = self.expert_feed_forward_length[il];
            if dense_ff > 0 && exp_ff > 0 {
                return Err(format!(
                    "block {il} cannot have both dense FFN ({dense_ff}) and MoE ({exp_ff})"
                ));
            }
            if kv == 0 {
                any_gdp = true;
            } else {
                any_mqa = true;
                if self.n_head % kv != 0 {
                    return Err(format!(
                        "block {il} n_head {} not divisible by n_head_kv {kv}",
                        self.n_head
                    ));
                }
            }
            if exp_ff > 0 {
                any_moe = true;
            }
            if il >= self.n_layer {
                if kv == 0 {
                    return Err(format!("MTP block {il} must use MQA+DSA (head_count_kv > 0)"));
                }
                if exp_ff == 0 {
                    return Err(format!("MTP block {il} must use LatentMoE (expert_ff > 0)"));
                }
            }
        }

        if any_gdp {
            if self.ssm_conv_kernel < 2
                || self.ssm_group_count == 0
                || self.ssm_state_size == 0
                || self.ssm_time_step_rank == 0
                || self.ssm_inner_size == 0
                || self.ssm_num_householder == 0
            {
                return Err(format!(
                    "invalid GDP dims: conv={} groups={} state={} dt_rank={} inner={} r={}",
                    self.ssm_conv_kernel,
                    self.ssm_group_count,
                    self.ssm_state_size,
                    self.ssm_time_step_rank,
                    self.ssm_inner_size,
                    self.ssm_num_householder
                ));
            }
            if self.ssm_time_step_rank != self.ssm_group_count {
                return Err(format!(
                    "GDP ssm_time_step_rank {} != ssm_group_count {}",
                    self.ssm_time_step_rank, self.ssm_group_count
                ));
            }
            if self.ssm_inner_size % self.ssm_group_count != 0 {
                return Err(format!(
                    "GDP ssm_inner_size {} not divisible by ssm_group_count {}",
                    self.ssm_inner_size, self.ssm_group_count
                ));
            }
            if !self.ssm_decay_min.is_finite() || self.ssm_decay_min > 0.0 {
                return Err(format!(
                    "invalid nemochonk ssm_decay_min {} (must be <= 0.0)",
                    self.ssm_decay_min
                ));
            }
        }

        if any_mqa
            && (self.indexer_n_head == 0 || self.indexer_head_dim == 0 || self.indexer_top_k == 0)
        {
            return Err(format!(
                "invalid DSA indexer dims: heads={} dim={} top_k={}",
                self.indexer_n_head, self.indexer_head_dim, self.indexer_top_k
            ));
        }

        if any_moe {
            if self.n_expert == 0
                || self.n_expert_used == 0
                || self.n_expert_used > self.n_expert
                || self.n_expert_shared != 1
                || self.moe_latent_size == 0
            {
                return Err(format!(
                    "invalid LatentMoE dims: n_expert={} used={} shared={} latent={}",
                    self.n_expert, self.n_expert_used, self.n_expert_shared, self.moe_latent_size
                ));
            }
            if !self.routed_scaling_factor.is_finite() || self.routed_scaling_factor <= 0.0 {
                return Err(format!(
                    "invalid routed_scaling_factor {}",
                    self.routed_scaling_factor
                ));
            }
        }

        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(format!("invalid rms_eps {}", self.rms_eps));
        }
        if !self.ln_eps.is_finite() || self.ln_eps <= 0.0 {
            return Err(format!("invalid ln_eps {}", self.ln_eps));
        }
        if !self.relu2_tanh_clamp.is_finite() || self.relu2_tanh_clamp <= 0.0 {
            return Err(format!("invalid relu2_tanh_clamp {}", self.relu2_tanh_clamp));
        }
        if !self.rope_freq_base.is_finite() || self.rope_freq_base < 0.0 {
            return Err(format!("invalid rope_freq_base {}", self.rope_freq_base));
        }
        Ok(())
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.n_layer + self.n_layer_nextn
    }

    #[inline]
    pub fn has_mtp(&self) -> bool {
        self.n_layer_nextn > 0
    }

    #[inline]
    pub fn mtp_layer_idx(&self) -> Option<usize> {
        if self.n_layer_nextn > 0 {
            Some(self.n_layer)
        } else {
            None
        }
    }

    #[inline]
    pub fn variant(&self) -> NemoChonkVariant {
        if self.n_layer == 40 && self.n_embd == 3072 && self.moe_latent_size == 768 {
            NemoChonkVariant::Nano95B
        } else if self.n_layer == 52 && self.n_embd == 5632 && self.moe_latent_size == 1536 {
            NemoChonkVariant::Flash422B
        } else {
            NemoChonkVariant::Custom
        }
    }

    #[inline]
    pub fn is_gdp_layer(&self, il: usize) -> bool {
        self.n_head_kv_per_layer.get(il).copied().unwrap_or(1) == 0
    }

    #[inline]
    pub fn is_mqa_dsa_layer(&self, il: usize) -> bool {
        self.n_head_kv_per_layer.get(il).copied().unwrap_or(0) > 0
    }

    #[inline]
    pub fn is_dense_layer(&self, il: usize) -> bool {
        self.feed_forward_length.get(il).copied().unwrap_or(0) > 0
    }

    #[inline]
    pub fn is_moe_layer(&self, il: usize) -> bool {
        self.expert_feed_forward_length.get(il).copied().unwrap_or(0) > 0
    }

    #[inline]
    pub fn is_ffn_none_layer(&self, il: usize) -> bool {
        il < self.block_count() && !self.is_dense_layer(il) && !self.is_moe_layer(il)
    }

    pub fn block_spec(&self, il: usize) -> Option<NemoChonkBlockSpec> {
        if il >= self.block_count() {
            return None;
        }
        let role = if il < self.n_layer {
            NemoChonkBlockRole::Trunk {
                wide_streams: self.wide_stream_count,
            }
        } else {
            NemoChonkBlockRole::Mtp {
                mtp_index: il - self.n_layer,
            }
        };
        let mixer = if self.is_gdp_layer(il) {
            NemoChonkMixerKind::GatedDeltaProduct
        } else {
            NemoChonkMixerKind::SparseMqaDsa
        };
        let dense_ff = self.feed_forward_length.get(il).copied().unwrap_or(0);
        let exp_ff = self.expert_feed_forward_length.get(il).copied().unwrap_or(0);
        let ffn = if dense_ff > 0 {
            NemoChonkFfnKind::Dense {
                intermediate: dense_ff,
            }
        } else if exp_ff > 0 {
            let shortcut = if il < self.n_layer {
                true
            } else {
                self.mtp_has_shortcut
            };
            NemoChonkFfnKind::LatentMoE {
                expert_ff: exp_ff,
                shortcut,
            }
        } else {
            NemoChonkFfnKind::None
        };
        Some(NemoChonkBlockSpec {
            layer: il,
            role,
            mixer,
            ffn,
        })
    }

    pub fn block_specs(&self) -> Vec<NemoChonkBlockSpec> {
        (0..self.block_count())
            .filter_map(|il| self.block_spec(il))
            .collect()
    }

    #[inline]
    pub fn n_gdp_layers(&self) -> usize {
        (0..self.n_layer).filter(|&il| self.is_gdp_layer(il)).count()
    }

    #[inline]
    pub fn n_mqa_dsa_layers(&self) -> usize {
        (0..self.n_layer)
            .filter(|&il| self.is_mqa_dsa_layer(il))
            .count()
    }

    #[inline]
    pub fn n_total_mqa_dsa_layers(&self) -> usize {
        (0..self.block_count())
            .filter(|&il| self.is_mqa_dsa_layer(il))
            .count()
    }

    #[inline]
    pub fn n_dense_layers(&self) -> usize {
        (0..self.n_layer)
            .filter(|&il| self.is_dense_layer(il))
            .count()
    }

    #[inline]
    pub fn n_ffn_none_layers(&self) -> usize {
        (0..self.n_layer)
            .filter(|&il| self.is_ffn_none_layer(il))
            .count()
    }

    #[inline]
    pub fn n_trunk_moe_layers(&self) -> usize {
        (0..self.n_layer).filter(|&il| self.is_moe_layer(il)).count()
    }

    #[inline]
    pub fn n_total_moe_layers(&self) -> usize {
        (0..self.block_count())
            .filter(|&il| self.is_moe_layer(il))
            .count()
    }

    #[inline]
    pub fn gdp_v_head_dim(&self) -> usize {
        if self.ssm_group_count == 0 {
            0
        } else {
            self.ssm_inner_size / self.ssm_group_count
        }
    }

    #[inline]
    pub fn gdp_q_dim(&self) -> usize {
        self.ssm_group_count.saturating_mul(self.ssm_state_size)
    }

    #[inline]
    pub fn gdp_k_dim(&self) -> usize {
        self.gdp_q_dim().saturating_mul(self.ssm_num_householder)
    }

    #[inline]
    pub fn gdp_v_dim(&self) -> usize {
        self.ssm_inner_size.saturating_mul(self.ssm_num_householder)
    }

    #[inline]
    pub fn gdp_conv_channels(&self) -> usize {
        self.gdp_q_dim()
            .saturating_add(self.gdp_k_dim())
            .saturating_add(self.gdp_v_dim())
    }

    #[inline]
    pub fn gdp_state_bytes_per_layer_f32(&self) -> usize {
        let conv_history = self.ssm_conv_kernel.saturating_sub(1);
        let conv_bytes = conv_history
            .saturating_mul(self.gdp_conv_channels())
            .saturating_mul(4);
        let rec_bytes = self
            .ssm_group_count
            .saturating_mul(self.gdp_v_head_dim())
            .saturating_mul(self.ssm_state_size)
            .saturating_mul(4);
        conv_bytes.saturating_add(rec_bytes)
    }

    #[inline]
    pub fn gdp_state_bytes_per_seq_f32(&self) -> usize {
        self.n_gdp_layers()
            .saturating_mul(self.gdp_state_bytes_per_layer_f32())
    }

    #[inline]
    pub fn kv_and_indexer_bytes_per_tok(&self, kv_quant: NemoChonkKvQuant) -> usize {
        let mut total = 0usize;
        let k_row = kv_quant.row_bytes(self.head_dim);
        let v_row = kv_quant.row_bytes(self.value_head_dim);
        let idx_k_row = kv_quant.row_bytes(self.indexer_head_dim);
        for il in 0..self.block_count() {
            let n_kv = self.n_head_kv_per_layer.get(il).copied().unwrap_or(0);
            if n_kv > 0 {
                let kv_layer = n_kv
                    .saturating_mul(k_row.saturating_add(v_row))
                    .saturating_add(idx_k_row);
                total = total.saturating_add(kv_layer);
            }
        }
        total
    }

    #[inline]
    pub fn mxfp4_expert_bytes(&self, il: usize) -> Option<usize> {
        let exp_ff = self.expert_feed_forward_length.get(il).copied().unwrap_or(0);
        if exp_ff == 0 || self.moe_latent_size == 0 {
            return None;
        }
        let nelems = self.moe_latent_size.checked_mul(exp_ff)?;
        let single = GgmlType::MXFP4.nbytes(nelems).ok()?;
        single.checked_mul(2)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkTensorSpec {
    pub name: String,
    pub ty: GgmlType,
    pub nbytes: usize,
    pub dims: Vec<u64>,
}

impl NemoChonkTensorSpec {
    #[inline]
    pub fn dims_2d(&self) -> Option<(usize, usize)> {
        if self.dims.len() < 2 || !self.dims[2..].iter().all(|&d| d == 1) {
            return None;
        }
        Some((
            usize::try_from(self.dims[0]).ok()?,
            usize::try_from(self.dims[1]).ok()?,
        ))
    }

    #[inline]
    pub fn dims_3d(&self) -> Option<(usize, usize, usize)> {
        if self.dims.len() < 3 || !self.dims[3..].iter().all(|&d| d == 1) {
            return None;
        }
        Some((
            usize::try_from(self.dims[0]).ok()?,
            usize::try_from(self.dims[1]).ok()?,
            usize::try_from(self.dims[2]).ok()?,
        ))
    }
}

pub fn trim_trailing_unit_dims(dims: &[u64], min_rank: usize) -> Vec<u64> {
    let mut out = dims.to_vec();
    while out.len() > min_rank && out.last() == Some(&1) {
        out.pop();
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkWideResFfnTensors {
    pub hc_ffn_read: NemoChonkTensorSpec,
    pub hc_ffn_write: NemoChonkTensorSpec,
    pub hc_ffn_mix: NemoChonkTensorSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NemoChonkBlockControlTensors {
    Trunk {
        hc_attn_read: NemoChonkTensorSpec,
        hc_attn_write: NemoChonkTensorSpec,
        hc_attn_mix: NemoChonkTensorSpec,
        hc_ffn: Option<NemoChonkWideResFfnTensors>,
        hc_moe_read: Option<NemoChonkTensorSpec>,
    },
    Mtp {
        nextn_eh_proj: NemoChonkTensorSpec,
        nextn_enorm: NemoChonkTensorSpec,
        nextn_hnorm: NemoChonkTensorSpec,
        nextn_shared_head_norm: NemoChonkTensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NemoChonkMixerTensors {
    Gdp {
        attn_q: NemoChonkTensorSpec,
        attn_k: NemoChonkTensorSpec,
        attn_v: NemoChonkTensorSpec,
        attn_output: NemoChonkTensorSpec,
        attn_gate: NemoChonkTensorSpec,
        ssm_conv1d: NemoChonkTensorSpec,
        ssm_alpha: NemoChonkTensorSpec,
        ssm_beta: NemoChonkTensorSpec,
        ssm_a: NemoChonkTensorSpec,
        ssm_dt_bias: NemoChonkTensorSpec,
        ssm_norm: NemoChonkTensorSpec,
    },
    MqaDsa {
        attn_q: NemoChonkTensorSpec,
        attn_k: NemoChonkTensorSpec,
        attn_v: NemoChonkTensorSpec,
        attn_output: NemoChonkTensorSpec,
        idx_q_norm_w: NemoChonkTensorSpec,
        idx_q_norm_b: NemoChonkTensorSpec,
        idx_k_norm_w: NemoChonkTensorSpec,
        idx_k_norm_b: NemoChonkTensorSpec,
        idx_attn_q_b: NemoChonkTensorSpec,
        idx_attn_k: NemoChonkTensorSpec,
        idx_proj: NemoChonkTensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NemoChonkFfnTensors {
    None,
    Dense {
        ffn_norm: NemoChonkTensorSpec,
        ffn_up: NemoChonkTensorSpec,
        ffn_down: NemoChonkTensorSpec,
    },
    LatentMoE {
        ffn_norm: NemoChonkTensorSpec,
        ffn_pre_exp_norm: Option<NemoChonkTensorSpec>,
        ffn_gate_inp: NemoChonkTensorSpec,
        exp_probs_b: NemoChonkTensorSpec,
        ffn_latent_down: NemoChonkTensorSpec,
        ffn_latent_up: NemoChonkTensorSpec,
        ffn_routed_norm: NemoChonkTensorSpec,
        ffn_up_exps: NemoChonkTensorSpec,
        ffn_down_exps: NemoChonkTensorSpec,
        ffn_up_shexp: NemoChonkTensorSpec,
        ffn_down_shexp: NemoChonkTensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkLayerTensors {
    pub layer: usize,
    pub attn_norm: NemoChonkTensorSpec,
    pub control: NemoChonkBlockControlTensors,
    pub mixer: NemoChonkMixerTensors,
    pub ffn: NemoChonkFfnTensors,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkTensorMap {
    pub token_embd: NemoChonkTensorSpec,
    pub output: NemoChonkTensorSpec,
    pub output_norm: NemoChonkTensorSpec,
    pub hc_head_read: NemoChonkTensorSpec,
    pub layers: Vec<NemoChonkLayerTensors>,
    pub token_embd_bytes: usize,
    pub output_bytes: usize,
    pub trunk_dense_bytes: usize,
    pub mtp_dense_bytes: usize,
    pub total_vram_dense_bytes: usize,
    pub total_routed_bytes: usize,
    pub total_tensor_count: usize,
}

fn spec_opt_rank(m: &GgufModel, name: &str, min_rank: usize) -> Option<NemoChonkTensorSpec> {
    let info = m.tensor_info(name)?;
    Some(NemoChonkTensorSpec {
        name: name.to_string(),
        ty: info.ggml_type,
        nbytes: info.nbytes,
        dims: trim_trailing_unit_dims(&info.dims, min_rank),
    })
}

fn spec_req_rank(m: &GgufModel, name: &str, min_rank: usize) -> io::Result<NemoChonkTensorSpec> {
    spec_opt_rank(m, name, min_rank).ok_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, format!("missing GGUF tensor {name}"))
    })
}

fn spec_req_any_rank(
    m: &GgufModel,
    names: &[&str],
    min_rank: usize,
) -> io::Result<NemoChonkTensorSpec> {
    for &name in names {
        if let Some(s) = spec_opt_rank(m, name, min_rank) {
            return Ok(s);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("missing GGUF tensor (tried {names:?})"),
    ))
}

impl NemoChonkTensorMap {
    pub fn from_gguf(m: &GgufModel, cfg: &NemoChonkConfig) -> io::Result<Self> {
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let token_embd = spec_req_rank(m, "token_embd.weight", 2)?;
        let output = spec_req_rank(m, "output.weight", 2)?;
        let output_norm = spec_req_rank(m, "output_norm.weight", 1)?;
        let hc_head_read = spec_req_rank(m, "hc_head_read.weight", 1)?;

        let token_embd_bytes = token_embd.nbytes;
        let output_bytes = output
            .nbytes
            .saturating_add(output_norm.nbytes)
            .saturating_add(hc_head_read.nbytes);
        let mut trunk_dense_bytes = 0usize;
        let mut mtp_dense_bytes = 0usize;
        let mut total_routed_bytes = 0usize;
        let mut total_tensor_count = 4usize;

        let mut layers = Vec::with_capacity(cfg.block_count());

        for il in 0..cfg.block_count() {
            let spec = cfg.block_spec(il).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("missing block spec {il}"))
            })?;
            let is_mtp = matches!(spec.role, NemoChonkBlockRole::Mtp { .. });
            let mut layer_dense_bytes = 0usize;

            let attn_norm = spec_req_rank(m, &format!("blk.{il}.attn_norm.weight"), 1)?;
            layer_dense_bytes = layer_dense_bytes.saturating_add(attn_norm.nbytes);
            total_tensor_count += 1;

            let control = if is_mtp {
                let nextn_eh_proj =
                    spec_req_rank(m, &format!("blk.{il}.nextn.eh_proj.weight"), 2)?;
                let nextn_enorm = spec_req_rank(m, &format!("blk.{il}.nextn.enorm.weight"), 1)?;
                let nextn_hnorm = spec_req_rank(m, &format!("blk.{il}.nextn.hnorm.weight"), 1)?;
                let nextn_shared_head_norm = spec_req_rank(
                    m,
                    &format!("blk.{il}.nextn.shared_head_norm.weight"),
                    1,
                )?;
                layer_dense_bytes = layer_dense_bytes
                    .saturating_add(nextn_eh_proj.nbytes)
                    .saturating_add(nextn_enorm.nbytes)
                    .saturating_add(nextn_hnorm.nbytes)
                    .saturating_add(nextn_shared_head_norm.nbytes);
                total_tensor_count += 4;
                NemoChonkBlockControlTensors::Mtp {
                    nextn_eh_proj,
                    nextn_enorm,
                    nextn_hnorm,
                    nextn_shared_head_norm,
                }
            } else {
                let hc_attn_read = spec_req_rank(m, &format!("blk.{il}.hc_attn_read.weight"), 1)?;
                let hc_attn_write =
                    spec_req_rank(m, &format!("blk.{il}.hc_attn_write.weight"), 1)?;
                let hc_attn_mix = spec_req_rank(m, &format!("blk.{il}.hc_attn_mix.weight"), 2)?;
                layer_dense_bytes = layer_dense_bytes
                    .saturating_add(hc_attn_read.nbytes)
                    .saturating_add(hc_attn_write.nbytes)
                    .saturating_add(hc_attn_mix.nbytes);
                total_tensor_count += 3;

                let hc_ffn = if matches!(spec.ffn, NemoChonkFfnKind::None) {
                    None
                } else {
                    let hc_ffn_read =
                        spec_req_rank(m, &format!("blk.{il}.hc_ffn_read.weight"), 1)?;
                    let hc_ffn_write =
                        spec_req_rank(m, &format!("blk.{il}.hc_ffn_write.weight"), 1)?;
                    let hc_ffn_mix = spec_req_rank(m, &format!("blk.{il}.hc_ffn_mix.weight"), 2)?;
                    layer_dense_bytes = layer_dense_bytes
                        .saturating_add(hc_ffn_read.nbytes)
                        .saturating_add(hc_ffn_write.nbytes)
                        .saturating_add(hc_ffn_mix.nbytes);
                    total_tensor_count += 3;
                    Some(NemoChonkWideResFfnTensors {
                        hc_ffn_read,
                        hc_ffn_write,
                        hc_ffn_mix,
                    })
                };

                let hc_moe_read = if matches!(spec.ffn, NemoChonkFfnKind::LatentMoE { .. }) {
                    let t = spec_req_rank(m, &format!("blk.{il}.hc_moe_read.weight"), 1)?;
                    layer_dense_bytes = layer_dense_bytes.saturating_add(t.nbytes);
                    total_tensor_count += 1;
                    Some(t)
                } else {
                    None
                };

                NemoChonkBlockControlTensors::Trunk {
                    hc_attn_read,
                    hc_attn_write,
                    hc_attn_mix,
                    hc_ffn,
                    hc_moe_read,
                }
            };

            let mixer = match spec.mixer {
                NemoChonkMixerKind::GatedDeltaProduct => {
                    let attn_q = spec_req_rank(m, &format!("blk.{il}.attn_q.weight"), 2)?;
                    let attn_k = spec_req_rank(m, &format!("blk.{il}.attn_k.weight"), 2)?;
                    let attn_v = spec_req_rank(m, &format!("blk.{il}.attn_v.weight"), 2)?;
                    let attn_output =
                        spec_req_rank(m, &format!("blk.{il}.attn_output.weight"), 2)?;
                    let attn_gate = spec_req_rank(m, &format!("blk.{il}.attn_gate.weight"), 2)?;
                    let ssm_conv1d = spec_req_rank(m, &format!("blk.{il}.ssm_conv1d.weight"), 2)?;
                    let ssm_alpha = spec_req_rank(m, &format!("blk.{il}.ssm_alpha.weight"), 2)?;
                    let ssm_beta = spec_req_rank(m, &format!("blk.{il}.ssm_beta.weight"), 2)?;
                    let ssm_a = spec_req_any_rank(
                        m,
                        &[
                            &format!("blk.{il}.ssm_a.weight"),
                            &format!("blk.{il}.ssm_a"),
                        ],
                        1,
                    )?;
                    let ssm_dt_bias = spec_req_rank(m, &format!("blk.{il}.ssm_dt.bias"), 1)?;
                    let ssm_norm = spec_req_rank(m, &format!("blk.{il}.ssm_norm.weight"), 1)?;
                    layer_dense_bytes = layer_dense_bytes
                        .saturating_add(attn_q.nbytes)
                        .saturating_add(attn_k.nbytes)
                        .saturating_add(attn_v.nbytes)
                        .saturating_add(attn_output.nbytes)
                        .saturating_add(attn_gate.nbytes)
                        .saturating_add(ssm_conv1d.nbytes)
                        .saturating_add(ssm_alpha.nbytes)
                        .saturating_add(ssm_beta.nbytes)
                        .saturating_add(ssm_a.nbytes)
                        .saturating_add(ssm_dt_bias.nbytes)
                        .saturating_add(ssm_norm.nbytes);
                    total_tensor_count += 11;
                    NemoChonkMixerTensors::Gdp {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_output,
                        attn_gate,
                        ssm_conv1d,
                        ssm_alpha,
                        ssm_beta,
                        ssm_a,
                        ssm_dt_bias,
                        ssm_norm,
                    }
                }
                NemoChonkMixerKind::SparseMqaDsa => {
                    let attn_q = spec_req_rank(m, &format!("blk.{il}.attn_q.weight"), 2)?;
                    let attn_k = spec_req_rank(m, &format!("blk.{il}.attn_k.weight"), 2)?;
                    let attn_v = spec_req_rank(m, &format!("blk.{il}.attn_v.weight"), 2)?;
                    let attn_output =
                        spec_req_rank(m, &format!("blk.{il}.attn_output.weight"), 2)?;
                    let idx_q_norm_w =
                        spec_req_rank(m, &format!("blk.{il}.indexer.q_norm.weight"), 1)?;
                    let idx_q_norm_b =
                        spec_req_rank(m, &format!("blk.{il}.indexer.q_norm.bias"), 1)?;
                    let idx_k_norm_w =
                        spec_req_rank(m, &format!("blk.{il}.indexer.k_norm.weight"), 1)?;
                    let idx_k_norm_b =
                        spec_req_rank(m, &format!("blk.{il}.indexer.k_norm.bias"), 1)?;
                    let idx_attn_q_b =
                        spec_req_rank(m, &format!("blk.{il}.indexer.attn_q_b.weight"), 2)?;
                    let idx_attn_k =
                        spec_req_rank(m, &format!("blk.{il}.indexer.attn_k.weight"), 2)?;
                    let idx_proj = spec_req_rank(m, &format!("blk.{il}.indexer.proj.weight"), 2)?;
                    layer_dense_bytes = layer_dense_bytes
                        .saturating_add(attn_q.nbytes)
                        .saturating_add(attn_k.nbytes)
                        .saturating_add(attn_v.nbytes)
                        .saturating_add(attn_output.nbytes)
                        .saturating_add(idx_q_norm_w.nbytes)
                        .saturating_add(idx_q_norm_b.nbytes)
                        .saturating_add(idx_k_norm_w.nbytes)
                        .saturating_add(idx_k_norm_b.nbytes)
                        .saturating_add(idx_attn_q_b.nbytes)
                        .saturating_add(idx_attn_k.nbytes)
                        .saturating_add(idx_proj.nbytes);
                    total_tensor_count += 11;
                    NemoChonkMixerTensors::MqaDsa {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_output,
                        idx_q_norm_w,
                        idx_q_norm_b,
                        idx_k_norm_w,
                        idx_k_norm_b,
                        idx_attn_q_b,
                        idx_attn_k,
                        idx_proj,
                    }
                }
            };

            let ffn = match spec.ffn {
                NemoChonkFfnKind::None => NemoChonkFfnTensors::None,
                NemoChonkFfnKind::Dense { .. } => {
                    let ffn_norm = spec_req_rank(m, &format!("blk.{il}.ffn_norm.weight"), 1)?;
                    let ffn_up = spec_req_rank(m, &format!("blk.{il}.ffn_up.weight"), 2)?;
                    let ffn_down = spec_req_rank(m, &format!("blk.{il}.ffn_down.weight"), 2)?;
                    layer_dense_bytes = layer_dense_bytes
                        .saturating_add(ffn_norm.nbytes)
                        .saturating_add(ffn_up.nbytes)
                        .saturating_add(ffn_down.nbytes);
                    total_tensor_count += 3;
                    NemoChonkFfnTensors::Dense {
                        ffn_norm,
                        ffn_up,
                        ffn_down,
                    }
                }
                NemoChonkFfnKind::LatentMoE { shortcut, .. } => {
                    let ffn_norm = spec_req_rank(m, &format!("blk.{il}.ffn_norm.weight"), 1)?;
                    let ffn_pre_exp_norm = if shortcut {
                        let t =
                            spec_req_rank(m, &format!("blk.{il}.ffn_pre_exp_norm.weight"), 1)?;
                        layer_dense_bytes = layer_dense_bytes.saturating_add(t.nbytes);
                        total_tensor_count += 1;
                        Some(t)
                    } else if let Some(t) =
                        spec_opt_rank(m, &format!("blk.{il}.ffn_pre_exp_norm.weight"), 1)
                    {
                        layer_dense_bytes = layer_dense_bytes.saturating_add(t.nbytes);
                        total_tensor_count += 1;
                        Some(t)
                    } else {
                        None
                    };
                    let ffn_gate_inp =
                        spec_req_rank(m, &format!("blk.{il}.ffn_gate_inp.weight"), 2)?;
                    let exp_probs_b = spec_req_any_rank(
                        m,
                        &[
                            &format!("blk.{il}.exp_probs_b.bias"),
                            &format!("blk.{il}.ffn_exp_probs_b.bias"),
                        ],
                        1,
                    )?;
                    let ffn_latent_down =
                        spec_req_rank(m, &format!("blk.{il}.ffn_latent_down.weight"), 2)?;
                    let ffn_latent_up =
                        spec_req_rank(m, &format!("blk.{il}.ffn_latent_up.weight"), 2)?;
                    let ffn_routed_norm =
                        spec_req_rank(m, &format!("blk.{il}.ffn_routed_norm.weight"), 1)?;
                    let ffn_up_exps =
                        spec_req_rank(m, &format!("blk.{il}.ffn_up_exps.weight"), 3)?;
                    let ffn_down_exps =
                        spec_req_rank(m, &format!("blk.{il}.ffn_down_exps.weight"), 3)?;
                    let ffn_up_shexp =
                        spec_req_rank(m, &format!("blk.{il}.ffn_up_shexp.weight"), 2)?;
                    let ffn_down_shexp =
                        spec_req_rank(m, &format!("blk.{il}.ffn_down_shexp.weight"), 2)?;

                    layer_dense_bytes = layer_dense_bytes
                        .saturating_add(ffn_norm.nbytes)
                        .saturating_add(ffn_gate_inp.nbytes)
                        .saturating_add(exp_probs_b.nbytes)
                        .saturating_add(ffn_latent_down.nbytes)
                        .saturating_add(ffn_latent_up.nbytes)
                        .saturating_add(ffn_routed_norm.nbytes)
                        .saturating_add(ffn_up_shexp.nbytes)
                        .saturating_add(ffn_down_shexp.nbytes);
                    total_routed_bytes = total_routed_bytes
                        .saturating_add(ffn_up_exps.nbytes)
                        .saturating_add(ffn_down_exps.nbytes);
                    total_tensor_count += 10;

                    NemoChonkFfnTensors::LatentMoE {
                        ffn_norm,
                        ffn_pre_exp_norm,
                        ffn_gate_inp,
                        exp_probs_b,
                        ffn_latent_down,
                        ffn_latent_up,
                        ffn_routed_norm,
                        ffn_up_exps,
                        ffn_down_exps,
                        ffn_up_shexp,
                        ffn_down_shexp,
                    }
                }
            };

            if is_mtp {
                mtp_dense_bytes = mtp_dense_bytes.saturating_add(layer_dense_bytes);
            } else {
                trunk_dense_bytes = trunk_dense_bytes.saturating_add(layer_dense_bytes);
            }

            layers.push(NemoChonkLayerTensors {
                layer: il,
                attn_norm,
                control,
                mixer,
                ffn,
            });
        }

        let total_vram_dense_bytes = output_bytes
            .saturating_add(trunk_dense_bytes)
            .saturating_add(mtp_dense_bytes);

        Ok(Self {
            token_embd,
            output,
            output_norm,
            hc_head_read,
            layers,
            token_embd_bytes,
            output_bytes,
            trunk_dense_bytes,
            mtp_dense_bytes,
            total_vram_dense_bytes,
            total_routed_bytes,
            total_tensor_count,
        })
    }

    pub fn effective_vram_dense_bytes(&self, trunk_q8: bool) -> usize {
        let mode = if trunk_q8 {
            NemoChonkTrunkQuant::Q8_0
        } else {
            NemoChonkTrunkQuant::Bf16
        };
        self.effective_vram_dense_bytes_for_mode(mode, false)
    }

    pub fn effective_vram_dense_bytes_for_mode(
        &self,
        mode: NemoChonkTrunkQuant,
        q4k_head: bool,
    ) -> usize {
        if mode == NemoChonkTrunkQuant::Bf16 {
            return self.total_vram_dense_bytes;
        }
        let mut total = self.total_vram_dense_bytes;
        let mut acc = |spec: &NemoChonkTensorSpec| {
            let target_b = match target_trunk_tensor_dtype(spec, mode, q4k_head) {
                Some(GgmlType::Q8_0) => q8_0_quantized_bytes(spec),
                Some(GgmlType::Q4_K) => q4_k_quantized_bytes(spec),
                _ => return,
            };
            total = total.saturating_sub(spec.nbytes).saturating_add(target_b);
        };
        acc(&self.output);
        for lt in &self.layers {
            if let NemoChonkBlockControlTensors::Mtp { nextn_eh_proj, .. } = &lt.control {
                acc(nextn_eh_proj);
            }
            match &lt.mixer {
                NemoChonkMixerTensors::Gdp {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_gate,
                    ..
                } => {
                    acc(attn_q);
                    acc(attn_k);
                    acc(attn_v);
                    acc(attn_output);
                    acc(attn_gate);
                }
                NemoChonkMixerTensors::MqaDsa {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    idx_attn_q_b,
                    idx_attn_k,
                    ..
                } => {
                    acc(attn_q);
                    acc(attn_k);
                    acc(attn_v);
                    acc(attn_output);
                    acc(idx_attn_q_b);
                    acc(idx_attn_k);
                }
            }
            match &lt.ffn {
                NemoChonkFfnTensors::None => {}
                NemoChonkFfnTensors::Dense {
                    ffn_up, ffn_down, ..
                } => {
                    acc(ffn_up);
                    acc(ffn_down);
                }
                NemoChonkFfnTensors::LatentMoE {
                    ffn_latent_down,
                    ffn_latent_up,
                    ffn_up_shexp,
                    ffn_down_shexp,
                    ..
                } => {
                    acc(ffn_latent_down);
                    acc(ffn_latent_up);
                    acc(ffn_up_shexp);
                    acc(ffn_down_shexp);
                }
            }
        }
        total
    }
}

#[inline]
pub fn is_never_quantized_trunk_tensor(name: &str) -> bool {
    name.ends_with(".ffn_gate_inp.weight")
        || name.ends_with(".ssm_alpha.weight")
        || name.ends_with(".ssm_beta.weight")
        || name.ends_with(".indexer.proj.weight")
}

#[inline]
pub fn is_sensitive_head_or_latent_tensor(name: &str) -> bool {
    name == "output.weight"
        || name.ends_with(".ffn_latent_down.weight")
        || name.ends_with(".ffn_latent_up.weight")
        || name.ends_with(".nextn.eh_proj.weight")
}

#[inline]
pub fn target_trunk_tensor_dtype(
    spec: &NemoChonkTensorSpec,
    mode: NemoChonkTrunkQuant,
    q4k_head: bool,
) -> Option<GgmlType> {
    if mode == NemoChonkTrunkQuant::Bf16 || is_never_quantized_trunk_tensor(&spec.name) {
        return None;
    }
    let Some((cols, rows)) = spec.dims_2d() else {
        return None;
    };
    if rows == 0 {
        return None;
    }
    match mode {
        NemoChonkTrunkQuant::Bf16 => None,
        NemoChonkTrunkQuant::Q8_0 => {
            if spec.ty == GgmlType::BF16 && cols >= 32 && cols % 32 == 0 {
                Some(GgmlType::Q8_0)
            } else {
                None
            }
        }
        NemoChonkTrunkQuant::Q4K => {
            let keep_q8 = is_sensitive_head_or_latent_tensor(&spec.name) && !q4k_head;
            if keep_q8 {
                if spec.ty == GgmlType::BF16 && cols >= 32 && cols % 32 == 0 {
                    Some(GgmlType::Q8_0)
                } else {
                    None
                }
            } else if matches!(
                spec.ty,
                GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::F16 | GgmlType::F32
            ) && cols >= 256
                && cols % 256 == 0
            {
                Some(GgmlType::Q4_K)
            } else if spec.ty == GgmlType::BF16 && cols >= 32 && cols % 32 == 0 {
                Some(GgmlType::Q8_0)
            } else {
                None
            }
        }
    }
}

#[inline]
pub fn should_quantize_trunk_tensor_to_q8(spec: &NemoChonkTensorSpec) -> bool {
    target_trunk_tensor_dtype(spec, NemoChonkTrunkQuant::Q8_0, false) == Some(GgmlType::Q8_0)
}

#[inline]
pub fn q8_0_quantized_bytes(spec: &NemoChonkTensorSpec) -> usize {
    let Some((cols, rows)) = spec.dims_2d() else {
        return spec.nbytes;
    };
    if cols % 32 != 0 {
        return spec.nbytes;
    }
    rows.saturating_mul(cols / 32).saturating_mul(34)
}

#[inline]
pub fn q4_k_quantized_bytes(spec: &NemoChonkTensorSpec) -> usize {
    let Some((cols, rows)) = spec.dims_2d() else {
        return spec.nbytes;
    };
    if cols % 256 != 0 {
        return spec.nbytes;
    }
    rows.saturating_mul(cols / 256).saturating_mul(144)
}

pub fn parse_nemochonk_shortlist_text(text: &str, vocab_size: usize) -> Result<Vec<u32>, String> {
    if vocab_size == 0 {
        return Err("shortlist vocab_size must be > 0".to_string());
    }
    let mut ids = Vec::new();
    let mut seen = BTreeSet::new();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        for tok in line.split(|c: char| c.is_ascii_whitespace() || c == ',') {
            if tok.is_empty() {
                continue;
            }
            let id = tok.parse::<u32>().map_err(|e| {
                format!(
                    "invalid token id {tok:?} on shortlist line {}: {e}",
                    line_no + 1
                )
            })?;
            if (id as usize) >= vocab_size {
                return Err(format!(
                    "shortlist token id {id} out of range 0..{vocab_size} on line {}",
                    line_no + 1
                ));
            }
            if !seen.insert(id) {
                return Err(format!(
                    "duplicate shortlist token id {id} on line {}",
                    line_no + 1
                ));
            }
            ids.push(id);
        }
    }
    if ids.is_empty() {
        return Err("shortlist file contains zero token ids".to_string());
    }
    Ok(ids)
}

#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkEngramConfig {
    pub graft_dir: Option<PathBuf>,
    pub engram_file: Option<PathBuf>,
    pub donor_gguf: Option<PathBuf>,
    pub alpha: f32,
    pub tau: f32,
    pub smooth_temp: f32,
    pub shuffled_control: bool,
    pub shuffle_seed: u64,
    pub stream_mask: [f32; NEMOCHONK_WIDE_STREAMS],
    pub window: usize,
    pub think_bridge_mode: u8,
    pub cache_slots: usize,
    pub default_on: bool,
}

impl Default for NemoChonkEngramConfig {
    fn default() -> Self {
        Self {
            graft_dir: None,
            engram_file: None,
            donor_gguf: None,
            alpha: DEFAULT_ENGRAM_ALPHA,
            tau: DEFAULT_ENGRAM_TAU,
            smooth_temp: 0.0,
            shuffled_control: false,
            shuffle_seed: DEFAULT_ENGRAM_SHUFFLE_SEED,
            stream_mask: DEFAULT_ENGRAM_STREAM_MASK,
            window: DEFAULT_ENGRAM_WINDOW,
            think_bridge_mode: 0,
            cache_slots: DEFAULT_ENGRAM_CACHE_SLOTS,
            default_on: false,
        }
    }
}

impl NemoChonkEngramConfig {
    #[inline]
    pub fn is_configured(&self) -> bool {
        self.graft_dir.is_some() && self.engram_file.is_some() && self.donor_gguf.is_some()
    }

    #[inline]
    pub fn any_path_set(&self) -> bool {
        self.graft_dir.is_some() || self.engram_file.is_some() || self.donor_gguf.is_some()
    }

    pub fn parse_stream_mask(raw: &str) -> Result<[f32; NEMOCHONK_WIDE_STREAMS], String> {
        let parts: Vec<&str> = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() != NEMOCHONK_WIDE_STREAMS {
            return Err(format!(
                "invalid engram stream_mask {raw:?}: expected {NEMOCHONK_WIDE_STREAMS} comma-separated floats"
            ));
        }
        let mut out = [0.0f32; NEMOCHONK_WIDE_STREAMS];
        for (i, p) in parts.iter().enumerate() {
            let v = p.parse::<f32>().map_err(|e| {
                format!("invalid engram stream_mask[{i}] {p:?}: {e}")
            })?;
            if !v.is_finite() {
                return Err(format!("non-finite engram stream_mask[{i}]: {v}"));
            }
            out[i] = if v == 0.0 { 0.0 } else { v };
        }
        Ok(out)
    }

    pub fn validate(&self) -> Result<(), String> {
        validate_engram_alpha(self.alpha)?;
        validate_engram_tau(self.tau)?;
        if !self.smooth_temp.is_finite() || !(0.0..=1.0).contains(&self.smooth_temp) {
            return Err(format!(
                "invalid engram smooth_temp={} (must be finite in 0.0..=1.0)",
                self.smooth_temp
            ));
        }
        for (i, &m) in self.stream_mask.iter().enumerate() {
            if !m.is_finite() {
                return Err(format!("invalid engram stream_mask[{i}]={m}: must be finite"));
            }
        }
        if self.window == 0 || self.window > MAX_ENGRAM_WINDOW {
            return Err(format!(
                "invalid engram window={} (must be in 1..={MAX_ENGRAM_WINDOW})",
                self.window
            ));
        }
        if self.think_bridge_mode > 2 {
            return Err(format!(
                "invalid engram think_bridge_mode={} (must be in 0..=2)",
                self.think_bridge_mode
            ));
        }
        if self.cache_slots != 0
            && (!self.cache_slots.is_power_of_two() || self.cache_slots > MAX_ENGRAM_CACHE_SLOTS)
        {
            return Err(format!(
                "invalid engram cache_slots={} (must be 0 or power-of-two <= {MAX_ENGRAM_CACHE_SLOTS})",
                self.cache_slots
            ));
        }
        if self.any_path_set() && !self.is_configured() {
            return Err(
                "NemoSand engram requires all three of graft_dir, engram_file, and donor_gguf"
                    .to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkRuntimeConfig {
    pub deterministic: bool,
    pub cpu_threads: usize,
    pub vram_cap_mib: usize,
    pub sys_ram_cap_mib: usize,
    pub zone_a_cap_mib: usize,
    pub zone_a_reserve_mib: usize,
    pub zone_b_spill_max_mib: usize,
    pub vcache_mode: VcacheMode,
    pub vcache_max_swaps: usize,
    pub kv_quant: NemoChonkKvQuant,
    pub max_context: usize,
    pub max_slots: usize,
    pub mtp_draft_depth: usize,
    pub optane_max_read_mb_s: u32,
    pub optane_throttle_temp_c: i32,
    pub use_cuda_graphs: bool,
    pub trunk_q8: bool,
    pub trunk_quant: NemoChonkTrunkQuant,
    pub trunk_q4k_head: bool,
    pub arena_exclusive: Option<bool>,
    pub cache_prior: NemoChonkCachePriorMode,
    pub mtp_shortlist_vocab: usize,
    pub draft_shortlist_path: Option<PathBuf>,
    pub layer_major_prefill: bool,
    pub miss_coexec: bool,
    pub expert_profile_path: Option<PathBuf>,
    pub lora_path: Option<PathBuf>,
    pub engram: NemoChonkEngramConfig,
    pub hugetlb_1g: bool,
    pub router_steer_path: Option<PathBuf>,
    pub router_steer_strength: f32,
    pub hist1024_sampling: bool,
    pub sparse_wdown: bool,
    pub gpu_greedy_argmax: bool,
    pub kv_grow: bool,
}

pub const NC_KV_VMM_INIT_TOKENS: usize = 4096;
pub const NC_KV_VMM_GROW_STEP_TOKENS: usize = 4096;

#[inline]
pub fn elastic_kv_should_enable(
    kv_grow: bool,
    max_slots: usize,
    max_context: usize,
    vmm_granularity: Option<usize>,
    can_evict_vram: bool,
) -> bool {
    kv_grow
        && can_evict_vram
        && vmm_granularity.is_some_and(|g| g > 0)
        && (max_slots > 1 || max_context > NC_KV_VMM_INIT_TOKENS)
}

#[inline]
pub fn elastic_kv_target_chunks(
    needed_tokens: usize,
    max_context: usize,
    row_bytes: usize,
    granularity: usize,
    capacity_chunks: usize,
) -> usize {
    if needed_tokens == 0 || row_bytes == 0 || granularity == 0 || capacity_chunks == 0 {
        return 0;
    }
    let target_toks = needed_tokens
        .div_ceil(NC_KV_VMM_GROW_STEP_TOKENS)
        .saturating_mul(NC_KV_VMM_GROW_STEP_TOKENS)
        .min(max_context);
    let target_bytes = target_toks.saturating_mul(row_bytes);
    target_bytes
        .max(granularity)
        .div_ceil(granularity)
        .min(capacity_chunks)
}

pub fn elastic_kv_init_vram_bytes(
    cfg: &NemoChonkConfig,
    kv_quant: NemoChonkKvQuant,
    max_context: usize,
    granularity: usize,
) -> usize {
    if granularity == 0 || max_context == 0 {
        return 0;
    }
    let init_toks = max_context.min(NC_KV_VMM_INIT_TOKENS);
    let n_mqa_total = cfg
        .n_mqa_dsa_layers()
        .saturating_add(usize::from(cfg.has_mtp()));
    if n_mqa_total == 0 {
        return 0;
    }
    let (k_row, v_row, idx_row) = match kv_quant {
        NemoChonkKvQuant::F16 => (
            cfg.head_dim.saturating_mul(2),
            cfg.value_head_dim.saturating_mul(2),
            cfg.indexer_head_dim.saturating_mul(2),
        ),
        NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => (
            (cfg.head_dim / 32).saturating_mul(34),
            (cfg.value_head_dim / 32).saturating_mul(34),
            (cfg.indexer_head_dim / 32).saturating_mul(34),
        ),
    };
    let k_cap = max_context.saturating_mul(k_row).max(granularity).div_ceil(granularity);
    let v_cap = max_context.saturating_mul(v_row).max(granularity).div_ceil(granularity);
    let i_cap = max_context.saturating_mul(idx_row).max(granularity).div_ceil(granularity);
    let per_layer_chunks = elastic_kv_target_chunks(init_toks, max_context, k_row, granularity, k_cap)
        .saturating_add(elastic_kv_target_chunks(init_toks, max_context, v_row, granularity, v_cap))
        .saturating_add(elastic_kv_target_chunks(init_toks, max_context, idx_row, granularity, i_cap));
    n_mqa_total
        .saturating_mul(per_layer_chunks)
        .saturating_mul(granularity)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WDownMatrixKind {
    RoutedExpertMxfp4,
    SharedExpert,
    DenseFfn,
}

#[inline]
pub const fn sparse_wdown_enabled_for_matrix(
    sparse_wdown: bool,
    kind: WDownMatrixKind,
    ty: GgmlType,
    fe: usize,
    dl: usize,
) -> bool {
    sparse_wdown
        && matches!(kind, WDownMatrixKind::RoutedExpertMxfp4)
        && matches!(ty, GgmlType::MXFP4)
        && fe > 0
        && dl > 0
        && fe % 32 == 0
        && dl % 2 == 0
}

#[inline]
pub fn greedy_argmax_readout_eligible(
    gpu_greedy_argmax: bool,
    temperature: f32,
    top_k: usize,
    has_penalties: bool,
    has_contrastive_beta: bool,
) -> bool {
    gpu_greedy_argmax
        && !has_penalties
        && !has_contrastive_beta
        && (temperature <= 0.0 || top_k == 1)
}

impl Default for NemoChonkRuntimeConfig {
    fn default() -> Self {
        Self {
            deterministic: false,
            cpu_threads: 12,
            vram_cap_mib: NEMOCHONK_VRAM_HARD_CAP_MIB,
            sys_ram_cap_mib: NEMOCHONK_SYS_RAM_HARD_CAP_MIB,
            zone_a_cap_mib: NEMOCHONK_ZONE_A_CAP_MIB,
            zone_a_reserve_mib: NEMOCHONK_DEFAULT_ZONE_A_RESERVE_MIB,
            zone_b_spill_max_mib: 0,
            vcache_mode: VcacheMode::Global,
            vcache_max_swaps: 4,
            kv_quant: NemoChonkKvQuant::F16,
            max_context: 32_768,
            max_slots: 4,
            mtp_draft_depth: NEMOCHONK_MTP_MAX_DEPTH,
            optane_max_read_mb_s: NEMOCHONK_FLASH_OPTANE_MAX_MB_S,
            optane_throttle_temp_c: DEFAULT_DAX_THROTTLE_TEMP_C,
            use_cuda_graphs: true,
            trunk_q8: false,
            trunk_quant: NemoChonkTrunkQuant::Bf16,
            trunk_q4k_head: false,
            arena_exclusive: None,
            cache_prior: NemoChonkCachePriorMode::Auto,
            mtp_shortlist_vocab: 0,
            draft_shortlist_path: None,
            layer_major_prefill: false,
            miss_coexec: false,
            expert_profile_path: None,
            lora_path: None,
            engram: NemoChonkEngramConfig::default(),
            hugetlb_1g: false,
            router_steer_path: None,
            router_steer_strength: ROUTER_STEER_DEFAULT_STRENGTH,
            hist1024_sampling: false,
            sparse_wdown: false,
            gpu_greedy_argmax: true,
            kv_grow: true,
        }
    }
}

impl NemoChonkRuntimeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(|k| std::env::var(k).ok())
    }

    pub fn parse_from<F>(mut get: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut cfg = Self::default();
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_DETERMINISTIC")) {
            cfg.deterministic = parse_env_bool("TI_NEMOCHONK_DETERMINISTIC", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_THREADS")) {
            cfg.cpu_threads = parse_env_usize("TI_NEMOCHONK_THREADS", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_VRAM_CAP_MIB")) {
            cfg.vram_cap_mib = parse_env_usize("TI_NEMOCHONK_VRAM_CAP_MIB", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_SYS_RAM_CAP_MIB")) {
            cfg.sys_ram_cap_mib = parse_env_usize("TI_NEMOCHONK_SYS_RAM_CAP_MIB", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ZONE_A_CAP_MIB")) {
            cfg.zone_a_cap_mib = parse_env_usize("TI_NEMOCHONK_ZONE_A_CAP_MIB", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ZONE_A_RESERVE_MIB")) {
            cfg.zone_a_reserve_mib = parse_env_usize("TI_NEMOCHONK_ZONE_A_RESERVE_MIB", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_VCACHE_MODE")) {
            cfg.vcache_mode = VcacheMode::parse(&v)
                .ok_or_else(|| format!("invalid TI_NEMOCHONK_VCACHE_MODE: {v:?}"))?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_VCACHE_MAX_SWAPS")) {
            cfg.vcache_max_swaps = parse_env_usize("TI_NEMOCHONK_VCACHE_MAX_SWAPS", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_KV_QUANT")) {
            cfg.kv_quant = NemoChonkKvQuant::parse(&v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_MAX_CONTEXT")) {
            cfg.max_context = parse_env_usize("TI_NEMOCHONK_MAX_CONTEXT", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_MAX_SLOTS")) {
            cfg.max_slots = parse_env_usize("TI_NEMOCHONK_MAX_SLOTS", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_MTP_DEPTH")) {
            cfg.mtp_draft_depth = parse_env_usize("TI_NEMOCHONK_MTP_DEPTH", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_OPTANE_MAX_MB_S")) {
            cfg.optane_max_read_mb_s = parse_env_u32("TI_NEMOCHONK_OPTANE_MAX_MB_S", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_OPTANE_THROTTLE_C")) {
            cfg.optane_throttle_temp_c = parse_env_i32("TI_NEMOCHONK_OPTANE_THROTTLE_C", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_CUDA_GRAPHS")) {
            cfg.use_cuda_graphs = parse_env_bool("TI_NEMOCHONK_CUDA_GRAPHS", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_TRUNK_Q8")) {
            cfg.trunk_q8 = parse_env_bool("TI_NEMOCHONK_TRUNK_Q8", &v)?;
            cfg.trunk_quant = if cfg.trunk_q8 {
                NemoChonkTrunkQuant::Q8_0
            } else {
                NemoChonkTrunkQuant::Bf16
            };
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_TRUNK_QUANT")) {
            cfg.trunk_quant = NemoChonkTrunkQuant::parse(&v)?;
            cfg.trunk_q8 = cfg.trunk_quant == NemoChonkTrunkQuant::Q8_0;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_TRUNK_Q4K_HEAD")) {
            cfg.trunk_q4k_head = parse_env_bool("TI_NEMOCHONK_TRUNK_Q4K_HEAD", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ARENA_EXCL")) {
            cfg.arena_exclusive = Some(parse_env_bool("TI_NEMOCHONK_ARENA_EXCL", &v)?);
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_CACHE_PRIOR")) {
            cfg.cache_prior = NemoChonkCachePriorMode::parse(&v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_MTP_SHORTLIST")) {
            cfg.mtp_shortlist_vocab = parse_env_usize("TI_NEMOCHONK_MTP_SHORTLIST", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_DRAFT_SHORTLIST")) {
            cfg.draft_shortlist_path = Some(PathBuf::from(v));
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_LAYER_MAJOR_PREFILL")) {
            cfg.layer_major_prefill = parse_env_bool("TI_NEMOCHONK_LAYER_MAJOR_PREFILL", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_MISS_COEXEC")) {
            cfg.miss_coexec = parse_env_bool("TI_NEMOCHONK_MISS_COEXEC", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_EXPERT_PROFILE")) {
            cfg.expert_profile_path = Some(PathBuf::from(v));
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_LORA")) {
            cfg.lora_path = Some(PathBuf::from(v));
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_GRAFT_DIR")) {
            cfg.engram.graft_dir = Some(PathBuf::from(v));
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_FILE")) {
            cfg.engram.engram_file = Some(PathBuf::from(v));
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_DONOR_GGUF")) {
            cfg.engram.donor_gguf = Some(PathBuf::from(v));
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_ALPHA")) {
            cfg.engram.alpha = parse_env_f32("TI_NEMOCHONK_ENGRAM_ALPHA", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_TAU")) {
            cfg.engram.tau = parse_env_f32("TI_NEMOCHONK_ENGRAM_TAU", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_SMOOTH_TEMP")) {
            cfg.engram.smooth_temp = parse_env_f32("TI_NEMOCHONK_ENGRAM_SMOOTH_TEMP", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_SHUFFLED")) {
            cfg.engram.shuffled_control = parse_env_bool("TI_NEMOCHONK_ENGRAM_SHUFFLED", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_SHUFFLE_SEED")) {
            cfg.engram.shuffle_seed = parse_env_u64("TI_NEMOCHONK_ENGRAM_SHUFFLE_SEED", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_SMASK")) {
            cfg.engram.stream_mask = NemoChonkEngramConfig::parse_stream_mask(&v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_WINDOW")) {
            cfg.engram.window = parse_env_usize("TI_NEMOCHONK_ENGRAM_WINDOW", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_THINK_BRIDGE")) {
            cfg.engram.think_bridge_mode = parse_env_u8("TI_NEMOCHONK_ENGRAM_THINK_BRIDGE", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_CACHE_SLOTS")) {
            cfg.engram.cache_slots = parse_env_usize("TI_NEMOCHONK_ENGRAM_CACHE_SLOTS", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ENGRAM_DEFAULT_ON")) {
            cfg.engram.default_on = parse_env_bool("TI_NEMOCHONK_ENGRAM_DEFAULT_ON", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_HUGETLB_1G")) {
            cfg.hugetlb_1g = parse_env_bool("TI_HUGETLB_1G", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ROUTER_STEER")) {
            cfg.router_steer_path = Some(PathBuf::from(v));
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_ROUTER_STEER_STRENGTH")) {
            cfg.router_steer_strength =
                parse_env_f32("TI_NEMOCHONK_ROUTER_STEER_STRENGTH", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_HIST1024")) {
            cfg.hist1024_sampling = parse_env_bool("TI_NEMOCHONK_HIST1024", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_SPARSE_WDOWN")) {
            cfg.sparse_wdown = parse_env_bool("TI_NEMOCHONK_SPARSE_WDOWN", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_GPU_GREEDY_ARGMAX")) {
            cfg.gpu_greedy_argmax = parse_env_bool("TI_NEMOCHONK_GPU_GREEDY_ARGMAX", &v)?;
        }
        if let Some(v) = env_nonempty(get("TI_NEMOCHONK_KV_GROW")) {
            cfg.kv_grow = parse_env_bool("TI_NEMOCHONK_KV_GROW", &v)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    #[inline]
    pub const fn effective_trunk_quant(&self) -> NemoChonkTrunkQuant {
        match self.trunk_quant {
            NemoChonkTrunkQuant::Bf16 if self.trunk_q8 => NemoChonkTrunkQuant::Q8_0,
            other => other,
        }
    }

    #[inline]
    pub const fn resolve_arena_exclusive(&self, allow_optane_dax: bool) -> bool {
        match self.arena_exclusive {
            Some(v) => v,
            None => allow_optane_dax,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.cpu_threads == 0 || self.cpu_threads > 64 {
            return Err(format!(
                "TI_NEMOCHONK_THREADS ({}) must be in 1..=64",
                self.cpu_threads
            ));
        }
        if self.vram_cap_mib == 0 || self.vram_cap_mib > NEMOCHONK_VRAM_HARD_CAP_MIB {
            return Err(format!(
                "TI_NEMOCHONK_VRAM_CAP_MIB ({}) must be in 1..={NEMOCHONK_VRAM_HARD_CAP_MIB}",
                self.vram_cap_mib
            ));
        }
        if self.sys_ram_cap_mib == 0 || self.sys_ram_cap_mib > NEMOCHONK_SYS_RAM_HARD_CAP_MIB {
            return Err(format!(
                "TI_NEMOCHONK_SYS_RAM_CAP_MIB ({}) must be in 1..={NEMOCHONK_SYS_RAM_HARD_CAP_MIB}",
                self.sys_ram_cap_mib
            ));
        }
        if self.zone_a_cap_mib == 0 || self.zone_a_cap_mib > NEMOCHONK_ZONE_A_CAP_MIB {
            return Err(format!(
                "TI_NEMOCHONK_ZONE_A_CAP_MIB ({}) must be in 1..={NEMOCHONK_ZONE_A_CAP_MIB}",
                self.zone_a_cap_mib
            ));
        }
        if !(NEMOCHONK_MIN_ZONE_A_RESERVE_MIB..=NEMOCHONK_MAX_ZONE_A_RESERVE_MIB)
            .contains(&self.zone_a_reserve_mib)
        {
            return Err(format!(
                "TI_NEMOCHONK_ZONE_A_RESERVE_MIB ({}) must be in {NEMOCHONK_MIN_ZONE_A_RESERVE_MIB}..={NEMOCHONK_MAX_ZONE_A_RESERVE_MIB}",
                self.zone_a_reserve_mib
            ));
        }
        if self.zone_b_spill_max_mib != 0 {
            return Err(format!(
                "NemoChonk forbids Zone-B spill (got {} MiB)",
                self.zone_b_spill_max_mib
            ));
        }
        if self.max_context == 0 || self.max_slots == 0 || self.max_slots > 32 {
            return Err(format!(
                "invalid nemochonk context/slots: max_context={} max_slots={}",
                self.max_context, self.max_slots
            ));
        }
        if self.mtp_draft_depth > NEMOCHONK_MTP_MAX_DEPTH {
            return Err(format!(
                "TI_NEMOCHONK_MTP_DEPTH ({}) must be in 0..={NEMOCHONK_MTP_MAX_DEPTH}",
                self.mtp_draft_depth
            ));
        }
        if self.optane_max_read_mb_s == 0
            || self.optane_max_read_mb_s > DEFAULT_DAX_MAX_READ_MB_PER_S
        {
            return Err(format!(
                "TI_NEMOCHONK_OPTANE_MAX_MB_S ({}) must be in 1..={DEFAULT_DAX_MAX_READ_MB_PER_S}",
                self.optane_max_read_mb_s
            ));
        }
        if self.optane_throttle_temp_c <= 50
            || self.optane_throttle_temp_c > DEFAULT_DAX_THROTTLE_TEMP_C
        {
            return Err(format!(
                "TI_NEMOCHONK_OPTANE_THROTTLE_C ({}) must be in 51..={DEFAULT_DAX_THROTTLE_TEMP_C}",
                self.optane_throttle_temp_c
            ));
        }
        if self.mtp_shortlist_vocab > 0 && self.mtp_shortlist_vocab < 64 {
            return Err(format!(
                "TI_NEMOCHONK_MTP_SHORTLIST ({}) must be 0 or >= 64",
                self.mtp_shortlist_vocab
            ));
        }
        self.engram.validate()?;
        validate_steer_strength(self.router_steer_strength)?;
        Ok(())
    }

    pub fn dax_throttle_config(&self) -> Result<DaxThrottleConfig, String> {
        let cfg = DaxThrottleConfig {
            max_read_mb_per_s: self.optane_max_read_mb_s,
            throttle_temp_c: self.optane_throttle_temp_c,
            resume_temp_c: self.optane_throttle_temp_c - 4,
            ..DaxThrottleConfig::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum NemoChonkTierTopology {
    VramPlusZoneA,
    ThreeTierOptaneDax {
        optane_cold_experts: usize,
        optane_cold_bytes: usize,
        projected_optane_mb_s: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkBudgetInput {
    pub dense_vram_bytes: usize,
    pub token_embd_host_bytes: usize,
    pub total_routed_bytes: usize,
    pub mean_expert_bytes: usize,
    pub max_context: usize,
    pub max_slots: usize,
    pub kv_quant: NemoChonkKvQuant,
    pub mtp_draft_depth: usize,
    pub vram_cap_bytes: usize,
    pub zone_a_cap_bytes: usize,
    pub sys_ram_cap_bytes: usize,
    pub zone_a_reserve_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub cuda_overhead_bytes: usize,
    pub target_decode_tok_s: f64,
    pub hot_hit_rate: f64,
    pub optane_max_read_mb_s: u32,
    pub allow_optane_dax: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkMemoryPlan {
    pub dense_vram_bytes: usize,
    pub kv_indexer_vram_bytes: usize,
    pub gdp_state_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub cuda_overhead_bytes: usize,
    pub vcache_vram_bytes: usize,
    pub vcache_slots: usize,
    pub total_vram_bytes: usize,
    pub token_embd_host_bytes: usize,
    pub r4_zone_a_bytes: usize,
    pub zone_a_expert_slots: usize,
    pub zone_b_spill_bytes: usize,
    pub total_sys_ram_bytes: usize,
    pub topology: NemoChonkTierTopology,
}

impl NemoChonkMemoryPlan {
    #[inline]
    pub fn optane_cold_experts(&self) -> usize {
        match self.topology {
            NemoChonkTierTopology::VramPlusZoneA => 0,
            NemoChonkTierTopology::ThreeTierOptaneDax {
                optane_cold_experts,
                ..
            } => optane_cold_experts,
        }
    }

    #[inline]
    pub fn projected_optane_mb_s(&self) -> f64 {
        match self.topology {
            NemoChonkTierTopology::VramPlusZoneA => 0.0,
            NemoChonkTierTopology::ThreeTierOptaneDax {
                projected_optane_mb_s,
                ..
            } => projected_optane_mb_s,
        }
    }
}

pub fn plan_nemochonk_memory_budget(
    cfg: &NemoChonkConfig,
    inp: &NemoChonkBudgetInput,
) -> Result<NemoChonkMemoryPlan, String> {
    cfg.validate()?;
    if inp.max_context == 0 || inp.max_slots == 0 {
        return Err("max_context and max_slots must be > 0".to_string());
    }
    if inp.max_context > cfg.context_length {
        return Err(format!(
            "requested max_context {} exceeds model context_length {}",
            inp.max_context, cfg.context_length
        ));
    }
    if inp.mean_expert_bytes == 0 {
        return Err("mean_expert_bytes must be > 0".to_string());
    }
    if inp.mtp_draft_depth > NEMOCHONK_MTP_MAX_DEPTH {
        return Err(format!(
            "mtp_draft_depth {} exceeds max {NEMOCHONK_MTP_MAX_DEPTH}",
            inp.mtp_draft_depth
        ));
    }
    if !inp.hot_hit_rate.is_finite() || !(0.0..=1.0).contains(&inp.hot_hit_rate) {
        return Err(format!(
            "hot_hit_rate {} must be in 0.0..=1.0",
            inp.hot_hit_rate
        ));
    }
    if !inp.target_decode_tok_s.is_finite() || inp.target_decode_tok_s < 0.0 {
        return Err(format!(
            "target_decode_tok_s {} must be finite and >= 0",
            inp.target_decode_tok_s
        ));
    }
    if inp.allow_optane_dax
        && (inp.optane_max_read_mb_s == 0
            || inp.optane_max_read_mb_s > DEFAULT_DAX_MAX_READ_MB_PER_S)
    {
        return Err(format!(
            "optane_max_read_mb_s {} must be in 1..={DEFAULT_DAX_MAX_READ_MB_PER_S}",
            inp.optane_max_read_mb_s
        ));
    }

    let hard_vram = NEMOCHONK_VRAM_HARD_CAP_MIB * 1024 * 1024;
    let hard_zone_a = NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024;
    let hard_sys_ram = NEMOCHONK_SYS_RAM_HARD_CAP_MIB * 1024 * 1024;

    if inp.vram_cap_bytes == 0 || inp.vram_cap_bytes > hard_vram {
        return Err(format!(
            "requested vram_cap {} MiB exceeds hard cap {NEMOCHONK_VRAM_HARD_CAP_MIB} MiB",
            inp.vram_cap_bytes >> 20
        ));
    }
    if inp.zone_a_cap_bytes == 0 || inp.zone_a_cap_bytes > hard_zone_a {
        return Err(format!(
            "requested zone_a_cap {} MiB exceeds Zone-A cap {NEMOCHONK_ZONE_A_CAP_MIB} MiB",
            inp.zone_a_cap_bytes >> 20
        ));
    }
    if inp.sys_ram_cap_bytes == 0 || inp.sys_ram_cap_bytes > hard_sys_ram {
        return Err(format!(
            "requested sys_ram_cap {} MiB exceeds hard cap {NEMOCHONK_SYS_RAM_HARD_CAP_MIB} MiB",
            inp.sys_ram_cap_bytes >> 20
        ));
    }

    let kv_indexer_raw = inp
        .max_slots
        .saturating_mul(inp.max_context)
        .saturating_mul(cfg.kv_and_indexer_bytes_per_tok(inp.kv_quant));
    let kv_indexer_vram_bytes = align_2mib(kv_indexer_raw);

    let gdp_snapshots = if cfg.has_mtp() && inp.mtp_draft_depth > 0 {
        2usize
    } else {
        1usize
    };
    let gdp_state_raw = inp
        .max_slots
        .saturating_mul(gdp_snapshots)
        .saturating_mul(cfg.gdp_state_bytes_per_seq_f32());
    let gdp_state_vram_bytes = align_2mib(gdp_state_raw);

    let dense_vram_bytes = align_2mib(inp.dense_vram_bytes);
    let scratch_vram_bytes = align_2mib(inp.scratch_vram_bytes);
    let cuda_overhead_bytes = align_2mib(inp.cuda_overhead_bytes);

    let fixed_vram = dense_vram_bytes
        .saturating_add(kv_indexer_vram_bytes)
        .saturating_add(gdp_state_vram_bytes)
        .saturating_add(scratch_vram_bytes)
        .saturating_add(cuda_overhead_bytes);
    if fixed_vram > inp.vram_cap_bytes {
        return Err(format!(
            "nemochonk fixed VRAM {} MiB exceeds cap {} MiB",
            fixed_vram >> 20,
            inp.vram_cap_bytes >> 20
        ));
    }

    let total_experts = cfg.n_total_moe_layers().saturating_mul(cfg.n_expert);
    let avail_vram = inp.vram_cap_bytes - fixed_vram;
    let max_vram_slots = (avail_vram / inp.mean_expert_bytes).min(total_experts);
    let vcache_vram_bytes = align_2mib(max_vram_slots.saturating_mul(inp.mean_expert_bytes))
        .min((avail_vram / NEMOCHONK_CUDA_SLAB_BYTES) * NEMOCHONK_CUDA_SLAB_BYTES);
    let vcache_slots = (vcache_vram_bytes / inp.mean_expert_bytes).min(total_experts);
    let total_vram_bytes = fixed_vram.saturating_add(vcache_vram_bytes);
    if total_vram_bytes > inp.vram_cap_bytes {
        return Err(format!(
            "nemochonk total VRAM {} MiB exceeds cap {} MiB",
            total_vram_bytes >> 20,
            inp.vram_cap_bytes >> 20
        ));
    }

    let token_embd_host_bytes = align_2mib(inp.token_embd_host_bytes);
    let zone_a_fixed = token_embd_host_bytes.saturating_add(inp.zone_a_reserve_bytes);
    if zone_a_fixed > inp.zone_a_cap_bytes {
        return Err(format!(
            "nemochonk fixed host Zone-A {} MiB exceeds cap {} MiB",
            zone_a_fixed >> 20,
            inp.zone_a_cap_bytes >> 20
        ));
    }
    if zone_a_fixed > inp.sys_ram_cap_bytes {
        return Err(format!(
            "nemochonk fixed host SysRAM {} MiB exceeds cap {} MiB",
            zone_a_fixed >> 20,
            inp.sys_ram_cap_bytes >> 20
        ));
    }

    let remaining_after_vram = total_experts.saturating_sub(vcache_slots);
    let avail_zone_a = inp.zone_a_cap_bytes - zone_a_fixed;
    let zone_a_expert_slots = (avail_zone_a / inp.mean_expert_bytes).min(remaining_after_vram);
    let r4_zone_a_bytes = align_2mib(zone_a_expert_slots.saturating_mul(inp.mean_expert_bytes))
        .min(avail_zone_a);
    let total_sys_ram_bytes = zone_a_fixed.saturating_add(r4_zone_a_bytes);
    if total_sys_ram_bytes > inp.sys_ram_cap_bytes {
        return Err(format!(
            "nemochonk SysRAM {} MiB exceeds cap {} MiB",
            total_sys_ram_bytes >> 20,
            inp.sys_ram_cap_bytes >> 20
        ));
    }

    let optane_cold_experts = remaining_after_vram.saturating_sub(zone_a_expert_slots);
    let topology = if optane_cold_experts == 0 {
        NemoChonkTierTopology::VramPlusZoneA
    } else {
        if !inp.allow_optane_dax {
            return Err(format!(
                "nemochonk has {optane_cold_experts} cold experts exceeding VRAM + Zone-A with allow_optane_dax=false"
            ));
        }
        let optane_cold_bytes = inp
            .total_routed_bytes
            .saturating_sub(vcache_vram_bytes.saturating_add(r4_zone_a_bytes));
        let active_evals_per_tok = (cfg.n_total_moe_layers() * cfg.n_expert_used) as f64;
        let cold_miss_rate = 1.0 - inp.hot_hit_rate;
        let cold_bytes_per_tok =
            active_evals_per_tok * cold_miss_rate * (inp.mean_expert_bytes as f64);
        let projected_optane_mb_s = (cold_bytes_per_tok * inp.target_decode_tok_s) / 1_000_000.0;
        if projected_optane_mb_s > inp.optane_max_read_mb_s as f64 {
            return Err(format!(
                "projected Optane DAX read {projected_optane_mb_s:.1} MB/s exceeds cap {} MB/s",
                inp.optane_max_read_mb_s
            ));
        }
        NemoChonkTierTopology::ThreeTierOptaneDax {
            optane_cold_experts,
            optane_cold_bytes,
            projected_optane_mb_s,
        }
    };

    Ok(NemoChonkMemoryPlan {
        dense_vram_bytes,
        kv_indexer_vram_bytes,
        gdp_state_vram_bytes,
        scratch_vram_bytes,
        cuda_overhead_bytes,
        vcache_vram_bytes,
        vcache_slots,
        total_vram_bytes,
        token_embd_host_bytes,
        r4_zone_a_bytes,
        zone_a_expert_slots,
        zone_b_spill_bytes: 0,
        total_sys_ram_bytes,
        topology,
    })
}
