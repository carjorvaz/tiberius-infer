use std::io;
use std::path::PathBuf;

use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};
use ti_moe::dax_throttle::{DaxThrottleConfig, DEFAULT_DAX_THROTTLE_TEMP_C};
use ti_moe::vcache_policy::VcacheMode;

use crate::exl3_cpu::Exlr8PrefetchHint;

pub const GLM53_CUDA_SLAB_BYTES: usize = 2 * 1024 * 1024;
pub const GLM53_VRAM_HARD_CAP_MIB: usize = 21_504;
pub const GLM53_SYS_RAM_HARD_CAP_MIB: usize = 145 * 1024;
pub const GLM53_ZONE_A_CAP_MIB: usize = 127 * 1024;
pub const GLM53_DEFAULT_CUDA_OVERHEAD_MIB: usize = 1024;

pub const GLM53_FLASH_IQ3S_OPTANE_MAX_MB_S: u32 = 4_000;
pub const GLM53_FLASH_IQ4XS_OPTANE_MAX_MB_S: u32 = 6_000;
pub const GLM53_744B_IQ2XXS_OPTANE_MAX_MB_S: u32 = 11_500;
pub const GLM53_744B_EXLR8_UP1_OPTANE_4WAY_MAX_MB_S: u32 = 11_500;
pub const GLM53_744B_EXLR8_UP1_OPTANE_MAX_MB_S: u32 = 13_800;
pub const GLM53_744B_EXLR8_BIT332_OPTANE_MAX_MB_S: u32 = 11_500;
pub const GLM53_744B_EXLR8_HXH_OPTANE_MAX_MB_S: u32 = 11_500;
pub const GLM53_744B_EXL3_MIXEDK_OPTANE_MAX_MB_S: u32 = 8_000;

pub const GLM53_DEFAULT_RMS_EPS: f32 = 1e-5;
pub const GLM53_DEFAULT_LN_EPS: f32 = 1e-6;
pub const GLM53_DEFAULT_ROUTED_SCALE: f32 = 2.5;
pub const GLM53_FLASH_SWIGLU_LIMIT: f32 = 10.0;
pub const GLM53_FLASH_KDA_GATE_LOWER_BOUND: f32 = -5.0;
pub const GLM53_FLASH_HC_MULT: usize = 4;
pub const GLM53_FLASH_HC_SINKHORN_ITERS: usize = 20;
pub const GLM53_FLASH_HC_EPS: f32 = 1e-6;
pub const GLM53_744B_ROPE_THETA: f32 = 8_000_000.0;

#[inline]
pub const fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v.saturating_add(align - rem)
    }
}

#[inline]
pub const fn align_2mib(v: usize) -> usize {
    align_up(v, GLM53_CUDA_SLAB_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53Arch {
    Glm5Next,
    GlmDsa,
}

impl Glm53Arch {
    pub fn from_gguf_arch(s: &str) -> io::Result<Self> {
        match s {
            "glm5-next" | "glm5next" => Ok(Self::Glm5Next),
            "glm-dsa" => Ok(Self::GlmDsa),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected general.architecture in [glm5-next, glm5next, glm-dsa], got {other}"),
            )),
        }
    }

    #[inline]
    pub const fn kv_prefix(self) -> &'static str {
        match self {
            Self::Glm5Next => "glm5-next",
            Self::GlmDsa => "glm-dsa",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53WeightFormat {
    Gguf,
    Exlr8,
    Exl3Safetensors,
}

impl Glm53WeightFormat {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Exlr8 => "exlr8",
            Self::Exl3Safetensors => "exl3-safetensors",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "gguf" => Ok(Self::Gguf),
            "exlr8" => Ok(Self::Exlr8),
            "exl3" | "exl3-safetensors" | "safetensors" => Ok(Self::Exl3Safetensors),
            other => Err(format!("invalid GLM-5.3 weight format {other:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53Track {
    FlashIq3S,
    FlashIq4Xs,
    Full744bIq2Xxs,
    Full744bExlr8Up1,
    Full744bExlr8Bit332,
    Full744bExlr8Hxh,
    Full744bExl3MixedK,
}

impl Glm53Track {
    #[inline]
    pub const fn arch(self) -> Glm53Arch {
        match self {
            Self::FlashIq3S | Self::FlashIq4Xs => Glm53Arch::Glm5Next,
            Self::Full744bIq2Xxs
            | Self::Full744bExlr8Up1
            | Self::Full744bExlr8Bit332
            | Self::Full744bExlr8Hxh
            | Self::Full744bExl3MixedK => Glm53Arch::GlmDsa,
        }
    }

    #[inline]
    pub const fn weight_format(self) -> Glm53WeightFormat {
        match self {
            Self::FlashIq3S | Self::FlashIq4Xs | Self::Full744bIq2Xxs => Glm53WeightFormat::Gguf,
            Self::Full744bExlr8Up1 | Self::Full744bExlr8Bit332 | Self::Full744bExlr8Hxh => {
                Glm53WeightFormat::Exlr8
            }
            Self::Full744bExl3MixedK => Glm53WeightFormat::Exl3Safetensors,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FlashIq3S => "glm53-flash-iq3s",
            Self::FlashIq4Xs => "glm53-flash-iq4xs",
            Self::Full744bIq2Xxs => "glm53-iq2xxs",
            Self::Full744bExlr8Up1 => "glm53-exlr8-up1",
            Self::Full744bExlr8Bit332 => "glm53-exlr8-bit332",
            Self::Full744bExlr8Hxh => "glm53-exlr8-hxh",
            Self::Full744bExl3MixedK => "glm53-exl3-mixedk",
        }
    }

    #[inline]
    pub const fn max_optane_read_mb_s(self) -> u32 {
        match self {
            Self::FlashIq3S => GLM53_FLASH_IQ3S_OPTANE_MAX_MB_S,
            Self::FlashIq4Xs => GLM53_FLASH_IQ4XS_OPTANE_MAX_MB_S,
            Self::Full744bIq2Xxs => GLM53_744B_IQ2XXS_OPTANE_MAX_MB_S,
            Self::Full744bExlr8Up1 => GLM53_744B_EXLR8_UP1_OPTANE_MAX_MB_S,
            Self::Full744bExlr8Bit332 => GLM53_744B_EXLR8_BIT332_OPTANE_MAX_MB_S,
            Self::Full744bExlr8Hxh => GLM53_744B_EXLR8_HXH_OPTANE_MAX_MB_S,
            Self::Full744bExl3MixedK => GLM53_744B_EXL3_MIXEDK_OPTANE_MAX_MB_S,
        }
    }

    #[inline]
    pub const fn max_optane_read_mb_s_for_dimms(self, five_dimm: bool) -> u32 {
        match self {
            Self::Full744bExlr8Up1 => {
                if five_dimm {
                    GLM53_744B_EXLR8_UP1_OPTANE_MAX_MB_S
                } else {
                    GLM53_744B_EXLR8_UP1_OPTANE_4WAY_MAX_MB_S
                }
            }
            _ => self.max_optane_read_mb_s(),
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "glm53-flash-iq3s" | "flash-iq3s" => Ok(Self::FlashIq3S),
            "glm53-flash-iq4xs" | "flash-iq4xs" => Ok(Self::FlashIq4Xs),
            "glm53-iq2xxs" | "744b-iq2xxs" => Ok(Self::Full744bIq2Xxs),
            "glm53-exlr8-up1" | "744b-exlr8-up1" | "exlr8-up1" => Ok(Self::Full744bExlr8Up1),
            "glm53-exlr8-bit332" | "744b-exlr8-bit332" | "exlr8-bit332" | "glm53-exlr8-bit340" => {
                Ok(Self::Full744bExlr8Bit332)
            }
            "glm53-exlr8-hxh" | "744b-exlr8-hxh" | "exlr8-hxh" => Ok(Self::Full744bExlr8Hxh),
            "glm53-exl3-mixedk" | "744b-exl3-mixedk" | "exl3-mixedk" => {
                Ok(Self::Full744bExl3MixedK)
            }
            other => Err(format!("invalid GLM-5.3 track {other:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerAttnKind {
    Kda,
    DsaNoPeMlaKpool,
    DsaRopeMlaFull,
    DsaRopeMlaShared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53MlpKind {
    Dense,
    SparseMoE,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53KvQuant {
    F16,
    Q8_0,
}

impl Glm53KvQuant {
    #[inline]
    pub const fn bytes_per_elem_num_den(self) -> (usize, usize) {
        match self {
            Self::F16 => (2, 1),
            Self::Q8_0 => (34, 32),
        }
    }

    #[inline]
    pub fn row_bytes(self, dim: usize) -> usize {
        let (num, den) = self.bytes_per_elem_num_den();
        align_up(dim, den) / den * num
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "q8" | "q8_0" | "int8" => Ok(Self::Q8_0),
            other => Err(format!("invalid TI_GLM53_KV_QUANT value {other:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Glm53Config {
    pub arch: Glm53Arch,
    pub n_layer: usize,
    pub n_layer_nextn: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_head: usize,
    pub n_head_kv_per_layer: Vec<usize>,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub rope_freq_base: f32,
    pub kda_head_dim: usize,
    pub ssm_conv_kernel: usize,
    pub kda_gate_lower_bound: f32,
    pub indexer_n_head: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool: usize,
    pub indexer_kpool_select_tail: bool,
    pub indexer_is_full: Vec<bool>,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub first_k_dense_replace: usize,
    pub dense_intermediate_size: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub tokenizer_pre: String,
}

fn req<'a>(m: &'a GgufModel, k: &str) -> io::Result<&'a GgufValue> {
    m.meta(k).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing GGUF KV {k}"))
    })
}

fn meta_any<'a>(m: &'a GgufModel, arch_raw: &str, canonical: &str, suffix: &str) -> Option<&'a GgufValue> {
    let k1 = format!("{arch_raw}.{suffix}");
    if let Some(v) = m.meta(&k1) {
        return Some(v);
    }
    if arch_raw != canonical {
        let k2 = format!("{canonical}.{suffix}");
        return m.meta(&k2);
    }
    None
}

fn req_usize_any(m: &GgufModel, arch_raw: &str, canonical: &str, suffix: &str) -> io::Result<usize> {
    meta_any(m, arch_raw, canonical, suffix)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("missing or invalid int KV {arch_raw}.{suffix}"),
            )
        })
}

fn opt_usize_any(m: &GgufModel, arch_raw: &str, canonical: &str, suffix: &str, default: usize) -> usize {
    meta_any(m, arch_raw, canonical, suffix)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default)
}

fn opt_f32_any(m: &GgufModel, arch_raw: &str, canonical: &str, suffix: &str, default: f32) -> f32 {
    meta_any(m, arch_raw, canonical, suffix)
        .and_then(|v| v.as_f32())
        .unwrap_or(default)
}

fn opt_bool_any(m: &GgufModel, arch_raw: &str, canonical: &str, suffix: &str, default: bool) -> bool {
    meta_any(m, arch_raw, canonical, suffix)
        .and_then(|v| v.as_bool())
        .unwrap_or(default)
}

fn val_usize_vec(v: &GgufValue) -> Option<Vec<usize>> {
    match v {
        GgufValue::U32(x) => Some(vec![*x as usize]),
        GgufValue::U64(x) => Some(vec![*x as usize]),
        GgufValue::I32(x) if *x >= 0 => Some(vec![*x as usize]),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as usize).collect()),
        GgufValue::Array(GgufArray::U64(a)) => Some(a.iter().map(|&x| x as usize).collect()),
        GgufValue::Array(GgufArray::I32(a)) => {
            if a.iter().all(|&x| x >= 0) {
                Some(a.iter().map(|&x| x as usize).collect())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn val_bool_vec(v: &GgufValue) -> Option<Vec<bool>> {
    match v {
        GgufValue::Bool(b) => Some(vec![*b]),
        GgufValue::Array(GgufArray::Bool(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U8(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        _ => None,
    }
}

fn val_f32_vec(v: &GgufValue) -> Option<Vec<f32>> {
    match v {
        GgufValue::F32(x) => Some(vec![*x]),
        GgufValue::F64(x) => Some(vec![*x as f32]),
        GgufValue::Array(GgufArray::F32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::F64(a)) => Some(a.iter().map(|&x| x as f32).collect()),
        _ => None,
    }
}

pub fn glm53_flash_kda_mask(n_layer: usize) -> Vec<bool> {
    (0..n_layer).map(|il| (il % 4) != 3).collect()
}

pub fn glm53_744b_full_indexer_mask(n_layer: usize) -> Vec<bool> {
    (0..n_layer)
        .map(|il| il < 3 || (il >= 6 && (il - 6) % 4 == 0))
        .collect()
}

impl Glm53Config {
    pub fn official_flash() -> Self {
        let n_layer = 45usize;
        let n_layer_nextn = 1usize;
        let block_count = n_layer + n_layer_nextn;
        let mut n_head_kv_per_layer: Vec<usize> = glm53_flash_kda_mask(n_layer)
            .into_iter()
            .map(|is_kda| if is_kda { 0 } else { 1 })
            .collect();
        n_head_kv_per_layer.resize(block_count, 1);

        Self {
            arch: Glm53Arch::Glm5Next,
            n_layer,
            n_layer_nextn,
            n_embd: 4096,
            vocab_size: 154_880,
            context_length: 1_048_576,
            n_head: 64,
            n_head_kv_per_layer,
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_nope_head_dim: 256,
            qk_rope_head_dim: 0,
            v_head_dim: 256,
            rms_eps: GLM53_DEFAULT_RMS_EPS,
            ln_eps: GLM53_DEFAULT_LN_EPS,
            rope_freq_base: 0.0,
            kda_head_dim: 128,
            ssm_conv_kernel: 4,
            kda_gate_lower_bound: GLM53_FLASH_KDA_GATE_LOWER_BOUND,
            indexer_n_head: 32,
            indexer_head_dim: 128,
            indexer_top_k: 2048,
            indexer_kpool: 4,
            indexer_kpool_select_tail: true,
            indexer_is_full: vec![true; n_layer],
            hc_mult: GLM53_FLASH_HC_MULT,
            hc_sinkhorn_iters: GLM53_FLASH_HC_SINKHORN_ITERS,
            hc_eps: GLM53_FLASH_HC_EPS,
            first_k_dense_replace: 3,
            dense_intermediate_size: 12_288,
            n_expert: 288,
            n_expert_used: 8,
            n_expert_shared: 1,
            n_ff_exp: 2048,
            routed_scaling_factor: GLM53_DEFAULT_ROUTED_SCALE,
            norm_topk_prob: true,
            swiglu_clamp_exp: vec![GLM53_FLASH_SWIGLU_LIMIT; block_count],
            swiglu_clamp_shexp: vec![GLM53_FLASH_SWIGLU_LIMIT; block_count],
            tokenizer_pre: "glm4".to_string(),
        }
    }

    pub fn official_744b() -> Self {
        let n_layer = 78usize;
        let n_layer_nextn = 1usize;
        let block_count = n_layer + n_layer_nextn;
        Self {
            arch: Glm53Arch::GlmDsa,
            n_layer,
            n_layer_nextn,
            n_embd: 6144,
            vocab_size: 154_880,
            context_length: 1_048_576,
            n_head: 64,
            n_head_kv_per_layer: vec![1; block_count],
            q_lora_rank: 2048,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            rms_eps: GLM53_DEFAULT_RMS_EPS,
            ln_eps: GLM53_DEFAULT_LN_EPS,
            rope_freq_base: GLM53_744B_ROPE_THETA,
            kda_head_dim: 0,
            ssm_conv_kernel: 0,
            kda_gate_lower_bound: f32::NEG_INFINITY,
            indexer_n_head: 32,
            indexer_head_dim: 128,
            indexer_top_k: 2048,
            indexer_kpool: 1,
            indexer_kpool_select_tail: false,
            indexer_is_full: glm53_744b_full_indexer_mask(n_layer),
            hc_mult: 0,
            hc_sinkhorn_iters: 0,
            hc_eps: 0.0,
            first_k_dense_replace: 3,
            dense_intermediate_size: 12_288,
            n_expert: 256,
            n_expert_used: 8,
            n_expert_shared: 1,
            n_ff_exp: 2048,
            routed_scaling_factor: GLM53_DEFAULT_ROUTED_SCALE,
            norm_topk_prob: true,
            swiglu_clamp_exp: vec![0.0; block_count],
            swiglu_clamp_shexp: vec![0.0; block_count],
            tokenizer_pre: "glm4".to_string(),
        }
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.n_layer + self.n_layer_nextn
    }

    #[inline]
    pub fn has_mhc(&self) -> bool {
        self.arch == Glm53Arch::Glm5Next && self.hc_mult > 1
    }

    #[inline]
    pub fn has_mtp(&self) -> bool {
        self.n_layer_nextn > 0
    }

    #[inline]
    pub fn kda_inner_dim(&self) -> usize {
        self.n_head * self.kda_head_dim
    }

    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hc_mult * self.n_embd
    }

    #[inline]
    pub fn hc_mix_dim(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }

    #[inline]
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    #[inline]
    pub fn kv_cache_head_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    #[inline]
    pub fn is_kda(&self, il: usize) -> bool {
        self.arch == Glm53Arch::Glm5Next
            && il < self.n_layer
            && self.n_head_kv_per_layer.get(il).copied().unwrap_or(1) == 0
    }

    #[inline]
    pub fn is_indexer_full(&self, il: usize) -> bool {
        if il >= self.n_layer {
            return true;
        }
        self.indexer_is_full.get(il).copied().unwrap_or(true)
    }

    #[inline]
    pub fn attn_kind(&self, il: usize) -> LayerAttnKind {
        match self.arch {
            Glm53Arch::Glm5Next => {
                if self.is_kda(il) {
                    LayerAttnKind::Kda
                } else {
                    LayerAttnKind::DsaNoPeMlaKpool
                }
            }
            Glm53Arch::GlmDsa => {
                if self.is_indexer_full(il) {
                    LayerAttnKind::DsaRopeMlaFull
                } else {
                    LayerAttnKind::DsaRopeMlaShared
                }
            }
        }
    }

    #[inline]
    pub fn mlp_kind(&self, il: usize) -> Glm53MlpKind {
        if il < self.first_k_dense_replace {
            Glm53MlpKind::Dense
        } else {
            Glm53MlpKind::SparseMoE
        }
    }

    #[inline]
    pub fn is_dense_layer(&self, il: usize) -> bool {
        il < self.first_k_dense_replace
    }

    #[inline]
    pub fn n_kda_layers(&self) -> usize {
        (0..self.n_layer).filter(|&il| self.is_kda(il)).count()
    }

    #[inline]
    pub fn n_dsa_layers(&self) -> usize {
        self.n_layer.saturating_sub(self.n_kda_layers())
    }

    #[inline]
    pub fn n_full_indexer_layers(&self) -> usize {
        (0..self.n_layer)
            .filter(|&il| !self.is_kda(il) && self.is_indexer_full(il))
            .count()
    }

    #[inline]
    pub fn n_shared_indexer_layers(&self) -> usize {
        (0..self.n_layer)
            .filter(|&il| !self.is_kda(il) && !self.is_indexer_full(il))
            .count()
    }

    #[inline]
    pub fn n_moe_layers(&self) -> usize {
        self.n_layer.saturating_sub(self.first_k_dense_replace)
    }

    #[inline]
    pub fn swiglu_clamp_exp_at(&self, il: usize) -> f32 {
        self.swiglu_clamp_exp.get(il).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn swiglu_clamp_shexp_at(&self, il: usize) -> f32 {
        self.swiglu_clamp_shexp.get(il).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn swiglu_clamp_dense_at(&self, il: usize) -> f32 {
        self.swiglu_clamp_shexp_at(il)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_layer == 0 {
            return Err("glm53 n_layer must be > 0".to_string());
        }
        if self.n_layer_nextn > 1 {
            return Err(format!(
                "glm53 supports n_layer_nextn in 0..=1, got {}",
                self.n_layer_nextn
            ));
        }
        if self.n_embd == 0 || self.vocab_size == 0 || self.context_length == 0 || self.n_head == 0 {
            return Err(format!(
                "invalid glm53 core dims: embd={} vocab={} ctx={} n_head={}",
                self.n_embd, self.vocab_size, self.context_length, self.n_head
            ));
        }
        if self.n_head_kv_per_layer.len() != self.block_count() {
            return Err(format!(
                "glm53 n_head_kv_per_layer len {} != block_count {}",
                self.n_head_kv_per_layer.len(),
                self.block_count()
            ));
        }
        if self.q_lora_rank == 0
            || self.kv_lora_rank == 0
            || self.qk_nope_head_dim == 0
            || self.v_head_dim == 0
        {
            return Err("invalid glm53 MLA dims".to_string());
        }
        if self.indexer_n_head == 0 || self.indexer_head_dim == 0 || self.indexer_top_k == 0 {
            return Err("invalid glm53 indexer dims".to_string());
        }
        if self.indexer_is_full.len() != self.n_layer {
            return Err(format!(
                "glm53 indexer_is_full len {} != n_layer {}",
                self.indexer_is_full.len(),
                self.n_layer
            ));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(format!("invalid glm53 rms_eps {}", self.rms_eps));
        }
        if !self.ln_eps.is_finite() || self.ln_eps <= 0.0 {
            return Err(format!("invalid glm53 ln_eps {}", self.ln_eps));
        }
        if self.first_k_dense_replace > self.n_layer {
            return Err(format!(
                "first_k_dense_replace {} > n_layer {}",
                self.first_k_dense_replace, self.n_layer
            ));
        }
        if self.first_k_dense_replace > 0 && self.dense_intermediate_size == 0 {
            return Err("dense_intermediate_size must be > 0".to_string());
        }
        if self.first_k_dense_replace < self.block_count() {
            if self.n_expert == 0
                || self.n_expert_used == 0
                || self.n_expert_used > self.n_expert
                || self.n_expert_shared == 0
                || self.n_ff_exp == 0
            {
                return Err("invalid glm53 MoE dims".to_string());
            }
        }
        if !self.routed_scaling_factor.is_finite() || self.routed_scaling_factor <= 0.0 {
            return Err(format!(
                "invalid routed_scaling_factor {}",
                self.routed_scaling_factor
            ));
        }
        if self.swiglu_clamp_exp.len() != self.block_count()
            || self.swiglu_clamp_shexp.len() != self.block_count()
        {
            return Err("swiglu clamp arrays must match block_count".to_string());
        }

        match self.arch {
            Glm53Arch::Glm5Next => {
                if self.qk_rope_head_dim != 0 {
                    return Err(format!(
                        "glm5-next requires nope-only MLA (qk_rope_head_dim=0), got {}",
                        self.qk_rope_head_dim
                    ));
                }
                if self.kda_head_dim == 0 || self.ssm_conv_kernel < 2 {
                    return Err(format!(
                        "invalid glm5-next KDA dims: head_dim={} conv_kernel={}",
                        self.kda_head_dim, self.ssm_conv_kernel
                    ));
                }
                if self.indexer_kpool <= 1 || self.indexer_top_k % self.indexer_kpool != 0 {
                    return Err(format!(
                        "glm5-next requires indexer_kpool > 1 dividing indexer_top_k (kpool={} topk={})",
                        self.indexer_kpool, self.indexer_top_k
                    ));
                }
                if self.hc_mult != GLM53_FLASH_HC_MULT || self.hc_sinkhorn_iters == 0 || self.hc_eps <= 0.0 {
                    return Err(format!(
                        "glm5-next requires mHC hc_mult=4, sinkhorn_iters>0, hc_eps>0 (got mult={} iters={} eps={})",
                        self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps
                    ));
                }
            }
            Glm53Arch::GlmDsa => {
                if self.qk_rope_head_dim == 0
                    || self.qk_rope_head_dim % 2 != 0
                    || self.qk_rope_head_dim > self.indexer_head_dim
                {
                    return Err(format!(
                        "invalid glm-dsa qk_rope_head_dim {}",
                        self.qk_rope_head_dim
                    ));
                }
                if !self.rope_freq_base.is_finite() || self.rope_freq_base <= 0.0 {
                    return Err(format!(
                        "invalid glm-dsa rope_freq_base {}",
                        self.rope_freq_base
                    ));
                }
                if self.hc_mult != 0 || self.kda_head_dim != 0 || self.ssm_conv_kernel != 0 {
                    return Err("glm-dsa must have zero KDA and zero mHC".to_string());
                }
                let mut seen_full = false;
                for il in 0..self.n_layer {
                    if self.is_indexer_full(il) {
                        seen_full = true;
                    } else if !seen_full {
                        return Err(format!(
                            "glm-dsa shared indexer at layer {il} precedes any full indexer layer"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let arch_raw = req(m, "general.architecture")?
            .as_str()
            .unwrap_or_default()
            .to_string();
        let arch = Glm53Arch::from_gguf_arch(&arch_raw)?;
        let canon = arch.kv_prefix();

        let block_count = req_usize_any(m, &arch_raw, canon, "block_count")?;
        let n_layer_nextn = opt_usize_any(m, &arch_raw, canon, "nextn_predict_layers", 0);
        if block_count <= n_layer_nextn {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("block_count {block_count} <= nextn_predict_layers {n_layer_nextn}"),
            ));
        }
        let n_layer = block_count - n_layer_nextn;
        let n_embd = req_usize_any(m, &arch_raw, canon, "embedding_length")?;
        let context_length = req_usize_any(m, &arch_raw, canon, "context_length")?;
        let n_head = req_usize_any(m, &arch_raw, canon, "attention.head_count")?;

        let vocab_size = opt_usize_any(
            m,
            &arch_raw,
            canon,
            "vocab_size",
            m.tensor_info("token_embd.weight")
                .and_then(|t| t.dims.get(1).copied())
                .map(|v| v as usize)
                .unwrap_or(154_880),
        );

        let n_head_kv_per_layer = if let Some(v) =
            meta_any(m, &arch_raw, canon, "attention.head_count_kv").and_then(val_usize_vec)
        {
            if v.len() == 1 {
                vec![v[0]; block_count]
            } else if v.len() >= block_count {
                v[..block_count].to_vec()
            } else {
                let mut padded = v;
                padded.resize(block_count, 1);
                padded
            }
        } else if arch == Glm53Arch::Glm5Next {
            let mut v: Vec<usize> = glm53_flash_kda_mask(n_layer)
                .into_iter()
                .map(|k| if k { 0 } else { 1 })
                .collect();
            v.resize(block_count, 1);
            v
        } else {
            vec![1; block_count]
        };

        let q_lora_rank = req_usize_any(m, &arch_raw, canon, "attention.q_lora_rank")?;
        let kv_lora_rank = req_usize_any(m, &arch_raw, canon, "attention.kv_lora_rank")?;
        let qk_rope_head_dim = opt_usize_any(
            m,
            &arch_raw,
            canon,
            "rope.dimension_count",
            if arch == Glm53Arch::Glm5Next { 0 } else { 64 },
        );
        let key_len_mla = meta_any(m, &arch_raw, canon, "attention.key_length_mla")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let key_len_total = meta_any(m, &arch_raw, canon, "attention.key_length")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let mut kb_nope: Option<usize> = None;
        let mut qb_nope: Option<usize> = None;
        for il in 0..block_count {
            if kb_nope.is_none() {
                if let Some(t) = m.tensor_info(&format!("blk.{il}.attn_k_b.weight")) {
                    if t.dims.len() >= 2 {
                        let d0 = t.dims[0] as usize;
                        let d1 = t.dims[1] as usize;
                        if d1 == kv_lora_rank && d0 > 0 {
                            kb_nope = Some(d0);
                        } else if d0 == kv_lora_rank && d1 > 0 {
                            kb_nope = Some(d1);
                        } else if d0 > 0 {
                            kb_nope = Some(d0);
                        }
                    }
                }
            }
            if qb_nope.is_none() {
                if let Some(t) = m.tensor_info(&format!("blk.{il}.attn_q_b.weight")) {
                    if t.dims.len() >= 2 && n_head > 0 {
                        let d1 = t.dims[1] as usize;
                        if d1 % n_head == 0 {
                            let qk_hd = d1 / n_head;
                            if qk_hd > qk_rope_head_dim {
                                qb_nope = Some(qk_hd - qk_rope_head_dim);
                            }
                        }
                    }
                }
            }
            if kb_nope.is_some() && qb_nope.is_some() {
                break;
            }
        }
        let tensor_nope = match (kb_nope, qb_nope) {
            (Some(kb), Some(qb)) => {
                if kb != qb {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "inconsistent MLA tensor shapes: attn_k_b nope={kb} != attn_q_b nope={qb}"
                        ),
                    ));
                }
                Some(kb)
            }
            (Some(kb), None) => Some(kb),
            (None, Some(qb)) => Some(qb),
            (None, None) => None,
        };

        let qk_nope_head_dim = if let Some(tn) = tensor_nope {
            if let Some(kl) = key_len_mla {
                if kl != tn && kl != tn.saturating_add(qk_rope_head_dim) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "attention.key_length_mla {kl} mismatches tensor qk_nope_head_dim {tn} (rope={qk_rope_head_dim})"
                        ),
                    ));
                }
            }
            tn
        } else if let Some(kl) = key_len_mla {
            if let Some(kt) = key_len_total {
                if kt == kl.saturating_add(qk_rope_head_dim) {
                    kl
                } else if kl == kt && kl > qk_rope_head_dim {
                    kl - qk_rope_head_dim
                } else {
                    kl
                }
            } else {
                kl
            }
        } else if let Some(kt) = key_len_total {
            if kt <= qk_rope_head_dim {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "attention.key_length {kt} <= rope.dimension_count {qk_rope_head_dim}"
                    ),
                ));
            }
            kt - qk_rope_head_dim
        } else if arch == Glm53Arch::Glm5Next {
            256
        } else {
            192
        };
        let v_head_dim = opt_usize_any(m, &arch_raw, canon, "attention.value_length_mla", 256);

        let rms_eps = opt_f32_any(
            m,
            &arch_raw,
            canon,
            "attention.layer_norm_rms_epsilon",
            GLM53_DEFAULT_RMS_EPS,
        );
        let ln_eps = opt_f32_any(
            m,
            &arch_raw,
            canon,
            "attention.layer_norm_epsilon",
            GLM53_DEFAULT_LN_EPS,
        );
        let rope_freq_base = opt_f32_any(
            m,
            &arch_raw,
            canon,
            "rope.freq_base",
            if arch == Glm53Arch::GlmDsa {
                GLM53_744B_ROPE_THETA
            } else {
                0.0
            },
        );

        let (kda_head_dim, ssm_conv_kernel, kda_gate_lower_bound) = match arch {
            Glm53Arch::Glm5Next => (
                opt_usize_any(m, &arch_raw, canon, "kda.head_dim", 128),
                opt_usize_any(m, &arch_raw, canon, "ssm.conv_kernel", 4),
                opt_f32_any(
                    m,
                    &arch_raw,
                    canon,
                    "kda.gate_lower_bound",
                    GLM53_FLASH_KDA_GATE_LOWER_BOUND,
                ),
            ),
            Glm53Arch::GlmDsa => (0, 0, f32::NEG_INFINITY),
        };

        let indexer_n_head = opt_usize_any(m, &arch_raw, canon, "attention.indexer.head_count", 32);
        let indexer_head_dim = opt_usize_any(m, &arch_raw, canon, "attention.indexer.key_length", 128);
        let indexer_top_k = opt_usize_any(m, &arch_raw, canon, "attention.indexer.top_k", 2048);
        let (indexer_kpool, indexer_kpool_select_tail) = match arch {
            Glm53Arch::Glm5Next => (
                opt_usize_any(m, &arch_raw, canon, "attention.indexer.kpool", 4),
                opt_bool_any(m, &arch_raw, canon, "attention.indexer.kpool_select_tail", true),
            ),
            Glm53Arch::GlmDsa => (1, false),
        };

        let indexer_is_full = if let Some(v) =
            meta_any(m, &arch_raw, canon, "attention.indexer.types").and_then(val_bool_vec)
        {
            if v.len() == 1 {
                vec![v[0]; n_layer]
            } else if v.len() >= n_layer {
                v[..n_layer].to_vec()
            } else {
                let mut padded = v;
                padded.resize(n_layer, true);
                padded
            }
        } else if arch == Glm53Arch::GlmDsa && context_length >= 1_048_576 {
            glm53_744b_full_indexer_mask(n_layer)
        } else {
            vec![true; n_layer]
        };

        let (hc_mult, hc_sinkhorn_iters, hc_eps) = match arch {
            Glm53Arch::Glm5Next => (
                opt_usize_any(m, &arch_raw, canon, "hyper_connection.count", GLM53_FLASH_HC_MULT),
                opt_usize_any(
                    m,
                    &arch_raw,
                    canon,
                    "hyper_connection.sinkhorn_iterations",
                    GLM53_FLASH_HC_SINKHORN_ITERS,
                ),
                opt_f32_any(m, &arch_raw, canon, "hyper_connection.epsilon", GLM53_FLASH_HC_EPS),
            ),
            Glm53Arch::GlmDsa => (0, 0, 0.0),
        };

        let first_k_dense_replace = opt_usize_any(m, &arch_raw, canon, "leading_dense_block_count", 3);
        let dense_intermediate_size = opt_usize_any(m, &arch_raw, canon, "feed_forward_length", 12_288);
        let n_expert = opt_usize_any(
            m,
            &arch_raw,
            canon,
            "expert_count",
            if arch == Glm53Arch::Glm5Next { 288 } else { 256 },
        );
        let n_expert_used = opt_usize_any(m, &arch_raw, canon, "expert_used_count", 8);
        let n_expert_shared = opt_usize_any(m, &arch_raw, canon, "expert_shared_count", 1);
        let n_ff_exp = if let Some(v) =
            meta_any(m, &arch_raw, canon, "expert_feed_forward_length").and_then(val_usize_vec)
        {
            v.first().copied().unwrap_or(2048)
        } else {
            2048
        };
        let routed_scaling_factor = opt_f32_any(
            m,
            &arch_raw,
            canon,
            "expert_weights_scale",
            GLM53_DEFAULT_ROUTED_SCALE,
        );
        let norm_topk_prob = opt_bool_any(m, &arch_raw, canon, "expert_weights_norm", true);

        let default_clamp = if arch == Glm53Arch::Glm5Next {
            GLM53_FLASH_SWIGLU_LIMIT
        } else {
            0.0
        };
        let swiglu_clamp_exp = if let Some(v) =
            meta_any(m, &arch_raw, canon, "swiglu_clamp_exp").and_then(val_f32_vec)
        {
            if v.len() == 1 {
                vec![v[0]; block_count]
            } else {
                let mut out = v;
                out.resize(block_count, default_clamp);
                out
            }
        } else {
            vec![default_clamp; block_count]
        };
        let swiglu_clamp_shexp = if let Some(v) =
            meta_any(m, &arch_raw, canon, "swiglu_clamp_shexp").and_then(val_f32_vec)
        {
            if v.len() == 1 {
                vec![v[0]; block_count]
            } else {
                let mut out = v;
                out.resize(block_count, default_clamp);
                out
            }
        } else {
            swiglu_clamp_exp.clone()
        };

        let tokenizer_pre = m
            .meta("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("glm4")
            .to_string();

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
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            tokenizer_pre,
        };
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(cfg)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53TensorSpec {
    pub name: String,
    pub ty: GgmlType,
    pub nbytes: usize,
    pub dims: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53LayerMhcTensors {
    pub hc_attn_fn: Glm53TensorSpec,
    pub hc_attn_base: Glm53TensorSpec,
    pub hc_attn_scale: Glm53TensorSpec,
    pub hc_ffn_fn: Glm53TensorSpec,
    pub hc_ffn_base: Glm53TensorSpec,
    pub hc_ffn_scale: Glm53TensorSpec,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53IndexerTensors {
    pub k_norm_weight: Glm53TensorSpec,
    pub k_norm_bias: Glm53TensorSpec,
    pub proj: Glm53TensorSpec,
    pub attn_k: Glm53TensorSpec,
    pub attn_q_b: Glm53TensorSpec,
    pub kpool_gate: Option<Glm53TensorSpec>,
    pub kpool_ape: Option<Glm53TensorSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Glm53LayerAttnTensors {
    Kda {
        attn_q: Glm53TensorSpec,
        attn_k: Glm53TensorSpec,
        attn_v: Glm53TensorSpec,
        attn_output: Glm53TensorSpec,
        ssm_conv1d_q: Glm53TensorSpec,
        ssm_conv1d_k: Glm53TensorSpec,
        ssm_conv1d_v: Glm53TensorSpec,
        ssm_f_a: Glm53TensorSpec,
        ssm_f_b: Glm53TensorSpec,
        ssm_beta: Glm53TensorSpec,
        ssm_a: Glm53TensorSpec,
        ssm_dt_bias: Glm53TensorSpec,
        ssm_g_a: Glm53TensorSpec,
        ssm_g_b: Glm53TensorSpec,
        ssm_norm: Glm53TensorSpec,
    },
    DsaMla {
        attn_q_a: Glm53TensorSpec,
        attn_q_a_norm: Glm53TensorSpec,
        attn_q_b: Glm53TensorSpec,
        attn_kv_a_mqa: Glm53TensorSpec,
        attn_kv_a_norm: Glm53TensorSpec,
        attn_k_b: Glm53TensorSpec,
        attn_v_b: Glm53TensorSpec,
        attn_output: Glm53TensorSpec,
        indexer: Option<Glm53IndexerTensors>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Glm53LayerMlpTensors {
    Dense {
        ffn_gate: Glm53TensorSpec,
        ffn_up: Glm53TensorSpec,
        ffn_down: Glm53TensorSpec,
    },
    SparseMoE {
        ffn_gate_inp: Glm53TensorSpec,
        ffn_exp_probs_b: Option<Glm53TensorSpec>,
        ffn_gate_exps: Glm53TensorSpec,
        ffn_up_exps: Glm53TensorSpec,
        ffn_down_exps: Glm53TensorSpec,
        ffn_gate_shexp: Glm53TensorSpec,
        ffn_up_shexp: Glm53TensorSpec,
        ffn_down_shexp: Glm53TensorSpec,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53LayerTensors {
    pub layer: usize,
    pub attn_norm: Glm53TensorSpec,
    pub ffn_norm: Glm53TensorSpec,
    pub mhc: Option<Glm53LayerMhcTensors>,
    pub attn: Glm53LayerAttnTensors,
    pub mlp: Glm53LayerMlpTensors,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53MtpTensors {
    pub block_id: usize,
    pub eh_proj: Glm53TensorSpec,
    pub enorm: Glm53TensorSpec,
    pub hnorm: Glm53TensorSpec,
    pub embed_tokens: Option<Glm53TensorSpec>,
    pub shared_head_norm: Option<Glm53TensorSpec>,
    pub shared_head_head: Option<Glm53TensorSpec>,
    pub layer: Glm53LayerTensors,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53TensorMap {
    pub token_embd: Glm53TensorSpec,
    pub output_norm: Glm53TensorSpec,
    pub output: Glm53TensorSpec,
    pub layers: Vec<Glm53LayerTensors>,
    pub mtp: Option<Glm53MtpTensors>,
    pub total_dense_bytes: usize,
    pub total_routed_bytes: usize,
    pub total_mtp_bytes: usize,
}

fn spec_opt(m: &GgufModel, name: &str) -> Option<Glm53TensorSpec> {
    let info = m.tensor_info(name)?;
    Some(Glm53TensorSpec {
        name: name.to_string(),
        ty: info.ggml_type,
        nbytes: info.nbytes,
        dims: info.dims.clone(),
    })
}

fn spec_req(m: &GgufModel, name: &str) -> io::Result<Glm53TensorSpec> {
    spec_opt(m, name).ok_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, format!("missing GGUF tensor {name}"))
    })
}

fn spec_req_any(m: &GgufModel, names: &[&str]) -> io::Result<Glm53TensorSpec> {
    for &name in names {
        if let Some(s) = spec_opt(m, name) {
            return Ok(s);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("missing GGUF tensor (tried {names:?})"),
    ))
}

fn spec_opt_any(m: &GgufModel, names: &[&str]) -> Option<Glm53TensorSpec> {
    for &name in names {
        if let Some(s) = spec_opt(m, name) {
            return Some(s);
        }
    }
    None
}

fn map_layer_tensors(
    m: &GgufModel,
    cfg: &Glm53Config,
    il: usize,
    is_mtp: bool,
) -> io::Result<(Glm53LayerTensors, usize, usize)> {
    let attn_norm = spec_req(m, &format!("blk.{il}.attn_norm.weight"))?;
    let ffn_norm = spec_req(m, &format!("blk.{il}.ffn_norm.weight"))?;
    let mut dense_bytes = attn_norm.nbytes + ffn_norm.nbytes;
    let mut routed_bytes = 0usize;

    let mhc = if !is_mtp && cfg.has_mhc() {
        let hc_attn_fn = spec_req(m, &format!("blk.{il}.hc_attn_fn.weight"))?;
        let hc_attn_base = spec_req(m, &format!("blk.{il}.hc_attn_base.weight"))?;
        let hc_attn_scale = spec_req(m, &format!("blk.{il}.hc_attn_scale.weight"))?;
        let hc_ffn_fn = spec_req(m, &format!("blk.{il}.hc_ffn_fn.weight"))?;
        let hc_ffn_base = spec_req(m, &format!("blk.{il}.hc_ffn_base.weight"))?;
        let hc_ffn_scale = spec_req(m, &format!("blk.{il}.hc_ffn_scale.weight"))?;
        dense_bytes += hc_attn_fn.nbytes
            + hc_attn_base.nbytes
            + hc_attn_scale.nbytes
            + hc_ffn_fn.nbytes
            + hc_ffn_base.nbytes
            + hc_ffn_scale.nbytes;
        Some(Glm53LayerMhcTensors {
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
        })
    } else {
        None
    };

    let attn = if !is_mtp && cfg.is_kda(il) {
        let attn_q = spec_req(m, &format!("blk.{il}.attn_q.weight"))?;
        let attn_k = spec_req(m, &format!("blk.{il}.attn_k.weight"))?;
        let attn_v = spec_req(m, &format!("blk.{il}.attn_v.weight"))?;
        let attn_output = spec_req(m, &format!("blk.{il}.attn_output.weight"))?;
        let ssm_conv1d_q = spec_req(m, &format!("blk.{il}.ssm_conv1d_q.weight"))?;
        let ssm_conv1d_k = spec_req(m, &format!("blk.{il}.ssm_conv1d_k.weight"))?;
        let ssm_conv1d_v = spec_req(m, &format!("blk.{il}.ssm_conv1d_v.weight"))?;
        let ssm_f_a = spec_req(m, &format!("blk.{il}.ssm_f_a.weight"))?;
        let ssm_f_b = spec_req(m, &format!("blk.{il}.ssm_f_b.weight"))?;
        let ssm_beta = spec_req(m, &format!("blk.{il}.ssm_beta.weight"))?;
        let ssm_a = spec_req_any(
            m,
            &[&format!("blk.{il}.ssm_a"), &format!("blk.{il}.ssm_a.weight")],
        )?;
        let ssm_dt_bias = spec_req_any(
            m,
            &[
                &format!("blk.{il}.ssm_dt.bias"),
                &format!("blk.{il}.ssm_dt_b.bias"),
            ],
        )?;
        let ssm_g_a = spec_req(m, &format!("blk.{il}.ssm_g_a.weight"))?;
        let ssm_g_b = spec_req(m, &format!("blk.{il}.ssm_g_b.weight"))?;
        let ssm_norm = spec_req(m, &format!("blk.{il}.ssm_norm.weight"))?;
        dense_bytes += attn_q.nbytes
            + attn_k.nbytes
            + attn_v.nbytes
            + attn_output.nbytes
            + ssm_conv1d_q.nbytes
            + ssm_conv1d_k.nbytes
            + ssm_conv1d_v.nbytes
            + ssm_f_a.nbytes
            + ssm_f_b.nbytes
            + ssm_beta.nbytes
            + ssm_a.nbytes
            + ssm_dt_bias.nbytes
            + ssm_g_a.nbytes
            + ssm_g_b.nbytes
            + ssm_norm.nbytes;
        Glm53LayerAttnTensors::Kda {
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            ssm_conv1d_q,
            ssm_conv1d_k,
            ssm_conv1d_v,
            ssm_f_a,
            ssm_f_b,
            ssm_beta,
            ssm_a,
            ssm_dt_bias,
            ssm_g_a,
            ssm_g_b,
            ssm_norm,
        }
    } else {
        let attn_q_a = spec_req(m, &format!("blk.{il}.attn_q_a.weight"))?;
        let attn_q_a_norm = spec_req(m, &format!("blk.{il}.attn_q_a_norm.weight"))?;
        let attn_q_b = spec_req(m, &format!("blk.{il}.attn_q_b.weight"))?;
        let attn_kv_a_mqa = spec_req(m, &format!("blk.{il}.attn_kv_a_mqa.weight"))?;
        let attn_kv_a_norm = spec_req(m, &format!("blk.{il}.attn_kv_a_norm.weight"))?;
        let attn_k_b = spec_req(m, &format!("blk.{il}.attn_k_b.weight"))?;
        let attn_v_b = spec_req(m, &format!("blk.{il}.attn_v_b.weight"))?;
        let attn_output = spec_req(m, &format!("blk.{il}.attn_output.weight"))?;
        dense_bytes += attn_q_a.nbytes
            + attn_q_a_norm.nbytes
            + attn_q_b.nbytes
            + attn_kv_a_mqa.nbytes
            + attn_kv_a_norm.nbytes
            + attn_k_b.nbytes
            + attn_v_b.nbytes
            + attn_output.nbytes;

        let need_indexer = if is_mtp {
            cfg.arch == Glm53Arch::Glm5Next
        } else {
            cfg.is_indexer_full(il)
        };
        let has_opt_idx = spec_opt(m, &format!("blk.{il}.indexer.attn_q_b.weight")).is_some();
        let indexer = if need_indexer || has_opt_idx {
            let k_norm_weight = spec_req(m, &format!("blk.{il}.indexer.k_norm.weight"))?;
            let k_norm_bias = spec_req(m, &format!("blk.{il}.indexer.k_norm.bias"))?;
            let proj = spec_req(m, &format!("blk.{il}.indexer.proj.weight"))?;
            let attn_k = spec_req(m, &format!("blk.{il}.indexer.attn_k.weight"))?;
            let attn_q_b = spec_req(m, &format!("blk.{il}.indexer.attn_q_b.weight"))?;
            let (kpool_gate, kpool_ape) = if cfg.arch == Glm53Arch::Glm5Next {
                let g = spec_req(m, &format!("blk.{il}.indexer_compressor_gate.weight"))?;
                let a = spec_req(m, &format!("blk.{il}.indexer_compressor_ape.weight"))?;
                dense_bytes += g.nbytes + a.nbytes;
                (Some(g), Some(a))
            } else {
                (None, None)
            };
            dense_bytes += k_norm_weight.nbytes
                + k_norm_bias.nbytes
                + proj.nbytes
                + attn_k.nbytes
                + attn_q_b.nbytes;
            Some(Glm53IndexerTensors {
                k_norm_weight,
                k_norm_bias,
                proj,
                attn_k,
                attn_q_b,
                kpool_gate,
                kpool_ape,
            })
        } else {
            None
        };

        Glm53LayerAttnTensors::DsaMla {
            attn_q_a,
            attn_q_a_norm,
            attn_q_b,
            attn_kv_a_mqa,
            attn_kv_a_norm,
            attn_k_b,
            attn_v_b,
            attn_output,
            indexer,
        }
    };

    let mlp = if !is_mtp && cfg.is_dense_layer(il) {
        let ffn_gate = spec_req(m, &format!("blk.{il}.ffn_gate.weight"))?;
        let ffn_up = spec_req(m, &format!("blk.{il}.ffn_up.weight"))?;
        let ffn_down = spec_req(m, &format!("blk.{il}.ffn_down.weight"))?;
        dense_bytes += ffn_gate.nbytes + ffn_up.nbytes + ffn_down.nbytes;
        Glm53LayerMlpTensors::Dense {
            ffn_gate,
            ffn_up,
            ffn_down,
        }
    } else {
        let ffn_gate_inp = spec_req(m, &format!("blk.{il}.ffn_gate_inp.weight"))?;
        let ffn_exp_probs_b = spec_opt_any(
            m,
            &[
                &format!("blk.{il}.exp_probs_b.bias"),
                &format!("blk.{il}.ffn_exp_probs_b.bias"),
            ],
        );
        let ffn_gate_exps = spec_req(m, &format!("blk.{il}.ffn_gate_exps.weight"))?;
        let ffn_up_exps = spec_req(m, &format!("blk.{il}.ffn_up_exps.weight"))?;
        let ffn_down_exps = spec_req(m, &format!("blk.{il}.ffn_down_exps.weight"))?;
        let ffn_gate_shexp = spec_req(m, &format!("blk.{il}.ffn_gate_shexp.weight"))?;
        let ffn_up_shexp = spec_req(m, &format!("blk.{il}.ffn_up_shexp.weight"))?;
        let ffn_down_shexp = spec_req(m, &format!("blk.{il}.ffn_down_shexp.weight"))?;
        dense_bytes += ffn_gate_inp.nbytes
            + ffn_exp_probs_b.as_ref().map_or(0, |t| t.nbytes)
            + ffn_gate_shexp.nbytes
            + ffn_up_shexp.nbytes
            + ffn_down_shexp.nbytes;
        routed_bytes += ffn_gate_exps.nbytes + ffn_up_exps.nbytes + ffn_down_exps.nbytes;
        Glm53LayerMlpTensors::SparseMoE {
            ffn_gate_inp,
            ffn_exp_probs_b,
            ffn_gate_exps,
            ffn_up_exps,
            ffn_down_exps,
            ffn_gate_shexp,
            ffn_up_shexp,
            ffn_down_shexp,
        }
    };

    Ok((
        Glm53LayerTensors {
            layer: il,
            attn_norm,
            ffn_norm,
            mhc,
            attn,
            mlp,
        },
        dense_bytes,
        routed_bytes,
    ))
}

impl Glm53TensorMap {
    pub fn from_gguf(m: &GgufModel, cfg: &Glm53Config) -> io::Result<Self> {
        let token_embd = spec_req(m, "token_embd.weight")?;
        let output_norm = spec_req(m, "output_norm.weight")?;
        let output = spec_opt(m, "output.weight").unwrap_or_else(|| token_embd.clone());

        let mut total_dense_bytes = token_embd.nbytes
            + output_norm.nbytes
            + if output.name != token_embd.name {
                output.nbytes
            } else {
                0
            };
        let mut total_routed_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layer);

        for il in 0..cfg.n_layer {
            let (lt, db, rb) = map_layer_tensors(m, cfg, il, false)?;
            total_dense_bytes += db;
            total_routed_bytes += rb;
            layers.push(lt);
        }

        let mut total_mtp_bytes = 0usize;
        let mtp = if cfg.has_mtp() {
            let bid = cfg.n_layer;
            let eh_proj = spec_req(m, &format!("blk.{bid}.nextn.eh_proj.weight"))?;
            let enorm = spec_req(m, &format!("blk.{bid}.nextn.enorm.weight"))?;
            let hnorm = spec_req(m, &format!("blk.{bid}.nextn.hnorm.weight"))?;
            let embed_tokens = spec_opt(m, &format!("blk.{bid}.nextn.embed_tokens.weight"));
            let shared_head_norm = spec_opt(m, &format!("blk.{bid}.nextn.shared_head_norm.weight"));
            let shared_head_head = spec_opt(m, &format!("blk.{bid}.nextn.shared_head_head.weight"));
            let (layer, db, rb) = map_layer_tensors(m, cfg, bid, true)?;
            total_mtp_bytes = eh_proj.nbytes
                + enorm.nbytes
                + hnorm.nbytes
                + embed_tokens.as_ref().map_or(0, |t| t.nbytes)
                + shared_head_norm.as_ref().map_or(0, |t| t.nbytes)
                + shared_head_head.as_ref().map_or(0, |t| t.nbytes)
                + db
                + rb;
            Some(Glm53MtpTensors {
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
            token_embd,
            output_norm,
            output,
            layers,
            mtp,
            total_dense_bytes,
            total_routed_bytes,
            total_mtp_bytes,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53RuntimeConfig {
    pub track: Glm53Track,
    pub device_id: i32,
    pub n_threads: usize,
    pub max_context: usize,
    pub max_slots: usize,
    pub vram_cap_mib: usize,
    pub sys_ram_cap_mib: usize,
    pub zone_a_cap_mib: usize,
    pub optane_max_read_mb_s: u32,
    pub optane_throttle_temp_c: i32,
    pub kv_quant: Glm53KvQuant,
    pub vcache_mode: VcacheMode,
    pub enable_mtp: bool,
    pub enable_suffix_fallback: bool,
    pub expert_profile_path: Option<PathBuf>,
    pub pool_threads: u16,
    pub za_slices: usize,
    pub opt_split_max: usize,
    pub pmem0_waterfill: bool,
    pub prefetch_hint: Exlr8PrefetchHint,
}

impl Glm53RuntimeConfig {
    pub fn default_for_track(track: Glm53Track) -> Self {
        Self {
            track,
            device_id: 0,
            n_threads: 12,
            max_context: 16_384,
            max_slots: 1,
            vram_cap_mib: GLM53_VRAM_HARD_CAP_MIB,
            sys_ram_cap_mib: GLM53_SYS_RAM_HARD_CAP_MIB,
            zone_a_cap_mib: GLM53_ZONE_A_CAP_MIB,
            optane_max_read_mb_s: track.max_optane_read_mb_s(),
            optane_throttle_temp_c: DEFAULT_DAX_THROTTLE_TEMP_C,
            kv_quant: Glm53KvQuant::Q8_0,
            vcache_mode: VcacheMode::Global,
            enable_mtp: true,
            enable_suffix_fallback: true,
            expert_profile_path: None,
            pool_threads: 8,
            za_slices: 0,
            opt_split_max: 6,
            pmem0_waterfill: false,
            prefetch_hint: Exlr8PrefetchHint::T0Burst,
        }
    }

    pub fn parse_from<F>(track: Glm53Track, mut get: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut cfg = Self::default_for_track(track);
        if let Some(v) = get("TI_GLM53_TRACK") {
            cfg.track = Glm53Track::parse(&v)?;
            cfg.optane_max_read_mb_s = cfg.track.max_optane_read_mb_s();
        }
        if let Some(v) = get("TI_GLM53_DEVICE") {
            cfg.device_id = v
                .parse::<i32>()
                .map_err(|e| format!("invalid TI_GLM53_DEVICE {v:?}: {e}"))?;
        }
        if let Some(v) = get("TI_GLM53_THREADS") {
            cfg.n_threads = v
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_GLM53_THREADS {v:?}: {e}"))?;
            if cfg.n_threads == 0 || cfg.n_threads > 128 {
                return Err(format!("TI_GLM53_THREADS {} out of range 1..=128", cfg.n_threads));
            }
        }
        if let Some(v) = get("TI_GLM53_MAX_CTX") {
            cfg.max_context = v
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_GLM53_MAX_CTX {v:?}: {e}"))?;
            if cfg.max_context == 0 || cfg.max_context > 1_048_576 {
                return Err(format!(
                    "TI_GLM53_MAX_CTX {} out of range 1..=1048576",
                    cfg.max_context
                ));
            }
        }
        if let Some(v) = get("TI_GLM53_MAX_SLOTS") {
            cfg.max_slots = v
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_GLM53_MAX_SLOTS {v:?}: {e}"))?;
            if cfg.max_slots == 0 || cfg.max_slots > 8 {
                return Err(format!(
                    "TI_GLM53_MAX_SLOTS {} out of range 1..=8",
                    cfg.max_slots
                ));
            }
        }
        if let Some(v) = get("TI_GLM53_VRAM_CAP_MIB") {
            cfg.vram_cap_mib = v
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_GLM53_VRAM_CAP_MIB {v:?}: {e}"))?;
        }
        if let Some(v) = get("TI_GLM53_SYS_RAM_CAP_MIB") {
            cfg.sys_ram_cap_mib = v
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_GLM53_SYS_RAM_CAP_MIB {v:?}: {e}"))?;
        }
        if let Some(v) = get("TI_GLM53_ZONE_A_CAP_MIB") {
            cfg.zone_a_cap_mib = v
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_GLM53_ZONE_A_CAP_MIB {v:?}: {e}"))?;
        }
        if let Some(v) = get("TI_GLM53_OPTANE_MAX_MB_S") {
            cfg.optane_max_read_mb_s = v
                .parse::<u32>()
                .map_err(|e| format!("invalid TI_GLM53_OPTANE_MAX_MB_S {v:?}: {e}"))?;
        }
        if let Some(v) = get("TI_GLM53_OPTANE_THROTTLE_C") {
            cfg.optane_throttle_temp_c = v
                .parse::<i32>()
                .map_err(|e| format!("invalid TI_GLM53_OPTANE_THROTTLE_C {v:?}: {e}"))?;
        }
        if let Some(v) = get("TI_GLM53_KV_QUANT") {
            cfg.kv_quant = Glm53KvQuant::parse(&v)?;
        }
        if let Some(v) = get("TI_GLM53_VCACHE_MODE") {
            cfg.vcache_mode = VcacheMode::parse(&v)
                .ok_or_else(|| format!("invalid TI_GLM53_VCACHE_MODE {v:?}"))?;
        }
        if let Some(v) = get("TI_GLM53_ENABLE_MTP") {
            cfg.enable_mtp = v == "1" || v.eq_ignore_ascii_case("true");
        }
        if let Some(v) = get("TI_GLM53_EXPERT_PROFILE") {
            if !v.is_empty() {
                cfg.expert_profile_path = Some(PathBuf::from(v));
            }
        }
        if let Some(v) = get("TI_GLM53_POOL_THREADS") {
            let pt = v
                .parse::<u16>()
                .map_err(|e| format!("invalid TI_GLM53_POOL_THREADS {v:?}: {e}"))?;
            if !(4..=12).contains(&pt) {
                return Err(format!("TI_GLM53_POOL_THREADS {pt} out of range 4..=12"));
            }
            cfg.pool_threads = pt;
        }
        if let Some(v) = get("TI_GLM53_ZA_SLICES") {
            let zs = v
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_GLM53_ZA_SLICES {v:?}: {e}"))?;
            if zs > 8 {
                return Err(format!("TI_GLM53_ZA_SLICES {zs} out of range 0..=8"));
            }
            cfg.za_slices = zs;
        }
        if let Some(v) = get("TI_GLM53_OPT_SPLIT_MAX") {
            let os = v
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_GLM53_OPT_SPLIT_MAX {v:?}: {e}"))?;
            if os > 10 {
                return Err(format!("TI_GLM53_OPT_SPLIT_MAX {os} out of range 0..=10"));
            }
            cfg.opt_split_max = os;
        }
        if let Some(v) = get("TI_GLM53_PMEM0_WATERFILL") {
            cfg.pmem0_waterfill = v == "1" || v.eq_ignore_ascii_case("true");
        }
        if let Some(v) = get("TI_GLM53_PREFETCH") {
            cfg.prefetch_hint = match v.to_ascii_lowercase().as_str() {
                "t0-burst" | "t0_burst" | "burst" => Exlr8PrefetchHint::T0Burst,
                "t0-paced" | "t0_paced" | "paced" | "t0" => Exlr8PrefetchHint::T0Paced,
                "two-level" | "two_level" | "2level" => Exlr8PrefetchHint::TwoLevel,
                "off" | "none" | "0" => Exlr8PrefetchHint::Off,
                _ => {
                    return Err(format!(
                        "invalid TI_GLM53_PREFETCH {v:?} (expected t0-burst|t0-paced|two-level|off)"
                    ));
                }
            };
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_env(track: Glm53Track) -> Result<Self, String> {
        Self::parse_from(track, |k| std::env::var(k).ok())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vram_cap_mib == 0 || self.vram_cap_mib > GLM53_VRAM_HARD_CAP_MIB {
            return Err(format!(
                "vram_cap_mib {} exceeds hard cap {GLM53_VRAM_HARD_CAP_MIB}",
                self.vram_cap_mib
            ));
        }
        if self.sys_ram_cap_mib == 0 || self.sys_ram_cap_mib > GLM53_SYS_RAM_HARD_CAP_MIB {
            return Err(format!(
                "sys_ram_cap_mib {} exceeds hard cap {GLM53_SYS_RAM_HARD_CAP_MIB}",
                self.sys_ram_cap_mib
            ));
        }
        if self.zone_a_cap_mib == 0 || self.zone_a_cap_mib > GLM53_ZONE_A_CAP_MIB {
            return Err(format!(
                "zone_a_cap_mib {} exceeds Zone-A cap {GLM53_ZONE_A_CAP_MIB}",
                self.zone_a_cap_mib
            ));
        }
        let track_bw_cap = self.track.max_optane_read_mb_s();
        if self.optane_max_read_mb_s == 0 || self.optane_max_read_mb_s > track_bw_cap {
            return Err(format!(
                "optane_max_read_mb_s {} exceeds track {:?} cap {track_bw_cap}",
                self.optane_max_read_mb_s, self.track
            ));
        }
        if self.optane_throttle_temp_c > DEFAULT_DAX_THROTTLE_TEMP_C || self.optane_throttle_temp_c < 45 {
            return Err(format!(
                "optane_throttle_temp_c {} must be in 45..={DEFAULT_DAX_THROTTLE_TEMP_C}",
                self.optane_throttle_temp_c
            ));
        }
        Ok(())
    }

    pub fn dax_throttle_config(&self) -> Result<DaxThrottleConfig, String> {
        let cfg = DaxThrottleConfig {
            max_read_mb_per_s: self.optane_max_read_mb_s,
            throttle_temp_c: self.optane_throttle_temp_c,
            resume_temp_c: self.optane_throttle_temp_c - 1,
            max_cold_experts_nominal: self.pool_threads.max(10),
            max_cold_experts_paced: 6,
            max_cold_experts_thermal: 4,
            ..DaxThrottleConfig::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
pub struct Glm53BudgetInput {
    pub track: Glm53Track,
    pub dense_vram_bytes: usize,
    pub mtp_vram_bytes: usize,
    pub total_routed_bytes: usize,
    pub mean_expert_bytes: usize,
    pub max_context: usize,
    pub max_slots: usize,
    pub kv_quant: Glm53KvQuant,
    pub vram_cap_bytes: usize,
    pub zone_a_cap_bytes: usize,
    pub sys_ram_cap_bytes: usize,
    pub zone_a_reserve_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub cuda_overhead_bytes: usize,
    pub target_decode_tok_s: f64,
    pub hot_hit_rate: f64,
    pub optane_max_read_mb_s: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Glm53BudgetPlan {
    pub dense_vram_bytes: usize,
    pub mtp_vram_bytes: usize,
    pub kda_state_vram_bytes: usize,
    pub mla_kv_vram_bytes: usize,
    pub indexer_kv_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub cuda_overhead_bytes: usize,
    pub vcache_vram_bytes: usize,
    pub vcache_slots: usize,
    pub total_vram_bytes: usize,
    pub zone_a_r4_bytes: usize,
    pub zone_a_expert_slots: usize,
    pub zone_b_spill_bytes: usize,
    pub total_sys_ram_bytes: usize,
    pub optane_cold_experts: usize,
    pub optane_cold_bytes: usize,
    pub projected_optane_mb_s: f64,
    pub dax_throttle_cfg: DaxThrottleConfig,
}

pub fn plan_glm53_3tier_budget(
    cfg: &Glm53Config,
    inp: &Glm53BudgetInput,
) -> Result<Glm53BudgetPlan, String> {
    cfg.validate()?;
    if cfg.arch != inp.track.arch() {
        return Err(format!(
            "config arch {:?} mismatches track {:?} arch {:?}",
            cfg.arch,
            inp.track,
            inp.track.arch()
        ));
    }
    let hard_vram = GLM53_VRAM_HARD_CAP_MIB * 1024 * 1024;
    let hard_sys = GLM53_SYS_RAM_HARD_CAP_MIB * 1024 * 1024;
    let hard_zone_a = GLM53_ZONE_A_CAP_MIB * 1024 * 1024;
    let track_optane_cap = inp.track.max_optane_read_mb_s();

    if inp.vram_cap_bytes == 0 || inp.vram_cap_bytes > hard_vram {
        return Err(format!(
            "vram_cap_bytes {} exceeds hard cap {hard_vram}",
            inp.vram_cap_bytes
        ));
    }
    if inp.sys_ram_cap_bytes == 0 || inp.sys_ram_cap_bytes > hard_sys {
        return Err(format!(
            "sys_ram_cap_bytes {} exceeds hard cap {hard_sys}",
            inp.sys_ram_cap_bytes
        ));
    }
    if inp.zone_a_cap_bytes == 0 || inp.zone_a_cap_bytes > hard_zone_a {
        return Err(format!(
            "zone_a_cap_bytes {} exceeds Zone-A cap {hard_zone_a}",
            inp.zone_a_cap_bytes
        ));
    }
    if inp.optane_max_read_mb_s == 0 || inp.optane_max_read_mb_s > track_optane_cap {
        return Err(format!(
            "optane_max_read_mb_s {} exceeds track {:?} cap {track_optane_cap}",
            inp.optane_max_read_mb_s, inp.track
        ));
    }
    if inp.mean_expert_bytes == 0 || inp.max_context == 0 || inp.max_slots == 0 {
        return Err("mean_expert_bytes, max_context, and max_slots must be > 0".to_string());
    }
    if !(0.0..=1.0).contains(&inp.hot_hit_rate) || !inp.target_decode_tok_s.is_finite() || inp.target_decode_tok_s < 0.0 {
        return Err("invalid hot_hit_rate or target_decode_tok_s".to_string());
    }

    let kda_layers = cfg.n_kda_layers();
    let kda_s_bytes = kda_layers
        .saturating_mul(cfg.n_head)
        .saturating_mul(cfg.kda_head_dim)
        .saturating_mul(cfg.kda_head_dim)
        .saturating_mul(4);
    let kda_conv_bytes = kda_layers
        .saturating_mul(3)
        .saturating_mul(cfg.ssm_conv_kernel.saturating_sub(1))
        .saturating_mul(cfg.kda_inner_dim())
        .saturating_mul(4);
    let kda_state_vram_bytes = align_2mib((kda_s_bytes + kda_conv_bytes).saturating_mul(inp.max_slots));

    let mla_layers = cfg.n_dsa_layers() + cfg.n_layer_nextn;
    let mla_row_bytes = inp.kv_quant.row_bytes(cfg.kv_cache_head_dim());
    let mla_kv_vram_bytes = align_2mib(
        mla_layers
            .saturating_mul(inp.max_slots)
            .saturating_mul(inp.max_context)
            .saturating_mul(mla_row_bytes),
    );

    let full_idx_layers = cfg.n_full_indexer_layers()
        + if cfg.arch == Glm53Arch::Glm5Next && cfg.has_mtp() {
            1
        } else {
            0
        };
    let idx_row_elems = if cfg.arch == Glm53Arch::Glm5Next {
        cfg.indexer_head_dim * 3
    } else {
        cfg.indexer_head_dim
    };
    let idx_row_bytes = inp.kv_quant.row_bytes(idx_row_elems);
    let indexer_kv_vram_bytes = align_2mib(
        full_idx_layers
            .saturating_mul(inp.max_slots)
            .saturating_mul(inp.max_context)
            .saturating_mul(idx_row_bytes),
    );

    let fixed_vram = inp
        .dense_vram_bytes
        .saturating_add(inp.mtp_vram_bytes)
        .saturating_add(kda_state_vram_bytes)
        .saturating_add(mla_kv_vram_bytes)
        .saturating_add(indexer_kv_vram_bytes)
        .saturating_add(inp.scratch_vram_bytes)
        .saturating_add(inp.cuda_overhead_bytes);

    if fixed_vram > inp.vram_cap_bytes {
        return Err(format!(
            "GLM-5.3 fixed VRAM {} MiB exceeds cap {} MiB",
            fixed_vram >> 20,
            inp.vram_cap_bytes >> 20
        ));
    }

    let total_experts = cfg.n_moe_layers() * cfg.n_expert;
    let vcache_free = (inp.vram_cap_bytes - fixed_vram) & !(GLM53_CUDA_SLAB_BYTES - 1);
    let vcache_slots = (vcache_free / inp.mean_expert_bytes).min(total_experts);
    let vcache_vram_bytes = align_2mib(vcache_slots * inp.mean_expert_bytes).min(vcache_free);
    let total_vram_bytes = fixed_vram + vcache_vram_bytes;
    if total_vram_bytes > inp.vram_cap_bytes {
        return Err(format!(
            "total VRAM {} MiB exceeds cap {} MiB",
            total_vram_bytes >> 20,
            inp.vram_cap_bytes >> 20
        ));
    }

    let rem_after_vram = total_experts.saturating_sub(vcache_slots);
    let max_zone_a_usable = inp
        .zone_a_cap_bytes
        .min(inp.sys_ram_cap_bytes)
        .saturating_sub(inp.zone_a_reserve_bytes);
    let zone_a_expert_slots = (max_zone_a_usable / inp.mean_expert_bytes).min(rem_after_vram);
    let zone_a_r4_bytes = zone_a_expert_slots * inp.mean_expert_bytes;
    let total_sys_ram_bytes = inp.zone_a_reserve_bytes + zone_a_r4_bytes;
    if total_sys_ram_bytes > inp.sys_ram_cap_bytes {
        return Err(format!(
            "total SysRAM {} MiB exceeds cap {} MiB",
            total_sys_ram_bytes >> 20,
            inp.sys_ram_cap_bytes >> 20
        ));
    }

    let optane_cold_experts = rem_after_vram.saturating_sub(zone_a_expert_slots);
    let optane_cold_bytes = inp
        .total_routed_bytes
        .saturating_sub(vcache_vram_bytes.saturating_add(zone_a_r4_bytes));

    let cold_miss_rate = if optane_cold_experts == 0 {
        0.0
    } else {
        (1.0 - inp.hot_hit_rate).max(0.0)
    };
    let active_experts_per_tok = (cfg.n_moe_layers() * cfg.n_expert_used) as f64;
    let optane_bytes_per_tok =
        active_experts_per_tok * cold_miss_rate * (inp.mean_expert_bytes as f64);
    let projected_optane_mb_s = (optane_bytes_per_tok * inp.target_decode_tok_s) / 1.0e6;
    if projected_optane_mb_s > (inp.optane_max_read_mb_s as f64) {
        return Err(format!(
            "projected Optane DAX read {projected_optane_mb_s:.1} MB/s exceeds cap {} MB/s",
            inp.optane_max_read_mb_s
        ));
    }

    let dax_throttle_cfg = DaxThrottleConfig {
        max_read_mb_per_s: inp.optane_max_read_mb_s,
        throttle_temp_c: DEFAULT_DAX_THROTTLE_TEMP_C,
        resume_temp_c: DEFAULT_DAX_THROTTLE_TEMP_C - 4,
        ..DaxThrottleConfig::default()
    };
    dax_throttle_cfg.validate()?;

    Ok(Glm53BudgetPlan {
        dense_vram_bytes: inp.dense_vram_bytes,
        mtp_vram_bytes: inp.mtp_vram_bytes,
        kda_state_vram_bytes,
        mla_kv_vram_bytes,
        indexer_kv_vram_bytes,
        scratch_vram_bytes: inp.scratch_vram_bytes,
        cuda_overhead_bytes: inp.cuda_overhead_bytes,
        vcache_vram_bytes,
        vcache_slots,
        total_vram_bytes,
        zone_a_r4_bytes,
        zone_a_expert_slots,
        zone_b_spill_bytes: 0,
        total_sys_ram_bytes,
        optane_cold_experts,
        optane_cold_bytes,
        projected_optane_mb_s,
        dax_throttle_cfg,
    })
}
