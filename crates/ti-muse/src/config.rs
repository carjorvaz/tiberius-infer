use std::path::PathBuf;

use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};

pub const MUSE_LORA_MAX_RANK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MuseLoraTarget {
    AttnQ,
    AttnK,
    AttnV,
    AttnGate,
    AttnOutput,
    FfnGate,
    FfnUp,
    FfnDown,
}

pub fn parse_muse_lora_target(base_name: &str) -> Option<(usize, MuseLoraTarget)> {
    let rest = base_name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let layer_idx = rest[..dot].parse::<usize>().ok()?;
    let tail = &rest[dot + 1..];
    let target = match tail {
        "attn_q.weight" | "attn_q" => MuseLoraTarget::AttnQ,
        "attn_k.weight" | "attn_k" => MuseLoraTarget::AttnK,
        "attn_v.weight" | "attn_v" => MuseLoraTarget::AttnV,
        "attn_gate.weight" | "attn_gate" => MuseLoraTarget::AttnGate,
        "attn_output.weight" | "attn_output" => MuseLoraTarget::AttnOutput,
        "ffn_gate.weight" | "ffn_gate" => MuseLoraTarget::FfnGate,
        "ffn_up.weight" | "ffn_up" => MuseLoraTarget::FfnUp,
        "ffn_down.weight" | "ffn_down" => MuseLoraTarget::FfnDown,
        _ => return None,
    };
    Some((layer_idx, target))
}

pub const MUSE_DEFAULT_LAYERS: usize = 52;
pub const MUSE_DEFAULT_HIDDEN: usize = 6656;
pub const MUSE_DEFAULT_FFN: usize = 19968;
pub const MUSE_DEFAULT_HEADS: usize = 32;
pub const MUSE_DEFAULT_KV_HEADS: usize = 2;
pub const MUSE_DEFAULT_HEAD_DIM: usize = 128;
pub const MUSE_DEFAULT_VOCAB: usize = 202_048;
pub const MUSE_DEFAULT_MAX_CONTEXT: usize = 1_048_576;
pub const MUSE_DEFAULT_SWA: usize = 2048;
pub const MUSE_DEFAULT_RMS_EPS: f32 = 1e-5;
pub const MUSE_POST_NORM_EPS: f32 = 1e-8;
pub const MUSE_DEFAULT_ROPE_FREQ_BASE: f32 = 500_000.0;
pub const MUSE_DEFAULT_LOGIT_SCALE: f32 = 0.196_116_14;
pub const MUSE_DEFAULT_SOFTCAP: f32 = 20.0;

pub const MUSE_BOS_TOKEN_ID: i32 = 200_000;
pub const MUSE_EOS_TOKEN_ID: i32 = 200_001;
pub const MUSE_EOM_TOKEN_ID: i32 = 200_007;
pub const MUSE_EOT_TOKEN_ID: i32 = 200_008;
pub const MUSE_PAD_TOKEN_ID: i32 = 200_018;
pub const MUSE_START_TOKEN_ID: i32 = 200_022;
pub const MUSE_MESSAGE_TOKEN_ID: i32 = 200_023;

pub const MUSE_VRAM_HARD_CAP_MIB: usize = 21_504;
pub const MUSE_VRAM_TARGET_CAP_MIB: usize = 21_000;
pub const MUSE_MAX_BATCH_TOKENS: usize = 2048;
pub const MUSE_PREFILL_CHUNK_MAX: usize = 1024;
pub const MUSE_SWA_RING_SLACK: usize = MUSE_PREFILL_CHUNK_MAX + 64;
pub const MUSE_DFLASH2_RING_SLACK: usize = 128;
pub const MUSE_SCRATCH_BASE_BYTES: usize = 512 * 1024 * 1024;
pub const MUSE_CUDA_CONTEXT_OVERHEAD_BYTES: usize = 384 * 1024 * 1024;
pub const MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD: usize = 1_536 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseTokenEmbdPolicy {
    Auto,
    Host,
    Gpu,
}

impl MuseTokenEmbdPolicy {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "auto" => Ok(Self::Auto),
            "1" | "true" | "yes" | "on" | "host" => Ok(Self::Host),
            "0" | "false" | "no" | "off" | "gpu" => Ok(Self::Gpu),
            _ => Err(format!(
                "invalid TI_MUSE_HOST_EMBD={raw:?} (expected auto|host|gpu|1|0)"
            )),
        }
    }

    pub fn parse_env_with<F>(mut get: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        match get("TI_MUSE_HOST_EMBD") {
            Some(v) => Self::parse(&v),
            None => Ok(Self::Auto),
        }
    }

    pub fn from_env() -> Result<Self, String> {
        Self::parse_env_with(|k| std::env::var(k).ok())
    }

    #[inline]
    pub const fn should_host_stage(
        self,
        embd_ty: GgmlType,
        embd_bytes: usize,
        prefer_host_flag: bool,
    ) -> bool {
        match self {
            Self::Host => true,
            Self::Gpu => false,
            Self::Auto => {
                prefer_host_flag
                    || matches!(embd_ty, GgmlType::BF16 | GgmlType::F32)
                    || embd_bytes >= MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD
            }
        }
    }
}

#[inline]
pub const fn muse_swa_ring_slots(sliding_window: usize, max_context: usize) -> usize {
    let needed = sliding_window.saturating_add(MUSE_SWA_RING_SLACK);
    if max_context > 0 && max_context < needed {
        max_context
    } else {
        needed
    }
}

pub const DFLASH2_DEFAULT_LAYERS: usize = 5;
pub const DFLASH2_DEFAULT_HEADS: usize = 32;
pub const DFLASH2_DEFAULT_KV_HEADS: usize = 8;
pub const DFLASH2_DEFAULT_BLOCK_SIZE: usize = 16;
pub const DFLASH2_DEFAULT_CONV_KERNEL: usize = 2;
pub const DFLASH2_DEFAULT_CONV_GROUP: usize = 16;
pub const DFLASH2_DEFAULT_SELECTOR_RANK: usize = 256;
pub const DFLASH2_DEFAULT_SELECTOR_TOP_K: usize = 16;
pub const DFLASH2_DEFAULT_MASK_TOKEN_ID: i32 = 201_818;
pub const DFLASH2_DEFAULT_TARGET_LAYERS: [usize; 5] = [2, 14, 26, 38, 50];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseKvQuant {
    F16,
    Q8_0,
}

impl MuseKvQuant {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            other => Err(format!("unsupported MuseKvQuant: {other}")),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    #[inline]
    pub fn bytes_per_head_token(self, head_dim: usize) -> Result<usize, String> {
        match self {
            Self::F16 => head_dim
                .checked_mul(2)
                .ok_or_else(|| "f16 kv bytes overflow".to_string()),
            Self::Q8_0 => {
                if head_dim == 0 || head_dim % 32 != 0 {
                    return Err(format!("q8_0 head_dim={head_dim} not divisible by 32"));
                }
                (head_dim / 32)
                    .checked_mul(34)
                    .ok_or_else(|| "q8_0 kv bytes overflow".to_string())
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MuseConfig {
    pub arch: String,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_context: usize,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub logit_scale: f32,
    pub final_logit_softcapping: f32,
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub eot_token_id: i32,
    pub eom_token_id: i32,
    pub pad_token_id: i32,
    pub start_token_id: i32,
    pub message_token_id: i32,
}

impl MuseConfig {
    pub fn official_30b() -> Self {
        let mut swa_pattern = Vec::with_capacity(MUSE_DEFAULT_LAYERS);
        for i in 0..MUSE_DEFAULT_LAYERS {
            swa_pattern.push(i % 4 != 3);
        }
        Self {
            arch: "muse-glimmer".to_string(),
            n_layers: MUSE_DEFAULT_LAYERS,
            hidden_size: MUSE_DEFAULT_HIDDEN,
            ffn_size: MUSE_DEFAULT_FFN,
            n_heads: MUSE_DEFAULT_HEADS,
            n_kv_heads: MUSE_DEFAULT_KV_HEADS,
            head_dim: MUSE_DEFAULT_HEAD_DIM,
            vocab_size: MUSE_DEFAULT_VOCAB,
            max_context: MUSE_DEFAULT_MAX_CONTEXT,
            rms_eps: MUSE_DEFAULT_RMS_EPS,
            post_norm_eps: MUSE_POST_NORM_EPS,
            rope_freq_base: MUSE_DEFAULT_ROPE_FREQ_BASE,
            rope_freq_base_swa: MUSE_DEFAULT_ROPE_FREQ_BASE,
            sliding_window: MUSE_DEFAULT_SWA,
            sliding_window_pattern: swa_pattern,
            logit_scale: MUSE_DEFAULT_LOGIT_SCALE,
            final_logit_softcapping: MUSE_DEFAULT_SOFTCAP,
            bos_token_id: MUSE_BOS_TOKEN_ID,
            eos_token_id: MUSE_EOS_TOKEN_ID,
            eot_token_id: MUSE_EOT_TOKEN_ID,
            eom_token_id: MUSE_EOM_TOKEN_ID,
            pad_token_id: MUSE_PAD_TOKEN_ID,
            start_token_id: MUSE_START_TOKEN_ID,
            message_token_id: MUSE_MESSAGE_TOKEN_ID,
        }
    }

    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let arch = m
            .meta("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| "GGUF missing general.architecture".to_string())?
            .to_string();
        if arch != "muse-glimmer" {
            return Err(format!(
                "expected general.architecture=muse-glimmer, got {arch}"
            ));
        }
        let n_layers = meta_usize(m, "muse-glimmer.block_count")?;
        let hidden_size = meta_usize(m, "muse-glimmer.embedding_length")?;
        let ffn_size = meta_usize(m, "muse-glimmer.feed_forward_length")?;
        let n_heads = meta_usize(m, "muse-glimmer.attention.head_count")?;
        let n_kv_heads = meta_usize(m, "muse-glimmer.attention.head_count_kv")?;
        let key_len = meta_usize_opt(m, "muse-glimmer.attention.key_length")
            .unwrap_or_else(|| hidden_size / n_heads.max(1));
        let val_len = meta_usize_opt(m, "muse-glimmer.attention.value_length").unwrap_or(key_len);
        if key_len != val_len {
            return Err(format!(
                "muse-glimmer key_length={key_len} != value_length={val_len}"
            ));
        }
        let max_context =
            meta_usize_opt(m, "muse-glimmer.context_length").unwrap_or(MUSE_DEFAULT_MAX_CONTEXT);
        let rms_eps = meta_f32_opt(m, "muse-glimmer.attention.layer_norm_rms_epsilon")
            .unwrap_or(MUSE_DEFAULT_RMS_EPS);
        let rope_freq_base =
            meta_f32_opt(m, "muse-glimmer.rope.freq_base").unwrap_or(MUSE_DEFAULT_ROPE_FREQ_BASE);
        let rope_freq_base_swa =
            meta_f32_opt(m, "muse-glimmer.rope.freq_base_swa").unwrap_or(rope_freq_base);
        let sliding_window =
            meta_usize_opt(m, "muse-glimmer.attention.sliding_window").unwrap_or(MUSE_DEFAULT_SWA);
        let sliding_window_pattern =
            if let Some(pat) = meta_bool_vec(m, "muse-glimmer.attention.sliding_window_pattern") {
                pat
            } else {
                (0..n_layers).map(|i| i % 4 != 3).collect()
            };
        let logit_scale = meta_f32_opt(m, "muse-glimmer.logit_scale").unwrap_or(1.0);
        let final_logit_softcapping =
            meta_f32_opt(m, "muse-glimmer.final_logit_softcapping").unwrap_or(0.0);

        let vocab_size = if let Some(toks) = m
            .meta("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_slice)
        {
            toks.len()
        } else if let Some(info) = m.tensor_info("token_embd.weight") {
            let dims = trim_trailing_unit_dims(&info.dims);
            if dims.len() == 2 {
                dims[1] as usize
            } else {
                return Err(format!(
                    "token_embd.weight unexpected dims {:?} without tokenizer.ggml.tokens",
                    info.dims
                ));
            }
        } else {
            return Err("GGUF missing vocab_size (tokenizer.ggml.tokens and token_embd.weight)".to_string());
        };

        let bos_token_id = meta_i32_opt(m, "tokenizer.ggml.bos_token_id").unwrap_or(MUSE_BOS_TOKEN_ID);
        let eos_token_id = meta_i32_opt(m, "tokenizer.ggml.eos_token_id").unwrap_or(MUSE_EOS_TOKEN_ID);
        let pad_token_id = meta_i32_opt(m, "tokenizer.ggml.padding_token_id").unwrap_or(MUSE_PAD_TOKEN_ID);
        let mut eot_token_id = MUSE_EOT_TOKEN_ID;
        let mut eom_token_id = MUSE_EOM_TOKEN_ID;
        let mut start_token_id = MUSE_START_TOKEN_ID;
        let mut message_token_id = MUSE_MESSAGE_TOKEN_ID;
        if let Some(toks) = m
            .meta("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_slice)
        {
            for (idx, s) in toks.iter().enumerate() {
                match s.as_str() {
                    "<|eot|>" => eot_token_id = idx as i32,
                    "<|eom|>" => eom_token_id = idx as i32,
                    "<|start|>" => start_token_id = idx as i32,
                    "<|message|>" => message_token_id = idx as i32,
                    _ => {}
                }
            }
        }

        let cfg = Self {
            arch,
            n_layers,
            hidden_size,
            ffn_size,
            n_heads,
            n_kv_heads,
            head_dim: key_len,
            vocab_size,
            max_context,
            rms_eps,
            post_norm_eps: MUSE_POST_NORM_EPS,
            rope_freq_base,
            rope_freq_base_swa,
            sliding_window,
            sliding_window_pattern,
            logit_scale,
            final_logit_softcapping,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            eom_token_id,
            pad_token_id,
            start_token_id,
            message_token_id,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.arch != "muse-glimmer" {
            return Err(format!("invalid muse arch {}", self.arch));
        }
        if self.n_layers == 0 || self.n_layers > 256 {
            return Err(format!("invalid n_layers={}", self.n_layers));
        }
        if self.hidden_size == 0 || self.hidden_size % 32 != 0 {
            return Err(format!("invalid hidden_size={}", self.hidden_size));
        }
        if self.ffn_size == 0 || self.ffn_size % 32 != 0 {
            return Err(format!("invalid ffn_size={}", self.ffn_size));
        }
        if self.n_heads == 0 || self.n_kv_heads == 0 || self.n_heads % self.n_kv_heads != 0 {
            return Err(format!(
                "invalid heads={} kv_heads={}",
                self.n_heads, self.n_kv_heads
            ));
        }
        if self.head_dim == 0 || self.head_dim % 2 != 0 {
            return Err(format!("invalid head_dim={}", self.head_dim));
        }
        if self.vocab_size == 0 {
            return Err("invalid vocab_size=0".to_string());
        }
        if self.max_context == 0 {
            return Err("invalid max_context=0".to_string());
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(format!("invalid rms_eps={}", self.rms_eps));
        }
        if !self.post_norm_eps.is_finite() || self.post_norm_eps <= 0.0 {
            return Err(format!("invalid post_norm_eps={}", self.post_norm_eps));
        }
        if !self.rope_freq_base.is_finite() || self.rope_freq_base <= 0.0 {
            return Err(format!("invalid rope_freq_base={}", self.rope_freq_base));
        }
        if !self.rope_freq_base_swa.is_finite() || self.rope_freq_base_swa <= 0.0 {
            return Err(format!(
                "invalid rope_freq_base_swa={}",
                self.rope_freq_base_swa
            ));
        }
        if self.sliding_window == 0 {
            return Err("invalid sliding_window=0".to_string());
        }
        if self.sliding_window_pattern.len() != self.n_layers {
            return Err(format!(
                "sliding_window_pattern len {} != n_layers {}",
                self.sliding_window_pattern.len(),
                self.n_layers
            ));
        }
        if !self.logit_scale.is_finite() || self.logit_scale <= 0.0 {
            return Err(format!("invalid logit_scale={}", self.logit_scale));
        }
        if !self.final_logit_softcapping.is_finite() || self.final_logit_softcapping < 0.0 {
            return Err(format!(
                "invalid final_logit_softcapping={}",
                self.final_logit_softcapping
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn is_swa_layer(&self, layer_idx: usize) -> bool {
        self.sliding_window_pattern
            .get(layer_idx)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn has_rope_layer(&self, layer_idx: usize) -> bool {
        self.is_swa_layer(layer_idx)
    }

    #[inline]
    pub fn num_swa_layers(&self) -> usize {
        self.sliding_window_pattern.iter().filter(|&&b| b).count()
    }

    #[inline]
    pub fn num_full_layers(&self) -> usize {
        self.sliding_window_pattern.iter().filter(|&&b| !b).count()
    }

    #[inline]
    pub const fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    #[inline]
    pub const fn gqa_ratio(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    #[inline]
    pub const fn is_stop_token(&self, id: i32) -> bool {
        id == self.eos_token_id || id == self.eot_token_id
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Config {
    pub arch: String,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_context: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub causal: bool,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: i32,
    pub logit_scale: f32,
    pub final_logit_softcapping: f32,
    pub selector_softcap_after_correction: bool,
}

impl DFlash2Config {
    pub fn official_muse_30b() -> Self {
        Self {
            arch: "dflash".to_string(),
            n_layers: DFLASH2_DEFAULT_LAYERS,
            hidden_size: MUSE_DEFAULT_HIDDEN,
            ffn_size: MUSE_DEFAULT_FFN,
            n_heads: DFLASH2_DEFAULT_HEADS,
            n_kv_heads: DFLASH2_DEFAULT_KV_HEADS,
            head_dim: MUSE_DEFAULT_HEAD_DIM,
            vocab_size: MUSE_DEFAULT_VOCAB,
            max_context: MUSE_DEFAULT_MAX_CONTEXT,
            rms_eps: MUSE_DEFAULT_RMS_EPS,
            rope_freq_base: MUSE_DEFAULT_ROPE_FREQ_BASE,
            sliding_window: MUSE_DEFAULT_SWA,
            sliding_window_pattern: vec![true; DFLASH2_DEFAULT_LAYERS],
            causal: false,
            block_size: DFLASH2_DEFAULT_BLOCK_SIZE,
            conv_kernel_size: DFLASH2_DEFAULT_CONV_KERNEL,
            conv_group_size: DFLASH2_DEFAULT_CONV_GROUP,
            selector_rank: DFLASH2_DEFAULT_SELECTOR_RANK,
            selector_top_k: DFLASH2_DEFAULT_SELECTOR_TOP_K,
            target_layers: DFLASH2_DEFAULT_TARGET_LAYERS.to_vec(),
            mask_token_id: DFLASH2_DEFAULT_MASK_TOKEN_ID,
            logit_scale: 0.0,
            final_logit_softcapping: 0.0,
            selector_softcap_after_correction: false,
        }
    }

    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let arch = m
            .meta("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| "DFlash2 GGUF missing general.architecture".to_string())?
            .to_string();
        if arch != "dflash" {
            return Err(format!(
                "expected DFlash2 general.architecture=dflash, got {arch}"
            ));
        }
        let n_layers = meta_usize(m, "dflash.block_count")?;
        let hidden_size = meta_usize(m, "dflash.embedding_length")?;
        let ffn_size = meta_usize(m, "dflash.feed_forward_length")?;
        let n_heads = meta_usize(m, "dflash.attention.head_count")?;
        let n_kv_heads = meta_usize(m, "dflash.attention.head_count_kv")?;
        let key_len = meta_usize_opt(m, "dflash.attention.key_length")
            .unwrap_or_else(|| hidden_size / n_heads.max(1));
        let val_len = meta_usize_opt(m, "dflash.attention.value_length").unwrap_or(key_len);
        if key_len != val_len {
            return Err(format!(
                "dflash key_length={key_len} != value_length={val_len}"
            ));
        }
        let max_context =
            meta_usize_opt(m, "dflash.context_length").unwrap_or(MUSE_DEFAULT_MAX_CONTEXT);
        let rms_eps = meta_f32_opt(m, "dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(MUSE_DEFAULT_RMS_EPS);
        let rope_freq_base =
            meta_f32_opt(m, "dflash.rope.freq_base").unwrap_or(MUSE_DEFAULT_ROPE_FREQ_BASE);
        let sliding_window =
            meta_usize_opt(m, "dflash.attention.sliding_window").unwrap_or(MUSE_DEFAULT_SWA);
        let sliding_window_pattern =
            if let Some(pat) = meta_bool_vec(m, "dflash.attention.sliding_window_pattern") {
                pat
            } else {
                vec![true; n_layers]
            };
        let causal = m
            .meta("dflash.attention.causal")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let block_size =
            meta_usize_opt(m, "dflash.block_size").unwrap_or(DFLASH2_DEFAULT_BLOCK_SIZE);
        let conv_kernel_size =
            meta_usize_opt(m, "dflash.conv_kernel_size").unwrap_or(DFLASH2_DEFAULT_CONV_KERNEL);
        let conv_group_size =
            meta_usize_opt(m, "dflash.conv_group_size").unwrap_or(DFLASH2_DEFAULT_CONV_GROUP);
        let selector_rank =
            meta_usize_opt(m, "dflash.selector_rank").unwrap_or(DFLASH2_DEFAULT_SELECTOR_RANK);
        let selector_top_k =
            meta_usize_opt(m, "dflash.selector_top_k").unwrap_or(DFLASH2_DEFAULT_SELECTOR_TOP_K);
        let target_layers = meta_usize_vec(m, "dflash.target_layers")
            .ok_or_else(|| "DFlash2 GGUF missing dflash.target_layers".to_string())?;
        let mask_token_id = meta_i32_opt(m, "tokenizer.ggml.mask_token_id")
            .unwrap_or(DFLASH2_DEFAULT_MASK_TOKEN_ID);
        let logit_scale = meta_f32_opt(m, "dflash.logit_scale").unwrap_or(0.0);
        let final_logit_softcapping =
            meta_f32_opt(m, "dflash.final_logit_softcapping").unwrap_or(0.0);
        let selector_softcap_after_correction = m
            .meta("dflash.selector_softcap_after_correction")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);

        let vocab_size = if let Some(info) = m.tensor_info("selector_predecessor.weight") {
            let dims = trim_trailing_unit_dims(&info.dims);
            if dims.len() == 2 {
                dims[1] as usize
            } else {
                return Err(format!(
                    "selector_predecessor.weight unexpected dims {:?}",
                    info.dims
                ));
            }
        } else if let Some(toks) = m
            .meta("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_slice)
        {
            toks.len()
        } else {
            return Err("DFlash2 GGUF missing vocab_size".to_string());
        };

        let cfg = Self {
            arch,
            n_layers,
            hidden_size,
            ffn_size,
            n_heads,
            n_kv_heads,
            head_dim: key_len,
            vocab_size,
            max_context,
            rms_eps,
            rope_freq_base,
            sliding_window,
            sliding_window_pattern,
            causal,
            block_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            target_layers,
            mask_token_id,
            logit_scale,
            final_logit_softcapping,
            selector_softcap_after_correction,
        };
        cfg.validate_standalone()?;
        Ok(cfg)
    }

    pub fn validate_standalone(&self) -> Result<(), String> {
        if self.arch != "dflash" {
            return Err(format!("invalid dflash arch {}", self.arch));
        }
        if self.n_layers == 0 || self.n_layers > 32 {
            return Err(format!("invalid dflash n_layers={}", self.n_layers));
        }
        if self.hidden_size == 0 || self.hidden_size % 32 != 0 {
            return Err(format!("invalid dflash hidden_size={}", self.hidden_size));
        }
        if self.ffn_size == 0 || self.ffn_size % 32 != 0 {
            return Err(format!("invalid dflash ffn_size={}", self.ffn_size));
        }
        if self.n_heads == 0 || self.n_kv_heads == 0 || self.n_heads % self.n_kv_heads != 0 {
            return Err(format!(
                "invalid dflash heads={} kv_heads={}",
                self.n_heads, self.n_kv_heads
            ));
        }
        if self.head_dim == 0 || self.head_dim % 2 != 0 {
            return Err(format!("invalid dflash head_dim={}", self.head_dim));
        }
        if self.vocab_size == 0 {
            return Err("invalid dflash vocab_size=0".to_string());
        }
        if self.block_size < 2 || self.block_size > 64 {
            return Err(format!("invalid dflash block_size={}", self.block_size));
        }
        if self.conv_kernel_size == 0 || self.conv_kernel_size > 8 {
            return Err(format!(
                "invalid dflash conv_kernel_size={}",
                self.conv_kernel_size
            ));
        }
        if self.conv_group_size == 0 || self.hidden_size % self.conv_group_size != 0 {
            return Err(format!(
                "dflash hidden_size={} not divisible by conv_group_size={}",
                self.hidden_size, self.conv_group_size
            ));
        }
        if self.selector_rank == 0 || self.selector_top_k == 0 {
            return Err(format!(
                "invalid dflash selector rank={} top_k={}",
                self.selector_rank, self.selector_top_k
            ));
        }
        if self.target_layers.is_empty() {
            return Err("dflash target_layers is empty".to_string());
        }
        if self.sliding_window == 0 {
            return Err("invalid dflash sliding_window=0".to_string());
        }
        if self.sliding_window_pattern.len() != self.n_layers {
            return Err(format!(
                "dflash sliding_window_pattern len {} != n_layers {}",
                self.sliding_window_pattern.len(),
                self.n_layers
            ));
        }
        if self.mask_token_id < 0 || (self.mask_token_id as usize) >= self.vocab_size {
            return Err(format!(
                "dflash mask_token_id={} out of vocab range {}",
                self.mask_token_id, self.vocab_size
            ));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(format!("invalid dflash rms_eps={}", self.rms_eps));
        }
        if !self.rope_freq_base.is_finite() || self.rope_freq_base <= 0.0 {
            return Err(format!(
                "invalid dflash rope_freq_base={}",
                self.rope_freq_base
            ));
        }
        if !self.logit_scale.is_finite() || self.logit_scale < 0.0 {
            return Err(format!("invalid dflash logit_scale={}", self.logit_scale));
        }
        if !self.final_logit_softcapping.is_finite() || self.final_logit_softcapping < 0.0 {
            return Err(format!(
                "invalid dflash final_logit_softcapping={}",
                self.final_logit_softcapping
            ));
        }
        Ok(())
    }

    pub fn validate(&self, target: &MuseConfig) -> Result<(), String> {
        self.validate_standalone()?;
        if self.hidden_size != target.hidden_size {
            return Err(format!(
                "dflash hidden_size={} != target hidden_size={}",
                self.hidden_size, target.hidden_size
            ));
        }
        if self.vocab_size != target.vocab_size {
            return Err(format!(
                "dflash vocab_size={} != target vocab_size={}",
                self.vocab_size, target.vocab_size
            ));
        }
        for &tl in &self.target_layers {
            if tl >= target.n_layers {
                return Err(format!(
                    "dflash target_layer {tl} >= target n_layers {}",
                    target.n_layers
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub const fn n_conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    #[inline]
    pub const fn conv_proj_dim(&self) -> usize {
        2 * self.conv_kernel_size * self.n_conv_groups()
    }

    #[inline]
    pub const fn max_draft_tokens(&self) -> usize {
        self.block_size - 1
    }

    #[inline]
    pub const fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    #[inline]
    pub fn is_swa_layer(&self, layer_idx: usize) -> bool {
        self.sliding_window_pattern
            .get(layer_idx)
            .copied()
            .unwrap_or(true)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MuseRuntimeConfig {
    pub max_context: usize,
    pub max_slots: usize,
    pub kv_quant: MuseKvQuant,
    pub host_stage_token_embd: bool,
    pub enable_dflash2: bool,
    pub dflash2_n_max: usize,
    pub enable_hybridspec: bool,
    pub enable_cuda_graphs: bool,
    pub deterministic: bool,
    pub hist1024_sampling: bool,
    pub lora_path: Option<PathBuf>,
    pub enable_ptxgen: bool,
}

impl Default for MuseRuntimeConfig {
    fn default() -> Self {
        Self {
            max_context: 32_768,
            max_slots: 4,
            kv_quant: MuseKvQuant::Q8_0,
            host_stage_token_embd: true,
            enable_dflash2: true,
            dflash2_n_max: DFLASH2_DEFAULT_BLOCK_SIZE - 1,
            enable_hybridspec: true,
            enable_cuda_graphs: true,
            deterministic: false,
            hist1024_sampling: false,
            lora_path: None,
            enable_ptxgen: false,
        }
    }
}

impl MuseRuntimeConfig {
    pub fn parse_hist1024_env_with<F>(mut get: F) -> Result<bool, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let Some(raw) = get("TI_MUSE_HIST1024") else {
            return Ok(false);
        };
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "" | "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(format!(
                "invalid TI_MUSE_HIST1024={raw:?} (expected 1|0|true|false|on|off)"
            )),
        }
    }

    pub fn parse_ptxgen_env_with<F>(mut get: F) -> Result<bool, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let Some(raw) = get("TI_PTXGEN") else {
            return Ok(false);
        };
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "" | "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(format!(
                "invalid TI_PTXGEN={raw:?} (expected 1|0|true|false|on|off)"
            )),
        }
    }

    pub fn hist1024_from_env() -> Result<bool, String> {
        Self::parse_hist1024_env_with(|k| std::env::var(k).ok())
    }

    pub fn ptxgen_from_env() -> Result<bool, String> {
        Self::parse_ptxgen_env_with(|k| std::env::var(k).ok())
    }

    pub fn from_env_with<F>(mut get: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut cfg = Self::default();
        cfg.hist1024_sampling = Self::parse_hist1024_env_with(&mut get)?;
        cfg.enable_ptxgen = Self::parse_ptxgen_env_with(&mut get)?;
        if let Some(raw) = get("TI_MUSE_LORA") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                cfg.lora_path = Some(PathBuf::from(trimmed));
            }
        }
        Ok(cfg)
    }

    pub fn from_env() -> Result<Self, String> {
        Self::from_env_with(|k| std::env::var(k).ok())
    }
    pub fn validate(&self, cfg: &MuseConfig) -> Result<(), String> {
        if self.max_context == 0 || self.max_context > cfg.max_context {
            return Err(format!(
                "invalid runtime max_context={} (model max {})",
                self.max_context, cfg.max_context
            ));
        }
        if self.max_slots == 0 || self.max_slots > 64 {
            return Err(format!("invalid runtime max_slots={}", self.max_slots));
        }
        if self.enable_dflash2 && self.dflash2_n_max == 0 {
            return Err("enable_dflash2=true requires dflash2_n_max >= 1".to_string());
        }
        Ok(())
    }

    #[inline]
    pub const fn resolve_host_stage_token_embd_with_policy(
        &self,
        token_embd: &MuseTensorSpec,
        policy: MuseTokenEmbdPolicy,
    ) -> bool {
        policy.should_host_stage(
            token_embd.ggml_type,
            token_embd.nbytes,
            self.host_stage_token_embd,
        )
    }

    pub fn resolve_host_stage_token_embd(&self, token_embd: &MuseTensorSpec) -> bool {
        let policy = MuseTokenEmbdPolicy::from_env().unwrap_or(MuseTokenEmbdPolicy::Auto);
        self.resolve_host_stage_token_embd_with_policy(token_embd, policy)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseTensorSpec {
    pub name: String,
    pub ggml_type: GgmlType,
    pub dims: Vec<u64>,
    pub nbytes: usize,
    pub rows: usize,
    pub cols: usize,
}

impl MuseTensorSpec {
    #[inline]
    pub const fn requires_host_embd_by_default(&self) -> bool {
        matches!(self.ggml_type, GgmlType::BF16 | GgmlType::F32)
            || self.nbytes >= MUSE_HOST_EMBD_AUTO_BYTES_THRESHOLD
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseLayerTensors {
    pub layer_idx: usize,
    pub is_swa: bool,
    pub attn_norm: MuseTensorSpec,
    pub post_attention_norm: MuseTensorSpec,
    pub attn_q: MuseTensorSpec,
    pub attn_k: MuseTensorSpec,
    pub attn_v: MuseTensorSpec,
    pub attn_gate: MuseTensorSpec,
    pub attn_output: MuseTensorSpec,
    pub attn_q_norm: MuseTensorSpec,
    pub attn_k_norm: MuseTensorSpec,
    pub ffn_norm: MuseTensorSpec,
    pub post_ffw_norm: MuseTensorSpec,
    pub ffn_gate: MuseTensorSpec,
    pub ffn_up: MuseTensorSpec,
    pub ffn_down: MuseTensorSpec,
}

impl MuseLayerTensors {
    pub fn total_bytes(&self) -> usize {
        self.attn_norm.nbytes
            + self.post_attention_norm.nbytes
            + self.attn_q.nbytes
            + self.attn_k.nbytes
            + self.attn_v.nbytes
            + self.attn_gate.nbytes
            + self.attn_output.nbytes
            + self.attn_q_norm.nbytes
            + self.attn_k_norm.nbytes
            + self.ffn_norm.nbytes
            + self.post_ffw_norm.nbytes
            + self.ffn_gate.nbytes
            + self.ffn_up.nbytes
            + self.ffn_down.nbytes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseTensorMap {
    pub token_embd: MuseTensorSpec,
    pub output: MuseTensorSpec,
    pub output_norm: MuseTensorSpec,
    pub layers: Vec<MuseLayerTensors>,
    pub total_tensor_count: usize,
    pub total_bytes: usize,
}

impl MuseTensorMap {
    pub fn from_gguf(m: &GgufModel, cfg: &MuseConfig) -> Result<Self, String> {
        cfg.validate()?;
        let d = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let hd = cfg.head_dim;
        let ff = cfg.ffn_size;
        let vocab = cfg.vocab_size;

        let token_embd = require_2d(m, "token_embd.weight", d, vocab)?;
        let output = require_2d(m, "output.weight", d, vocab)?;
        let output_norm = require_1d(m, "output_norm.weight", d)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut total_bytes = token_embd.nbytes + output.nbytes + output_norm.nbytes;

        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let layer = MuseLayerTensors {
                layer_idx: il,
                is_swa: cfg.is_swa_layer(il),
                attn_norm: require_1d(m, &format!("{p}.attn_norm.weight"), d)?,
                post_attention_norm: require_1d(m, &format!("{p}.post_attention_norm.weight"), d)?,
                attn_q: require_2d(m, &format!("{p}.attn_q.weight"), d, qd)?,
                attn_k: require_2d(m, &format!("{p}.attn_k.weight"), d, kvd)?,
                attn_v: require_2d(m, &format!("{p}.attn_v.weight"), d, kvd)?,
                attn_gate: require_2d(m, &format!("{p}.attn_gate.weight"), d, qd)?,
                attn_output: require_2d(m, &format!("{p}.attn_output.weight"), qd, d)?,
                attn_q_norm: require_1d(m, &format!("{p}.attn_q_norm.weight"), hd)?,
                attn_k_norm: require_1d(m, &format!("{p}.attn_k_norm.weight"), hd)?,
                ffn_norm: require_1d(m, &format!("{p}.ffn_norm.weight"), d)?,
                post_ffw_norm: require_1d(m, &format!("{p}.post_ffw_norm.weight"), d)?,
                ffn_gate: require_2d(m, &format!("{p}.ffn_gate.weight"), d, ff)?,
                ffn_up: require_2d(m, &format!("{p}.ffn_up.weight"), d, ff)?,
                ffn_down: require_2d(m, &format!("{p}.ffn_down.weight"), ff, d)?,
            };
            total_bytes = total_bytes
                .checked_add(layer.total_bytes())
                .ok_or_else(|| "MuseTensorMap total_bytes overflow".to_string())?;
            layers.push(layer);
        }

        let total_tensor_count = 3 + cfg.n_layers * 14;
        Ok(Self {
            token_embd,
            output,
            output_norm,
            layers,
            total_tensor_count,
            total_bytes,
        })
    }

    #[inline]
    pub fn active_vram_weight_bytes(&self, host_stage_token_embd: bool) -> usize {
        if host_stage_token_embd {
            self.total_bytes.saturating_sub(self.token_embd.nbytes)
        } else {
            self.total_bytes
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFlash2LayerTensors {
    pub layer_idx: usize,
    pub attn_norm: MuseTensorSpec,
    pub ffn_norm: MuseTensorSpec,
    pub attn_q_norm: MuseTensorSpec,
    pub attn_k_norm: MuseTensorSpec,
    pub attn_q: MuseTensorSpec,
    pub attn_k: MuseTensorSpec,
    pub attn_v: MuseTensorSpec,
    pub attn_output: MuseTensorSpec,
    pub attn_conv_base: MuseTensorSpec,
    pub attn_conv_proj: MuseTensorSpec,
    pub ffn_gate: MuseTensorSpec,
    pub ffn_up: MuseTensorSpec,
    pub ffn_down: MuseTensorSpec,
    pub ffn_conv_base: MuseTensorSpec,
    pub ffn_conv_proj: MuseTensorSpec,
}

impl DFlash2LayerTensors {
    pub fn total_bytes(&self) -> usize {
        self.attn_norm.nbytes
            + self.ffn_norm.nbytes
            + self.attn_q_norm.nbytes
            + self.attn_k_norm.nbytes
            + self.attn_q.nbytes
            + self.attn_k.nbytes
            + self.attn_v.nbytes
            + self.attn_output.nbytes
            + self.attn_conv_base.nbytes
            + self.attn_conv_proj.nbytes
            + self.ffn_gate.nbytes
            + self.ffn_up.nbytes
            + self.ffn_down.nbytes
            + self.ffn_conv_base.nbytes
            + self.ffn_conv_proj.nbytes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFlash2TensorMap {
    pub enc_output_norm: MuseTensorSpec,
    pub output_norm: MuseTensorSpec,
    pub fc: MuseTensorSpec,
    pub selector_hidden: MuseTensorSpec,
    pub selector_predecessor: MuseTensorSpec,
    pub selector_successor: MuseTensorSpec,
    pub layers: Vec<DFlash2LayerTensors>,
    pub total_tensor_count: usize,
    pub total_bytes: usize,
}

impl DFlash2TensorMap {
    pub fn from_gguf(m: &GgufModel, cfg: &DFlash2Config) -> Result<Self, String> {
        cfg.validate_standalone()?;
        let d = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let hd = cfg.head_dim;
        let ff = cfg.ffn_size;
        let vocab = cfg.vocab_size;
        let rank = cfg.selector_rank;
        let fc_in = cfg
            .target_layers
            .len()
            .checked_mul(d)
            .ok_or_else(|| "dflash fc_in overflow".to_string())?;
        let conv_k = cfg.conv_kernel_size;
        let conv_proj_dim = cfg.conv_proj_dim();

        let enc_output_norm = require_1d(m, "enc.output_norm.weight", d)?;
        let output_norm = require_1d(m, "output_norm.weight", d)?;
        let fc = require_2d(m, "fc.weight", fc_in, d)?;
        let selector_hidden = require_2d(m, "selector_hidden.weight", d, rank)?;
        let selector_predecessor = require_2d(m, "selector_predecessor.weight", rank, vocab)?;
        let selector_successor = require_2d(m, "selector_successor.weight", rank, vocab)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut total_bytes = enc_output_norm.nbytes
            + output_norm.nbytes
            + fc.nbytes
            + selector_hidden.nbytes
            + selector_predecessor.nbytes
            + selector_successor.nbytes;

        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let layer = DFlash2LayerTensors {
                layer_idx: il,
                attn_norm: require_1d(m, &format!("{p}.attn_norm.weight"), d)?,
                ffn_norm: require_1d(m, &format!("{p}.ffn_norm.weight"), d)?,
                attn_q_norm: require_1d(m, &format!("{p}.attn_q_norm.weight"), hd)?,
                attn_k_norm: require_1d(m, &format!("{p}.attn_k_norm.weight"), hd)?,
                attn_q: require_2d(m, &format!("{p}.attn_q.weight"), d, qd)?,
                attn_k: require_2d(m, &format!("{p}.attn_k.weight"), d, kvd)?,
                attn_v: require_2d(m, &format!("{p}.attn_v.weight"), d, kvd)?,
                attn_output: require_2d(m, &format!("{p}.attn_output.weight"), qd, d)?,
                attn_conv_base: require_3d(m, &format!("{p}.attn_conv_base"), d, conv_k, 2)?,
                attn_conv_proj: require_2d(
                    m,
                    &format!("{p}.attn_conv_proj.weight"),
                    d,
                    conv_proj_dim,
                )?,
                ffn_gate: require_2d(m, &format!("{p}.ffn_gate.weight"), d, ff)?,
                ffn_up: require_2d(m, &format!("{p}.ffn_up.weight"), d, ff)?,
                ffn_down: require_2d(m, &format!("{p}.ffn_down.weight"), ff, d)?,
                ffn_conv_base: require_3d(m, &format!("{p}.ffn_conv_base"), d, conv_k, 2)?,
                ffn_conv_proj: require_2d(
                    m,
                    &format!("{p}.ffn_conv_proj.weight"),
                    d,
                    conv_proj_dim,
                )?,
            };
            total_bytes = total_bytes
                .checked_add(layer.total_bytes())
                .ok_or_else(|| "DFlash2TensorMap total_bytes overflow".to_string())?;
            layers.push(layer);
        }

        let total_tensor_count = 6 + cfg.n_layers * 15;
        Ok(Self {
            enc_output_norm,
            output_norm,
            fc,
            selector_hidden,
            selector_predecessor,
            selector_successor,
            layers,
            total_tensor_count,
            total_bytes,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseVramBudget {
    pub target_weights_bytes: usize,
    pub host_staged_embd_bytes: usize,
    pub dflash2_weights_bytes: usize,
    pub target_swa_kv_bytes: usize,
    pub target_full_kv_bytes: usize,
    pub dflash2_kv_bytes: usize,
    pub scratch_and_runtime_bytes: usize,
    pub total_vram_bytes: usize,
    pub total_vram_mib: usize,
    pub zone_b_bytes: usize,
    pub optane_dax_bytes: usize,
    pub fits_target_cap: bool,
    pub fits_hard_cap: bool,
}

pub fn plan_muse_vram_budget(
    cfg: &MuseConfig,
    target_map: &MuseTensorMap,
    dflash_cfg: Option<&DFlash2Config>,
    dflash_map: Option<&DFlash2TensorMap>,
    rt: &MuseRuntimeConfig,
) -> Result<MuseVramBudget, String> {
    cfg.validate()?;
    rt.validate(cfg)?;

    let target_weights_bytes = target_map.active_vram_weight_bytes(rt.host_stage_token_embd);
    let host_staged_embd_bytes = if rt.host_stage_token_embd {
        target_map.token_embd.nbytes
    } else {
        0
    };
    let dflash2_weights_bytes = if rt.enable_dflash2 {
        dflash_map.map_or(0, |dm| dm.total_bytes)
    } else {
        0
    };

    let bytes_per_head = rt.kv_quant.bytes_per_head_token(cfg.head_dim)?;
    let target_kv_per_layer_tok = 2usize
        .checked_mul(cfg.n_kv_heads)
        .and_then(|v| v.checked_mul(bytes_per_head))
        .ok_or_else(|| "target kv per token overflow".to_string())?;

    let swa_slots_per_seq = muse_swa_ring_slots(cfg.sliding_window, rt.max_context);
    let target_swa_kv_bytes = cfg
        .num_swa_layers()
        .checked_mul(rt.max_slots)
        .and_then(|v| v.checked_mul(swa_slots_per_seq))
        .and_then(|v| v.checked_mul(target_kv_per_layer_tok))
        .ok_or_else(|| "target_swa_kv_bytes overflow".to_string())?;

    let target_full_kv_bytes = cfg
        .num_full_layers()
        .checked_mul(rt.max_context)
        .and_then(|v| v.checked_mul(target_kv_per_layer_tok))
        .ok_or_else(|| "target_full_kv_bytes overflow".to_string())?;

    let dflash2_kv_bytes = if let (true, Some(dc)) = (rt.enable_dflash2, dflash_cfg) {
        let df_head_bytes = rt.kv_quant.bytes_per_head_token(dc.head_dim)?;
        let df_per_layer_tok = 2usize
            .checked_mul(dc.n_kv_heads)
            .and_then(|v| v.checked_mul(df_head_bytes))
            .ok_or_else(|| "dflash kv per token overflow".to_string())?;
        let df_window = dc.sliding_window.min(rt.max_context);
        dc.n_layers
            .checked_mul(rt.max_slots)
            .and_then(|v| v.checked_mul(df_window))
            .and_then(|v| v.checked_mul(df_per_layer_tok))
            .ok_or_else(|| "dflash2_kv_bytes overflow".to_string())?
    } else {
        0
    };

    let scratch_and_runtime_bytes = MUSE_SCRATCH_BASE_BYTES + MUSE_CUDA_CONTEXT_OVERHEAD_BYTES;
    let total_vram_bytes = target_weights_bytes
        .checked_add(dflash2_weights_bytes)
        .and_then(|v| v.checked_add(target_swa_kv_bytes))
        .and_then(|v| v.checked_add(target_full_kv_bytes))
        .and_then(|v| v.checked_add(dflash2_kv_bytes))
        .and_then(|v| v.checked_add(scratch_and_runtime_bytes))
        .ok_or_else(|| "total_vram_bytes overflow".to_string())?;

    let total_vram_mib = total_vram_bytes.div_ceil(1024 * 1024);
    let fits_target_cap = total_vram_mib <= MUSE_VRAM_TARGET_CAP_MIB;
    let fits_hard_cap = total_vram_mib <= MUSE_VRAM_HARD_CAP_MIB;

    let budget = MuseVramBudget {
        target_weights_bytes,
        host_staged_embd_bytes,
        dflash2_weights_bytes,
        target_swa_kv_bytes,
        target_full_kv_bytes,
        dflash2_kv_bytes,
        scratch_and_runtime_bytes,
        total_vram_bytes,
        total_vram_mib,
        zone_b_bytes: 0,
        optane_dax_bytes: 0,
        fits_target_cap,
        fits_hard_cap,
    };

    if !budget.fits_hard_cap {
        return Err(format!(
            "Muse VRAM budget {} MiB exceeds hard cap {} MiB",
            budget.total_vram_mib, MUSE_VRAM_HARD_CAP_MIB
        ));
    }
    Ok(budget)
}

pub fn is_supported_muse_ggml_type(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q8_0
            | GgmlType::Q2_0
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ1_S
            | GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
    )
}

pub fn trim_trailing_unit_dims(dims: &[u64]) -> Vec<u64> {
    let mut end = dims.len();
    while end > 1 && dims[end - 1] == 1 {
        end -= 1;
    }
    dims[..end].to_vec()
}

fn require_1d(m: &GgufModel, name: &str, expected_len: usize) -> Result<MuseTensorSpec, String> {
    let info = m
        .tensor_info(name)
        .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
    if !is_supported_muse_ggml_type(info.ggml_type) {
        return Err(format!(
            "tensor {name} has unsupported ggml_type {:?}",
            info.ggml_type
        ));
    }
    let dims = trim_trailing_unit_dims(&info.dims);
    if dims.len() != 1 || dims[0] as usize != expected_len {
        return Err(format!(
            "tensor {name} dims {:?} (trimmed {:?}) != [{expected_len}]",
            info.dims, dims
        ));
    }
    Ok(MuseTensorSpec {
        name: info.name.clone(),
        ggml_type: info.ggml_type,
        dims,
        nbytes: info.nbytes,
        rows: 1,
        cols: expected_len,
    })
}

fn require_2d(
    m: &GgufModel,
    name: &str,
    expected_ne0: usize,
    expected_ne1: usize,
) -> Result<MuseTensorSpec, String> {
    let info = m
        .tensor_info(name)
        .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
    if !is_supported_muse_ggml_type(info.ggml_type) {
        return Err(format!(
            "tensor {name} has unsupported ggml_type {:?}",
            info.ggml_type
        ));
    }
    let dims = trim_trailing_unit_dims(&info.dims);
    if dims.len() != 2 || dims[0] as usize != expected_ne0 || dims[1] as usize != expected_ne1 {
        return Err(format!(
            "tensor {name} dims {:?} (trimmed {:?}) != [{expected_ne0}, {expected_ne1}]",
            info.dims, dims
        ));
    }
    Ok(MuseTensorSpec {
        name: info.name.clone(),
        ggml_type: info.ggml_type,
        dims,
        nbytes: info.nbytes,
        rows: expected_ne1,
        cols: expected_ne0,
    })
}

fn require_3d(
    m: &GgufModel,
    name: &str,
    expected_ne0: usize,
    expected_ne1: usize,
    expected_ne2: usize,
) -> Result<MuseTensorSpec, String> {
    let info = m
        .tensor_info(name)
        .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
    if !is_supported_muse_ggml_type(info.ggml_type) {
        return Err(format!(
            "tensor {name} has unsupported ggml_type {:?}",
            info.ggml_type
        ));
    }
    let dims = trim_trailing_unit_dims(&info.dims);
    if dims.len() != 3
        || dims[0] as usize != expected_ne0
        || dims[1] as usize != expected_ne1
        || dims[2] as usize != expected_ne2
    {
        return Err(format!(
            "tensor {name} dims {:?} (trimmed {:?}) != [{expected_ne0}, {expected_ne1}, {expected_ne2}]",
            info.dims, dims
        ));
    }
    Ok(MuseTensorSpec {
        name: info.name.clone(),
        ggml_type: info.ggml_type,
        dims,
        nbytes: info.nbytes,
        rows: expected_ne1 * expected_ne2,
        cols: expected_ne0,
    })
}

fn meta_usize(m: &GgufModel, key: &str) -> Result<usize, String> {
    let v = m
        .meta(key)
        .and_then(GgufValue::as_u64)
        .ok_or_else(|| format!("GGUF missing integer metadata {key}"))?;
    usize::try_from(v).map_err(|_| format!("GGUF metadata {key}={v} overflows usize"))
}

fn meta_usize_opt(m: &GgufModel, key: &str) -> Option<usize> {
    m.meta(key)
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn meta_i32_opt(m: &GgufModel, key: &str) -> Option<i32> {
    m.meta(key).and_then(GgufValue::as_i32)
}

fn meta_f32_opt(m: &GgufModel, key: &str) -> Option<f32> {
    m.meta(key).and_then(GgufValue::as_f32)
}

fn meta_bool_vec(m: &GgufModel, key: &str) -> Option<Vec<bool>> {
    match m.meta(key)? {
        GgufValue::Array(GgufArray::Bool(v)) => Some(v.clone()),
        GgufValue::Array(GgufArray::U8(v)) => Some(v.iter().map(|&b| b != 0).collect()),
        GgufValue::Array(GgufArray::U32(v)) => Some(v.iter().map(|&b| b != 0).collect()),
        GgufValue::Array(GgufArray::I32(v)) => Some(v.iter().map(|&b| b != 0).collect()),
        _ => None,
    }
}

fn meta_usize_vec(m: &GgufModel, key: &str) -> Option<Vec<usize>> {
    match m.meta(key)? {
        GgufValue::Array(GgufArray::U32(v)) => Some(v.iter().map(|&x| x as usize).collect()),
        GgufValue::Array(GgufArray::I32(v)) => {
            let mut out = Vec::with_capacity(v.len());
            for &x in v {
                if x < 0 {
                    return None;
                }
                out.push(x as usize);
            }
            Some(out)
        }
        GgufValue::Array(GgufArray::U64(v)) => {
            let mut out = Vec::with_capacity(v.len());
            for &x in v {
                out.push(usize::try_from(x).ok()?);
            }
            Some(out)
        }
        GgufValue::Array(GgufArray::I64(v)) => {
            let mut out = Vec::with_capacity(v.len());
            for &x in v {
                if x < 0 {
                    return None;
                }
                out.push(usize::try_from(x).ok()?);
            }
            Some(out)
        }
        _ => None,
    }
}
