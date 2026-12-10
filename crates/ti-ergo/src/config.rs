use std::io;
use std::path::PathBuf;

use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};
use ti_moe::dax_throttle::{
    DaxThrottleConfig, DEFAULT_DAX_MAX_READ_MB_PER_S, DEFAULT_DAX_THROTTLE_TEMP_C,
};
use ti_moe::vcache_policy::VcacheMode;

pub const ERGO_CUDA_SLAB_BYTES: usize = 2 * 1024 * 1024;
pub const ERGO_VRAM_HARD_CAP_MIB: usize = 21_504;
pub const ERGO_SYS_RAM_HARD_CAP_MIB: usize = 145 * 1024;
pub const ERGO_ZONE_A_CAP_MIB: usize = 127 * 1024;
pub const ERGO_DEFAULT_CUDA_OVERHEAD_MIB: usize = 1024;
pub const ERGO_DEFAULT_ROUTED_SCALE: f32 = 2.828;
pub const ERGO_DEFAULT_RMS_EPS: f32 = 1e-12;
pub const ERGO_DEFAULT_ROPE_THETA: f32 = 1_000_000.0;
pub const ERGO_DEFAULT_SWA_WINDOW: usize = 512;
pub const ERGO_DEFAULT_GLOBAL_INTERVAL: usize = 4;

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
    align_up(v, ERGO_CUDA_SLAB_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErgoAttentionKind {
    SlidingWindow { window: usize },
    GlobalNoPe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErgoMlpKind {
    Dense,
    SparseMoE,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ErgoConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub sliding_window: usize,
    pub global_attn_interval: usize,
    pub is_swa: Vec<bool>,
    pub num_dense_blocks: usize,
    pub first_dense_intermediate_size: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub tokenizer_pre: String,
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

fn opt_usize(m: &GgufModel, k: &str, default: usize) -> usize {
    m.meta(k)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default)
}

fn opt_f32(m: &GgufModel, k: &str, default: f32) -> f32 {
    m.meta(k).and_then(|v| v.as_f32()).unwrap_or(default)
}

fn opt_bool(m: &GgufModel, k: &str, default: bool) -> bool {
    m.meta(k).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn val_bool_vec(v: &GgufValue) -> Option<Vec<bool>> {
    match v {
        GgufValue::Array(GgufArray::Bool(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U8(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        _ => None,
    }
}

impl ErgoConfig {
    pub fn official_1t() -> Self {
        let n_layer = 64usize;
        let is_swa: Vec<bool> = (0..n_layer)
            .map(|il| (il + 1) % ERGO_DEFAULT_GLOBAL_INTERVAL != 0)
            .collect();
        Self {
            n_layer,
            n_embd: 8192,
            vocab_size: 262_144,
            context_length: 1_048_576,
            n_head: 64,
            n_head_kv: 8,
            head_dim: 128,
            rms_eps: ERGO_DEFAULT_RMS_EPS,
            rope_freq_base: ERGO_DEFAULT_ROPE_THETA,
            sliding_window: ERGO_DEFAULT_SWA_WINDOW,
            global_attn_interval: ERGO_DEFAULT_GLOBAL_INTERVAL,
            is_swa,
            num_dense_blocks: 1,
            first_dense_intermediate_size: 32_768,
            n_expert: 256,
            n_expert_used: 8,
            n_ff_exp: 4096,
            n_ff_shexp: 8192,
            routed_scaling_factor: ERGO_DEFAULT_ROUTED_SCALE,
            norm_topk_prob: true,
            tokenizer_pre: "ergo".to_string(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_layer == 0 {
            return Err("ergo n_layer must be > 0".to_string());
        }
        if self.n_embd == 0 || self.vocab_size == 0 || self.context_length == 0 {
            return Err(format!(
                "invalid ergo dims: n_embd={} vocab={} ctx={}",
                self.n_embd, self.vocab_size, self.context_length
            ));
        }
        if self.n_head == 0
            || self.n_head_kv == 0
            || self.head_dim == 0
            || self.n_head % self.n_head_kv != 0
            || self.head_dim % 2 != 0
        {
            return Err(format!(
                "invalid ergo GQA config: n_head={} n_head_kv={} head_dim={}",
                self.n_head, self.n_head_kv, self.head_dim
            ));
        }
        if self.is_swa.len() != self.n_layer {
            return Err(format!(
                "ergo is_swa len {} != n_layer {}",
                self.is_swa.len(),
                self.n_layer
            ));
        }
        if self.is_swa.iter().any(|&s| s) && self.sliding_window == 0 {
            return Err("ergo sliding_window must be > 0 when SWA layers exist".to_string());
        }
        if self.num_dense_blocks > self.n_layer {
            return Err(format!(
                "ergo num_dense_blocks {} > n_layer {}",
                self.num_dense_blocks, self.n_layer
            ));
        }
        if self.num_dense_blocks > 0 && self.first_dense_intermediate_size == 0 {
            return Err("ergo first_dense_intermediate_size must be > 0".to_string());
        }
        if self.num_dense_blocks < self.n_layer {
            if self.n_expert == 0
                || self.n_expert_used == 0
                || self.n_expert_used > self.n_expert
                || self.n_ff_exp == 0
                || self.n_ff_shexp == 0
            {
                return Err(format!(
                    "invalid ergo MoE config: experts={} used={} ff_exp={} ff_shexp={}",
                    self.n_expert, self.n_expert_used, self.n_ff_exp, self.n_ff_shexp
                ));
            }
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(format!("invalid ergo rms_eps {}", self.rms_eps));
        }
        if !self.rope_freq_base.is_finite() || self.rope_freq_base <= 0.0 {
            return Err(format!("invalid ergo rope_freq_base {}", self.rope_freq_base));
        }
        if !self.routed_scaling_factor.is_finite() || self.routed_scaling_factor <= 0.0 {
            return Err(format!(
                "invalid ergo routed_scaling_factor {}",
                self.routed_scaling_factor
            ));
        }
        Ok(())
    }

    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let arch = req(m, "general.architecture")?
            .as_str()
            .unwrap_or_default();
        if arch != "ergo" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected general.architecture=ergo, got {arch}"),
            ));
        }

        let n_layer = req_usize(m, "ergo.block_count")?;
        let n_embd = req_usize(m, "ergo.embedding_length")?;
        let context_length = req_usize(m, "ergo.context_length")?;
        let n_head = req_usize(m, "ergo.attention.head_count")?;
        let n_head_kv = req_usize(m, "ergo.attention.head_count_kv")?;
        let head_dim = opt_usize(m, "ergo.attention.key_length", n_embd / n_head.max(1));
        let rms_eps = opt_f32(
            m,
            "ergo.attention.layer_norm_rms_epsilon",
            ERGO_DEFAULT_RMS_EPS,
        );
        let rope_freq_base = opt_f32(m, "ergo.rope.freq_base", ERGO_DEFAULT_ROPE_THETA);
        let sliding_window = opt_usize(m, "ergo.attention.sliding_window", ERGO_DEFAULT_SWA_WINDOW);
        let global_attn_interval = opt_usize(
            m,
            "ergo.attention.global_interval",
            ERGO_DEFAULT_GLOBAL_INTERVAL,
        )
        .max(1);

        let is_swa = if let Some(v) = m.meta("ergo.attention.is_swa").and_then(val_bool_vec) {
            if v.len() < n_layer {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("ergo.attention.is_swa len {} < block_count {n_layer}", v.len()),
                ));
            }
            v[..n_layer].to_vec()
        } else {
            (0..n_layer)
                .map(|il| (il + 1) % global_attn_interval != 0)
                .collect()
        };

        let num_dense_blocks = opt_usize(m, "ergo.leading_dense_block_count", 1);
        let first_dense_intermediate_size = opt_usize(
            m,
            "ergo.feed_forward_length",
            opt_usize(m, "ergo.first_dense_intermediate_size", 32_768),
        );
        let n_expert = req_usize(m, "ergo.expert_count")?;
        let n_expert_used = req_usize(m, "ergo.expert_used_count")?;
        let n_ff_exp = req_usize(m, "ergo.expert_feed_forward_length")?;
        let n_ff_shexp = opt_usize(
            m,
            "ergo.expert_shared_feed_forward_length",
            n_embd,
        );
        let routed_scaling_factor = opt_f32(
            m,
            "ergo.expert_weights_scale",
            ERGO_DEFAULT_ROUTED_SCALE,
        );
        let norm_topk_prob = opt_bool(m, "ergo.expert_weights_norm", true);

        let vocab_size = if let Some(info) = m.tensor_info("token_embd.weight") {
            if info.dims.len() >= 2 {
                info.dims[1] as usize
            } else {
                0
            }
        } else {
            m.meta("tokenizer.ggml.tokens")
                .and_then(|v| v.as_str_slice())
                .map(|s| s.len())
                .unwrap_or(0)
        };
        if vocab_size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "could not determine ergo vocab_size from token_embd.weight or tokenizer",
            ));
        }

        let tokenizer_pre = m
            .meta("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("ergo")
            .to_string();

        let cfg = Self {
            n_layer,
            n_embd,
            vocab_size,
            context_length,
            n_head,
            n_head_kv,
            head_dim,
            rms_eps,
            rope_freq_base,
            sliding_window,
            global_attn_interval,
            is_swa,
            num_dense_blocks,
            first_dense_intermediate_size,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            routed_scaling_factor,
            norm_topk_prob,
            tokenizer_pre,
        };
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(cfg)
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    #[inline]
    pub fn is_swa_layer(&self, il: usize) -> bool {
        il < self.is_swa.len() && self.is_swa[il]
    }

    #[inline]
    pub fn is_dense_layer(&self, il: usize) -> bool {
        il < self.num_dense_blocks
    }

    #[inline]
    pub fn attn_kind(&self, il: usize) -> ErgoAttentionKind {
        if self.is_swa_layer(il) {
            ErgoAttentionKind::SlidingWindow {
                window: self.sliding_window,
            }
        } else {
            ErgoAttentionKind::GlobalNoPe
        }
    }

    #[inline]
    pub fn mlp_kind(&self, il: usize) -> ErgoMlpKind {
        if self.is_dense_layer(il) {
            ErgoMlpKind::Dense
        } else {
            ErgoMlpKind::SparseMoE
        }
    }

    #[inline]
    pub fn n_swa_layers(&self) -> usize {
        self.is_swa.iter().filter(|&&s| s).count()
    }

    #[inline]
    pub fn n_global_layers(&self) -> usize {
        self.n_layer.saturating_sub(self.n_swa_layers())
    }

    #[inline]
    pub fn n_moe_layers(&self) -> usize {
        self.n_layer.saturating_sub(self.num_dense_blocks)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErgoTensorSpec {
    pub name: String,
    pub ty: GgmlType,
    pub nbytes: usize,
    pub dims: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ErgoLayerMlpTensors {
    Dense {
        ffn_up: ErgoTensorSpec,
        ffn_down: ErgoTensorSpec,
    },
    SparseMoE {
        ffn_gate_inp: ErgoTensorSpec,
        ffn_gate_bias: Option<ErgoTensorSpec>,
        ffn_up_exps: ErgoTensorSpec,
        ffn_down_exps: ErgoTensorSpec,
        ffn_exp_post_norm: Option<ErgoTensorSpec>,
        ffn_up_shexp: ErgoTensorSpec,
        ffn_down_shexp: ErgoTensorSpec,
        ffn_shexp_post_norm: Option<ErgoTensorSpec>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErgoLayerTensors {
    pub layer: usize,
    pub attn_norm: ErgoTensorSpec,
    pub attn_post_norm: ErgoTensorSpec,
    pub attn_res_gate: ErgoTensorSpec,
    pub attn_q: ErgoTensorSpec,
    pub attn_k: ErgoTensorSpec,
    pub attn_v: ErgoTensorSpec,
    pub attn_output: ErgoTensorSpec,
    pub attn_q_norm: ErgoTensorSpec,
    pub attn_k_norm: ErgoTensorSpec,
    pub ffn_norm: ErgoTensorSpec,
    pub ffn_post_norm: ErgoTensorSpec,
    pub ffn_res_gate: ErgoTensorSpec,
    pub mlp: ErgoLayerMlpTensors,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErgoTensorMap {
    pub token_embd: ErgoTensorSpec,
    pub output_norm: ErgoTensorSpec,
    pub output: ErgoTensorSpec,
    pub layers: Vec<ErgoLayerTensors>,
    pub total_dense_bytes: usize,
    pub total_routed_bytes: usize,
}

fn spec_opt(m: &GgufModel, name: &str) -> Option<ErgoTensorSpec> {
    let info = m.tensor_info(name)?;
    Some(ErgoTensorSpec {
        name: name.to_string(),
        ty: info.ggml_type,
        nbytes: info.nbytes,
        dims: info.dims.clone(),
    })
}

fn spec_req(m: &GgufModel, name: &str) -> io::Result<ErgoTensorSpec> {
    spec_opt(m, name).ok_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, format!("missing GGUF tensor {name}"))
    })
}

fn spec_req_any(m: &GgufModel, names: &[&str]) -> io::Result<ErgoTensorSpec> {
    for &name in names {
        if let Some(s) = spec_opt(m, name) {
            return Ok(s);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("missing GGUF tensor (tried {:?})", names),
    ))
}

fn spec_opt_any(m: &GgufModel, names: &[&str]) -> Option<ErgoTensorSpec> {
    for &name in names {
        if let Some(s) = spec_opt(m, name) {
            return Some(s);
        }
    }
    None
}

impl ErgoTensorMap {
    pub fn from_gguf(m: &GgufModel, cfg: &ErgoConfig) -> io::Result<Self> {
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
            let attn_norm = spec_req(m, &format!("blk.{il}.attn_norm.weight"))?;
            let attn_post_norm = spec_req_any(
                m,
                &[
                    &format!("blk.{il}.post_attention_norm.weight"),
                    &format!("blk.{il}.attn_post_norm.weight"),
                ],
            )?;
            let attn_res_gate = spec_req_any(
                m,
                &[
                    &format!("blk.{il}.attn_res_gate.weight"),
                    &format!("blk.{il}.attn_gate_res.weight"),
                ],
            )?;
            let attn_q = spec_req(m, &format!("blk.{il}.attn_q.weight"))?;
            let attn_k = spec_req(m, &format!("blk.{il}.attn_k.weight"))?;
            let attn_v = spec_req(m, &format!("blk.{il}.attn_v.weight"))?;
            let attn_output = spec_req(m, &format!("blk.{il}.attn_output.weight"))?;
            let attn_q_norm = spec_req(m, &format!("blk.{il}.attn_q_norm.weight"))?;
            let attn_k_norm = spec_req(m, &format!("blk.{il}.attn_k_norm.weight"))?;
            let ffn_norm = spec_req(m, &format!("blk.{il}.ffn_norm.weight"))?;
            let ffn_post_norm = spec_req_any(
                m,
                &[
                    &format!("blk.{il}.post_ffw_norm.weight"),
                    &format!("blk.{il}.ffn_post_norm.weight"),
                ],
            )?;
            let ffn_res_gate = spec_req_any(
                m,
                &[
                    &format!("blk.{il}.ffn_res_gate.weight"),
                    &format!("blk.{il}.ffn_gate_res.weight"),
                ],
            )?;

            total_dense_bytes += attn_norm.nbytes
                + attn_post_norm.nbytes
                + attn_res_gate.nbytes
                + attn_q.nbytes
                + attn_k.nbytes
                + attn_v.nbytes
                + attn_output.nbytes
                + attn_q_norm.nbytes
                + attn_k_norm.nbytes
                + ffn_norm.nbytes
                + ffn_post_norm.nbytes
                + ffn_res_gate.nbytes;

            let mlp = if cfg.is_dense_layer(il) {
                let ffn_up = spec_req(m, &format!("blk.{il}.ffn_up.weight"))?;
                let ffn_down = spec_req(m, &format!("blk.{il}.ffn_down.weight"))?;
                total_dense_bytes += ffn_up.nbytes + ffn_down.nbytes;
                ErgoLayerMlpTensors::Dense { ffn_up, ffn_down }
            } else {
                let ffn_gate_inp = spec_req(m, &format!("blk.{il}.ffn_gate_inp.weight"))?;
                let ffn_gate_bias = spec_opt_any(
                    m,
                    &[
                        &format!("blk.{il}.ffn_exp_probs_b.bias"),
                        &format!("blk.{il}.ffn_gate_inp.bias"),
                    ],
                );
                let ffn_up_exps = spec_req(m, &format!("blk.{il}.ffn_up_exps.weight"))?;
                let ffn_down_exps = spec_req(m, &format!("blk.{il}.ffn_down_exps.weight"))?;
                let ffn_exp_post_norm = spec_opt_any(
                    m,
                    &[
                        &format!("blk.{il}.ffn_post_exps_norm.weight"),
                        &format!("blk.{il}.ffn_exp_post_norm.weight"),
                    ],
                );
                let ffn_up_shexp = spec_req(m, &format!("blk.{il}.ffn_up_shexp.weight"))?;
                let ffn_down_shexp = spec_req(m, &format!("blk.{il}.ffn_down_shexp.weight"))?;
                let ffn_shexp_post_norm = spec_opt_any(
                    m,
                    &[
                        &format!("blk.{il}.ffn_post_shexp_norm.weight"),
                        &format!("blk.{il}.ffn_shexp_post_norm.weight"),
                    ],
                );
                total_dense_bytes += ffn_gate_inp.nbytes
                    + ffn_gate_bias.as_ref().map_or(0, |t| t.nbytes)
                    + ffn_exp_post_norm.as_ref().map_or(0, |t| t.nbytes)
                    + ffn_up_shexp.nbytes
                    + ffn_down_shexp.nbytes
                    + ffn_shexp_post_norm.as_ref().map_or(0, |t| t.nbytes);
                total_routed_bytes += ffn_up_exps.nbytes + ffn_down_exps.nbytes;
                ErgoLayerMlpTensors::SparseMoE {
                    ffn_gate_inp,
                    ffn_gate_bias,
                    ffn_up_exps,
                    ffn_down_exps,
                    ffn_exp_post_norm,
                    ffn_up_shexp,
                    ffn_down_shexp,
                    ffn_shexp_post_norm,
                }
            };

            layers.push(ErgoLayerTensors {
                layer: il,
                attn_norm,
                attn_post_norm,
                attn_res_gate,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                ffn_post_norm,
                ffn_res_gate,
                mlp,
            });
        }

        Ok(Self {
            token_embd,
            output_norm,
            output,
            layers,
            total_dense_bytes,
            total_routed_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErgoKvQuant {
    Int8,
    Q8_0,
    F16,
}

impl ErgoKvQuant {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "int8" | "q8" => Some(Self::Int8),
            "q8_0" => Some(Self::Q8_0),
            "f16" | "fp16" => Some(Self::F16),
            _ => None,
        }
    }

    #[inline]
    pub const fn bytes_per_kv_head(self, head_dim: usize) -> usize {
        match self {
            Self::Int8 => head_dim + 4,
            Self::Q8_0 => (head_dim / 32) * 34,
            Self::F16 => head_dim * 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ErgoRuntimeConfig {
    pub deterministic: bool,
    pub cpu_threads: usize,
    pub vram_cap_mib: usize,
    pub sys_ram_cap_mib: usize,
    pub zone_a_cap_mib: usize,
    pub zone_b_spill_max_mib: usize,
    pub vcache_mode: VcacheMode,
    pub vcache_max_swaps: usize,
    pub kv_quant: ErgoKvQuant,
    pub max_context: usize,
    pub max_slots: usize,
    pub optane_max_read_mb_s: u32,
    pub optane_throttle_temp_c: i32,
    pub dspark_path: Option<PathBuf>,
    pub dspark_block_size: usize,
    pub use_col_major_wdown: bool,
    pub use_cuda_graphs: bool,
}

impl Default for ErgoRuntimeConfig {
    fn default() -> Self {
        Self {
            deterministic: false,
            cpu_threads: 12,
            vram_cap_mib: ERGO_VRAM_HARD_CAP_MIB,
            sys_ram_cap_mib: ERGO_SYS_RAM_HARD_CAP_MIB,
            zone_a_cap_mib: ERGO_ZONE_A_CAP_MIB,
            zone_b_spill_max_mib: 0,
            vcache_mode: VcacheMode::Global,
            vcache_max_swaps: 2,
            kv_quant: ErgoKvQuant::Q8_0,
            max_context: 32_768,
            max_slots: 1,
            optane_max_read_mb_s: DEFAULT_DAX_MAX_READ_MB_PER_S,
            optane_throttle_temp_c: DEFAULT_DAX_THROTTLE_TEMP_C,
            dspark_path: None,
            dspark_block_size: 8,
            use_col_major_wdown: true,
            use_cuda_graphs: true,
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

fn parse_env_i32(name: &str, raw: &str) -> Result<i32, String> {
    raw.trim()
        .parse::<i32>()
        .map_err(|e| format!("invalid i32 for {name}: {raw:?} ({e})"))
}

impl ErgoRuntimeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(|k| std::env::var(k).ok())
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
        if let Some(v) = get_ne("TI_ERGO_DETERMINISTIC") {
            cfg.deterministic = parse_env_bool("TI_ERGO_DETERMINISTIC", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_THREADS") {
            cfg.cpu_threads = parse_env_usize("TI_ERGO_THREADS", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_VRAM_CAP_MIB") {
            cfg.vram_cap_mib = parse_env_usize("TI_ERGO_VRAM_CAP_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_SYS_RAM_CAP_MIB") {
            cfg.sys_ram_cap_mib = parse_env_usize("TI_ERGO_SYS_RAM_CAP_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_ZONE_A_CAP_MIB") {
            cfg.zone_a_cap_mib = parse_env_usize("TI_ERGO_ZONE_A_CAP_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_VCACHE_MODE") {
            cfg.vcache_mode = VcacheMode::parse(&v)
                .ok_or_else(|| format!("invalid TI_ERGO_VCACHE_MODE: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_ERGO_VCACHE_MAX_SWAPS") {
            cfg.vcache_max_swaps = parse_env_usize("TI_ERGO_VCACHE_MAX_SWAPS", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_KV_QUANT") {
            cfg.kv_quant = ErgoKvQuant::parse(&v)
                .ok_or_else(|| format!("invalid TI_ERGO_KV_QUANT: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_ERGO_MAX_CONTEXT") {
            cfg.max_context = parse_env_usize("TI_ERGO_MAX_CONTEXT", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_MAX_SLOTS") {
            cfg.max_slots = parse_env_usize("TI_ERGO_MAX_SLOTS", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_OPTANE_MAX_MB_S") {
            cfg.optane_max_read_mb_s = parse_env_u32("TI_ERGO_OPTANE_MAX_MB_S", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_OPTANE_THROTTLE_C") {
            cfg.optane_throttle_temp_c = parse_env_i32("TI_ERGO_OPTANE_THROTTLE_C", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_DSPARK_PATH") {
            cfg.dspark_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_ERGO_DSPARK_BLOCK") {
            cfg.dspark_block_size = parse_env_usize("TI_ERGO_DSPARK_BLOCK", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_COL_MAJOR_WDOWN") {
            cfg.use_col_major_wdown = parse_env_bool("TI_ERGO_COL_MAJOR_WDOWN", &v)?;
        }
        if let Some(v) = get_ne("TI_ERGO_CUDA_GRAPHS") {
            cfg.use_cuda_graphs = parse_env_bool("TI_ERGO_CUDA_GRAPHS", &v)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.cpu_threads == 0 || self.cpu_threads > 64 {
            return Err(format!("TI_ERGO_THREADS ({}) must be in 1..=64", self.cpu_threads));
        }
        if self.vram_cap_mib == 0 || self.vram_cap_mib > ERGO_VRAM_HARD_CAP_MIB {
            return Err(format!(
                "TI_ERGO_VRAM_CAP_MIB ({}) must be in 1..={ERGO_VRAM_HARD_CAP_MIB}",
                self.vram_cap_mib
            ));
        }
        if self.sys_ram_cap_mib == 0 || self.sys_ram_cap_mib > ERGO_SYS_RAM_HARD_CAP_MIB {
            return Err(format!(
                "TI_ERGO_SYS_RAM_CAP_MIB ({}) must be in 1..={ERGO_SYS_RAM_HARD_CAP_MIB}",
                self.sys_ram_cap_mib
            ));
        }
        if self.zone_a_cap_mib == 0 || self.zone_a_cap_mib > ERGO_ZONE_A_CAP_MIB {
            return Err(format!(
                "TI_ERGO_ZONE_A_CAP_MIB ({}) must be in 1..={ERGO_ZONE_A_CAP_MIB}",
                self.zone_a_cap_mib
            ));
        }
        if self.zone_b_spill_max_mib != 0 {
            return Err(format!(
                "Ergo forbids Zone-B spill (got {} MiB)",
                self.zone_b_spill_max_mib
            ));
        }
        if self.max_context == 0 || self.max_slots == 0 || self.max_slots > 32 {
            return Err(format!(
                "invalid ergo context/slots: max_context={} max_slots={}",
                self.max_context, self.max_slots
            ));
        }
        if self.optane_max_read_mb_s == 0
            || self.optane_max_read_mb_s > DEFAULT_DAX_MAX_READ_MB_PER_S
        {
            return Err(format!(
                "TI_ERGO_OPTANE_MAX_MB_S ({}) must be in 1..={DEFAULT_DAX_MAX_READ_MB_PER_S}",
                self.optane_max_read_mb_s
            ));
        }
        if self.optane_throttle_temp_c <= 50 || self.optane_throttle_temp_c > DEFAULT_DAX_THROTTLE_TEMP_C {
            return Err(format!(
                "TI_ERGO_OPTANE_THROTTLE_C ({}) must be in 51..={DEFAULT_DAX_THROTTLE_TEMP_C}",
                self.optane_throttle_temp_c
            ));
        }
        if self.dspark_block_size < 2 || self.dspark_block_size > 16 {
            return Err(format!(
                "TI_ERGO_DSPARK_BLOCK ({}) must be in 2..=16",
                self.dspark_block_size
            ));
        }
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
pub struct ErgoBudgetInput {
    pub dense_vram_bytes: usize,
    pub dspark_vram_bytes: usize,
    pub total_routed_bytes: usize,
    pub mean_expert_bytes: usize,
    pub max_context: usize,
    pub max_slots: usize,
    pub kv_quant: ErgoKvQuant,
    pub vram_cap_bytes: usize,
    pub zone_a_cap_bytes: usize,
    pub sys_ram_cap_bytes: usize,
    pub zone_a_reserve_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub cuda_overhead_bytes: usize,
    pub target_decode_tok_s: f64,
    pub hot_hit_rate: f64,
    pub relu2_active_frac: f64,
    pub optane_max_read_mb_s: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ergo3TierPlan {
    pub dense_vram_bytes: usize,
    pub dspark_vram_bytes: usize,
    pub kv_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub cuda_overhead_bytes: usize,
    pub vcache_vram_bytes: usize,
    pub vcache_slots: usize,
    pub total_vram_bytes: usize,
    pub r4_zone_a_bytes: usize,
    pub zone_a_expert_slots: usize,
    pub zone_b_spill_bytes: usize,
    pub optane_cold_bytes: usize,
    pub optane_cold_experts: usize,
    pub projected_optane_mb_s: f64,
    pub total_sys_ram_bytes: usize,
}

pub fn plan_ergo_3tier_budget(
    cfg: &ErgoConfig,
    inp: &ErgoBudgetInput,
) -> Result<Ergo3TierPlan, String> {
    cfg.validate()?;
    if inp.max_context == 0 || inp.max_slots == 0 {
        return Err("max_context and max_slots must be > 0".to_string());
    }
    if inp.mean_expert_bytes == 0 {
        return Err("mean_expert_bytes must be > 0".to_string());
    }
    if !inp.hot_hit_rate.is_finite() || !(0.0..=1.0).contains(&inp.hot_hit_rate) {
        return Err(format!("hot_hit_rate {} must be in 0.0..=1.0", inp.hot_hit_rate));
    }
    if !inp.relu2_active_frac.is_finite() || !(0.0..=1.0).contains(&inp.relu2_active_frac) {
        return Err(format!(
            "relu2_active_frac {} must be in 0.0..=1.0",
            inp.relu2_active_frac
        ));
    }
    if !inp.target_decode_tok_s.is_finite() || inp.target_decode_tok_s < 0.0 {
        return Err(format!(
            "target_decode_tok_s {} must be finite and >= 0",
            inp.target_decode_tok_s
        ));
    }
    if inp.optane_max_read_mb_s == 0
        || inp.optane_max_read_mb_s > DEFAULT_DAX_MAX_READ_MB_PER_S
    {
        return Err(format!(
            "optane_max_read_mb_s {} exceeds cap {DEFAULT_DAX_MAX_READ_MB_PER_S}",
            inp.optane_max_read_mb_s
        ));
    }

    let hard_vram = ERGO_VRAM_HARD_CAP_MIB * 1024 * 1024;
    let hard_zone_a = ERGO_ZONE_A_CAP_MIB * 1024 * 1024;
    let hard_sys_ram = ERGO_SYS_RAM_HARD_CAP_MIB * 1024 * 1024;

    if inp.vram_cap_bytes > hard_vram {
        return Err(format!(
            "requested vram_cap {} MiB exceeds hard cap {ERGO_VRAM_HARD_CAP_MIB} MiB",
            inp.vram_cap_bytes >> 20
        ));
    }
    if inp.zone_a_cap_bytes > hard_zone_a {
        return Err(format!(
            "requested zone_a_cap {} MiB exceeds Zone-A cap {ERGO_ZONE_A_CAP_MIB} MiB",
            inp.zone_a_cap_bytes >> 20
        ));
    }
    if inp.sys_ram_cap_bytes > hard_sys_ram {
        return Err(format!(
            "requested sys_ram_cap {} MiB exceeds hard cap {ERGO_SYS_RAM_HARD_CAP_MIB} MiB",
            inp.sys_ram_cap_bytes >> 20
        ));
    }

    let kv_per_tok_layer = 2 * cfg.n_head_kv * inp.kv_quant.bytes_per_kv_head(cfg.head_dim);
    let swa_tokens = inp.max_context.min(cfg.sliding_window);
    let swa_kv_bytes = cfg
        .n_swa_layers()
        .saturating_mul(inp.max_slots)
        .saturating_mul(swa_tokens)
        .saturating_mul(kv_per_tok_layer);
    let global_kv_bytes = cfg
        .n_global_layers()
        .saturating_mul(inp.max_slots)
        .saturating_mul(inp.max_context)
        .saturating_mul(kv_per_tok_layer);
    let kv_vram_bytes = align_2mib(swa_kv_bytes.saturating_add(global_kv_bytes));

    let dense_vram_bytes = align_2mib(inp.dense_vram_bytes);
    let dspark_vram_bytes = align_2mib(inp.dspark_vram_bytes);
    let scratch_vram_bytes = align_2mib(inp.scratch_vram_bytes);
    let cuda_overhead_bytes = align_2mib(inp.cuda_overhead_bytes);

    let fixed_vram = dense_vram_bytes
        .saturating_add(dspark_vram_bytes)
        .saturating_add(kv_vram_bytes)
        .saturating_add(scratch_vram_bytes)
        .saturating_add(cuda_overhead_bytes);
    if fixed_vram > inp.vram_cap_bytes {
        return Err(format!(
            "ergo fixed VRAM {} MiB exceeds cap {} MiB",
            fixed_vram >> 20,
            inp.vram_cap_bytes >> 20
        ));
    }

    let total_experts = cfg.n_moe_layers().saturating_mul(cfg.n_expert);
    let avail_vram = inp.vram_cap_bytes - fixed_vram;
    let max_vram_slots = (avail_vram / inp.mean_expert_bytes).min(total_experts);
    let vcache_vram_bytes = align_2mib(max_vram_slots.saturating_mul(inp.mean_expert_bytes))
        .min((avail_vram / ERGO_CUDA_SLAB_BYTES) * ERGO_CUDA_SLAB_BYTES);
    let vcache_slots = (vcache_vram_bytes / inp.mean_expert_bytes).min(total_experts);
    let total_vram_bytes = fixed_vram.saturating_add(vcache_vram_bytes);
    if total_vram_bytes > inp.vram_cap_bytes {
        return Err(format!(
            "ergo total VRAM {} MiB exceeds cap {} MiB",
            total_vram_bytes >> 20,
            inp.vram_cap_bytes >> 20
        ));
    }

    let remaining_after_vram = total_experts.saturating_sub(vcache_slots);
    let avail_zone_a = inp.zone_a_cap_bytes.saturating_sub(inp.zone_a_reserve_bytes);
    let zone_a_expert_slots = (avail_zone_a / inp.mean_expert_bytes).min(remaining_after_vram);
    let r4_zone_a_bytes = align_2mib(zone_a_expert_slots.saturating_mul(inp.mean_expert_bytes))
        .min(avail_zone_a);
    let total_sys_ram_bytes = r4_zone_a_bytes.saturating_add(inp.zone_a_reserve_bytes);
    if total_sys_ram_bytes > inp.sys_ram_cap_bytes {
        return Err(format!(
            "ergo SysRAM {} MiB exceeds cap {} MiB",
            total_sys_ram_bytes >> 20,
            inp.sys_ram_cap_bytes >> 20
        ));
    }

    let optane_cold_experts = remaining_after_vram.saturating_sub(zone_a_expert_slots);
    let optane_cold_bytes = inp
        .total_routed_bytes
        .saturating_sub(vcache_vram_bytes.saturating_add(r4_zone_a_bytes));

    let effective_exp_factor = 0.5 + 0.5 * inp.relu2_active_frac;
    let active_evals_per_tok = (cfg.n_moe_layers() * cfg.n_expert_used) as f64;
    let cold_miss_rate = if optane_cold_experts == 0 {
        0.0
    } else {
        1.0 - inp.hot_hit_rate
    };
    let cold_bytes_per_tok = active_evals_per_tok
        * cold_miss_rate
        * (inp.mean_expert_bytes as f64)
        * effective_exp_factor;
    let projected_optane_mb_s = (cold_bytes_per_tok * inp.target_decode_tok_s) / 1_000_000.0;
    if projected_optane_mb_s > inp.optane_max_read_mb_s as f64 {
        return Err(format!(
            "projected Optane DAX read {:.1} MB/s exceeds cap {} MB/s",
            projected_optane_mb_s, inp.optane_max_read_mb_s
        ));
    }

    Ok(Ergo3TierPlan {
        dense_vram_bytes,
        dspark_vram_bytes,
        kv_vram_bytes,
        scratch_vram_bytes,
        cuda_overhead_bytes,
        vcache_vram_bytes,
        vcache_slots,
        total_vram_bytes,
        r4_zone_a_bytes,
        zone_a_expert_slots,
        zone_b_spill_bytes: 0,
        optane_cold_bytes,
        optane_cold_experts,
        projected_optane_mb_s,
        total_sys_ram_bytes,
    })
}
