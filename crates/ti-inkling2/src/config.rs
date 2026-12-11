use std::io;
use std::path::PathBuf;

use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};

pub const INKLING2_CUDA_SLAB_BYTES: usize = 2 * 1024 * 1024;
pub const INKLING2_VRAM_HARD_CAP_MIB: usize = 21_504;
pub const INKLING2_SYS_RAM_HARD_CAP_MIB: usize = 145 * 1024;
pub const INKLING2_DEFAULT_CUDA_OVERHEAD_MIB: usize = 768;
pub const INKLING2_DEFAULT_RMS_EPS: f32 = 1e-6;
pub const INKLING2_DEFAULT_QK_CLIP: f32 = 22.627_417;
pub const INKLING2_DEFAULT_REL_CLIP: f32 = 8.0;
pub const INKLING2_DEFAULT_LOG_SCALE_FLOOR: usize = 8192;
pub const INKLING2_DEFAULT_LOG_SCALE_ALPHA: f32 = 0.1;
pub const INKLING2_DEFAULT_SWA_WINDOW: usize = 1024;
pub const INKLING2_DEFAULT_D_REL: usize = 16;
pub const INKLING2_DEFAULT_REL_EXTENT: usize = 1024;
pub const INKLING2_DEFAULT_SCONV_KERNEL: usize = 4;
pub const INKLING2_DEFAULT_ATTN_RES_BLOCK: usize = 6;
pub const INKLING2_DEFAULT_ROUTE_SCALE: f32 = 8.0;
pub const INKLING2_DEFAULT_EXPERT_NORM_EPS: f32 = 1e-20;
pub const INKLING2_DEFAULT_SITU_BETA: f32 = 4.0;
pub const INKLING2_DEFAULT_SITU_LINEAR_BETA: f32 = 25.0;
pub const INKLING2_DEFAULT_FINAL_SOFTCAP: f32 = 30.0;
pub const INKLING2_DEFAULT_LOOP_START: usize = 6;
pub const INKLING2_DEFAULT_LOOP_END: usize = 18;
pub const INKLING2_DEFAULT_LOOP_PASSES: usize = 3;
pub const INKLING2_DEFAULT_LOOP_GATE_RANK: usize = 64;
pub const INKLING2_LOOP_CTRL_COUNT: usize = 4;
pub const INKLING2_MAX_LOGICAL_LAYERS: usize = 256;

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
    align_up(v, INKLING2_CUDA_SLAB_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inkling2AttentionKind {
    SlidingWindow { window: usize },
    GlobalNoPeRel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inkling2KvQuant {
    Fp16,
    Q8_0,
}

impl Inkling2KvQuant {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "q8" | "q8_0" | "int8" => Ok(Self::Q8_0),
            other => Err(format!("unsupported TI_INKLING2_KV_QUANT={other:?}")),
        }
    }

    pub const fn bytes_per_elem_num_den(self) -> (usize, usize) {
        match self {
            Self::Fp16 => (2, 1),
            Self::Q8_0 => (34, 32),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Config {
    pub n_layer_phys: usize,
    pub n_embd: usize,
    pub vocab_size_padded: usize,
    pub vocab_size_unpadded: usize,
    pub context_length: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub sconv_kernel_size: usize,
    pub attn_res_block_size: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_shared_experts: usize,
    pub n_ff_exp: usize,
    pub route_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,
    pub loop_cfg: Inkling2LoopConfig,
    pub eos_token_id: u32,
}

fn req<'a>(m: &'a GgufModel, k: &str) -> io::Result<&'a GgufValue> {
    m.meta(k).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing GGUF KV {k}"))
    })
}

fn req_usize_any(m: &GgufModel, keys: &[&str]) -> io::Result<usize> {
    for &k in keys {
        if let Some(v) = m.meta(k) {
            if let Some(u) = v.as_u64() {
                return Ok(u as usize);
            }
            if let Some(sl) = v.as_u32_slice() {
                if let Some(&first) = sl.first() {
                    return Ok(first as usize);
                }
            }
            if let Some(sl) = v.as_i32_slice() {
                if let Some(&bad) = sl.iter().find(|&&x| x < 0) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("negative integer GGUF KV {k} element {bad}"),
                    ));
                }
                if let Some(&first) = sl.first() {
                    return Ok(first as usize);
                }
            }
            if let Some(sl) = v.as_u64_slice() {
                if let Some(&first) = sl.first() {
                    return Ok(first as usize);
                }
            }
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("missing integer GGUF KV among {keys:?}"),
    ))
}

fn opt_usize_any(m: &GgufModel, keys: &[&str], default: usize) -> usize {
    req_usize_any(m, keys).unwrap_or(default)
}

fn opt_f32_any(m: &GgufModel, keys: &[&str], default: f32) -> f32 {
    for &k in keys {
        if let Some(v) = m.meta(k).and_then(GgufValue::as_f32) {
            return v;
        }
    }
    default
}

fn opt_bool_any(m: &GgufModel, keys: &[&str], default: bool) -> bool {
    for &k in keys {
        if let Some(v) = m.meta(k).and_then(GgufValue::as_bool) {
            return v;
        }
    }
    default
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

impl Inkling2Config {
    pub fn official_mini() -> Self {
        let n_layer_phys = 24usize;
        let is_swa: Vec<bool> = (0..n_layer_phys)
            .map(|il| (il + 1) % INKLING2_DEFAULT_ATTN_RES_BLOCK != 0)
            .collect();
        Self {
            n_layer_phys,
            n_embd: 2304,
            vocab_size_padded: 201_024,
            vocab_size_unpadded: 200_058,
            context_length: 1_048_576,
            n_head: 24,
            n_head_kv: 8,
            head_dim: 128,
            d_rel: INKLING2_DEFAULT_D_REL,
            rel_extent: INKLING2_DEFAULT_REL_EXTENT,
            sliding_window: INKLING2_DEFAULT_SWA_WINDOW,
            is_swa,
            rms_eps: INKLING2_DEFAULT_RMS_EPS,
            qk_clip: INKLING2_DEFAULT_QK_CLIP,
            rel_clip: INKLING2_DEFAULT_REL_CLIP,
            log_scale_floor: INKLING2_DEFAULT_LOG_SCALE_FLOOR,
            log_scale_alpha: INKLING2_DEFAULT_LOG_SCALE_ALPHA,
            sconv_kernel_size: INKLING2_DEFAULT_SCONV_KERNEL,
            attn_res_block_size: INKLING2_DEFAULT_ATTN_RES_BLOCK,
            n_expert: 128,
            n_expert_used: 8,
            n_shared_experts: 0,
            n_ff_exp: 1152,
            route_scale: INKLING2_DEFAULT_ROUTE_SCALE,
            situ_beta: INKLING2_DEFAULT_SITU_BETA,
            situ_linear_beta: INKLING2_DEFAULT_SITU_LINEAR_BETA,
            final_logit_softcapping: INKLING2_DEFAULT_FINAL_SOFTCAP,
            loop_cfg: Inkling2LoopConfig {
                core_start: INKLING2_DEFAULT_LOOP_START,
                core_end: INKLING2_DEFAULT_LOOP_END,
                num_passes: INKLING2_DEFAULT_LOOP_PASSES,
                gate_rank: INKLING2_DEFAULT_LOOP_GATE_RANK,
                is_varloop: false,
            },
            eos_token_id: 200_006,
        }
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
    pub fn rel_dim(&self) -> usize {
        self.n_head * self.d_rel
    }

    #[inline]
    pub fn sconv_channels(&self) -> usize {
        2 * self.kv_dim() + 2 * self.n_embd
    }

    #[inline]
    pub fn core_len(&self) -> usize {
        self.loop_cfg.core_end.saturating_sub(self.loop_cfg.core_start)
    }

    #[inline]
    pub fn n_logical_layers(&self) -> usize {
        self.n_layer_phys + self.loop_cfg.num_passes.saturating_sub(1) * self.core_len()
    }

    #[inline]
    pub fn n_swa_phys(&self) -> usize {
        self.is_swa.iter().filter(|&&s| s).count()
    }

    #[inline]
    pub fn n_global_phys(&self) -> usize {
        self.is_swa.iter().filter(|&&s| !s).count()
    }

    #[inline]
    pub fn n_swa_logical(&self) -> usize {
        let mut c = 0usize;
        for slot in 0..self.n_logical_layers() {
            if self.is_swa[self.slot_to_phys(slot)] {
                c += 1;
            }
        }
        c
    }

    #[inline]
    pub fn n_global_logical(&self) -> usize {
        self.n_logical_layers().saturating_sub(self.n_swa_logical())
    }

    #[inline]
    pub fn slot_to_phys(&self, slot: usize) -> usize {
        if slot < self.n_layer_phys {
            slot
        } else {
            let core_w = self.core_len();
            self.loop_cfg.core_start + (slot - self.n_layer_phys) % core_w
        }
    }

    #[inline]
    pub fn attn_kind(&self, phys_layer: usize) -> Inkling2AttentionKind {
        if self.is_swa[phys_layer] {
            Inkling2AttentionKind::SlidingWindow {
                window: self.sliding_window,
            }
        } else {
            Inkling2AttentionKind::GlobalNoPeRel
        }
    }

    #[inline]
    pub fn rel_extent_for_layer(&self, phys_layer: usize) -> usize {
        if self.is_swa[phys_layer] {
            self.sliding_window
        } else {
            self.rel_extent
        }
    }

    #[inline]
    pub fn is_core_layer(&self, phys_layer: usize) -> bool {
        phys_layer >= self.loop_cfg.core_start && phys_layer < self.loop_cfg.core_end
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_layer_phys == 0 {
            return Err("inkling2 n_layer_phys must be > 0".to_string());
        }
        if self.n_embd == 0 || self.context_length == 0 {
            return Err(format!(
                "invalid inkling2 dims: n_embd={} ctx={}",
                self.n_embd, self.context_length
            ));
        }
        if self.vocab_size_unpadded == 0 || self.vocab_size_unpadded > self.vocab_size_padded {
            return Err(format!(
                "invalid inkling2 vocab: unpadded={} padded={}",
                self.vocab_size_unpadded, self.vocab_size_padded
            ));
        }
        if self.n_head == 0
            || self.n_head_kv == 0
            || self.head_dim == 0
            || self.n_head % self.n_head_kv != 0
        {
            return Err(format!(
                "invalid inkling2 GQA config: n_head={} n_head_kv={} head_dim={}",
                self.n_head, self.n_head_kv, self.head_dim
            ));
        }
        if self.d_rel == 0 || self.rel_extent == 0 || self.sliding_window == 0 {
            return Err(format!(
                "invalid inkling2 rel/swa config: d_rel={} rel_extent={} swa={}",
                self.d_rel, self.rel_extent, self.sliding_window
            ));
        }
        if self.is_swa.len() != self.n_layer_phys {
            return Err(format!(
                "inkling2 is_swa len {} != n_layer_phys {}",
                self.is_swa.len(),
                self.n_layer_phys
            ));
        }
        if self.sconv_kernel_size < 2 || self.sconv_kernel_size > 64 {
            return Err(format!(
                "inkling2 sconv_kernel_size {} out of range [2, 64]",
                self.sconv_kernel_size
            ));
        }
        if self.attn_res_block_size == 0 {
            return Err("inkling2 attn_res_block_size must be > 0".to_string());
        }
        if self.log_scale_floor == 0
            || !self.log_scale_alpha.is_finite()
            || self.log_scale_alpha < 0.0
        {
            return Err(format!(
                "invalid inkling2 log_scale: floor={} alpha={}",
                self.log_scale_floor, self.log_scale_alpha
            ));
        }
        for (name, val) in [
            ("rms_eps", self.rms_eps),
            ("qk_clip", self.qk_clip),
            ("rel_clip", self.rel_clip),
            ("situ_beta", self.situ_beta),
            ("situ_linear_beta", self.situ_linear_beta),
            ("route_scale", self.route_scale),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(format!("inkling2 {name} must be finite and > 0, got {val}"));
            }
        }
        if !self.final_logit_softcapping.is_finite() || self.final_logit_softcapping < 0.0 {
            return Err(format!(
                "inkling2 final_logit_softcapping must be finite and >= 0, got {}",
                self.final_logit_softcapping
            ));
        }
        if self.n_shared_experts != 0 {
            return Err(format!(
                "inkling2 expects n_shared_experts=0, got {}",
                self.n_shared_experts
            ));
        }
        if self.n_expert == 0
            || self.n_expert_used == 0
            || self.n_expert_used > self.n_expert
            || self.n_ff_exp == 0
        {
            return Err(format!(
                "invalid inkling2 MoE: n_expert={} top_k={} n_ff_exp={}",
                self.n_expert, self.n_expert_used, self.n_ff_exp
            ));
        }

        let lc = &self.loop_cfg;
        let min_passes = if lc.is_varloop { 1 } else { 2 };
        if lc.num_passes < min_passes
            || lc.gate_rank == 0
            || lc.core_start == 0
            || lc.core_start >= lc.core_end
            || lc.core_end > self.n_layer_phys
            || lc.core_start % self.attn_res_block_size != 0
            || lc.core_end % self.attn_res_block_size != 0
        {
            return Err(format!(
                "invalid inkling2 loop_cfg {:?} for n_layer_phys={} attn_res_block={}",
                lc, self.n_layer_phys, self.attn_res_block_size
            ));
        }
        let n_logical = self.n_logical_layers();
        if n_logical > INKLING2_MAX_LOGICAL_LAYERS {
            return Err(format!(
                "inkling2 logical layers {n_logical} exceeds cap {INKLING2_MAX_LOGICAL_LAYERS}"
            ));
        }
        Ok(())
    }

    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let arch = req(m, "general.architecture")?.as_str().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "general.architecture not string")
        })?;
        if arch != "inkling2_loop" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected general.architecture=inkling2_loop, got {arch}"),
            ));
        }
        let n_layer_phys = req_usize_any(m, &["inkling2_loop.block_count"])?;
        let n_embd = req_usize_any(m, &["inkling2_loop.embedding_length"])?;
        let context_length = opt_usize_any(m, &["inkling2_loop.context_length"], 1_048_576);
        let n_head = req_usize_any(m, &["inkling2_loop.attention.head_count"])?;
        let n_head_kv = req_usize_any(m, &["inkling2_loop.attention.head_count_kv"])?;
        let head_dim = req_usize_any(
            m,
            &[
                "inkling2_loop.attention.key_length",
                "inkling2_loop.attention.key_length_swa",
            ],
        )?;
        let vocab_from_embd = m
            .tensor_info("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .unwrap_or(201_024);
        let vocab_size_padded =
            opt_usize_any(m, &["inkling2_loop.vocab_size"], vocab_from_embd);
        let vocab_size_unpadded = opt_usize_any(
            m,
            &["inkling2_loop.vocab_size_unpadded"],
            vocab_size_padded,
        );
        let d_rel = opt_usize_any(
            m,
            &["inkling2_loop.attention.relative_length"],
            INKLING2_DEFAULT_D_REL,
        );
        let rel_extent = opt_usize_any(
            m,
            &["inkling2_loop.attention.relative_extent"],
            INKLING2_DEFAULT_REL_EXTENT,
        );
        let sliding_window = opt_usize_any(
            m,
            &["inkling2_loop.attention.sliding_window"],
            INKLING2_DEFAULT_SWA_WINDOW,
        );
        let attn_res_block_size = opt_usize_any(
            m,
            &["inkling2_loop.attn_res.block_size"],
            INKLING2_DEFAULT_ATTN_RES_BLOCK,
        );
        let is_swa = if let Some(arr) = m
            .meta("inkling2_loop.attention.sliding_window_pattern")
            .and_then(val_bool_vec)
        {
            arr
        } else {
            (0..n_layer_phys)
                .map(|il| (il + 1) % attn_res_block_size != 0)
                .collect()
        };
        let rms_eps = opt_f32_any(
            m,
            &["inkling2_loop.attention.layer_norm_rms_epsilon"],
            INKLING2_DEFAULT_RMS_EPS,
        );
        let qk_clip = opt_f32_any(
            m,
            &["inkling2_loop.attention.qk_clip"],
            INKLING2_DEFAULT_QK_CLIP,
        );
        let rel_clip = opt_f32_any(
            m,
            &["inkling2_loop.attention.relative_clip"],
            INKLING2_DEFAULT_REL_CLIP,
        );
        let log_scale_floor = opt_usize_any(
            m,
            &["inkling2_loop.attention.log_scale_floor"],
            INKLING2_DEFAULT_LOG_SCALE_FLOOR,
        );
        let log_scale_alpha = opt_f32_any(
            m,
            &["inkling2_loop.attention.log_scale_alpha"],
            INKLING2_DEFAULT_LOG_SCALE_ALPHA,
        );
        let sconv_kernel_size = opt_usize_any(
            m,
            &["inkling2_loop.shortconv.l_cache"],
            INKLING2_DEFAULT_SCONV_KERNEL,
        );
        let n_expert = req_usize_any(m, &["inkling2_loop.expert_count"])?;
        let n_expert_used = req_usize_any(m, &["inkling2_loop.expert_used_count"])?;
        let n_ff_exp = req_usize_any(m, &["inkling2_loop.expert_feed_forward_length"])?;
        let route_scale = opt_f32_any(
            m,
            &["inkling2_loop.expert_weights_scale"],
            INKLING2_DEFAULT_ROUTE_SCALE,
        );
        let situ_beta = opt_f32_any(
            m,
            &["inkling2_loop.activation.situ_beta"],
            INKLING2_DEFAULT_SITU_BETA,
        );
        let situ_linear_beta = opt_f32_any(
            m,
            &["inkling2_loop.activation.situ_linear_beta"],
            INKLING2_DEFAULT_SITU_LINEAR_BETA,
        );
        let final_logit_softcapping = opt_f32_any(
            m,
            &["inkling2_loop.final_logit_softcapping"],
            INKLING2_DEFAULT_FINAL_SOFTCAP,
        );
        let loop_cfg = Inkling2LoopConfig {
            core_start: req_usize_any(m, &["inkling2_loop.loop.start"])?,
            core_end: req_usize_any(m, &["inkling2_loop.loop.end"])?,
            num_passes: req_usize_any(m, &["inkling2_loop.loop.count"])?,
            gate_rank: req_usize_any(m, &["inkling2_loop.loop.gate_rank"])?,
            is_varloop: opt_bool_any(m, &["inkling2_loop.loop.varying"], false),
        };
        let eos_token_id =
            opt_usize_any(m, &["tokenizer.ggml.eos_token_id"], 200_006) as u32;

        let cfg = Self {
            n_layer_phys,
            n_embd,
            vocab_size_padded,
            vocab_size_unpadded,
            context_length,
            n_head,
            n_head_kv,
            head_dim,
            d_rel,
            rel_extent,
            sliding_window,
            is_swa,
            rms_eps,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            sconv_kernel_size,
            attn_res_block_size,
            n_expert,
            n_expert_used,
            n_shared_experts: 0,
            n_ff_exp,
            route_scale,
            situ_beta,
            situ_linear_beta,
            final_logit_softcapping,
            loop_cfg,
            eos_token_id,
        };
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
pub struct Inkling2TensorSpec {
    pub name: String,
    pub ggml_type: GgmlType,
    pub dims: Vec<u64>,
    pub nbytes: usize,
}

#[derive(Clone, Debug)]
pub struct Inkling2LoopCtrlTensors {
    pub msg_query: Inkling2TensorSpec,
    pub ctrl_down: [Inkling2TensorSpec; INKLING2_LOOP_CTRL_COUNT],
    pub ctrl_gain: [Inkling2TensorSpec; INKLING2_LOOP_CTRL_COUNT],
    pub ctrl_forget: [Inkling2TensorSpec; INKLING2_LOOP_CTRL_COUNT],
}

#[derive(Clone, Debug)]
pub struct Inkling2LayerTensors {
    pub phys_layer: usize,
    pub is_swa: bool,
    pub attn_norm: Option<Inkling2TensorSpec>,
    pub attn_q_inp_norm: Option<Inkling2TensorSpec>,
    pub attn_k_inp_norm: Option<Inkling2TensorSpec>,
    pub attn_v_inp_norm: Option<Inkling2TensorSpec>,
    pub attn_res_query: Option<Inkling2TensorSpec>,
    pub attn_q: Inkling2TensorSpec,
    pub attn_k: Inkling2TensorSpec,
    pub attn_v: Inkling2TensorSpec,
    pub attn_output: Inkling2TensorSpec,
    pub attn_gate: Inkling2TensorSpec,
    pub attn_q_clip: Inkling2TensorSpec,
    pub attn_sink_proj: Inkling2TensorSpec,
    pub attn_rel: Inkling2TensorSpec,
    pub attn_rel_bias: Inkling2TensorSpec,
    pub attn_rel_clip: Inkling2TensorSpec,
    pub attn_k_conv: Inkling2TensorSpec,
    pub attn_v_conv: Inkling2TensorSpec,
    pub attn_k_conv_proj: Option<Inkling2TensorSpec>,
    pub attn_v_conv_proj: Option<Inkling2TensorSpec>,
    pub attn_post_conv: Inkling2TensorSpec,
    pub ffn_res_query: Inkling2TensorSpec,
    pub ffn_norm: Inkling2TensorSpec,
    pub ffn_gate_inp: Inkling2TensorSpec,
    pub exp_probs_b: Option<Inkling2TensorSpec>,
    pub ffn_gate_up_exps: Inkling2TensorSpec,
    pub ffn_down_exps: Inkling2TensorSpec,
    pub ffn_post_conv: Inkling2TensorSpec,
    pub loop_ctrl: Option<Inkling2LoopCtrlTensors>,
}

#[derive(Clone, Debug)]
pub struct Inkling2TensorMap {
    pub token_embd: Inkling2TensorSpec,
    pub token_embd_norm: Inkling2TensorSpec,
    pub output_norm: Inkling2TensorSpec,
    pub output_res_query: Inkling2TensorSpec,
    pub output: Inkling2TensorSpec,
    pub layers: Vec<Inkling2LayerTensors>,
    pub total_trunk_bytes: usize,
    pub total_expert_bytes: usize,
    pub total_loop_ctrl_bytes: usize,
}

fn spec_req(m: &GgufModel, name: &str) -> io::Result<Inkling2TensorSpec> {
    let info = m.tensor_info(name).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing GGUF tensor {name}"))
    })?;
    Ok(Inkling2TensorSpec {
        name: info.name.clone(),
        ggml_type: info.ggml_type,
        dims: info.dims.clone(),
        nbytes: info.nbytes,
    })
}

fn spec_opt(m: &GgufModel, name: &str) -> Option<Inkling2TensorSpec> {
    m.tensor_info(name).map(|info| Inkling2TensorSpec {
        name: info.name.clone(),
        ggml_type: info.ggml_type,
        dims: info.dims.clone(),
        nbytes: info.nbytes,
    })
}

impl Inkling2TensorMap {
    pub fn from_gguf(m: &GgufModel, cfg: &Inkling2Config) -> io::Result<Self> {
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let token_embd = spec_req(m, "token_embd.weight")?;
        let token_embd_norm = spec_req(m, "token_embd_norm.weight")?;
        let output_norm = spec_req(m, "output_norm.weight")?;
        let output_res_query = spec_req(m, "output_res_query.weight")?;
        let output = spec_req(m, "output.weight")?;

        let mut total_trunk_bytes = token_embd.nbytes
            + token_embd_norm.nbytes
            + output_norm.nbytes
            + output_res_query.nbytes
            + output.nbytes;
        let mut total_expert_bytes = 0usize;
        let mut total_loop_ctrl_bytes = 0usize;

        let mut layers = Vec::with_capacity(cfg.n_layer_phys);
        for il in 0..cfg.n_layer_phys {
            let is_swa = cfg.is_swa[il];
            let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm) = if is_swa {
                let n = spec_req(m, &format!("blk.{il}.attn_norm.weight"))?;
                total_trunk_bytes += n.nbytes;
                (Some(n), None, None, None)
            } else {
                let qn = spec_req(m, &format!("blk.{il}.attn_q_inp_norm.weight"))?;
                let kn = spec_req(m, &format!("blk.{il}.attn_k_inp_norm.weight"))?;
                let vn = spec_req(m, &format!("blk.{il}.attn_v_inp_norm.weight"))?;
                total_trunk_bytes += qn.nbytes + kn.nbytes + vn.nbytes;
                (None, Some(qn), Some(kn), Some(vn))
            };

            let attn_res_query = if il > 0 {
                let q = spec_req(m, &format!("blk.{il}.attn_res_query.weight"))?;
                total_trunk_bytes += q.nbytes;
                Some(q)
            } else {
                None
            };

            let attn_q = spec_req(m, &format!("blk.{il}.attn_q.weight"))?;
            let attn_k = spec_req(m, &format!("blk.{il}.attn_k.weight"))?;
            let attn_v = spec_req(m, &format!("blk.{il}.attn_v.weight"))?;
            let attn_output = spec_req(m, &format!("blk.{il}.attn_output.weight"))?;
            let attn_gate = spec_req(m, &format!("blk.{il}.attn_gate.weight"))?;
            let attn_q_clip = spec_req(m, &format!("blk.{il}.attn_q_clip.weight"))?;
            let attn_sink_proj = spec_req(m, &format!("blk.{il}.attn_sink_proj.weight"))?;
            let attn_rel = spec_req(m, &format!("blk.{il}.attn_rel.weight"))?;
            let attn_rel_bias = spec_req(m, &format!("blk.{il}.attn_rel_bias.weight"))?;
            let attn_rel_clip = spec_req(m, &format!("blk.{il}.attn_rel_clip.weight"))?;
            let attn_k_conv = spec_req(m, &format!("blk.{il}.attn_k_conv.weight"))?;
            let attn_v_conv = spec_req(m, &format!("blk.{il}.attn_v_conv.weight"))?;
            let (attn_k_conv_proj, attn_v_conv_proj) = if is_swa {
                (None, None)
            } else {
                let kp = spec_req(m, &format!("blk.{il}.attn_k_conv_proj.weight"))?;
                let vp = spec_req(m, &format!("blk.{il}.attn_v_conv_proj.weight"))?;
                total_trunk_bytes += kp.nbytes + vp.nbytes;
                (Some(kp), Some(vp))
            };
            let attn_post_conv = spec_req(m, &format!("blk.{il}.attn_post_conv.weight"))?;
            let ffn_res_query = spec_req(m, &format!("blk.{il}.ffn_res_query.weight"))?;
            let ffn_norm = spec_req(m, &format!("blk.{il}.ffn_norm.weight"))?;
            let ffn_gate_inp = spec_req(m, &format!("blk.{il}.ffn_gate_inp.weight"))?;
            let exp_probs_b = spec_opt(m, &format!("blk.{il}.exp_probs_b.bias"));
            let ffn_gate_up_exps = spec_req(m, &format!("blk.{il}.ffn_gate_up_exps.weight"))?;
            let ffn_down_exps = spec_req(m, &format!("blk.{il}.ffn_down_exps.weight"))?;
            let ffn_post_conv = spec_req(m, &format!("blk.{il}.ffn_post_conv.weight"))?;

            total_trunk_bytes += attn_q.nbytes
                + attn_k.nbytes
                + attn_v.nbytes
                + attn_output.nbytes
                + attn_gate.nbytes
                + attn_q_clip.nbytes
                + attn_sink_proj.nbytes
                + attn_rel.nbytes
                + attn_rel_bias.nbytes
                + attn_rel_clip.nbytes
                + attn_k_conv.nbytes
                + attn_v_conv.nbytes
                + attn_post_conv.nbytes
                + ffn_res_query.nbytes
                + ffn_norm.nbytes
                + ffn_gate_inp.nbytes
                + exp_probs_b.as_ref().map_or(0, |s| s.nbytes)
                + ffn_post_conv.nbytes;
            total_expert_bytes += ffn_gate_up_exps.nbytes + ffn_down_exps.nbytes;

            let loop_ctrl = if cfg.is_core_layer(il) {
                let msg_query = spec_req(m, &format!("blk.{il}.loop_msg_query.weight"))?;
                let ctrl_names = ["q", "k", "v", "ffn"];
                let down = [
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_down.weight", ctrl_names[0]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_down.weight", ctrl_names[1]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_down.weight", ctrl_names[2]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_down.weight", ctrl_names[3]))?,
                ];
                let gain = [
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_gain.weight", ctrl_names[0]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_gain.weight", ctrl_names[1]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_gain.weight", ctrl_names[2]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_gain.weight", ctrl_names[3]))?,
                ];
                let forget = [
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_forget.weight", ctrl_names[0]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_forget.weight", ctrl_names[1]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_forget.weight", ctrl_names[2]))?,
                    spec_req(m, &format!("blk.{il}.loop_{}_ctrl_forget.weight", ctrl_names[3]))?,
                ];
                let lc_bytes = msg_query.nbytes
                    + down.iter().map(|s| s.nbytes).sum::<usize>()
                    + gain.iter().map(|s| s.nbytes).sum::<usize>()
                    + forget.iter().map(|s| s.nbytes).sum::<usize>();
                total_loop_ctrl_bytes += lc_bytes;
                Some(Inkling2LoopCtrlTensors {
                    msg_query,
                    ctrl_down: down,
                    ctrl_gain: gain,
                    ctrl_forget: forget,
                })
            } else {
                None
            };

            layers.push(Inkling2LayerTensors {
                phys_layer: il,
                is_swa,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                attn_res_query,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_gate,
                attn_q_clip,
                attn_sink_proj,
                attn_rel,
                attn_rel_bias,
                attn_rel_clip,
                attn_k_conv,
                attn_v_conv,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_post_conv,
                ffn_res_query,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_gate_up_exps,
                ffn_down_exps,
                ffn_post_conv,
                loop_ctrl,
            });
        }

        Ok(Self {
            token_embd,
            token_embd_norm,
            output_norm,
            output_res_query,
            output,
            layers,
            total_trunk_bytes,
            total_expert_bytes,
            total_loop_ctrl_bytes,
        })
    }

    #[inline]
    pub fn total_model_bytes(&self) -> usize {
        self.total_trunk_bytes + self.total_expert_bytes + self.total_loop_ctrl_bytes
    }
}

#[derive(Clone, Debug)]
pub struct Inkling2RuntimeConfig {
    pub device_id: i32,
    pub n_threads: usize,
    pub max_context: usize,
    pub max_slots: usize,
    pub kv_quant: Inkling2KvQuant,
    pub vram_cap_mib: usize,
    pub dspark_enabled: bool,
    pub dspark_path: Option<PathBuf>,
}

impl Default for Inkling2RuntimeConfig {
    fn default() -> Self {
        Self {
            device_id: 0,
            n_threads: 8,
            max_context: 32_768,
            max_slots: 1,
            kv_quant: Inkling2KvQuant::Fp16,
            vram_cap_mib: INKLING2_VRAM_HARD_CAP_MIB,
            dspark_enabled: true,
            dspark_path: None,
        }
    }
}

impl Inkling2RuntimeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(|k| std::env::var(k).ok())
    }

    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Result<Self, String> {
        let mut cfg = Self::default();
        if let Some(v) = get("TI_INKLING2_DEVICE") {
            cfg.device_id = v
                .trim()
                .parse::<i32>()
                .map_err(|e| format!("invalid TI_INKLING2_DEVICE={v:?}: {e}"))?;
        }
        if let Some(v) = get("TI_INKLING2_THREADS") {
            let n = v
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_INKLING2_THREADS={v:?}: {e}"))?;
            if n == 0 || n > 128 {
                return Err(format!("TI_INKLING2_THREADS={n} out of range 1..=128"));
            }
            cfg.n_threads = n;
        }
        if let Some(v) = get("TI_INKLING2_MAX_CONTEXT") {
            let c = v
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_INKLING2_MAX_CONTEXT={v:?}: {e}"))?;
            if c == 0 || c > 1_048_576 {
                return Err(format!("TI_INKLING2_MAX_CONTEXT={c} out of range"));
            }
            cfg.max_context = c;
        }
        if let Some(v) = get("TI_INKLING2_MAX_SLOTS") {
            let s = v
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_INKLING2_MAX_SLOTS={v:?}: {e}"))?;
            if s == 0 || s > 16 {
                return Err(format!("TI_INKLING2_MAX_SLOTS={s} out of range 1..=16"));
            }
            cfg.max_slots = s;
        }
        if let Some(v) = get("TI_INKLING2_KV_QUANT") {
            cfg.kv_quant = Inkling2KvQuant::parse(&v)?;
        }
        if let Some(v) = get("TI_INKLING2_VRAM_CAP_MIB") {
            let mib = v
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid TI_INKLING2_VRAM_CAP_MIB={v:?}: {e}"))?;
            if mib == 0 || mib > INKLING2_VRAM_HARD_CAP_MIB {
                return Err(format!(
                    "TI_INKLING2_VRAM_CAP_MIB={mib} exceeds hard cap {INKLING2_VRAM_HARD_CAP_MIB} MiB"
                ));
            }
            cfg.vram_cap_mib = mib;
        }
        if let Some(v) = get("TI_INKLING2_DSPARK_ENABLED") {
            cfg.dspark_enabled = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
        }
        if let Some(v) = get("TI_INKLING2_DSPARK_PATH") {
            let t = v.trim();
            if !t.is_empty() {
                cfg.dspark_path = Some(PathBuf::from(t));
            }
        }
        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
pub struct Inkling2BudgetInput {
    pub trunk_vram_bytes: usize,
    pub experts_vram_bytes: usize,
    pub loop_ctrl_vram_bytes: usize,
    pub dspark_vram_bytes: usize,
    pub max_context: usize,
    pub max_slots: usize,
    pub kv_quant: Inkling2KvQuant,
    pub vram_cap_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub cuda_overhead_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inkling2VramPlan {
    pub n_logical_slots: usize,
    pub n_swa_slots: usize,
    pub n_global_slots: usize,
    pub swa_kv_bytes: usize,
    pub global_kv_bytes: usize,
    pub sconv_state_bytes: usize,
    pub model_weights_bytes: usize,
    pub total_vram_bytes: usize,
    pub vram_headroom_bytes: usize,
    pub host_offload_experts: usize,
}

pub fn plan_inkling2_vram_budget(
    cfg: &Inkling2Config,
    inp: &Inkling2BudgetInput,
) -> Result<Inkling2VramPlan, String> {
    cfg.validate()?;
    let hard_vram_cap = INKLING2_VRAM_HARD_CAP_MIB * 1024 * 1024;
    if inp.vram_cap_bytes == 0 || inp.vram_cap_bytes > hard_vram_cap {
        return Err(format!(
            "vram_cap_bytes={} exceeds hard watchdog cap {}",
            inp.vram_cap_bytes, hard_vram_cap
        ));
    }
    if inp.max_context == 0 || inp.max_slots == 0 {
        return Err("max_context and max_slots must be > 0".to_string());
    }

    let n_logical_slots = cfg.n_logical_layers();
    let n_swa_slots = cfg.n_swa_logical();
    let n_global_slots = cfg.n_global_logical();
    let (q_num, q_den) = inp.kv_quant.bytes_per_elem_num_den();
    let kv_elems_per_tok = 2usize
        .checked_mul(cfg.kv_dim())
        .ok_or("kv_elems_per_tok overflow")?;
    let kv_bytes_per_tok = align_up(kv_elems_per_tok * q_num / q_den, 16);

    let swa_ring_toks = inp.max_context.min(cfg.sliding_window + 16);
    let swa_kv_raw = n_swa_slots
        .checked_mul(inp.max_slots)
        .and_then(|v| v.checked_mul(swa_ring_toks))
        .and_then(|v| v.checked_mul(kv_bytes_per_tok))
        .ok_or("swa_kv_bytes overflow")?;
    let swa_kv_bytes = align_2mib(swa_kv_raw);

    let global_kv_raw = n_global_slots
        .checked_mul(inp.max_slots)
        .and_then(|v| v.checked_mul(inp.max_context))
        .and_then(|v| v.checked_mul(kv_bytes_per_tok))
        .ok_or("global_kv_bytes overflow")?;
    let global_kv_bytes = align_2mib(global_kv_raw);

    let sconv_frames = cfg.sconv_kernel_size - 1;
    let sconv_raw = n_logical_slots
        .checked_mul(inp.max_slots)
        .and_then(|v| v.checked_mul(sconv_frames))
        .and_then(|v| v.checked_mul(cfg.sconv_channels()))
        .and_then(|v| v.checked_mul(4))
        .ok_or("sconv_state_bytes overflow")?;
    let sconv_state_bytes = align_2mib(sconv_raw);

    let model_weights_bytes = align_2mib(
        inp.trunk_vram_bytes
            .checked_add(inp.experts_vram_bytes)
            .and_then(|v| v.checked_add(inp.loop_ctrl_vram_bytes))
            .and_then(|v| v.checked_add(inp.dspark_vram_bytes))
            .ok_or("model_weights_bytes overflow")?,
    );

    let total_vram_bytes = model_weights_bytes
        .checked_add(swa_kv_bytes)
        .and_then(|v| v.checked_add(global_kv_bytes))
        .and_then(|v| v.checked_add(sconv_state_bytes))
        .and_then(|v| v.checked_add(align_2mib(inp.scratch_vram_bytes)))
        .and_then(|v| v.checked_add(align_2mib(inp.cuda_overhead_bytes)))
        .ok_or("total_vram_bytes overflow")?;

    if total_vram_bytes > inp.vram_cap_bytes {
        return Err(format!(
            "pure-VRAM Inkling-2-Mini footprint {} MiB exceeds cap {} MiB",
            total_vram_bytes >> 20,
            inp.vram_cap_bytes >> 20
        ));
    }

    Ok(Inkling2VramPlan {
        n_logical_slots,
        n_swa_slots,
        n_global_slots,
        swa_kv_bytes,
        global_kv_bytes,
        sconv_state_bytes,
        model_weights_bytes,
        total_vram_bytes,
        vram_headroom_bytes: inp.vram_cap_bytes - total_vram_bytes,
        host_offload_experts: 0,
    })
}
