use std::io;

use ti_format::gguf::{GgufArray, GgufModel, GgufValue};
use ti_kv::{PagedKvPool, SeqKvState};

use crate::attention::apply_final_logit_softcap_inplace_f32;
use crate::attn_res::rmsnorm_weighted_f32;
use crate::config::{
    INKLING2_DEFAULT_FINAL_SOFTCAP, INKLING2_DEFAULT_RMS_EPS, INKLING2_DEFAULT_SWA_WINDOW,
};
use crate::loop_state::Inkling2LoopState;
use crate::moe::dequantize_row_any;
use crate::sconv::SConvLayerBankSnapshot;

pub const INKLING2_DSPARK_DEFAULT_LAYERS: usize = 3;
pub const INKLING2_DSPARK_DEFAULT_BLOCK_SIZE: usize = 8;
pub const INKLING2_DSPARK_DEFAULT_MARKOV_RANK: usize = 256;
pub const INKLING2_DSPARK_DEFAULT_ROPE_THETA: f32 = 1_000_000.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2DsparkConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window_size: usize,
    pub is_swa: Vec<bool>,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub markov_rank: usize,
    pub final_logit_softcapping: f32,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
    pub has_markov_context: bool,
    pub vocab_size_unpadded: usize,
}

fn val_usize_vec(v: &GgufValue) -> Option<Vec<usize>> {
    match v {
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as usize).collect()),
        GgufValue::Array(GgufArray::I32(a)) => {
            if a.iter().any(|&x| x < 0) {
                None
            } else {
                Some(a.iter().map(|&x| x as usize).collect())
            }
        }
        GgufValue::Array(GgufArray::U64(a)) => Some(a.iter().map(|&x| x as usize).collect()),
        _ => None,
    }
}

fn val_bool_vec(v: &GgufValue) -> Option<Vec<bool>> {
    match v {
        GgufValue::Array(GgufArray::Bool(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U8(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x != 0).collect()),
        _ => None,
    }
}

impl Inkling2DsparkConfig {
    pub fn official_mini() -> Self {
        Self {
            num_hidden_layers: INKLING2_DSPARK_DEFAULT_LAYERS,
            hidden_size: 2304,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            intermediate_size: 9216,
            max_position_embeddings: 1_048_576,
            rms_norm_eps: INKLING2_DEFAULT_RMS_EPS,
            rope_theta: INKLING2_DSPARK_DEFAULT_ROPE_THETA,
            sliding_window_size: INKLING2_DEFAULT_SWA_WINDOW,
            is_swa: vec![true, false, true],
            block_size: INKLING2_DSPARK_DEFAULT_BLOCK_SIZE,
            target_layer_ids: vec![5, 23, 41, 48],
            markov_rank: INKLING2_DSPARK_DEFAULT_MARKOV_RANK,
            final_logit_softcapping: INKLING2_DEFAULT_FINAL_SOFTCAP,
            sample_from_anchor: false,
            has_confidence_head: false,
            has_markov_context: true,
            vocab_size_unpadded: 200_058,
        }
    }

    #[inline]
    pub fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn validate(&self, n_target_logical_layers: usize) -> Result<(), String> {
        if self.num_hidden_layers == 0 || self.hidden_size == 0 || self.intermediate_size == 0 {
            return Err("invalid DSpark layer/hidden/intermediate dimensions".to_string());
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.head_dim % 2 != 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            return Err("invalid DSpark GQA head geometry".to_string());
        }
        if self.is_swa.len() != self.num_hidden_layers {
            return Err(format!(
                "DSpark is_swa len {} != num_hidden_layers {}",
                self.is_swa.len(),
                self.num_hidden_layers
            ));
        }
        if self.block_size < 2 || self.markov_rank == 0 || self.vocab_size_unpadded == 0 {
            return Err(format!(
                "invalid DSpark block_size={} markov_rank={} vocab={}",
                self.block_size, self.markov_rank, self.vocab_size_unpadded
            ));
        }
        if self.target_layer_ids.len() < 2 {
            return Err("DSpark requires at least 2 target_layer_ids".to_string());
        }
        for w in self.target_layer_ids.windows(2) {
            if w[0] >= w[1] {
                return Err(format!(
                    "DSpark target_layer_ids {:?} must be strictly sorted",
                    self.target_layer_ids
                ));
            }
        }
        if self.target_layer_ids.last().copied() != Some(n_target_logical_layers) {
            return Err(format!(
                "DSpark target_layer_ids {:?} must end at final norm tap {}",
                self.target_layer_ids, n_target_logical_layers
            ));
        }
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err("invalid DSpark rms_norm_eps or rope_theta".to_string());
        }
        Ok(())
    }

    pub fn from_gguf(m: &GgufModel, n_target_logical_layers: usize) -> io::Result<Self> {
        let arch = m
            .meta("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "missing general.architecture")
            })?;
        if arch != "dflash" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected general.architecture=dflash for Inkling2 DSpark, got {arch}"),
            ));
        }
        let req_u = |k: &str| -> io::Result<usize> {
            m.meta(k)
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("missing GGUF KV {k}"))
                })
        };
        let num_hidden_layers = req_u("dflash.block_count")?;
        let hidden_size = req_u("dflash.embedding_length")?;
        let intermediate_size = req_u("dflash.feed_forward_length")?;
        let num_attention_heads = req_u("dflash.attention.head_count")?;
        let num_key_value_heads = req_u("dflash.attention.head_count_kv")?;
        let head_dim = req_u("dflash.attention.key_length")?;
        let max_position_embeddings = m
            .meta("dflash.context_length")
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or(1_048_576);
        let rms_norm_eps = m
            .meta("dflash.attention.layer_norm_rms_epsilon")
            .and_then(GgufValue::as_f32)
            .unwrap_or(INKLING2_DEFAULT_RMS_EPS);
        let rope_theta = m
            .meta("dflash.rope.freq_base")
            .and_then(GgufValue::as_f32)
            .unwrap_or(INKLING2_DSPARK_DEFAULT_ROPE_THETA);
        let raw_swa = m
            .meta("dflash.attention.sliding_window")
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or(INKLING2_DEFAULT_SWA_WINDOW + 1);
        let sliding_window_size = raw_swa.saturating_sub(1).max(1);
        let is_swa = m
            .meta("dflash.attention.sliding_window_pattern")
            .and_then(val_bool_vec)
            .unwrap_or_else(|| vec![true; num_hidden_layers]);
        let block_size = req_u("dflash.block_size")?;
        let target_layer_ids = m
            .meta("dflash.target_layers")
            .and_then(val_usize_vec)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "missing dflash.target_layers")
            })?;
        let final_logit_softcapping = m
            .meta("dflash.final_logit_softcapping")
            .and_then(GgufValue::as_f32)
            .unwrap_or(INKLING2_DEFAULT_FINAL_SOFTCAP);
        let sample_from_anchor = m
            .meta("dflash.sample_from_anchor")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let has_confidence_head = m
            .meta("dflash.has_confidence_head")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let has_markov_context = m
            .meta("dflash.has_markov_context")
            .and_then(GgufValue::as_bool)
            .unwrap_or(true);
        let w1_info = m.tensor_info("markov_w1.weight").ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "missing markov_w1.weight")
        })?;
        let markov_rank = *w1_info.dims.first().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid markov_w1.weight dims")
        })? as usize;
        let vocab_size_unpadded = *w1_info.dims.get(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid markov_w1.weight vocab dim")
        })? as usize;

        let cfg = Self {
            num_hidden_layers,
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            sliding_window_size,
            is_swa,
            block_size,
            target_layer_ids,
            markov_rank,
            final_logit_softcapping,
            sample_from_anchor,
            has_confidence_head,
            has_markov_context,
            vocab_size_unpadded,
        };
        cfg.validate(n_target_logical_layers)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(cfg)
    }
}

pub fn apply_rope_single_f32(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_theta: f32,
) {
    assert_eq!(x.len(), n_heads * head_dim);
    assert_eq!(head_dim % 2, 0);
    let half = head_dim / 2;
    let theta = rope_theta as f64;
    let p = pos as f64;
    for pair in 0..half {
        let freq = theta.powf(-2.0 * (pair as f64) / (head_dim as f64));
        let (sin_a, cos_a) = (p * freq).sin_cos();
        for h in 0..n_heads {
            let base = h * head_dim;
            let x0 = x[base + pair] as f64;
            let x1 = x[base + pair + half] as f64;
            x[base + pair] = (x0 * cos_a - x1 * sin_a) as f32;
            x[base + pair + half] = (x0 * sin_a + x1 * cos_a) as f32;
        }
    }
}

fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (row[c] as f64) * (x[c] as f64);
        }
        out[r] = acc as f32;
    }
}

pub fn fuse_target_taps_f32(
    taps: &[&[f32]],
    ctx_mix: &[f32],
    ctx_norm: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    assert_eq!(taps.len(), ctx_mix.len());
    let h = ctx_norm.len();
    assert_eq!(out.len(), h);
    let mut mixed = vec![0.0f32; h];
    for j in 0..h {
        let mut acc = 0.0f64;
        for (ti, &alpha) in ctx_mix.iter().enumerate() {
            acc += (alpha as f64) * (taps[ti][j] as f64);
        }
        mixed[j] = acc as f32;
    }
    rmsnorm_weighted_f32(&mixed, ctx_norm, eps, out);
}

pub fn rnn_markov_step_f32(
    state: &mut [f32],
    w1_prev: &[f32],
    hidden_i: &[f32],
    f_rnn: &[f32],
    joint_proj_w: &[f32],
    joint_proj_b: &[f32],
    markov_out: &mut [f32],
) {
    let rank = state.len();
    let n_embd = hidden_i.len();
    assert_eq!(w1_prev.len(), rank);
    assert_eq!(f_rnn.len(), n_embd);
    assert_eq!(markov_out.len(), rank);
    let n_joint = 2 * rank + 2 * n_embd;
    assert_eq!(joint_proj_w.len(), 3 * rank * n_joint);
    assert_eq!(joint_proj_b.len(), 3 * rank);

    let mut joint_in = Vec::with_capacity(n_joint);
    joint_in.extend_from_slice(state);
    joint_in.extend_from_slice(w1_prev);
    joint_in.extend_from_slice(hidden_i);
    joint_in.extend_from_slice(f_rnn);

    let mut z = vec![0.0f32; 3 * rank];
    matvec_f32(joint_proj_w, 3 * rank, n_joint, &joint_in, &mut z);
    for k in 0..(3 * rank) {
        z[k] = ((z[k] as f64) + (joint_proj_b[k] as f64)) as f32;
    }

    for r in 0..rank {
        let gate = 1.0f64 / (1.0f64 + (-(z[r] as f64)).exp());
        let cand = (z[rank + r] as f64).tanh();
        let prev_s = state[r] as f64;
        state[r] = (gate * prev_s + (1.0f64 - gate) * cand) as f32;
        markov_out[r] = (z[2 * rank + r] as f64).tanh() as f32;
    }
}

#[derive(Clone, Debug)]
pub struct Inkling2DsparkLayerWeights {
    pub ctx_mix: Vec<f32>,
    pub ctx_norm: Vec<f32>,
    pub attn_k_ctx: Vec<f32>,
    pub attn_v_ctx: Vec<f32>,
    pub attn_k_ctx_norm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub attn_q: Vec<f32>,
    pub attn_k: Vec<f32>,
    pub attn_v: Vec<f32>,
    pub attn_output: Vec<f32>,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_down: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Inkling2DsparkKvCache {
    pub is_swa: Vec<bool>,
    pub sliding_window: usize,
    pub kv_dim: usize,
    pub ctx_k: Vec<Vec<Vec<f32>>>,
    pub ctx_v: Vec<Vec<Vec<f32>>>,
    pub ctx_pos: Vec<usize>,
}

impl Inkling2DsparkKvCache {
    pub fn new(cfg: &Inkling2DsparkConfig) -> Self {
        let nl = cfg.num_hidden_layers;
        Self {
            is_swa: cfg.is_swa.clone(),
            sliding_window: cfg.sliding_window_size,
            kv_dim: cfg.kv_dim(),
            ctx_k: vec![Vec::new(); nl],
            ctx_v: vec![Vec::new(); nl],
            ctx_pos: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.ctx_pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ctx_pos.is_empty()
    }

    pub fn rollback(&mut self, new_len: usize) {
        if new_len < self.ctx_pos.len() {
            self.ctx_pos.truncate(new_len);
            for l in 0..self.ctx_k.len() {
                self.ctx_k[l].truncate(new_len);
                self.ctx_v[l].truncate(new_len);
            }
        }
    }

    pub fn reset(&mut self) {
        self.ctx_pos.clear();
        for l in 0..self.ctx_k.len() {
            self.ctx_k[l].clear();
            self.ctx_v[l].clear();
        }
    }
}

#[derive(Clone, Debug)]
pub struct Inkling2DsparkCpuModel {
    pub cfg: Inkling2DsparkConfig,
    pub target_tok_embd: Vec<f32>,
    pub target_unembed: Vec<f32>,
    pub tok_norm: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub mask_embd: Vec<f32>,
    pub markov_ctx_mix: Vec<f32>,
    pub markov_ctx_norm: Vec<f32>,
    pub markov_w1: Vec<f32>,
    pub markov_w2: Vec<f32>,
    pub markov_w2_b: Vec<f32>,
    pub joint_proj_w: Vec<f32>,
    pub joint_proj_b: Vec<f32>,
    pub layers: Vec<Inkling2DsparkLayerWeights>,
}

fn load_gguf_f32_tensor(m: &GgufModel, name: &str, expected_elems: usize) -> Result<Vec<f32>, String> {
    let info = m
        .tensor_info(name)
        .ok_or_else(|| format!("missing DSpark GGUF tensor {name}"))?;
    let bytes = m
        .tensor_bytes(name)
        .ok_or_else(|| format!("DSpark GGUF tensor {name} is not mmap-backed"))?;
    let nelems = info.nelems().ok_or("nelems overflow")? as usize;
    if nelems != expected_elems {
        return Err(format!(
            "DSpark tensor {name} nelems {nelems} != expected {expected_elems}"
        ));
    }
    let mut out = vec![0.0f32; nelems];
    let inner = *info.dims.first().unwrap_or(&1) as usize;
    let rows = nelems / inner;
    let row_bytes = info.ggml_type.nbytes(inner).map_err(|e| e.to_string())?;
    for r in 0..rows {
        dequantize_row_any(
            info.ggml_type,
            &bytes[r * row_bytes..(r + 1) * row_bytes],
            &mut out[r * inner..(r + 1) * inner],
        )?;
    }
    Ok(out)
}

impl Inkling2DsparkCpuModel {
    pub fn from_gguf(
        m: &GgufModel,
        n_target_logical_layers: usize,
        target_tok_embd: Vec<f32>,
        target_unembed: Vec<f32>,
    ) -> Result<Self, String> {
        let cfg = Inkling2DsparkConfig::from_gguf(m, n_target_logical_layers)
            .map_err(|e| e.to_string())?;
        let h = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let hd = cfg.head_dim;
        let inter = cfg.intermediate_size;
        let n_taps = cfg.target_layer_ids.len();
        let rank = cfg.markov_rank;
        let vocab = cfg.vocab_size_unpadded;

        if target_tok_embd.len() < vocab * h || target_unembed.len() < vocab * h {
            return Err("target embedding/unembed smaller than DSpark unpadded vocab".to_string());
        }

        let tok_norm = load_gguf_f32_tensor(m, "token_embd_norm.weight", h)?;
        let output_norm = load_gguf_f32_tensor(m, "output_norm.weight", h)?;
        let mask_embd = load_gguf_f32_tensor(m, "mask_embd.weight", cfg.max_draft_tokens() * h)?;
        let markov_ctx_mix = load_gguf_f32_tensor(m, "markov_ctx_mix.weight", n_taps)?;
        let markov_ctx_norm = load_gguf_f32_tensor(m, "markov_ctx_norm.weight", h)?;
        let markov_w1 = load_gguf_f32_tensor(m, "markov_w1.weight", vocab * rank)?;
        let markov_w2 = load_gguf_f32_tensor(m, "markov_w2.weight", vocab * rank)?;
        let markov_w2_b = if m.tensor_info("markov_w2.bias").is_some() {
            load_gguf_f32_tensor(m, "markov_w2.bias", vocab)?
        } else {
            vec![0.0f32; vocab]
        };
        let n_joint = 2 * rank + 2 * h;
        let joint_proj_w = load_gguf_f32_tensor(m, "joint_proj.weight", 3 * rank * n_joint)?;
        let joint_proj_b = load_gguf_f32_tensor(m, "joint_proj.bias", 3 * rank)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for il in 0..cfg.num_hidden_layers {
            layers.push(Inkling2DsparkLayerWeights {
                ctx_mix: load_gguf_f32_tensor(m, &format!("blk.{il}.ctx_mix.weight"), n_taps)?,
                ctx_norm: load_gguf_f32_tensor(m, &format!("blk.{il}.ctx_norm.weight"), h)?,
                attn_k_ctx: load_gguf_f32_tensor(
                    m,
                    &format!("blk.{il}.attn_k_ctx.weight"),
                    kvd * h,
                )?,
                attn_v_ctx: load_gguf_f32_tensor(
                    m,
                    &format!("blk.{il}.attn_v_ctx.weight"),
                    kvd * h,
                )?,
                attn_k_ctx_norm: load_gguf_f32_tensor(
                    m,
                    &format!("blk.{il}.attn_k_ctx_norm.weight"),
                    hd,
                )?,
                attn_norm: load_gguf_f32_tensor(m, &format!("blk.{il}.attn_norm.weight"), h)?,
                attn_q: load_gguf_f32_tensor(m, &format!("blk.{il}.attn_q.weight"), qd * h)?,
                attn_k: load_gguf_f32_tensor(m, &format!("blk.{il}.attn_k.weight"), kvd * h)?,
                attn_v: load_gguf_f32_tensor(m, &format!("blk.{il}.attn_v.weight"), kvd * h)?,
                attn_output: load_gguf_f32_tensor(
                    m,
                    &format!("blk.{il}.attn_output.weight"),
                    h * qd,
                )?,
                attn_q_norm: load_gguf_f32_tensor(m, &format!("blk.{il}.attn_q_norm.weight"), hd)?,
                attn_k_norm: load_gguf_f32_tensor(m, &format!("blk.{il}.attn_k_norm.weight"), hd)?,
                ffn_norm: load_gguf_f32_tensor(m, &format!("blk.{il}.ffn_norm.weight"), h)?,
                ffn_gate: load_gguf_f32_tensor(m, &format!("blk.{il}.ffn_gate.weight"), inter * h)?,
                ffn_up: load_gguf_f32_tensor(m, &format!("blk.{il}.ffn_up.weight"), inter * h)?,
                ffn_down: load_gguf_f32_tensor(m, &format!("blk.{il}.ffn_down.weight"), h * inter)?,
            });
        }

        Ok(Self {
            cfg,
            target_tok_embd,
            target_unembed,
            tok_norm,
            output_norm,
            mask_embd,
            markov_ctx_mix,
            markov_ctx_norm,
            markov_w1,
            markov_w2,
            markov_w2_b,
            joint_proj_w,
            joint_proj_b,
            layers,
        })
    }

    pub fn inject_context(
        &self,
        kv: &mut Inkling2DsparkKvCache,
        pos: usize,
        taps: &[&[f32]],
    ) -> Result<Vec<f32>, String> {
        if taps.len() != self.cfg.target_layer_ids.len() {
            return Err(format!(
                "inject_context got {} taps, expected {}",
                taps.len(),
                self.cfg.target_layer_ids.len()
            ));
        }
        let h = self.cfg.hidden_size;
        let kvd = self.cfg.kv_dim();
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;

        let mut f_rnn = vec![0.0f32; h];
        fuse_target_taps_f32(
            taps,
            &self.markov_ctx_mix,
            &self.markov_ctx_norm,
            self.cfg.rms_norm_eps,
            &mut f_rnn,
        );

        let mut mixed = vec![0.0f32; h];
        let mut head_tmp = vec![0.0f32; hd];
        for (il, layer) in self.layers.iter().enumerate() {
            fuse_target_taps_f32(
                taps,
                &layer.ctx_mix,
                &layer.ctx_norm,
                self.cfg.rms_norm_eps,
                &mut mixed,
            );
            let mut kc = vec![0.0f32; kvd];
            let mut vc = vec![0.0f32; kvd];
            matvec_f32(&layer.attn_k_ctx, kvd, h, &mixed, &mut kc);
            matvec_f32(&layer.attn_v_ctx, kvd, h, &mixed, &mut vc);
            for kh in 0..n_kv {
                let off = kh * hd;
                rmsnorm_weighted_f32(
                    &kc[off..off + hd],
                    &layer.attn_k_ctx_norm,
                    self.cfg.rms_norm_eps,
                    &mut head_tmp,
                );
                kc[off..off + hd].copy_from_slice(&head_tmp);
            }
            apply_rope_single_f32(&mut kc, n_kv, hd, pos, self.cfg.rope_theta);
            kv.ctx_k[il].push(kc);
            kv.ctx_v[il].push(vc);
        }
        kv.ctx_pos.push(pos);
        Ok(f_rnn)
    }

    pub fn draft_block_greedy(
        &self,
        kv: &Inkling2DsparkKvCache,
        anchor_tok: usize,
        anchor_pos: usize,
        f_rnn: &[f32],
        block_len: usize,
    ) -> Result<(Vec<usize>, Vec<Vec<f32>>), String> {
        let h = self.cfg.hidden_size;
        let qd = self.cfg.q_dim();
        let kvd = self.cfg.kv_dim();
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let group = nh / nkv;
        let inter = self.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size_unpadded;
        let rank = self.cfg.markov_rank;

        if block_len < 2 || block_len > self.cfg.block_size {
            return Err(format!(
                "invalid block_len {block_len} for block_size {}",
                self.cfg.block_size
            ));
        }
        if anchor_tok >= vocab || f_rnn.len() != h {
            return Err("invalid anchor_tok or f_rnn length".to_string());
        }

        let mut block = vec![vec![0.0f32; h]; block_len];
        rmsnorm_weighted_f32(
            &self.target_tok_embd[anchor_tok * h..(anchor_tok + 1) * h],
            &self.tok_norm,
            self.cfg.rms_norm_eps,
            &mut block[0],
        );
        for slot in 1..block_len {
            let m_off = (slot - 1) * h;
            block[slot].copy_from_slice(&self.mask_embd[m_off..m_off + h]);
        }

        let scale = 1.0f64 / (hd as f64).sqrt();
        let mut head_tmp = vec![0.0f32; hd];
        for (il, layer) in self.layers.iter().enumerate() {
            let mut qs = vec![vec![0.0f32; qd]; block_len];
            let mut ks = vec![vec![0.0f32; kvd]; block_len];
            let mut vs = vec![vec![0.0f32; kvd]; block_len];

            for s in 0..block_len {
                let mut normed = vec![0.0f32; h];
                rmsnorm_weighted_f32(&block[s], &layer.attn_norm, self.cfg.rms_norm_eps, &mut normed);
                matvec_f32(&layer.attn_q, qd, h, &normed, &mut qs[s]);
                matvec_f32(&layer.attn_k, kvd, h, &normed, &mut ks[s]);
                matvec_f32(&layer.attn_v, kvd, h, &normed, &mut vs[s]);
                for qh in 0..nh {
                    let off = qh * hd;
                    rmsnorm_weighted_f32(
                        &qs[s][off..off + hd],
                        &layer.attn_q_norm,
                        self.cfg.rms_norm_eps,
                        &mut head_tmp,
                    );
                    qs[s][off..off + hd].copy_from_slice(&head_tmp);
                }
                for kh in 0..nkv {
                    let off = kh * hd;
                    rmsnorm_weighted_f32(
                        &ks[s][off..off + hd],
                        &layer.attn_k_norm,
                        self.cfg.rms_norm_eps,
                        &mut head_tmp,
                    );
                    ks[s][off..off + hd].copy_from_slice(&head_tmp);
                }
                let tok_pos = anchor_pos + s;
                apply_rope_single_f32(&mut qs[s], nh, hd, tok_pos, self.cfg.rope_theta);
                apply_rope_single_f32(&mut ks[s], nkv, hd, tok_pos, self.cfg.rope_theta);
            }

            let is_swa = self.cfg.is_swa[il];
            let min_ctx_pos = if is_swa {
                anchor_pos.saturating_sub(self.cfg.sliding_window_size)
            } else {
                0
            };

            let mut visible_ctx = Vec::new();
            for (ci, &cpos) in kv.ctx_pos.iter().enumerate() {
                if cpos <= anchor_pos && (!is_swa || cpos >= min_ctx_pos) {
                    visible_ctx.push(ci);
                }
            }
            let total_keys = visible_ctx.len() + block_len;

            for s in 0..block_len {
                let mut attn_cat = vec![0.0f32; qd];
                let mut scores = vec![0.0f64; total_keys];
                for qh in 0..nh {
                    let kvh = qh / group;
                    let qv = &qs[s][qh * hd..(qh + 1) * hd];
                    let mut max_sc = f64::NEG_INFINITY;
                    for (idx, &ci) in visible_ctx.iter().enumerate() {
                        let kv_k = &kv.ctx_k[il][ci][kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (qv[d] as f64) * (kv_k[d] as f64);
                        }
                        let sc = dot * scale;
                        scores[idx] = sc;
                        if sc > max_sc {
                            max_sc = sc;
                        }
                    }
                    for bs in 0..block_len {
                        let kv_k = &ks[bs][kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (qv[d] as f64) * (kv_k[d] as f64);
                        }
                        let sc = dot * scale;
                        scores[visible_ctx.len() + bs] = sc;
                        if sc > max_sc {
                            max_sc = sc;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for sc in &mut scores {
                        let e = (*sc - max_sc).exp();
                        *sc = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0f64 / sum_e;
                    let oh = &mut attn_cat[qh * hd..(qh + 1) * hd];
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (idx, &ci) in visible_ctx.iter().enumerate() {
                            acc += (scores[idx] * inv_e)
                                * (kv.ctx_v[il][ci][kvh * hd + d] as f64);
                        }
                        for bs in 0..block_len {
                            acc += (scores[visible_ctx.len() + bs] * inv_e)
                                * (vs[bs][kvh * hd + d] as f64);
                        }
                        oh[d] = acc as f32;
                    }
                }
                let mut proj = vec![0.0f32; h];
                matvec_f32(&layer.attn_output, h, qd, &attn_cat, &mut proj);
                for j in 0..h {
                    block[s][j] = ((block[s][j] as f64) + (proj[j] as f64)) as f32;
                }

                let mut ffn_in = vec![0.0f32; h];
                rmsnorm_weighted_f32(&block[s], &layer.ffn_norm, self.cfg.rms_norm_eps, &mut ffn_in);
                let mut gate_v = vec![0.0f32; inter];
                let mut up_v = vec![0.0f32; inter];
                matvec_f32(&layer.ffn_gate, inter, h, &ffn_in, &mut gate_v);
                matvec_f32(&layer.ffn_up, inter, h, &ffn_in, &mut up_v);
                for j in 0..inter {
                    let g = gate_v[j] as f64;
                    let silu = g / (1.0f64 + (-g).exp());
                    gate_v[j] = (silu * (up_v[j] as f64)) as f32;
                }
                let mut ffn_out = vec![0.0f32; h];
                matvec_f32(&layer.ffn_down, h, inter, &gate_v, &mut ffn_out);
                for j in 0..h {
                    block[s][j] = ((block[s][j] as f64) + (ffn_out[j] as f64)) as f32;
                }
            }
        }

        let mut hidden = vec![vec![0.0f32; h]; block_len];
        for s in 0..block_len {
            rmsnorm_weighted_f32(&block[s], &self.output_norm, self.cfg.rms_norm_eps, &mut hidden[s]);
        }

        let mut draft_tokens = Vec::with_capacity(block_len - 1);
        let mut draft_logits = Vec::with_capacity(block_len - 1);
        let mut state = vec![0.0f32; rank];
        let mut markov = vec![0.0f32; rank];
        let mut prev = anchor_tok;

        for i in 1..block_len {
            let mut base = vec![0.0f32; vocab];
            matvec_f32(
                &self.target_unembed[..vocab * h],
                vocab,
                h,
                &hidden[i],
                &mut base,
            );

            let w1_prev = &self.markov_w1[prev * rank..(prev + 1) * rank];
            rnn_markov_step_f32(
                &mut state,
                w1_prev,
                &hidden[i],
                f_rnn,
                &self.joint_proj_w,
                &self.joint_proj_b,
                &mut markov,
            );

            let mut bias = vec![0.0f32; vocab];
            matvec_f32(&self.markov_w2, vocab, rank, &markov, &mut bias);
            for v in 0..vocab {
                base[v] = ((base[v] as f64) + (bias[v] as f64) + (self.markov_w2_b[v] as f64)) as f32;
            }
            apply_final_logit_softcap_inplace_f32(&mut base, self.cfg.final_logit_softcapping);

            let best = base
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            draft_tokens.push(best);
            draft_logits.push(base);
            prev = best;
        }

        Ok((draft_tokens, draft_logits))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inkling2SpecVerifyState {
    Idle,
    Verifying {
        orig_len: usize,
        draft_len: usize,
    },
}

#[derive(Clone, Debug)]
pub struct Inkling2SpecSession {
    block_size: usize,
    state: Inkling2SpecVerifyState,
}

impl Inkling2SpecSession {
    pub fn new(block_size: usize) -> Result<Self, String> {
        if block_size < 2 || block_size > 16 {
            return Err(format!("invalid Inkling2 DSpark block_size={block_size}"));
        }
        Ok(Self {
            block_size,
            state: Inkling2SpecVerifyState::Idle,
        })
    }

    #[inline]
    pub fn state(&self) -> &Inkling2SpecVerifyState {
        &self.state
    }

    #[inline]
    pub fn max_draft_tokens(&self) -> usize {
        self.block_size - 1
    }

    pub fn begin_verify(
        &mut self,
        pool: &mut PagedKvPool,
        seq: &mut SeqKvState,
        loop_state: &mut Inkling2LoopState,
        draft_tokens: &[i32],
    ) -> Result<Vec<(usize, usize)>, String> {
        if self.state != Inkling2SpecVerifyState::Idle {
            return Err("begin_verify called while already Verifying".to_string());
        }
        if draft_tokens.is_empty() || draft_tokens.len() > self.max_draft_tokens() {
            return Err(format!(
                "invalid draft_tokens len {} (max {})",
                draft_tokens.len(),
                self.max_draft_tokens()
            ));
        }
        let orig_len = seq.seq_len;
        let reserve_count = draft_tokens.len() + 1;
        let slots = pool.reserve_positions(seq, reserve_count)?;
        if let Err(e) = loop_state.begin_speculate(reserve_count) {
            pool.rollback_seq(seq, orig_len);
            return Err(e);
        }
        self.state = Inkling2SpecVerifyState::Verifying {
            orig_len,
            draft_len: draft_tokens.len(),
        };
        Ok(slots)
    }

    pub fn commit_or_rollback(
        &mut self,
        pool: &mut PagedKvPool,
        seq: &mut SeqKvState,
        loop_state: &mut Inkling2LoopState,
        accepted: usize,
        accepted_sconv_snap: Option<&SConvLayerBankSnapshot>,
    ) -> Result<usize, String> {
        let (orig_len, draft_len) = match self.state {
            Inkling2SpecVerifyState::Verifying {
                orig_len,
                draft_len,
            } => (orig_len, draft_len),
            Inkling2SpecVerifyState::Idle => {
                return Err("commit_or_rollback called while Idle".to_string());
            }
        };
        if accepted > draft_len {
            return Err(format!("accepted {accepted} > draft_len {draft_len}"));
        }
        let committed_len = orig_len + accepted + 1;
        pool.rollback_seq(seq, committed_len);
        let _ = loop_state.commit_speculate(accepted + 1, accepted_sconv_snap)?;
        self.state = Inkling2SpecVerifyState::Idle;
        Ok(committed_len)
    }

    pub fn abort_rollback(
        &mut self,
        pool: &mut PagedKvPool,
        seq: &mut SeqKvState,
        loop_state: &mut Inkling2LoopState,
    ) -> Result<usize, String> {
        let orig_len = match self.state {
            Inkling2SpecVerifyState::Verifying { orig_len, .. } => orig_len,
            Inkling2SpecVerifyState::Idle => {
                return Err("abort_rollback called while Idle".to_string());
            }
        };
        pool.rollback_seq(seq, orig_len);
        let _ = loop_state.rollback_speculate()?;
        self.state = Inkling2SpecVerifyState::Idle;
        Ok(orig_len)
    }
}
