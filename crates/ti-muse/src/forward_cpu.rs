use std::collections::BTreeMap;

use ti_format::gguf::{GgmlType, GgufModel};
use ti_format::lora::LoraAdapter;

use crate::config::{
    parse_muse_lora_target, DFlash2Config, DFlash2TensorMap, MuseConfig, MuseLoraTarget,
    MuseTensorMap, MuseTensorSpec, MUSE_LORA_MAX_RANK,
};
use crate::dflash2::{
    extract_top_k_candidates, solve_dflash2_selector_chain, verify_greedy_draft_block,
    DFlash2SelectorLattice, DFlash2VerifyResult,
};
use crate::quants::{
    apply_rope_neox_inplace, apply_rope_norm_inplace, dequantize_row_any, dot_f32, gemv_any_f32,
    rmsnorm, rmsnorm_inplace, rmsnorm_no_weight, sigmoid_f32, silu_f32, softmax_inplace,
};

const SWA_RING_SLACK: usize = 64;

#[derive(Clone, Copy)]
struct MatrixRef<'a> {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    bytes: &'a [u8],
}

impl<'a> MatrixRef<'a> {
    fn from_spec(m: &'a GgufModel, spec: &MuseTensorSpec) -> Result<Self, String> {
        let bytes = m
            .tensor_bytes(&spec.name)
            .ok_or_else(|| format!("tensor {} not mmap-backed in GGUF", spec.name))?;
        let row_bytes = spec
            .ggml_type
            .nbytes(spec.cols)
            .map_err(|e| format!("tensor {} row_bytes: {e}", spec.name))?;
        let expected = spec
            .rows
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("tensor {} size overflow", spec.name))?;
        if bytes.len() != expected {
            return Err(format!(
                "tensor {} bytes {} != expected {}",
                spec.name,
                bytes.len(),
                expected
            ));
        }
        Ok(Self {
            ty: spec.ggml_type,
            rows: spec.rows,
            cols: spec.cols,
            row_bytes,
            bytes,
        })
    }

    fn dequant_row(&self, row_idx: usize, out: &mut [f32]) -> Result<(), String> {
        if row_idx >= self.rows {
            return Err(format!("row_idx={row_idx} >= rows={}", self.rows));
        }
        let off = row_idx * self.row_bytes;
        dequantize_row_any(self.ty, &self.bytes[off..off + self.row_bytes], out)
    }

    fn gemv(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        gemv_any_f32(self.ty, self.bytes, self.rows, self.cols, x, out)
    }
}

fn load_vec_f32(m: &GgufModel, spec: &MuseTensorSpec) -> Result<Vec<f32>, String> {
    let bytes = m
        .tensor_bytes(&spec.name)
        .ok_or_else(|| format!("tensor {} not mmap-backed in GGUF", spec.name))?;
    let total = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| format!("tensor {} elem count overflow", spec.name))?;
    let mut out = vec![0.0f32; total];
    dequantize_row_any(spec.ggml_type, bytes, &mut out)?;
    Ok(out)
}

struct MuseLayerWeights<'a> {
    is_swa: bool,
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    attn_q: MatrixRef<'a>,
    attn_k: MatrixRef<'a>,
    attn_v: MatrixRef<'a>,
    attn_gate: MatrixRef<'a>,
    attn_output: MatrixRef<'a>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Vec<f32>,
    ffn_gate: MatrixRef<'a>,
    ffn_up: MatrixRef<'a>,
    ffn_down: MatrixRef<'a>,
}

pub struct MuseCpuModel<'a> {
    pub cfg: MuseConfig,
    pub tensor_map: MuseTensorMap,
    token_embd: MatrixRef<'a>,
    output: MatrixRef<'a>,
    output_norm: Vec<f32>,
    layers: Vec<MuseLayerWeights<'a>>,
}

impl<'a> MuseCpuModel<'a> {
    pub fn from_gguf(m: &'a GgufModel) -> Result<Self, String> {
        let cfg = MuseConfig::from_gguf(m)?;
        let tensor_map = MuseTensorMap::from_gguf(m, &cfg)?;
        let token_embd = MatrixRef::from_spec(m, &tensor_map.token_embd)?;
        let output = MatrixRef::from_spec(m, &tensor_map.output)?;
        let output_norm = load_vec_f32(m, &tensor_map.output_norm)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for lt in &tensor_map.layers {
            layers.push(MuseLayerWeights {
                is_swa: lt.is_swa,
                attn_norm: load_vec_f32(m, &lt.attn_norm)?,
                post_attention_norm: load_vec_f32(m, &lt.post_attention_norm)?,
                attn_q: MatrixRef::from_spec(m, &lt.attn_q)?,
                attn_k: MatrixRef::from_spec(m, &lt.attn_k)?,
                attn_v: MatrixRef::from_spec(m, &lt.attn_v)?,
                attn_gate: MatrixRef::from_spec(m, &lt.attn_gate)?,
                attn_output: MatrixRef::from_spec(m, &lt.attn_output)?,
                attn_q_norm: load_vec_f32(m, &lt.attn_q_norm)?,
                attn_k_norm: load_vec_f32(m, &lt.attn_k_norm)?,
                ffn_norm: load_vec_f32(m, &lt.ffn_norm)?,
                post_ffw_norm: load_vec_f32(m, &lt.post_ffw_norm)?,
                ffn_gate: MatrixRef::from_spec(m, &lt.ffn_gate)?,
                ffn_up: MatrixRef::from_spec(m, &lt.ffn_up)?,
                ffn_down: MatrixRef::from_spec(m, &lt.ffn_down)?,
            });
        }

        Ok(Self {
            cfg,
            tensor_map,
            token_embd,
            output,
            output_norm,
            layers,
        })
    }

    pub fn embed_raw_token(&self, token_id: i32, out: &mut [f32]) -> Result<(), String> {
        if token_id < 0 || (token_id as usize) >= self.cfg.vocab_size {
            return Err(format!(
                "token_id={token_id} out of vocab range {}",
                self.cfg.vocab_size
            ));
        }
        self.token_embd.dequant_row(token_id as usize, out)
    }

    pub fn project_lm_head(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        self.output.gemv(x, out)
    }
}

#[derive(Clone, Debug)]
struct LayerKvStore {
    is_swa: bool,
    cap: usize,
    kv_dim: usize,
    slot_pos: Vec<Option<usize>>,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl LayerKvStore {
    fn new(is_swa: bool, cap: usize, kv_dim: usize) -> Self {
        Self {
            is_swa,
            cap,
            kv_dim,
            slot_pos: vec![None; cap],
            k: vec![0.0f32; cap * kv_dim],
            v: vec![0.0f32; cap * kv_dim],
        }
    }

    fn clear(&mut self) {
        self.slot_pos.fill(None);
    }

    fn write(&mut self, pos: usize, k_vec: &[f32], v_vec: &[f32]) -> Result<(), String> {
        if k_vec.len() != self.kv_dim || v_vec.len() != self.kv_dim {
            return Err(format!(
                "kv write dim mismatch: k={} v={} expected {}",
                k_vec.len(),
                v_vec.len(),
                self.kv_dim
            ));
        }
        let slot = if self.is_swa {
            pos % self.cap
        } else {
            if pos >= self.cap {
                return Err(format!(
                    "full KV cache overflow: pos={pos} >= cap={}",
                    self.cap
                ));
            }
            pos
        };
        let off = slot * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k_vec);
        self.v[off..off + self.kv_dim].copy_from_slice(v_vec);
        self.slot_pos[slot] = Some(pos);
        Ok(())
    }

    fn get(&self, pos: usize) -> Option<(&[f32], &[f32])> {
        let slot = if self.is_swa {
            pos % self.cap
        } else if pos < self.cap {
            pos
        } else {
            return None;
        };
        if self.slot_pos[slot] != Some(pos) {
            return None;
        }
        let off = slot * self.kv_dim;
        Some((&self.k[off..off + self.kv_dim], &self.v[off..off + self.kv_dim]))
    }

    fn rollback_to(&mut self, new_len: usize) {
        for slot in &mut self.slot_pos {
            if let Some(p) = *slot {
                if p >= new_len {
                    *slot = None;
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MuseStateCheckpoint {
    pub seq_len: usize,
}

#[derive(Clone, Debug)]
pub struct MuseKvCache {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub max_seq_len: usize,
    pub seq_len: usize,
    layers: Vec<LayerKvStore>,
}

impl MuseKvCache {
    pub fn new(cfg: &MuseConfig, max_seq_len: usize) -> Result<Self, String> {
        cfg.validate()?;
        if max_seq_len == 0 {
            return Err("MuseKvCache max_seq_len must be > 0".to_string());
        }
        let kv_dim = cfg.kv_dim();
        let swa_cap = (cfg.sliding_window + SWA_RING_SLACK).min(max_seq_len);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let is_swa = cfg.is_swa_layer(il);
            let cap = if is_swa { swa_cap } else { max_seq_len };
            layers.push(LayerKvStore::new(is_swa, cap, kv_dim));
        }
        Ok(Self {
            n_layers: cfg.n_layers,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            sliding_window: cfg.sliding_window,
            max_seq_len,
            seq_len: 0,
            layers,
        })
    }

    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.clear();
        }
        self.seq_len = 0;
    }

    pub fn checkpoint(&self) -> MuseStateCheckpoint {
        MuseStateCheckpoint {
            seq_len: self.seq_len,
        }
    }

    pub fn rollback_to(&mut self, new_len: usize) {
        for l in &mut self.layers {
            l.rollback_to(new_len);
        }
        if new_len < self.seq_len {
            self.seq_len = new_len;
        }
    }

    pub fn rollback_to_checkpoint(&mut self, ckpt: &MuseStateCheckpoint) {
        self.rollback_to(ckpt.seq_len);
    }
}

#[derive(Clone, Debug)]
pub struct MuseForwardOutput {
    pub logits: Vec<f32>,
    pub target_taps: Vec<Vec<f32>>,
    pub checkpoints: BTreeMap<String, Vec<f32>>,
}

pub fn argmax_logits(logits: &[f32]) -> Result<i32, String> {
    if logits.is_empty() {
        return Err("argmax_logits on empty slice".to_string());
    }
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    for (idx, &v) in logits.iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    Ok(best_idx as i32)
}

#[derive(Clone, Debug)]
pub struct MuseCpuLoraPair {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub a_row_major: Vec<f32>,
    pub b_t_scaled: Vec<f32>,
}

impl MuseCpuLoraPair {
    pub fn apply_add(&self, x: &[f32], y: &mut [f32], scale: f32) -> Result<(), String> {
        if scale == 0.0 {
            return Ok(());
        }
        if x.len() != self.in_dim || y.len() != self.out_dim {
            return Err(format!(
                "MuseCpuLoraPair dim mismatch: x={} y={} expected ({}, {})",
                x.len(),
                y.len(),
                self.in_dim,
                self.out_dim
            ));
        }
        let mut z = [0.0f64; MUSE_LORA_MAX_RANK];
        for r in 0..self.rank {
            let a_row = &self.a_row_major[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0f64;
            for k in 0..self.in_dim {
                acc += (a_row[k] as f64) * (x[k] as f64);
            }
            z[r] = acc * (scale as f64);
        }
        for o in 0..self.out_dim {
            let mut delta = 0.0f64;
            for r in 0..self.rank {
                delta += (self.b_t_scaled[r * self.out_dim + o] as f64) * z[r];
            }
            y[o] += delta as f32;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct MuseCpuLora {
    pub hash_u64: u64,
    pub pairs: BTreeMap<(usize, MuseLoraTarget), MuseCpuLoraPair>,
}

impl MuseCpuLora {
    pub fn from_adapter(cfg: &MuseConfig, adapter: &LoraAdapter) -> Result<Self, String> {
        if let Some(arch) = adapter.architecture() {
            let a = arch.trim();
            if !a.is_empty()
                && !a.eq_ignore_ascii_case("muse-glimmer")
                && !a.eq_ignore_ascii_case("muse")
                && !a.eq_ignore_ascii_case("muse_glimmer")
            {
                return Err(format!(
                    "MuseCpuLora architecture mismatch: expected 'muse-glimmer', got '{a}'"
                ));
            }
        }
        let d = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let ff = cfg.ffn_size;
        let mut pairs = BTreeMap::new();
        for (base_name, spec) in adapter.pairs() {
            if spec.is_3d_experts {
                return Err(format!("MuseCpuLora unsupported 3D expert LoRA '{base_name}'"));
            }
            let Some((il, target)) = parse_muse_lora_target(base_name) else {
                return Err(format!("MuseCpuLora unsupported target '{base_name}'"));
            };
            if il >= cfg.n_layers {
                return Err(format!(
                    "MuseCpuLora target '{base_name}' layer {il} >= n_layers {}",
                    cfg.n_layers
                ));
            }
            if spec.rank == 0 || spec.rank > MUSE_LORA_MAX_RANK {
                return Err(format!(
                    "MuseCpuLora '{base_name}' rank {} outside 1..={MUSE_LORA_MAX_RANK}",
                    spec.rank
                ));
            }
            let (exp_in, exp_out) = match target {
                MuseLoraTarget::AttnQ | MuseLoraTarget::AttnGate => (d, qd),
                MuseLoraTarget::AttnK | MuseLoraTarget::AttnV => (d, kvd),
                MuseLoraTarget::AttnOutput => (qd, d),
                MuseLoraTarget::FfnGate | MuseLoraTarget::FfnUp => (d, ff),
                MuseLoraTarget::FfnDown => (ff, d),
            };
            if spec.in_dim != exp_in || spec.out_dim != exp_out {
                return Err(format!(
                    "MuseCpuLora '{base_name}' shape ({}, {}) != expected ({exp_in}, {exp_out})",
                    spec.in_dim, spec.out_dim
                ));
            }
            let (a_row_major, b_t_scaled) = adapter.load_pair_f32(base_name)?;
            pairs.insert(
                (il, target),
                MuseCpuLoraPair {
                    rank: spec.rank,
                    in_dim: spec.in_dim,
                    out_dim: spec.out_dim,
                    a_row_major,
                    b_t_scaled,
                },
            );
        }
        if pairs.is_empty() {
            return Err("MuseCpuLora adapter has 0 LoRA pairs".to_string());
        }
        Ok(Self {
            hash_u64: adapter.adapter_hash_u64(),
            pairs,
        })
    }

    #[inline]
    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    pub fn apply_if_present(
        &self,
        layer_idx: usize,
        target: MuseLoraTarget,
        x: &[f32],
        y: &mut [f32],
        scale: f32,
    ) -> Result<(), String> {
        if scale == 0.0 {
            return Ok(());
        }
        if let Some(pair) = self.pairs.get(&(layer_idx, target)) {
            pair.apply_add(x, y, scale)?;
        }
        Ok(())
    }
}

pub fn forward_token_cpu(
    model: &MuseCpuModel<'_>,
    kv: &mut MuseKvCache,
    token_id: i32,
    pos: usize,
    tap_layers: &[usize],
    record_checkpoints: bool,
) -> Result<MuseForwardOutput, String> {
    forward_token_cpu_with_lora(
        model,
        kv,
        token_id,
        pos,
        tap_layers,
        record_checkpoints,
        None,
        0.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token_cpu_with_lora(
    model: &MuseCpuModel<'_>,
    kv: &mut MuseKvCache,
    token_id: i32,
    pos: usize,
    tap_layers: &[usize],
    record_checkpoints: bool,
    lora: Option<&MuseCpuLora>,
    lora_scale: f32,
) -> Result<MuseForwardOutput, String> {
    let cfg = &model.cfg;
    if kv.n_layers != cfg.n_layers || kv.n_kv_heads != cfg.n_kv_heads || kv.head_dim != cfg.head_dim
    {
        return Err("MuseKvCache dimensions mismatch MuseCpuModel".to_string());
    }
    if pos >= kv.max_seq_len {
        return Err(format!("pos={pos} >= kv.max_seq_len={}", kv.max_seq_len));
    }
    for &tl in tap_layers {
        if tl >= cfg.n_layers {
            return Err(format!("tap_layer={tl} >= n_layers={}", cfg.n_layers));
        }
    }

    let d = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let ff = cfg.ffn_size;
    let gqa = cfg.gqa_ratio();
    let attn_scale = 1.0f32 / (hd as f32).sqrt();

    let mut checkpoints = BTreeMap::new();
    let mut target_taps = vec![Vec::new(); tap_layers.len()];

    let mut embd_raw = vec![0.0f32; d];
    model.embed_raw_token(token_id, &mut embd_raw)?;
    let mut h = vec![0.0f32; d];
    rmsnorm_no_weight(&embd_raw, cfg.rms_eps, &mut h)?;
    if record_checkpoints {
        checkpoints.insert("embd_norm".to_string(), h.clone());
    }

    let mut attn_inp = vec![0.0f32; d];
    let mut q = vec![0.0f32; qd];
    let mut k = vec![0.0f32; kvd];
    let mut v = vec![0.0f32; kvd];
    let mut sdpa_out = vec![0.0f32; qd];
    let mut gate = vec![0.0f32; qd];
    let mut gated = vec![0.0f32; qd];
    let mut attn_proj = vec![0.0f32; d];
    let mut attn_post = vec![0.0f32; d];
    let mut ffn_inp = vec![0.0f32; d];
    let mut ffn_normed = vec![0.0f32; d];
    let mut ffn_g = vec![0.0f32; ff];
    let mut ffn_u = vec![0.0f32; ff];
    let mut ffn_act = vec![0.0f32; ff];
    let mut ffn_raw = vec![0.0f32; d];
    let mut ffn_post = vec![0.0f32; d];

    for (il, layer) in model.layers.iter().enumerate() {
        for (tap_slot, &tl) in tap_layers.iter().enumerate() {
            if tl == il {
                target_taps[tap_slot] = h.clone();
            }
        }

        rmsnorm(&h, &layer.attn_norm, cfg.rms_eps, &mut attn_inp)?;
        if record_checkpoints {
            checkpoints.insert(format!("attn_norm-{il}"), attn_inp.clone());
        }

        layer.attn_q.gemv(&attn_inp, &mut q)?;
        layer.attn_k.gemv(&attn_inp, &mut k)?;
        layer.attn_v.gemv(&attn_inp, &mut v)?;
        if let Some(la) = lora {
            la.apply_if_present(il, MuseLoraTarget::AttnQ, &attn_inp, &mut q, lora_scale)?;
            la.apply_if_present(il, MuseLoraTarget::AttnK, &attn_inp, &mut k, lora_scale)?;
            la.apply_if_present(il, MuseLoraTarget::AttnV, &attn_inp, &mut v, lora_scale)?;
        }

        for qh in 0..cfg.n_heads {
            rmsnorm_inplace(
                &mut q[qh * hd..(qh + 1) * hd],
                &layer.attn_q_norm,
                cfg.rms_eps,
            )?;
        }
        if record_checkpoints {
            checkpoints.insert(format!("Qcur_normed-{il}"), q.clone());
        }
        for kvh in 0..cfg.n_kv_heads {
            rmsnorm_inplace(
                &mut k[kvh * hd..(kvh + 1) * hd],
                &layer.attn_k_norm,
                cfg.rms_eps,
            )?;
        }

        if layer.is_swa {
            for qh in 0..cfg.n_heads {
                apply_rope_norm_inplace(
                    &mut q[qh * hd..(qh + 1) * hd],
                    pos,
                    cfg.rope_freq_base_swa,
                )?;
            }
            if record_checkpoints {
                checkpoints.insert(format!("Qcur_rope-{il}"), q.clone());
            }
            for kvh in 0..cfg.n_kv_heads {
                apply_rope_norm_inplace(
                    &mut k[kvh * hd..(kvh + 1) * hd],
                    pos,
                    cfg.rope_freq_base_swa,
                )?;
            }
        }

        kv.layers[il].write(pos, &k, &v)?;

        let pk_start = if layer.is_swa {
            pos.saturating_sub(cfg.sliding_window.saturating_sub(1))
        } else {
            0
        };
        let n_attend = pos - pk_start + 1;
        let mut scores = vec![0.0f32; n_attend];

        for qh in 0..cfg.n_heads {
            let kvh = qh / gqa;
            let q_head = &q[qh * hd..(qh + 1) * hd];
            for (ti, pk) in (pk_start..=pos).enumerate() {
                let (k_row, _) = kv.layers[il].get(pk).ok_or_else(|| {
                    format!("MuseKvCache missing layer={il} pos={pk} during attend at pos={pos}")
                })?;
                let k_head = &k_row[kvh * hd..(kvh + 1) * hd];
                scores[ti] = dot_f32(q_head, k_head)? * attn_scale;
            }
            softmax_inplace(&mut scores);
            let out_head = &mut sdpa_out[qh * hd..(qh + 1) * hd];
            out_head.fill(0.0);
            for (ti, pk) in (pk_start..=pos).enumerate() {
                let w = scores[ti];
                if let Some((_, v_row)) = kv.layers[il].get(pk) {
                    let v_head = &v_row[kvh * hd..(kvh + 1) * hd];
                    for j in 0..hd {
                        out_head[j] += w * v_head[j];
                    }
                }
            }
        }

        layer.attn_gate.gemv(&attn_inp, &mut gate)?;
        if let Some(la) = lora {
            la.apply_if_present(il, MuseLoraTarget::AttnGate, &attn_inp, &mut gate, lora_scale)?;
        }
        for gv in &mut gate {
            *gv = sigmoid_f32(*gv);
        }
        if record_checkpoints {
            checkpoints.insert(format!("attn_gate_sig-{il}"), gate.clone());
        }
        for j in 0..qd {
            gated[j] = sdpa_out[j] * gate[j];
        }

        layer.attn_output.gemv(&gated, &mut attn_proj)?;
        if let Some(la) = lora {
            la.apply_if_present(il, MuseLoraTarget::AttnOutput, &gated, &mut attn_proj, lora_scale)?;
        }
        rmsnorm(
            &attn_proj,
            &layer.post_attention_norm,
            cfg.post_norm_eps,
            &mut attn_post,
        )?;
        if record_checkpoints {
            checkpoints.insert(format!("attn_post_norm-{il}"), attn_post.clone());
        }
        for j in 0..d {
            ffn_inp[j] = attn_post[j] + h[j];
        }

        rmsnorm(&ffn_inp, &layer.ffn_norm, cfg.rms_eps, &mut ffn_normed)?;
        layer.ffn_gate.gemv(&ffn_normed, &mut ffn_g)?;
        layer.ffn_up.gemv(&ffn_normed, &mut ffn_u)?;
        if let Some(la) = lora {
            la.apply_if_present(il, MuseLoraTarget::FfnGate, &ffn_normed, &mut ffn_g, lora_scale)?;
            la.apply_if_present(il, MuseLoraTarget::FfnUp, &ffn_normed, &mut ffn_u, lora_scale)?;
        }
        for j in 0..ff {
            ffn_act[j] = silu_f32(ffn_g[j]) * ffn_u[j];
        }
        layer.ffn_down.gemv(&ffn_act, &mut ffn_raw)?;
        if let Some(la) = lora {
            la.apply_if_present(il, MuseLoraTarget::FfnDown, &ffn_act, &mut ffn_raw, lora_scale)?;
        }
        rmsnorm(
            &ffn_raw,
            &layer.post_ffw_norm,
            cfg.post_norm_eps,
            &mut ffn_post,
        )?;
        if record_checkpoints {
            checkpoints.insert(format!("ffn_post_norm-{il}"), ffn_post.clone());
        }
        for j in 0..d {
            h[j] = ffn_post[j] + ffn_inp[j];
        }
        if record_checkpoints {
            checkpoints.insert(format!("l_out-{il}"), h.clone());
        }
    }

    let mut result_norm = vec![0.0f32; d];
    rmsnorm(&h, &model.output_norm, cfg.rms_eps, &mut result_norm)?;
    if record_checkpoints {
        checkpoints.insert("result_norm".to_string(), result_norm.clone());
    }

    let mut logits = vec![0.0f32; cfg.vocab_size];
    model.project_lm_head(&result_norm, &mut logits)?;
    let scale = cfg.logit_scale;
    let cap = cfg.final_logit_softcapping;
    for lv in &mut logits {
        let mut x = *lv * scale;
        if cap > 0.0 {
            x = cap * (x / cap).tanh();
        }
        *lv = x;
    }
    if record_checkpoints {
        checkpoints.insert("result_output".to_string(), logits.clone());
    }

    kv.seq_len = kv.seq_len.max(pos + 1);
    Ok(MuseForwardOutput {
        logits,
        target_taps,
        checkpoints,
    })
}

struct DFlash2LayerWeights<'a> {
    is_swa: bool,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_q: MatrixRef<'a>,
    attn_k: MatrixRef<'a>,
    attn_v: MatrixRef<'a>,
    attn_output: MatrixRef<'a>,
    attn_conv_base: Vec<f32>,
    attn_conv_proj: MatrixRef<'a>,
    ffn_gate: MatrixRef<'a>,
    ffn_up: MatrixRef<'a>,
    ffn_down: MatrixRef<'a>,
    ffn_conv_base: Vec<f32>,
    ffn_conv_proj: MatrixRef<'a>,
}

pub struct DFlash2CpuModel<'a> {
    pub cfg: DFlash2Config,
    pub tensor_map: DFlash2TensorMap,
    enc_output_norm: Vec<f32>,
    output_norm: Vec<f32>,
    fc: MatrixRef<'a>,
    selector_hidden: MatrixRef<'a>,
    selector_predecessor: MatrixRef<'a>,
    selector_successor: MatrixRef<'a>,
    layers: Vec<DFlash2LayerWeights<'a>>,
}

impl<'a> DFlash2CpuModel<'a> {
    pub fn from_gguf(m: &'a GgufModel) -> Result<Self, String> {
        let cfg = DFlash2Config::from_gguf(m)?;
        let tensor_map = DFlash2TensorMap::from_gguf(m, &cfg)?;
        let enc_output_norm = load_vec_f32(m, &tensor_map.enc_output_norm)?;
        let output_norm = load_vec_f32(m, &tensor_map.output_norm)?;
        let fc = MatrixRef::from_spec(m, &tensor_map.fc)?;
        let selector_hidden = MatrixRef::from_spec(m, &tensor_map.selector_hidden)?;
        let selector_predecessor = MatrixRef::from_spec(m, &tensor_map.selector_predecessor)?;
        let selector_successor = MatrixRef::from_spec(m, &tensor_map.selector_successor)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for (il, lt) in tensor_map.layers.iter().enumerate() {
            layers.push(DFlash2LayerWeights {
                is_swa: cfg.is_swa_layer(il),
                attn_norm: load_vec_f32(m, &lt.attn_norm)?,
                ffn_norm: load_vec_f32(m, &lt.ffn_norm)?,
                attn_q_norm: load_vec_f32(m, &lt.attn_q_norm)?,
                attn_k_norm: load_vec_f32(m, &lt.attn_k_norm)?,
                attn_q: MatrixRef::from_spec(m, &lt.attn_q)?,
                attn_k: MatrixRef::from_spec(m, &lt.attn_k)?,
                attn_v: MatrixRef::from_spec(m, &lt.attn_v)?,
                attn_output: MatrixRef::from_spec(m, &lt.attn_output)?,
                attn_conv_base: load_vec_f32(m, &lt.attn_conv_base)?,
                attn_conv_proj: MatrixRef::from_spec(m, &lt.attn_conv_proj)?,
                ffn_gate: MatrixRef::from_spec(m, &lt.ffn_gate)?,
                ffn_up: MatrixRef::from_spec(m, &lt.ffn_up)?,
                ffn_down: MatrixRef::from_spec(m, &lt.ffn_down)?,
                ffn_conv_base: load_vec_f32(m, &lt.ffn_conv_base)?,
                ffn_conv_proj: MatrixRef::from_spec(m, &lt.ffn_conv_proj)?,
            });
        }

        Ok(Self {
            cfg,
            tensor_map,
            enc_output_norm,
            output_norm,
            fc,
            selector_hidden,
            selector_predecessor,
            selector_successor,
            layers,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DFlash2KvCache {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub max_seq_len: usize,
    pub seq_len: usize,
    layers: Vec<LayerKvStore>,
}

impl DFlash2KvCache {
    pub fn new(cfg: &DFlash2Config, max_seq_len: usize) -> Result<Self, String> {
        cfg.validate_standalone()?;
        if max_seq_len == 0 {
            return Err("DFlash2KvCache max_seq_len must be > 0".to_string());
        }
        let kv_dim = cfg.kv_dim();
        let swa_cap = (cfg.sliding_window + SWA_RING_SLACK).min(max_seq_len);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let is_swa = cfg.is_swa_layer(il);
            let cap = if is_swa { swa_cap } else { max_seq_len };
            layers.push(LayerKvStore::new(is_swa, cap, kv_dim));
        }
        Ok(Self {
            n_layers: cfg.n_layers,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            sliding_window: cfg.sliding_window,
            max_seq_len,
            seq_len: 0,
            layers,
        })
    }

    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.clear();
        }
        self.seq_len = 0;
    }

    pub fn rollback_to(&mut self, new_len: usize) {
        for l in &mut self.layers {
            l.rollback_to(new_len);
        }
        if new_len < self.seq_len {
            self.seq_len = new_len;
        }
    }
}

pub fn dflash2_conv_cpu(
    hidden: &[f32],
    dynamic: &[f32],
    base: &[f32],
    block_size: usize,
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
    side: usize,
) -> Result<Vec<f32>, String> {
    if side >= 2 {
        return Err(format!("dflash2_conv_cpu: invalid side={side}"));
    }
    if group_size == 0 || hidden_size % group_size != 0 {
        return Err(format!(
            "dflash2_conv_cpu: hidden_size={hidden_size} not divisible by group_size={group_size}"
        ));
    }
    let n_groups = hidden_size / group_size;
    let proj_dim = 2 * kernel_size * n_groups;
    if hidden.len() != block_size * hidden_size {
        return Err(format!(
            "dflash2_conv_cpu: hidden len {} != {}",
            hidden.len(),
            block_size * hidden_size
        ));
    }
    if dynamic.len() != block_size * proj_dim {
        return Err(format!(
            "dflash2_conv_cpu: dynamic len {} != {}",
            dynamic.len(),
            block_size * proj_dim
        ));
    }
    if base.len() != 2 * kernel_size * hidden_size {
        return Err(format!(
            "dflash2_conv_cpu: base len {} != {}",
            base.len(),
            2 * kernel_size * hidden_size
        ));
    }

    let n_taps = kernel_size.min(block_size);
    let mut out = vec![0.0f32; block_size * hidden_size];
    for t in 0..block_size {
        let dyn_t = &dynamic[t * proj_dim..(t + 1) * proj_dim];
        let out_t = &mut out[t * hidden_size..(t + 1) * hidden_size];
        for tap in 0..n_taps {
            if tap > t {
                break;
            }
            let prev_h = &hidden[(t - tap) * hidden_size..(t - tap + 1) * hidden_size];
            let dyn_off = (side * kernel_size + tap) * n_groups;
            let base_off = (side * kernel_size + tap) * hidden_size;
            for g in 0..n_groups {
                let dw = dyn_t[dyn_off + g];
                let ch_start = g * group_size;
                for c in 0..group_size {
                    let h_idx = ch_start + c;
                    let w = dw + base[base_off + h_idx];
                    out_t[h_idx] += w * prev_h[h_idx];
                }
            }
        }
    }
    Ok(out)
}

pub fn dflash2_inject_cpu(
    df_model: &DFlash2CpuModel<'_>,
    df_kv: &mut DFlash2KvCache,
    target_taps: &[Vec<f32>],
    pos: usize,
) -> Result<Vec<f32>, String> {
    let cfg = &df_model.cfg;
    if pos >= df_kv.max_seq_len {
        return Err(format!(
            "dflash2_inject_cpu: pos={pos} >= df_kv.max_seq_len={}",
            df_kv.max_seq_len
        ));
    }
    if target_taps.len() != cfg.target_layers.len() {
        return Err(format!(
            "dflash2_inject_cpu: got {} taps != expected {}",
            target_taps.len(),
            cfg.target_layers.len()
        ));
    }
    let d = cfg.hidden_size;
    let mut flat = Vec::with_capacity(cfg.target_layers.len() * d);
    for (idx, tap) in target_taps.iter().enumerate() {
        if tap.len() != d {
            return Err(format!(
                "dflash2_inject_cpu: tap[{idx}] len {} != hidden_size {d}",
                tap.len()
            ));
        }
        flat.extend_from_slice(tap);
    }

    let mut fc_out = vec![0.0f32; d];
    df_model.fc.gemv(&flat, &mut fc_out)?;
    let mut inp_g = vec![0.0f32; d];
    rmsnorm(&fc_out, &df_model.enc_output_norm, cfg.rms_eps, &mut inp_g)?;

    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let mut k = vec![0.0f32; kvd];
    let mut v = vec![0.0f32; kvd];
    for (il, layer) in df_model.layers.iter().enumerate() {
        layer.attn_k.gemv(&inp_g, &mut k)?;
        layer.attn_v.gemv(&inp_g, &mut v)?;
        for kvh in 0..cfg.n_kv_heads {
            let head_k = &mut k[kvh * hd..(kvh + 1) * hd];
            rmsnorm_inplace(head_k, &layer.attn_k_norm, cfg.rms_eps)?;
            apply_rope_neox_inplace(head_k, pos, cfg.rope_freq_base)?;
        }
        df_kv.layers[il].write(pos, &k, &v)?;
    }

    df_kv.seq_len = df_kv.seq_len.max(pos + 1);
    Ok(inp_g)
}

#[derive(Clone, Debug)]
pub struct DFlash2DraftBlockOutput {
    pub draft_tokens: Vec<i32>,
    pub lattice: DFlash2SelectorLattice,
    pub embd: Vec<f32>,
    pub logits: Vec<f32>,
}

pub fn dflash2_draft_block_cpu(
    target_model: &MuseCpuModel<'_>,
    df_model: &DFlash2CpuModel<'_>,
    df_kv: &DFlash2KvCache,
    anchor_token: i32,
    pos0: usize,
    n_drafts: usize,
) -> Result<DFlash2DraftBlockOutput, String> {
    let cfg = &df_model.cfg;
    cfg.validate(&target_model.cfg)?;
    let block_size = (n_drafts + 1).min(cfg.block_size);
    if block_size < 2 {
        return Err(format!("dflash2_draft_block_cpu: block_size={block_size} < 2"));
    }

    let d = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let ff = cfg.ffn_size;
    let gqa = cfg.n_heads / cfg.n_kv_heads;
    let proj_dim = cfg.conv_proj_dim();
    let attn_scale = 1.0f32 / (hd as f32).sqrt();

    let mut inp_l = vec![0.0f32; block_size * d];
    for t in 0..block_size {
        let tok = if t == 0 {
            anchor_token
        } else {
            cfg.mask_token_id
        };
        target_model.embed_raw_token(tok, &mut inp_l[t * d..(t + 1) * d])?;
    }

    let mut noise_norm = vec![0.0f32; block_size * d];
    let mut attn_dyn = vec![0.0f32; block_size * proj_dim];
    let mut q_blk = vec![0.0f32; block_size * qd];
    let mut k_blk = vec![0.0f32; block_size * kvd];
    let mut v_blk = vec![0.0f32; block_size * kvd];
    let mut attn_out_blk = vec![0.0f32; block_size * d];
    let mut ffn_inp = vec![0.0f32; block_size * d];
    let mut ffn_normed = vec![0.0f32; block_size * d];
    let mut ffn_dyn = vec![0.0f32; block_size * proj_dim];
    let mut ffn_out_blk = vec![0.0f32; block_size * d];
    let mut sdpa_t = vec![0.0f32; qd];
    let mut ffn_g = vec![0.0f32; ff];
    let mut ffn_u = vec![0.0f32; ff];
    let mut ffn_act = vec![0.0f32; ff];

    for (il, layer) in df_model.layers.iter().enumerate() {
        for t in 0..block_size {
            rmsnorm(
                &inp_l[t * d..(t + 1) * d],
                &layer.attn_norm,
                cfg.rms_eps,
                &mut noise_norm[t * d..(t + 1) * d],
            )?;
            layer.attn_conv_proj.gemv(
                &noise_norm[t * d..(t + 1) * d],
                &mut attn_dyn[t * proj_dim..(t + 1) * proj_dim],
            )?;
        }

        let conv_in = dflash2_conv_cpu(
            &noise_norm,
            &attn_dyn,
            &layer.attn_conv_base,
            block_size,
            d,
            cfg.conv_kernel_size,
            cfg.conv_group_size,
            0,
        )?;

        for t in 0..block_size {
            let x_t = &conv_in[t * d..(t + 1) * d];
            let q_t = &mut q_blk[t * qd..(t + 1) * qd];
            let k_t = &mut k_blk[t * kvd..(t + 1) * kvd];
            let v_t = &mut v_blk[t * kvd..(t + 1) * kvd];
            layer.attn_q.gemv(x_t, q_t)?;
            layer.attn_k.gemv(x_t, k_t)?;
            layer.attn_v.gemv(x_t, v_t)?;
            let pos_t = pos0 + t;
            for qh in 0..cfg.n_heads {
                let qh_slice = &mut q_t[qh * hd..(qh + 1) * hd];
                rmsnorm_inplace(qh_slice, &layer.attn_q_norm, cfg.rms_eps)?;
                apply_rope_neox_inplace(qh_slice, pos_t, cfg.rope_freq_base)?;
            }
            for kvh in 0..cfg.n_kv_heads {
                let kh_slice = &mut k_t[kvh * hd..(kvh + 1) * hd];
                rmsnorm_inplace(kh_slice, &layer.attn_k_norm, cfg.rms_eps)?;
                apply_rope_neox_inplace(kh_slice, pos_t, cfg.rope_freq_base)?;
            }
        }

        for t in 0..block_size {
            let pos_q = pos0 + t;
            let ctx_start = if layer.is_swa {
                pos_q.saturating_sub(cfg.sliding_window.saturating_sub(1))
            } else {
                0
            };
            let ctx_end = pos0.min(df_kv.seq_len);
            let ctx_positions: Vec<usize> = if ctx_start < ctx_end {
                (ctx_start..ctx_end)
                    .filter(|&pk| df_kv.layers[il].get(pk).is_some())
                    .collect()
            } else {
                Vec::new()
            };
            let blk_limit = if cfg.causal { t + 1 } else { block_size };
            let total_k = ctx_positions.len() + blk_limit;
            let mut scores = vec![0.0f32; total_k];
            let q_t = &q_blk[t * qd..(t + 1) * qd];

            for qh in 0..cfg.n_heads {
                let kvh = qh / gqa;
                let q_head = &q_t[qh * hd..(qh + 1) * hd];
                for (ci, &pk) in ctx_positions.iter().enumerate() {
                    if let Some((k_row, _)) = df_kv.layers[il].get(pk) {
                        let k_head = &k_row[kvh * hd..(kvh + 1) * hd];
                        scores[ci] = dot_f32(q_head, k_head)? * attn_scale;
                    }
                }
                for u in 0..blk_limit {
                    let k_head = &k_blk[u * kvd + kvh * hd..u * kvd + (kvh + 1) * hd];
                    scores[ctx_positions.len() + u] = dot_f32(q_head, k_head)? * attn_scale;
                }
                softmax_inplace(&mut scores);

                let out_head = &mut sdpa_t[qh * hd..(qh + 1) * hd];
                out_head.fill(0.0);
                for (ci, &pk) in ctx_positions.iter().enumerate() {
                    let w = scores[ci];
                    if let Some((_, v_row)) = df_kv.layers[il].get(pk) {
                        let v_head = &v_row[kvh * hd..(kvh + 1) * hd];
                        for j in 0..hd {
                            out_head[j] += w * v_head[j];
                        }
                    }
                }
                for u in 0..blk_limit {
                    let w = scores[ctx_positions.len() + u];
                    let v_head = &v_blk[u * kvd + kvh * hd..u * kvd + (kvh + 1) * hd];
                    for j in 0..hd {
                        out_head[j] += w * v_head[j];
                    }
                }
            }
            layer
                .attn_output
                .gemv(&sdpa_t, &mut attn_out_blk[t * d..(t + 1) * d])?;
        }

        let attn_conv_out = dflash2_conv_cpu(
            &attn_out_blk,
            &attn_dyn,
            &layer.attn_conv_base,
            block_size,
            d,
            cfg.conv_kernel_size,
            cfg.conv_group_size,
            1,
        )?;
        for j in 0..(block_size * d) {
            ffn_inp[j] = attn_conv_out[j] + inp_l[j];
        }

        for t in 0..block_size {
            rmsnorm(
                &ffn_inp[t * d..(t + 1) * d],
                &layer.ffn_norm,
                cfg.rms_eps,
                &mut ffn_normed[t * d..(t + 1) * d],
            )?;
            layer.ffn_conv_proj.gemv(
                &ffn_normed[t * d..(t + 1) * d],
                &mut ffn_dyn[t * proj_dim..(t + 1) * proj_dim],
            )?;
        }

        let ffn_conv_in = dflash2_conv_cpu(
            &ffn_normed,
            &ffn_dyn,
            &layer.ffn_conv_base,
            block_size,
            d,
            cfg.conv_kernel_size,
            cfg.conv_group_size,
            0,
        )?;
        for t in 0..block_size {
            let x_t = &ffn_conv_in[t * d..(t + 1) * d];
            layer.ffn_gate.gemv(x_t, &mut ffn_g)?;
            layer.ffn_up.gemv(x_t, &mut ffn_u)?;
            for j in 0..ff {
                ffn_act[j] = silu_f32(ffn_g[j]) * ffn_u[j];
            }
            layer
                .ffn_down
                .gemv(&ffn_act, &mut ffn_out_blk[t * d..(t + 1) * d])?;
        }

        let ffn_conv_out = dflash2_conv_cpu(
            &ffn_out_blk,
            &ffn_dyn,
            &layer.ffn_conv_base,
            block_size,
            d,
            cfg.conv_kernel_size,
            cfg.conv_group_size,
            1,
        )?;
        for j in 0..(block_size * d) {
            inp_l[j] = ffn_conv_out[j] + ffn_inp[j];
        }
    }

    let mut embd = vec![0.0f32; block_size * d];
    let vocab = cfg.vocab_size;
    let mut logits = vec![0.0f32; block_size * vocab];
    for t in 0..block_size {
        rmsnorm(
            &inp_l[t * d..(t + 1) * d],
            &df_model.output_norm,
            cfg.rms_eps,
            &mut embd[t * d..(t + 1) * d],
        )?;
        let logit_row = &mut logits[t * vocab..(t + 1) * vocab];
        target_model.project_lm_head(&embd[t * d..(t + 1) * d], logit_row)?;
        if cfg.logit_scale != 0.0 {
            for lv in logit_row.iter_mut() {
                *lv *= cfg.logit_scale;
            }
        }
        if cfg.final_logit_softcapping > 0.0 && !cfg.selector_softcap_after_correction {
            let cap = cfg.final_logit_softcapping;
            for lv in logit_row.iter_mut() {
                *lv = cap * (*lv / cap).tanh();
            }
        }
    }

    let top_k = cfg.selector_top_k;
    let rank = cfg.selector_rank;
    let mut candidates = vec![0i32; block_size * top_k];
    let mut unaries = vec![0.0f32; block_size * top_k];
    let mut gates = vec![0.0f32; block_size * rank];
    for p in 0..block_size {
        let (cids, uvals) = extract_top_k_candidates(&logits[p * vocab..(p + 1) * vocab], top_k)?;
        candidates[p * top_k..(p + 1) * top_k].copy_from_slice(&cids);
        unaries[p * top_k..(p + 1) * top_k].copy_from_slice(&uvals);
        df_model
            .selector_hidden
            .gemv(&embd[p * d..(p + 1) * d], &mut gates[p * rank..(p + 1) * rank])?;
    }

    let mut scores = vec![0.0f32; block_size * top_k * top_k];
    let mut pred_vec = vec![0.0f32; rank];
    let mut cond_vec = vec![0.0f32; rank];
    let mut succ_vec = vec![0.0f32; rank];
    let apply_post_cap = cfg.selector_softcap_after_correction && cfg.final_logit_softcapping > 0.0;
    let post_cap = cfg.final_logit_softcapping;

    if block_size > 1 {
        df_model
            .selector_predecessor
            .dequant_row(anchor_token as usize, &mut pred_vec)?;
        let gate_1 = &gates[rank..2 * rank];
        for r in 0..rank {
            cond_vec[r] = pred_vec[r] * gate_1[r];
        }
        let mut row1 = vec![0.0f32; top_k];
        for c in 0..top_k {
            let cid = candidates[top_k + c] as usize;
            df_model.selector_successor.dequant_row(cid, &mut succ_vec)?;
            let mut s = unaries[top_k + c] + dot_f32(&succ_vec, &cond_vec)?;
            if apply_post_cap {
                s = post_cap * (s / post_cap).tanh();
            }
            row1[c] = s;
        }
        for j in 0..top_k {
            let off = (top_k + j) * top_k;
            scores[off..off + top_k].copy_from_slice(&row1);
        }
    }

    for p in 2..block_size {
        let gate_p = &gates[p * rank..(p + 1) * rank];
        let mut succ_rows = vec![0.0f32; top_k * rank];
        for c in 0..top_k {
            let cid = candidates[p * top_k + c] as usize;
            df_model
                .selector_successor
                .dequant_row(cid, &mut succ_rows[c * rank..(c + 1) * rank])?;
        }
        for j in 0..top_k {
            let pid = candidates[(p - 1) * top_k + j] as usize;
            df_model
                .selector_predecessor
                .dequant_row(pid, &mut pred_vec)?;
            for r in 0..rank {
                cond_vec[r] = pred_vec[r] * gate_p[r];
            }
            let off = (p * top_k + j) * top_k;
            for c in 0..top_k {
                let mut s = unaries[p * top_k + c]
                    + dot_f32(&succ_rows[c * rank..(c + 1) * rank], &cond_vec)?;
                if apply_post_cap {
                    s = post_cap * (s / post_cap).tanh();
                }
                scores[off + c] = s;
            }
        }
    }

    let lattice = DFlash2SelectorLattice {
        block_size,
        top_k,
        candidates,
        scores,
    };
    let draft_tokens = solve_dflash2_selector_chain(&lattice, n_drafts, 0.0)?;
    Ok(DFlash2DraftBlockOutput {
        draft_tokens,
        lattice,
        embd,
        logits,
    })
}

pub fn run_dflash2_greedy_step_cpu(
    target_model: &MuseCpuModel<'_>,
    target_kv: &mut MuseKvCache,
    df_model: &DFlash2CpuModel<'_>,
    df_kv: &mut DFlash2KvCache,
    anchor_token: i32,
    pos0: usize,
    n_drafts: usize,
) -> Result<(DFlash2VerifyResult, Vec<i32>), String> {
    let draft_out =
        dflash2_draft_block_cpu(target_model, df_model, df_kv, anchor_token, pos0, n_drafts)?;
    let draft_tokens = draft_out.draft_tokens;
    let n_verify = draft_tokens.len() + 1;
    let mut target_argmax = Vec::with_capacity(n_verify);
    let mut verify_taps = Vec::with_capacity(n_verify);

    for step in 0..n_verify {
        let tok = if step == 0 {
            anchor_token
        } else {
            draft_tokens[step - 1]
        };
        let out = forward_token_cpu(
            target_model,
            target_kv,
            tok,
            pos0 + step,
            &df_model.cfg.target_layers,
            false,
        )?;
        target_argmax.push(argmax_logits(&out.logits)?);
        verify_taps.push(out.target_taps);
    }

    let res = verify_greedy_draft_block(&draft_tokens, &target_argmax, pos0)?;
    target_kv.rollback_to(res.target_committed_len);
    for (step, taps) in verify_taps.iter().take(res.draft_inject_count).enumerate() {
        dflash2_inject_cpu(df_model, df_kv, taps, pos0 + step)?;
    }
    Ok((res, draft_tokens))
}
