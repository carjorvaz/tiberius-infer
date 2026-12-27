use std::path::Path;

use ti_cpu::gguf_kquant::{
    dequantize_row_any, dot_row_any_f32, eval_kquant_moe_batch_r4, matmul_row_major_f32,
    repack_kquant_to_r4_vec, swiglu_limit_inplace, swiglu_unclamped_inplace, KQuantExpertR4View,
    KQuantR4Type,
};
use ti_engram::{engram_hash, GgufEngramReader};
use ti_format::gguf::{GgufMemoryModel, GgufModel, GgufTensorInfo, GgufValue};
use ti_format::ortho_proj::{apply_ortho_proj_layer_f32, OrthoProjBasis, OrthoProjMode};
use ti_format::router_steer::{validate_steer_strength, RouterSteerBias, RouterSteerSpace};

use super::config::{
    Hy4GgufConfig, Hy4GgufFfnTensors, Hy4GgufSource, Hy4GgufTensorMap, Hy4GgufTensorSpec,
    HY4_GGUF_ENGRAM_EPS, HY4_GGUF_ROUTER_NORM_EPS,
};
use super::dfly21::{
    dfly21_draft_block_cpu, DFly21DraftOutput, DFly21TargetKvLayerView, DFly21Weights,
};

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
fn rmsnorm_rows_slice(input: &[f32], w: &[f32], out: &mut [f32], d: usize, eps: f32) {
    debug_assert_eq!(input.len(), out.len());
    debug_assert_eq!(w.len(), d);
    let rows = input.len() / d;
    for r in 0..rows {
        let x = &input[r * d..(r + 1) * d];
        let y = &mut out[r * d..(r + 1) * d];
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / (d as f32) + eps).sqrt();
        for i in 0..d {
            y[i] = x[i] * inv * w[i];
        }
    }
}

#[inline]
fn rope_interleaved_slice(slice: &mut [f32], pos: usize, theta: f64) {
    let half = slice.len() / 2;
    let dim_f = slice.len() as f64;
    for i in 0..half {
        let freq = 1.0f64 / theta.powf((2 * i) as f64 / dim_f);
        let ang = (pos as f64) * freq;
        let sn = ang.sin() as f32;
        let cs = ang.cos() as f32;
        let x0 = slice[2 * i];
        let x1 = slice[2 * i + 1];
        slice[2 * i] = x0 * cs - x1 * sn;
        slice[2 * i + 1] = x0 * sn + x1 * cs;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn hc_pre_mix_norm_gguf(
    x: &[f32],
    hc_fn: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    norm_w: &[f32],
    nout: usize,
    t: usize,
    cfg: &Hy4GgufConfig,
    cur_out: &mut [f32],
    mut post_out: Option<&mut [f32]>,
) -> Result<(), String> {
    let nhc = cfg.hc_mult;
    let hid = cfg.hidden;
    let k = nhc * hid;
    if nout != nhc && nout != 2 * nhc {
        return Err(format!("hc_pre_mix_norm_gguf: invalid nout={nout} for hc_mult={nhc}"));
    }
    if x.len() != t * k || hc_fn.len() != nout * k || hc_base.len() != nout || cur_out.len() != t * hid {
        return Err("hc_pre_mix_norm_gguf: buffer length mismatch".to_string());
    }
    if let Some(ref p) = post_out {
        if p.len() != t * nhc {
            return Err("hc_pre_mix_norm_gguf: post_out length mismatch".to_string());
        }
    }

    let mut acc = vec![0.0f32; nout];
    let mut pre = vec![0.0f32; nhc];

    for tok in 0..t {
        let xt = &x[tok * k..(tok + 1) * k];
        let mut ss = 0.0f32;
        acc.fill(0.0);
        for i in 0..k {
            let v = xt[i];
            ss += v * v;
            for j in 0..nout {
                acc[j] += v * hc_fn[j * k + i];
            }
        }
        let inv = 1.0f32 / (ss / (k as f32) + cfg.rms_eps).sqrt();

        for h in 0..nhc {
            let m = acc[h] * inv;
            pre[h] = sigmoid_f32(m * hc_scale[0] + hc_base[h]) + cfg.hc_eps;
        }
        if nout == 2 * nhc {
            if let Some(ref mut p_all) = post_out {
                let p_dst = &mut p_all[tok * nhc..(tok + 1) * nhc];
                for h in 0..nhc {
                    let m = acc[nhc + h] * inv;
                    p_dst[h] =
                        cfg.hc_mag * sigmoid_f32(m * hc_scale[1] + hc_base[nhc + h]) + cfg.hc_eps;
                }
            }
        }

        let c_dst = &mut cur_out[tok * hid..(tok + 1) * hid];
        let mut c_ss = 0.0f32;
        for d in 0..hid {
            let mut c = 0.0f32;
            for h in 0..nhc {
                c += xt[h * hid + d] * pre[h];
            }
            c_dst[d] = c;
            c_ss += c * c;
        }
        let c_inv = 1.0f32 / (c_ss / (hid as f32) + cfg.rms_eps).sqrt();
        for d in 0..hid {
            c_dst[d] = c_dst[d] * c_inv * norm_w[d];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn add_rms_post_gguf(
    a: &[f32],
    b_opt: Option<&[f32]>,
    norm_w: &[f32],
    x: &mut [f32],
    post: &[f32],
    t: usize,
    hid: usize,
    nhc: usize,
    eps: f32,
) {
    let mut tmp = vec![0.0f32; hid];
    for tok in 0..t {
        let ao = &a[tok * hid..(tok + 1) * hid];
        let mut ss = 0.0f32;
        if let Some(b) = b_opt {
            let bo = &b[tok * hid..(tok + 1) * hid];
            for d in 0..hid {
                let v = ao[d] + bo[d];
                tmp[d] = v;
                ss += v * v;
            }
        } else {
            for d in 0..hid {
                let v = ao[d];
                tmp[d] = v;
                ss += v * v;
            }
        }
        let inv = 1.0f32 / (ss / (hid as f32) + eps).sqrt();
        let p = &post[tok * nhc..(tok + 1) * nhc];
        let xt = &mut x[tok * nhc * hid..(tok + 1) * nhc * hid];
        for d in 0..hid {
            let s = tmp[d] * inv * norm_w[d];
            for h in 0..nhc {
                xt[h * hid + d] += s * p[h];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn route_topk_hy4_gguf(
    logits: &[f32],
    bias: &[f32],
    steer_bias: Option<(&[f32], RouterSteerSpace, f32)>,
    t: usize,
    n_experts: usize,
    top_k: usize,
    routed_scale: f32,
    router_norm: bool,
) -> Result<(Vec<i32>, Vec<f32>), String> {
    if logits.len() != t * n_experts || bias.len() != n_experts || top_k > n_experts {
        return Err("route_topk_hy4_gguf: dimension mismatch".to_string());
    }
    let active_steer = match steer_bias {
        Some((sb, sp, st)) => {
            let valid_st = validate_steer_strength(st)?;
            if valid_st == 0.0 {
                None
            } else {
                if sb.len() != n_experts {
                    return Err(format!(
                        "route_topk_hy4_gguf: steer_bias len {} != n_experts {n_experts}",
                        sb.len()
                    ));
                }
                Some((sb, sp, valid_st))
            }
        }
        None => None,
    };

    let mut out_idx = vec![0i32; t * top_k];
    let mut out_w = vec![0.0f32; t * top_k];
    let mut p = vec![0.0f32; n_experts];
    let mut scores = vec![0.0f32; n_experts];

    for tok in 0..t {
        let lg = &logits[tok * n_experts..(tok + 1) * n_experts];
        for e in 0..n_experts {
            let eff_logit = match active_steer {
                Some((sb, RouterSteerSpace::Logit, st)) => lg[e] + st * sb[e],
                _ => lg[e],
            };
            let pe = sigmoid_f32(eff_logit);
            p[e] = pe;
            let sel_steer = match active_steer {
                Some((sb, RouterSteerSpace::Selection, st)) => st * sb[e],
                _ => 0.0,
            };
            scores[e] = pe + bias[e] + sel_steer;
        }
        let mut psum = 0.0f32;
        for k in 0..top_k {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_e = usize::MAX;
            for e in 0..n_experts {
                let v = scores[e];
                if v > best_v || (v == best_v && e < best_e) {
                    best_v = v;
                    best_e = e;
                }
            }
            if best_e >= n_experts {
                best_e = 0;
            }
            scores[best_e] = f32::NEG_INFINITY;
            out_idx[tok * top_k + k] = best_e as i32;
            psum += p[best_e];
        }
        let denom = if router_norm {
            psum.max(HY4_GGUF_ROUTER_NORM_EPS)
        } else {
            1.0f32
        };
        let inv = routed_scale / denom;
        for k in 0..top_k {
            let e = out_idx[tok * top_k + k] as usize;
            out_w[tok * top_k + k] = p[e] * inv;
        }
    }
    Ok((out_idx, out_w))
}

#[derive(Clone, Debug)]
pub struct Hy4GgufCpuLayerCache {
    pub is_swa: bool,
    pub window: usize,
    pub kv_row_stride: usize,
    pub idx_dim: usize,
    pub kcache: Vec<f32>,
    pub ivg: Vec<f32>,
    pub pooled: Vec<f32>,
    pub last_sparse_keys: Option<Vec<usize>>,
}

impl Hy4GgufCpuLayerCache {
    pub fn new(is_swa: bool, window: usize, kv_row_stride: usize, idx_dim: usize) -> Self {
        let kcache = if is_swa {
            vec![0.0f32; window * kv_row_stride]
        } else {
            Vec::new()
        };
        Self {
            is_swa,
            window,
            kv_row_stride,
            idx_dim,
            kcache,
            ivg: Vec::new(),
            pooled: Vec::new(),
            last_sparse_keys: None,
        }
    }

    #[inline]
    fn write_kv_slot(&mut self, pos: usize, kv_cmpr: &[f32], kpe: &[f32]) {
        let kv_lora = kv_cmpr.len();
        if self.is_swa {
            let slot = pos % self.window;
            let off = slot * self.kv_row_stride;
            self.kcache[off..off + kv_lora].copy_from_slice(kv_cmpr);
            self.kcache[off + kv_lora..off + self.kv_row_stride].copy_from_slice(kpe);
        } else {
            let need = (pos + 1) * self.kv_row_stride;
            if self.kcache.len() < need {
                self.kcache.resize(need, 0.0);
            }
            let off = pos * self.kv_row_stride;
            self.kcache[off..off + kv_lora].copy_from_slice(kv_cmpr);
            self.kcache[off + kv_lora..off + self.kv_row_stride].copy_from_slice(kpe);
        }
    }

    #[inline]
    fn read_kv_slot(&self, pos: usize) -> &[f32] {
        let slot = if self.is_swa { pos % self.window } else { pos };
        let off = slot * self.kv_row_stride;
        &self.kcache[off..off + self.kv_row_stride]
    }
}

#[derive(Clone, Debug)]
pub struct Hy4GgufCpuState {
    pub caches: Vec<Hy4GgufCpuLayerCache>,
    pub tok_history: Vec<i32>,
    pub last_h_final: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Hy4GgufCpuCheckpoint {
    state: Hy4GgufCpuState,
}

impl Hy4GgufCpuState {
    pub fn new(cfg: &Hy4GgufConfig) -> Self {
        let kv_row = cfg.kv_lora + cfg.qk_rope;
        let caches = (0..cfg.n_layers)
            .map(|il| Hy4GgufCpuLayerCache::new(cfg.is_swa[il], cfg.sliding_window, kv_row, cfg.idx_dim))
            .collect();
        Self {
            caches,
            tok_history: Vec::new(),
            last_h_final: vec![0.0f32; cfg.hidden],
        }
    }

    pub fn reset(&mut self, cfg: &Hy4GgufConfig) {
        *self = Self::new(cfg);
    }

    pub fn checkpoint(&self) -> Hy4GgufCpuCheckpoint {
        Hy4GgufCpuCheckpoint {
            state: self.clone(),
        }
    }

    pub fn rollback_to(&mut self, cp: Hy4GgufCpuCheckpoint) {
        *self = cp.state;
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.tok_history.len()
    }
}

#[derive(Clone, Copy, Default)]
pub struct Hy4GgufCpuAdapters<'a> {
    pub ortho_proj: Option<&'a OrthoProjBasis>,
    pub ortho_strength: f32,
    pub ortho_mode_override: Option<OrthoProjMode>,
    pub router_steer: Option<&'a RouterSteerBias>,
    pub steer_strength: f32,
}

#[derive(Clone, Debug)]
pub struct Hy4GgufCpuOutput {
    pub x_streams: Vec<f32>,
    pub h_final: Vec<f32>,
    pub logits: Vec<f32>,
}

enum Hy4GgufBacking {
    Model(GgufModel),
    Memory(GgufMemoryModel),
}

impl Hy4GgufSource for Hy4GgufBacking {
    #[inline]
    fn gguf_meta(&self, key: &str) -> Option<&GgufValue> {
        match self {
            Self::Model(m) => m.gguf_meta(key),
            Self::Memory(m) => m.gguf_meta(key),
        }
    }

    #[inline]
    fn gguf_tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        match self {
            Self::Model(m) => m.gguf_tensor_info(name),
            Self::Memory(m) => m.gguf_tensor_info(name),
        }
    }

    #[inline]
    fn gguf_tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        match self {
            Self::Model(m) => m.gguf_tensor_bytes(name),
            Self::Memory(m) => m.gguf_tensor_bytes(name),
        }
    }

    fn gguf_read_tensor_owned(&self, name: &str) -> Result<Vec<u8>, String> {
        match self {
            Self::Model(m) => m.gguf_read_tensor_owned(name),
            Self::Memory(m) => m.gguf_read_tensor_owned(name),
        }
    }
}

pub struct Hy4GgufCpuRuntime {
    backing: Hy4GgufBacking,
    pub cfg: Hy4GgufConfig,
    pub tensors: Hy4GgufTensorMap,
    pub engram: Option<GgufEngramReader>,
    pub dfly21: Option<DFly21Weights>,
    pub use_r4_moe: bool,
}

impl Hy4GgufCpuRuntime {
    pub fn open(gguf_path: &Path, engram_path: Option<&Path>) -> Result<Self, String> {
        let model = GgufModel::open(gguf_path)
            .map_err(|e| format!("failed opening Hy4 GGUF {}: {e}", gguf_path.display()))?;
        let engram = match engram_path {
            Some(p) => Some(GgufEngramReader::open(p)?),
            None => None,
        };
        Self::from_gguf(model, engram)
    }

    pub fn from_gguf(model: GgufModel, engram: Option<GgufEngramReader>) -> Result<Self, String> {
        let backing = Hy4GgufBacking::Model(model);
        Self::from_backing(backing, engram)
    }

    pub fn from_gguf_bytes(
        bytes: Vec<u8>,
        engram: Option<GgufEngramReader>,
    ) -> Result<Self, String> {
        let mem = GgufMemoryModel::from_bytes(bytes)
            .map_err(|e| format!("Hy4GgufCpuRuntime::from_gguf_bytes: {e}"))?;
        let backing = Hy4GgufBacking::Memory(mem);
        Self::from_backing(backing, engram)
    }

    fn from_backing(
        backing: Hy4GgufBacking,
        engram: Option<GgufEngramReader>,
    ) -> Result<Self, String> {
        let cfg = Hy4GgufConfig::from_source(&backing)?;
        let tensors = Hy4GgufTensorMap::from_source(&backing, &cfg)?;
        if let Some(ref eng) = engram {
            if cfg.engram.is_some() && eng.dim() != cfg.ple_dim {
                return Err(format!(
                    "Hy4GgufCpuRuntime: engram reader dim {} != cfg.ple_dim {}",
                    eng.dim(),
                    cfg.ple_dim
                ));
            }
        }
        Ok(Self {
            backing,
            cfg,
            tensors,
            engram,
            dfly21: None,
            use_r4_moe: false,
        })
    }

    pub fn set_dfly21(&mut self, dfly: Option<DFly21Weights>) {
        self.dfly21 = dfly;
    }

    pub fn set_use_r4_moe(&mut self, enable: bool) {
        self.use_r4_moe = enable;
    }

    pub fn new_state(&self) -> Hy4GgufCpuState {
        Hy4GgufCpuState::new(&self.cfg)
    }

    fn read_tensor_f32(&self, spec: &Hy4GgufTensorSpec) -> Result<Vec<f32>, String> {
        let nelems: usize = spec
            .dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| format!("tensor '{}' nelems overflow", spec.name))?;
        let mut out = vec![0.0f32; nelems];
        if let Some(bytes) = self.backing.gguf_tensor_bytes(&spec.name) {
            dequantize_row_any(spec.ggml_type, bytes, &mut out)?;
        } else {
            let owned = self.backing.gguf_read_tensor_owned(&spec.name)?;
            dequantize_row_any(spec.ggml_type, &owned, &mut out)?;
        }
        Ok(out)
    }

    fn linear(
        &self,
        spec: &Hy4GgufTensorSpec,
        rows: usize,
        cols: usize,
        x: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        if let Some(bytes) = self.backing.gguf_tensor_bytes(&spec.name) {
            matmul_row_major_f32(spec.ggml_type, bytes, rows, cols, x, m, out)
        } else {
            let owned = self.backing.gguf_read_tensor_owned(&spec.name)?;
            matmul_row_major_f32(spec.ggml_type, &owned, rows, cols, x, m, out)
        }
    }

    pub fn embed_single_token(&self, tok: i32, out: &mut [f32]) -> Result<(), String> {
        let d = self.cfg.hidden;
        if out.len() != d {
            return Err(format!(
                "embed_single_token: out len {} != hidden {d}",
                out.len()
            ));
        }
        if tok < 0 || (tok as usize) >= self.cfg.vocab {
            return Err(format!(
                "embed_single_token: token {tok} out of vocab range 0..{}",
                self.cfg.vocab
            ));
        }
        let spec = &self.tensors.token_embd;
        let rb = spec.ggml_type.nbytes(d).map_err(|e| e.to_string())?;
        let off = (tok as usize) * rb;
        if let Some(bytes) = self.backing.gguf_tensor_bytes(&spec.name) {
            dequantize_row_any(spec.ggml_type, &bytes[off..off + rb], out)
        } else {
            let owned = self.backing.gguf_read_tensor_owned(&spec.name)?;
            dequantize_row_any(spec.ggml_type, &owned[off..off + rb], out)
        }
    }

    pub fn lm_head_batch(&self, h_final: &[f32], m: usize, out_logits: &mut [f32]) -> Result<(), String> {
        self.linear(
            &self.tensors.output,
            self.cfg.vocab,
            self.cfg.hidden,
            h_final,
            m,
            out_logits,
        )
    }

    fn apply_engram_layer(
        &self,
        il: usize,
        mo: usize,
        tok_history: &[i32],
        p0: usize,
        t: usize,
        x: &mut [f32],
    ) -> Result<(), String> {
        let Some(ref reader) = self.engram else {
            return Ok(());
        };
        let Some(ref ecfg) = self.cfg.engram else {
            return Ok(());
        };
        let Some(ref et) = self.tensors.layers[il].engram else {
            return Ok(());
        };

        let hid = self.cfg.hidden;
        let nhc = self.cfg.hc_mult;
        let n_cols = ecfg.n_cols;
        let ple_dim = self.cfg.ple_dim;
        let ple_w = n_cols * ple_dim;

        let mut row_ids = vec![0u64; t * n_cols];
        let mut valid = vec![0u8; t * n_cols];
        engram_hash(ecfg, mo, tok_history, p0, p0 + t, &mut row_ids, &mut valid);

        let mut raw_f32 = vec![0.0f32; t * ple_w];
        reader.fetch_dequant_f32(&row_ids, &valid, &mut raw_f32)?;

        let lookup_norm = self.read_tensor_f32(&et.lookup_norm)?;
        let mut er = vec![0.0f32; t * ple_w];
        for tok in 0..t {
            for c in 0..n_cols {
                if valid[tok * n_cols + c] == 0 {
                    continue;
                }
                let src = &raw_f32[tok * ple_w + c * ple_dim..tok * ple_w + (c + 1) * ple_dim];
                let dst = &mut er[tok * ple_w + c * ple_dim..tok * ple_w + (c + 1) * ple_dim];
                let nw = &lookup_norm[c * ple_dim..(c + 1) * ple_dim];
                let mut ss = 0.0f32;
                for &v in src {
                    ss += v * v;
                }
                let inv = 1.0f32 / (ss / (ple_dim as f32) + HY4_GGUF_ENGRAM_EPS).sqrt();
                for i in 0..ple_dim {
                    dst[i] = src[i] * inv * nw[i];
                }
            }
        }

        let kv_rows = (nhc + 1) * hid;
        let mut kv = vec![0.0f32; t * kv_rows];
        self.linear(&et.kv, kv_rows, ple_w, &er, t, &mut kv)?;

        let kv_b = self.read_tensor_f32(&et.kv_b)?;
        let egate = self.read_tensor_f32(&et.gate)?;
        let hc_scale = self.read_tensor_f32(&et.hc_scale)?;
        let pre_gamma = self.read_tensor_f32(&et.pre_gamma)?;

        let inv_sqrt_hid = 1.0f32 / (hid as f32).sqrt();
        for tok in 0..t {
            let anyv = valid[tok * n_cols..(tok + 1) * n_cols]
                .iter()
                .any(|&v| v != 0);
            if !anyv {
                continue;
            }
            let kv_t = &kv[tok * kv_rows..(tok + 1) * kv_rows];
            let v_off = nhc * hid;
            let mut sv = 0.0f32;
            for d in 0..hid {
                let vv = kv_t[v_off + d] + kv_b[v_off + d];
                sv += vv * vv;
            }
            let vi = 1.0f32 / (sv / (hid as f32) + HY4_GGUF_ENGRAM_EPS).sqrt();

            for j in 0..nhc {
                let xs = &mut x[(tok * nhc + j) * hid..(tok * nhc + j + 1) * hid];
                let k_off = j * hid;
                let eg = &egate[j * hid..(j + 1) * hid];
                let hcs = &hc_scale[j * hid..(j + 1) * hid];

                let mut sx = 0.0f32;
                let mut sk = 0.0f32;
                for d in 0..hid {
                    let a = xs[d];
                    let k = kv_t[k_off + d] + kv_b[k_off + d];
                    sx += a * a;
                    sk += k * k;
                }
                let xi = 1.0f32 / (sx / (hid as f32) + HY4_GGUF_ENGRAM_EPS).sqrt();
                let ki = 1.0f32 / (sk / (hid as f32) + HY4_GGUF_ENGRAM_EPS).sqrt();

                let mut dot = 0.0f32;
                for d in 0..hid {
                    let a = xs[d];
                    let k = kv_t[k_off + d] + kv_b[k_off + d];
                    dot += (a * xi) * (k * ki) * eg[d];
                }
                dot *= inv_sqrt_hid;
                let mag = dot.abs().max(1e-6).sqrt();
                let gate = sigmoid_f32(if dot < 0.0 { -mag } else { mag });

                for d in 0..hid {
                    let vv = kv_t[v_off + d] + kv_b[v_off + d];
                    xs[d] += (vv * vi * pre_gamma[d]) * (gate + hcs[d]);
                }
            }
        }
        Ok(())
    }

    fn apply_attention_layer(
        &self,
        il: usize,
        cache: &mut Hy4GgufCpuLayerCache,
        p0: usize,
        t: usize,
        x: &mut [f32],
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let lt = &self.tensors.layers[il];
        let hid = cfg.hidden;
        let nhc = cfg.hc_mult;
        let is_swa = cfg.is_swa[il];
        let nh = cfg.heads_at(il);
        let theta = cfg.rope_theta_at(il);
        let kv_row = cfg.kv_lora + cfg.qk_rope;

        let hfn = self.read_tensor_f32(&lt.hc_attn_fn)?;
        let hsc = self.read_tensor_f32(&lt.hc_attn_scale)?;
        let hbs = self.read_tensor_f32(&lt.hc_attn_base)?;
        let in_ln = self.read_tensor_f32(&lt.attn_norm)?;

        let mut cur = vec![0.0f32; t * hid];
        let mut post = vec![0.0f32; t * nhc];
        hc_pre_mix_norm_gguf(
            x,
            &hfn,
            &hsc,
            &hbs,
            &in_ln,
            2 * nhc,
            t,
            cfg,
            &mut cur,
            Some(&mut post),
        )?;

        let mut q_a = vec![0.0f32; t * cfg.q_lora];
        self.linear(&lt.attn_q_a, cfg.q_lora, hid, &cur, t, &mut q_a)?;
        let q_a_ln = self.read_tensor_f32(&lt.attn_q_a_norm)?;
        let mut qr = vec![0.0f32; t * cfg.q_lora];
        rmsnorm_rows_slice(&q_a, &q_a_ln, &mut qr, cfg.q_lora, cfg.rms_eps);

        let mut q_b = vec![0.0f32; t * nh * cfg.qk_head];
        self.linear(&lt.attn_q_b, nh * cfg.qk_head, cfg.q_lora, &qr, t, &mut q_b)?;

        let mut gate = vec![0.0f32; t * nh * cfg.v_head];
        self.linear(&lt.attn_gate, nh * cfg.v_head, hid, &cur, t, &mut gate)?;

        let mut kv_a = vec![0.0f32; t * kv_row];
        self.linear(&lt.attn_kv_a_mqa, kv_row, hid, &cur, t, &mut kv_a)?;
        let kv_a_ln = self.read_tensor_f32(&lt.attn_kv_a_norm)?;

        let mut kv_normed = vec![0.0f32; cfg.kv_lora];
        let mut k_pe = vec![0.0f32; cfg.qk_rope];
        let mut swa_kv_stage = if is_swa {
            vec![0.0f32; t * kv_row]
        } else {
            Vec::new()
        };
        for tok in 0..t {
            let row = &kv_a[tok * kv_row..(tok + 1) * kv_row];
            rmsnorm_rows_slice(
                &row[..cfg.kv_lora],
                &kv_a_ln,
                &mut kv_normed,
                cfg.kv_lora,
                cfg.rms_eps,
            );
            k_pe.copy_from_slice(&row[cfg.kv_lora..kv_row]);
            rope_interleaved_slice(&mut k_pe, p0 + tok, theta);
            if is_swa {
                let dst = &mut swa_kv_stage[tok * kv_row..(tok + 1) * kv_row];
                dst[..cfg.kv_lora].copy_from_slice(&kv_normed);
                dst[cfg.kv_lora..kv_row].copy_from_slice(&k_pe);
            } else {
                cache.write_kv_slot(p0 + tok, &kv_normed, &k_pe);
            }
        }

        let kb_rb = lt
            .attn_k_b
            .ggml_type
            .nbytes(cfg.qk_nope)
            .map_err(|e| e.to_string())?;
        let kb_head_bytes = cfg.kv_lora * kb_rb;
        let kb_owned = if self.backing.gguf_tensor_bytes(&lt.attn_k_b.name).is_none() {
            Some(self.backing.gguf_read_tensor_owned(&lt.attn_k_b.name)?)
        } else {
            None
        };
        let kb_raw = match (&kb_owned, self.backing.gguf_tensor_bytes(&lt.attn_k_b.name)) {
            (_, Some(s)) => s,
            (Some(v), None) => v.as_slice(),
            (None, None) => return Err(format!("missing tensor '{}'", lt.attn_k_b.name)),
        };

        let mut qa = vec![0.0f32; t * nh * kv_row];
        let mut qpe = vec![0.0f32; cfg.qk_rope];
        for tok in 0..t {
            let pos = p0 + tok;
            for h in 0..nh {
                let qb_h = &q_b[(tok * nh + h) * cfg.qk_head..(tok * nh + h + 1) * cfg.qk_head];
                let qa_h = &mut qa[(tok * nh + h) * kv_row..(tok * nh + h + 1) * kv_row];
                let h_raw = &kb_raw[h * kb_head_bytes..(h + 1) * kb_head_bytes];
                for k in 0..cfg.kv_lora {
                    qa_h[k] = dot_row_any_f32(
                        lt.attn_k_b.ggml_type,
                        &h_raw[k * kb_rb..(k + 1) * kb_rb],
                        &qb_h[..cfg.qk_nope],
                    )?;
                }
                qpe.copy_from_slice(&qb_h[cfg.qk_nope..cfg.qk_head]);
                rope_interleaved_slice(&mut qpe, pos, theta);
                qa_h[cfg.kv_lora..kv_row].copy_from_slice(&qpe);
            }
        }

        let mut sparse_keys: Option<Vec<Vec<usize>>> = None;
        if let Some(ref idx_t) = lt.indexer {
            let idx_dim = cfg.idx_dim;
            let kpool = cfg.idx_kpool;
            let rope_start = idx_dim - cfg.qk_rope;

            let mut ik_f = vec![0.0f32; t * idx_dim];
            self.linear(&idx_t.attn_k, idx_dim, hid, &cur, t, &mut ik_f)?;
            let tk_nw = self.read_tensor_f32(&idx_t.k_norm)?;
            let mut ik_h = vec![0.0f32; t * idx_dim];
            rmsnorm_rows_slice(&ik_f, &tk_nw, &mut ik_h, idx_dim, cfg.rms_eps);

            let mut iv_f = vec![0.0f32; t * idx_dim];
            let mut ig_f = vec![0.0f32; t * idx_dim];
            self.linear(&idx_t.comp_value, idx_dim, idx_dim, &ik_h, t, &mut iv_f)?;
            self.linear(&idx_t.comp_gate, idx_dim, idx_dim, &ik_h, t, &mut ig_f)?;

            let need_ivg = (p0 + t) * (2 * idx_dim);
            if cache.ivg.len() < need_ivg {
                cache.ivg.resize(need_ivg, 0.0);
            }
            for tok in 0..t {
                let off = (p0 + tok) * (2 * idx_dim);
                cache.ivg[off..off + idx_dim]
                    .copy_from_slice(&iv_f[tok * idx_dim..(tok + 1) * idx_dim]);
                cache.ivg[off + idx_dim..off + 2 * idx_dim]
                    .copy_from_slice(&ig_f[tok * idx_dim..(tok + 1) * idx_dim]);
            }

            let g_lo = p0 / kpool;
            let n_grp_total = (p0 + t) / kpool;
            if n_grp_total > g_lo {
                let ape = self.read_tensor_f32(&idx_t.comp_ape)?;
                let knw = self.read_tensor_f32(&idx_t.comp_norm)?;
                if cache.pooled.len() < n_grp_total * idx_dim {
                    cache.pooled.resize(n_grp_total * idx_dim, 0.0);
                }
                let mut l_buf = vec![0.0f32; kpool];
                let mut acc = vec![0.0f32; idx_dim];
                let mut normed = vec![0.0f32; idx_dim];
                for g in g_lo..n_grp_total {
                    for d in 0..idx_dim {
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..kpool {
                            let v = cache.ivg[(kpool * g + j) * (2 * idx_dim) + idx_dim + d]
                                + ape[j * idx_dim + d];
                            l_buf[j] = v;
                            if v > mx {
                                mx = v;
                            }
                        }
                        let mut s = 0.0f32;
                        for j in 0..kpool {
                            l_buf[j] = (l_buf[j] - mx).exp();
                            s += l_buf[j];
                        }
                        let mut wv = 0.0f32;
                        for j in 0..kpool {
                            wv += (l_buf[j] / s)
                                * cache.ivg[(kpool * g + j) * (2 * idx_dim) + d];
                        }
                        acc[d] = wv;
                    }
                    rmsnorm_rows_slice(&acc, &knw, &mut normed, idx_dim, cfg.rms_eps);
                    rope_interleaved_slice(&mut normed[rope_start..idx_dim], kpool * g, theta);
                    cache.pooled[g * idx_dim..(g + 1) * idx_dim].copy_from_slice(&normed);
                }
            }

            if p0 + t > cfg.idx_topk {
                let n_ih = cfg.idx_heads;
                let mut iq = vec![0.0f32; t * n_ih * idx_dim];
                self.linear(&idx_t.attn_q_b, n_ih * idx_dim, cfg.q_lora, &qr, t, &mut iq)?;
                let mut hw = vec![0.0f32; t * n_ih];
                self.linear(&idx_t.proj, n_ih, hid, &cur, t, &mut hw)?;

                let hscale = 1.0f32 / ((idx_dim * n_ih) as f32).sqrt();
                let n_top = cfg.idx_topk / kpool - usize::from(cfg.idx_kpool_select_tail);
                let mut per_tok_keys = Vec::with_capacity(t);
                for tok in 0..t {
                    let pos = p0 + tok;
                    let grp = pos / kpool;
                    for h in 0..n_ih {
                        let qh = &mut iq[(tok * n_ih + h) * idx_dim..(tok * n_ih + h + 1) * idx_dim];
                        rope_interleaved_slice(&mut qh[rope_start..idx_dim], pos, theta);
                    }
                    if grp <= n_top {
                        per_tok_keys.push((0..=pos).collect());
                    } else {
                        let mut scored: Vec<(f32, usize)> = (0..grp)
                            .map(|g| {
                                let pk = &cache.pooled[g * idx_dim..(g + 1) * idx_dim];
                                let mut res = 0.0f32;
                                for h in 0..n_ih {
                                    let qh = &iq
                                        [(tok * n_ih + h) * idx_dim..(tok * n_ih + h + 1) * idx_dim];
                                    let mut dsum = 0.0f32;
                                    for d in 0..idx_dim {
                                        dsum += qh[d] * pk[d];
                                    }
                                    res += dsum.max(0.0) * hw[tok * n_ih + h] * hscale;
                                }
                                (res, g)
                            })
                            .collect();
                        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        let mut kl = Vec::with_capacity(cfg.idx_topk);
                        for &(_, g) in scored.iter().take(n_top) {
                            for j in 0..kpool {
                                kl.push(g * kpool + j);
                            }
                        }
                        if cfg.idx_kpool_select_tail {
                            for p_own in (grp * kpool)..=pos {
                                kl.push(p_own);
                            }
                        }
                        per_tok_keys.push(kl);
                    }
                }
                cache.last_sparse_keys = per_tok_keys.last().cloned();
                sparse_keys = Some(per_tok_keys);
            } else {
                cache.last_sparse_keys = None;
            }
        }

        let vb_rb = lt
            .attn_v_b
            .ggml_type
            .nbytes(cfg.kv_lora)
            .map_err(|e| e.to_string())?;
        let vb_head_bytes = cfg.v_head * vb_rb;
        let vb_owned = if self.backing.gguf_tensor_bytes(&lt.attn_v_b.name).is_none() {
            Some(self.backing.gguf_read_tensor_owned(&lt.attn_v_b.name)?)
        } else {
            None
        };
        let vb_raw = match (&vb_owned, self.backing.gguf_tensor_bytes(&lt.attn_v_b.name)) {
            (_, Some(s)) => s,
            (Some(v), None) => v.as_slice(),
            (None, None) => return Err(format!("missing tensor '{}'", lt.attn_v_b.name)),
        };

        let sinks = self.read_tensor_f32(&lt.attn_sinks)?;
        let mut o_buf = vec![0.0f32; t * nh * cfg.v_head];
        let mut ctx_h = vec![0.0f32; cfg.kv_lora];
        let mut logits = Vec::new();

        for tok in 0..t {
            let pos = p0 + tok;
            if is_swa {
                let staged = &swa_kv_stage[tok * kv_row..(tok + 1) * kv_row];
                cache.write_kv_slot(pos, &staged[..cfg.kv_lora], &staged[cfg.kv_lora..kv_row]);
            }
            let (lo, hi_inc) = if is_swa {
                ((pos + 1).saturating_sub(cfg.sliding_window), pos)
            } else {
                (0usize, pos)
            };
            for h in 0..nh {
                let qa_h = &qa[(tok * nh + h) * kv_row..(tok * nh + h + 1) * kv_row];
                logits.clear();
                let mut max_s = sinks[h];
                if let Some(ref sk) = sparse_keys {
                    let kl = &sk[tok];
                    logits.reserve(kl.len());
                    for &kp in kl {
                        let kr = cache.read_kv_slot(kp);
                        let mut d = 0.0f32;
                        for i in 0..kv_row {
                            d += qa_h[i] * kr[i];
                        }
                        let s = d * cfg.attn_scale;
                        if s > max_s {
                            max_s = s;
                        }
                        logits.push((kp, s));
                    }
                } else {
                    logits.reserve(hi_inc - lo + 1);
                    for kp in lo..=hi_inc {
                        let kr = cache.read_kv_slot(kp);
                        let mut d = 0.0f32;
                        for i in 0..kv_row {
                            d += qa_h[i] * kr[i];
                        }
                        let s = d * cfg.attn_scale;
                        if s > max_s {
                            max_s = s;
                        }
                        logits.push((kp, s));
                    }
                }

                let mut l_sum = (sinks[h] - max_s).exp();
                ctx_h.fill(0.0);
                for &(kp, s) in &logits {
                    let w_exp = (s - max_s).exp();
                    l_sum += w_exp;
                    let vr = cache.read_kv_slot(kp);
                    for d in 0..cfg.kv_lora {
                        ctx_h[d] += w_exp * vr[d];
                    }
                }
                let inv_l = 1.0f32 / l_sum;
                for v in &mut ctx_h {
                    *v *= inv_l;
                }

                let h_vb = &vb_raw[h * vb_head_bytes..(h + 1) * vb_head_bytes];
                let gi_base = (tok * nh + h) * cfg.v_head;
                for j in 0..cfg.v_head {
                    let acc = dot_row_any_f32(
                        lt.attn_v_b.ggml_type,
                        &h_vb[j * vb_rb..(j + 1) * vb_rb],
                        &ctx_h,
                    )?;
                    o_buf[gi_base + j] = acc * sigmoid_f32(gate[gi_base + j]);
                }
            }
        }

        let mut o_proj_out = vec![0.0f32; t * hid];
        self.linear(&lt.attn_output, hid, nh * cfg.v_head, &o_buf, t, &mut o_proj_out)?;
        let post_proj_norm = self.read_tensor_f32(&lt.post_attention_norm)?;
        add_rms_post_gguf(
            &o_proj_out,
            None,
            &post_proj_norm,
            x,
            &post,
            t,
            hid,
            nhc,
            cfg.rms_eps,
        );
        Ok(())
    }

    fn apply_ffn_layer(
        &self,
        il: usize,
        t: usize,
        x: &mut [f32],
        adapters: &Hy4GgufCpuAdapters<'_>,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let lt = &self.tensors.layers[il];
        let hid = cfg.hidden;
        let nhc = cfg.hc_mult;

        let hfn = self.read_tensor_f32(&lt.hc_ffn_fn)?;
        let hsc = self.read_tensor_f32(&lt.hc_ffn_scale)?;
        let hbs = self.read_tensor_f32(&lt.hc_ffn_base)?;
        let ffn_ln = self.read_tensor_f32(&lt.ffn_norm)?;

        let mut cur = vec![0.0f32; t * hid];
        let mut post = vec![0.0f32; t * nhc];
        hc_pre_mix_norm_gguf(
            x,
            &hfn,
            &hsc,
            &hbs,
            &ffn_ln,
            2 * nhc,
            t,
            cfg,
            &mut cur,
            Some(&mut post),
        )?;

        let post_ffw_norm = self.read_tensor_f32(&lt.post_ffw_norm)?;

        match &lt.ffn {
            Hy4GgufFfnTensors::Dense { gate, up, down } => {
                let inter = cfg.ff_dense;
                let mut g = vec![0.0f32; t * inter];
                let mut u = vec![0.0f32; t * inter];
                self.linear(gate, inter, hid, &cur, t, &mut g)?;
                self.linear(up, inter, hid, &cur, t, &mut u)?;
                swiglu_unclamped_inplace(&mut g, &u);
                let mut down_out = vec![0.0f32; t * hid];
                self.linear(down, hid, inter, &g, t, &mut down_out)?;
                add_rms_post_gguf(
                    &down_out,
                    None,
                    &post_ffw_norm,
                    x,
                    &post,
                    t,
                    hid,
                    nhc,
                    cfg.rms_eps,
                );
            }
            Hy4GgufFfnTensors::LatentMoe {
                gate_inp,
                exp_probs_b,
                routed_down,
                routed_up,
                shexp_gate,
                shexp_up,
                shexp_down,
                exps_gate,
                exps_up,
                exps_down,
            } => {
                let lat = cfg.latent_dim;
                let ff_e = cfg.ff_exp;
                let ne = cfg.n_experts;

                let mut router_logits = vec![0.0f32; t * ne];
                self.linear(gate_inp, ne, hid, &cur, t, &mut router_logits)?;
                let router_bias = self.read_tensor_f32(exp_probs_b)?;

                let steer_opt = match adapters.router_steer {
                    Some(sb) if adapters.steer_strength != 0.0 => {
                        let s_idx = if sb.n_layers == cfg.n_layers {
                            il
                        } else {
                            il.saturating_sub(cfg.leading_dense_block_count)
                        };
                        sb.layer_bias(s_idx)
                            .map(|sl| (sl, sb.space, adapters.steer_strength))
                    }
                    _ => None,
                };

                let (eids, ew) = route_topk_hy4_gguf(
                    &router_logits,
                    &router_bias,
                    steer_opt,
                    t,
                    ne,
                    cfg.top_k,
                    cfg.routed_scale,
                    cfg.router_norm,
                )?;

                let mut z_in = vec![0.0f32; t * lat];
                self.linear(routed_down, lat, hid, &cur, t, &mut z_in)?;

                let eg_owned = if self.backing.gguf_tensor_bytes(&exps_gate.name).is_none() {
                    Some(self.backing.gguf_read_tensor_owned(&exps_gate.name)?)
                } else {
                    None
                };
                let eu_owned = if self.backing.gguf_tensor_bytes(&exps_up.name).is_none() {
                    Some(self.backing.gguf_read_tensor_owned(&exps_up.name)?)
                } else {
                    None
                };
                let ed_owned = if self.backing.gguf_tensor_bytes(&exps_down.name).is_none() {
                    Some(self.backing.gguf_read_tensor_owned(&exps_down.name)?)
                } else {
                    None
                };
                let eg_all = match (&eg_owned, self.backing.gguf_tensor_bytes(&exps_gate.name)) {
                    (_, Some(s)) => s,
                    (Some(v), None) => v.as_slice(),
                    (None, None) => return Err(format!("missing tensor '{}'", exps_gate.name)),
                };
                let eu_all = match (&eu_owned, self.backing.gguf_tensor_bytes(&exps_up.name)) {
                    (_, Some(s)) => s,
                    (Some(v), None) => v.as_slice(),
                    (None, None) => return Err(format!("missing tensor '{}'", exps_up.name)),
                };
                let ed_all = match (&ed_owned, self.backing.gguf_tensor_bytes(&exps_down.name)) {
                    (_, Some(s)) => s,
                    (Some(v), None) => v.as_slice(),
                    (None, None) => return Err(format!("missing tensor '{}'", exps_down.name)),
                };

                let eg_exp_bytes = ff_e * exps_gate.ggml_type.nbytes(lat).map_err(|e| e.to_string())?;
                let eu_exp_bytes = ff_e * exps_up.ggml_type.nbytes(lat).map_err(|e| e.to_string())?;
                let ed_exp_bytes = lat * exps_down.ggml_type.nbytes(ff_e).map_err(|e| e.to_string())?;

                let mut z_out = vec![0.0f32; t * lat];

                let can_r4 = self.use_r4_moe
                    && KQuantR4Type::from_ggml(exps_gate.ggml_type).is_some()
                    && KQuantR4Type::from_ggml(exps_up.ggml_type).is_some()
                    && KQuantR4Type::from_ggml(exps_down.ggml_type).is_some();

                if can_r4 {
                    let mut repacked: Vec<Option<(Vec<u8>, Vec<u8>, Vec<u8>)>> =
                        (0..ne).map(|_| None).collect();
                    for &raw_e in &eids {
                        if raw_e < 0 {
                            continue;
                        }
                        let e = raw_e as usize;
                        if e >= ne || repacked[e].is_some() {
                            continue;
                        }
                        let eg_raw = &eg_all[e * eg_exp_bytes..(e + 1) * eg_exp_bytes];
                        let eu_raw = &eu_all[e * eu_exp_bytes..(e + 1) * eu_exp_bytes];
                        let ed_raw = &ed_all[e * ed_exp_bytes..(e + 1) * ed_exp_bytes];
                        let eg_r4 =
                            repack_kquant_to_r4_vec(exps_gate.ggml_type, eg_raw, ff_e, lat)?;
                        let eu_r4 =
                            repack_kquant_to_r4_vec(exps_up.ggml_type, eu_raw, ff_e, lat)?;
                        let ed_r4 =
                            repack_kquant_to_r4_vec(exps_down.ggml_type, ed_raw, lat, ff_e)?;
                        repacked[e] = Some((eg_r4, eu_r4, ed_r4));
                    }
                    let views: Vec<Option<KQuantExpertR4View<'_>>> = repacked
                        .iter()
                        .map(|opt| {
                            opt.as_ref().map(|(g, u, d)| KQuantExpertR4View {
                                gate_ty: exps_gate.ggml_type,
                                gate_r4: g.as_slice(),
                                up_ty: exps_up.ggml_type,
                                up_r4: u.as_slice(),
                                down_ty: exps_down.ggml_type,
                                down_r4: d.as_slice(),
                            })
                        })
                        .collect();
                    eval_kquant_moe_batch_r4(
                        None,
                        &views,
                        lat,
                        ff_e,
                        cfg.top_k,
                        t,
                        &z_in,
                        &eids,
                        &ew,
                        Some(cfg.swiglu_limit),
                        &mut z_out,
                    )?;
                } else {
                    let mut eg_buf = vec![0.0f32; ff_e];
                    let mut eu_buf = vec![0.0f32; ff_e];
                    let mut ed_buf = vec![0.0f32; lat];
                    for tok in 0..t {
                        let zt = &z_in[tok * lat..(tok + 1) * lat];
                        let zo = &mut z_out[tok * lat..(tok + 1) * lat];
                        for slot in 0..cfg.top_k {
                            let e = eids[tok * cfg.top_k + slot] as usize;
                            let w = ew[tok * cfg.top_k + slot];
                            let eg_raw = &eg_all[e * eg_exp_bytes..(e + 1) * eg_exp_bytes];
                            let eu_raw = &eu_all[e * eu_exp_bytes..(e + 1) * eu_exp_bytes];
                            let ed_raw = &ed_all[e * ed_exp_bytes..(e + 1) * ed_exp_bytes];
                            matmul_row_major_f32(
                                exps_gate.ggml_type,
                                eg_raw,
                                ff_e,
                                lat,
                                zt,
                                1,
                                &mut eg_buf,
                            )?;
                            matmul_row_major_f32(
                                exps_up.ggml_type,
                                eu_raw,
                                ff_e,
                                lat,
                                zt,
                                1,
                                &mut eu_buf,
                            )?;
                            swiglu_limit_inplace(&mut eg_buf, &eu_buf, cfg.swiglu_limit);
                            matmul_row_major_f32(
                                exps_down.ggml_type,
                                ed_raw,
                                lat,
                                ff_e,
                                &eg_buf,
                                1,
                                &mut ed_buf,
                            )?;
                            for d in 0..lat {
                                zo[d] += w * ed_buf[d];
                            }
                        }
                    }
                }

                let mut f2 = vec![0.0f32; t * hid];
                self.linear(routed_up, hid, lat, &z_out, t, &mut f2)?;

                if cfg.n_shared_experts > 0 {
                    let mut sg = vec![0.0f32; t * lat];
                    let mut su = vec![0.0f32; t * lat];
                    self.linear(shexp_gate, lat, hid, &cur, t, &mut sg)?;
                    self.linear(shexp_up, lat, hid, &cur, t, &mut su)?;
                    swiglu_unclamped_inplace(&mut sg, &su);
                    let mut f3m = vec![0.0f32; t * hid];
                    self.linear(shexp_down, hid, lat, &sg, t, &mut f3m)?;
                    add_rms_post_gguf(
                        &f2,
                        Some(&f3m),
                        &post_ffw_norm,
                        x,
                        &post,
                        t,
                        hid,
                        nhc,
                        cfg.rms_eps,
                    );
                } else {
                    add_rms_post_gguf(
                        &f2,
                        None,
                        &post_ffw_norm,
                        x,
                        &post,
                        t,
                        hid,
                        nhc,
                        cfg.rms_eps,
                    );
                }
            }
        }
        Ok(())
    }

    pub fn forward_chunk_with_adapters(
        &self,
        state: &mut Hy4GgufCpuState,
        tokens: &[i32],
        adapters: &Hy4GgufCpuAdapters<'_>,
    ) -> Result<Hy4GgufCpuOutput, String> {
        let t = tokens.len();
        if t == 0 {
            return Err("forward_chunk_with_adapters: empty tokens slice".to_string());
        }
        if state.caches.len() != self.cfg.n_layers {
            return Err(format!(
                "forward_chunk_with_adapters: state caches len {} != n_layers {}",
                state.caches.len(),
                self.cfg.n_layers
            ));
        }
        let cfg = &self.cfg;
        let hid = cfg.hidden;
        let nhc = cfg.hc_mult;
        let p0 = state.tok_history.len();
        state.tok_history.extend_from_slice(tokens);

        let mut x = vec![0.0f32; t * nhc * hid];
        let mut emb = vec![0.0f32; hid];
        for (ti, &tok) in tokens.iter().enumerate() {
            self.embed_single_token(tok, &mut emb)?;
            for s in 0..nhc {
                let dst = &mut x[(ti * nhc + s) * hid..(ti * nhc + s + 1) * hid];
                dst.copy_from_slice(&emb);
            }
        }

        for il in 0..cfg.n_layers {
            if let Some(mo) = cfg.engram_module_for_layer(il) {
                self.apply_engram_layer(il, mo, &state.tok_history, p0, t, &mut x)?;
            }
            self.apply_attention_layer(il, &mut state.caches[il], p0, t, &mut x)?;
            self.apply_ffn_layer(il, t, &mut x, adapters)?;

            if let Some(basis) = adapters.ortho_proj {
                if adapters.ortho_strength != 0.0 {
                    if let Some(layer_basis) = basis.layer(il) {
                        let mode = basis.effective_mode(adapters.ortho_mode_override);
                        apply_ortho_proj_layer_f32(
                            &mut x,
                            hid,
                            layer_basis,
                            adapters.ortho_strength,
                            mode,
                        )?;
                    }
                }
            }
        }

        let hfn = self.read_tensor_f32(&self.tensors.output_hc_fn)?;
        let hsc = self.read_tensor_f32(&self.tensors.output_hc_scale)?;
        let hbs = self.read_tensor_f32(&self.tensors.output_hc_base)?;
        let out_ln = self.read_tensor_f32(&self.tensors.output_norm)?;

        let mut h_final = vec![0.0f32; t * hid];
        hc_pre_mix_norm_gguf(
            &x,
            &hfn,
            &hsc,
            &hbs,
            &out_ln,
            nhc,
            t,
            cfg,
            &mut h_final,
            None,
        )?;
        state
            .last_h_final
            .copy_from_slice(&h_final[(t - 1) * hid..t * hid]);

        let mut logits = vec![0.0f32; t * cfg.vocab];
        self.lm_head_batch(&h_final, t, &mut logits)?;

        Ok(Hy4GgufCpuOutput {
            x_streams: x,
            h_final,
            logits,
        })
    }

    pub fn forward_chunk(
        &self,
        state: &mut Hy4GgufCpuState,
        tokens: &[i32],
    ) -> Result<Hy4GgufCpuOutput, String> {
        self.forward_chunk_with_adapters(state, tokens, &Hy4GgufCpuAdapters::default())
    }

    pub fn draft_block_dfly21(
        &self,
        state: &Hy4GgufCpuState,
        anchor_tok: i32,
        k_req: usize,
    ) -> Result<DFly21DraftOutput, String> {
        let dfly = self
            .dfly21
            .as_ref()
            .ok_or_else(|| "Hy4GgufCpuRuntime::draft_block_dfly21: no DFly2.1 weights loaded".to_string())?;
        let anchor_pos = state.tok_history.len();
        let mut kv_views = Vec::with_capacity(dfly.cfg.target_kv_layers.len());
        for &tl in &dfly.cfg.target_kv_layers {
            if tl >= state.caches.len() {
                return Err(format!(
                    "draft_block_dfly21: target_kv_layer {tl} >= n_layers {}",
                    state.caches.len()
                ));
            }
            let c = &state.caches[tl];
            kv_views.push(DFly21TargetKvLayerView {
                kv_cache: &c.kcache,
                kv_row_stride: c.kv_row_stride,
                sparse_keys: c.last_sparse_keys.as_deref(),
            });
        }
        dfly21_draft_block_cpu(
            dfly,
            anchor_tok,
            &state.last_h_final,
            anchor_pos,
            k_req,
            &kv_views,
            |tok, out| self.embed_single_token(tok, out),
            |hf, m, out| self.lm_head_batch(hf, m, out),
        )
    }
}
