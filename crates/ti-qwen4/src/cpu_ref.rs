use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::{
    GdnBetaAlphaLayout, GdnQkvGateLayout, LayerResTensors, MtpHeadNormTensors, OutputNormTensors,
    Qwen4Config, Qwen4LayerTensors, Qwen4MixerTensors, Qwen4TensorMap, Qwen4TensorSpec,
    Qwen4Variant,
};
use crate::quants::{bf16_to_f32, dequantize_row_f32_any, f16_to_f32};

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0f32 {
        x
    } else {
        (1.0f32 + x.exp()).ln()
    }
}

fn rms_norm_f32(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        let vf = v as f64;
        ss += vf * vf;
    }
    let inv = (1.0f64 / (ss / (n as f64) + eps as f64).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

pub fn gdn_gated_rmsnorm_step(
    o: &[f32],
    z: &[f32],
    ssm_norm: &[f32],
    eps: f32,
    gate_silu: bool,
    out: &mut [f32],
) {
    let n = o.len();
    let mut ss = 0.0f64;
    for &v in o {
        let vf = v as f64;
        ss += vf * vf;
    }
    let inv = (1.0f64 / (ss / (n as f64) + eps as f64).sqrt()) as f32;
    for j in 0..n {
        let g = if gate_silu {
            silu_f32(z[j])
        } else {
            sigmoid_f32(z[j])
        };
        out[j] = o[j] * inv * ssm_norm[j] * g;
    }
}

pub fn apply_imrope_1d_neox(
    vec: &mut [f32],
    n_head: usize,
    head_dim: usize,
    n_rot: usize,
    pos: usize,
    freq_base: f32,
) {
    let half = n_rot / 2;
    let theta = freq_base as f64;
    for h in 0..n_head {
        let base = h * head_dim;
        for pair in 0..half {
            let freq = theta.powf(-2.0f64 * (pair as f64) / (n_rot as f64));
            let angle = (pos as f64) * freq;
            let (s, c) = angle.sin_cos();
            let x0 = vec[base + pair] as f64;
            let x1 = vec[base + pair + half] as f64;
            vec[base + pair] = (x0 * c - x1 * s) as f32;
            vec[base + pair + half] = (x0 * s + x1 * c) as f32;
        }
    }
}

fn read_tensor_bytes<'a>(m: &'a GgufModel, spec: &Qwen4TensorSpec) -> Result<&'a [u8], String> {
    m.tensor_bytes(&spec.name)
        .ok_or_else(|| format!("missing tensor bytes for {}", spec.name))
}

fn decode_1d_f32(m: &GgufModel, spec: &Qwen4TensorSpec) -> Result<Vec<f32>, String> {
    let raw = read_tensor_bytes(m, spec)?;
    match spec.ty {
        GgmlType::F32 => {
            if raw.len() % 4 != 0 {
                return Err(format!("bad F32 len {} for {}", raw.len(), spec.name));
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        GgmlType::F16 => {
            if raw.len() % 2 != 0 {
                return Err(format!("bad F16 len {} for {}", raw.len(), spec.name));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        GgmlType::BF16 => {
            if raw.len() % 2 != 0 {
                return Err(format!("bad BF16 len {} for {}", raw.len(), spec.name));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        other => {
            let n: usize = spec.dims.iter().fold(1usize, |acc, &v| acc.saturating_mul(v as usize));
            let mut out = vec![0.0f32; n];
            dequantize_row_f32_any(other, raw, &mut out);
            Ok(out)
        }
    }
}

fn decode_conv1d_f32(
    m: &GgufModel,
    spec: &Qwen4TensorSpec,
    conv_ch: usize,
    k_len: usize,
) -> Result<Vec<f32>, String> {
    let vals = decode_1d_f32(m, spec)?;
    if vals.len() != conv_ch * k_len {
        return Err(format!(
            "conv1d {} len {} != {}*{}",
            spec.name,
            vals.len(),
            conv_ch,
            k_len
        ));
    }
    if !spec.dims.is_empty() && spec.dims[0] as usize == k_len {
        Ok(vals)
    } else {
        let mut out = vec![0.0f32; conv_ch * k_len];
        for ch in 0..conv_ch {
            for k in 0..k_len {
                out[ch * k_len + k] = vals[k * conv_ch + ch];
            }
        }
        Ok(out)
    }
}

#[derive(Clone)]
struct CpuMatrix {
    ty: GgmlType,
    n_rows: usize,
    n_cols: usize,
    row_bytes: usize,
    raw: Vec<u8>,
}

impl CpuMatrix {
    fn from_spec(m: &GgufModel, spec: &Qwen4TensorSpec) -> Result<Self, String> {
        let raw = read_tensor_bytes(m, spec)?;
        let n_cols = spec.dims.first().copied().unwrap_or(1) as usize;
        let n_rows = if spec.dims.len() >= 2 {
            spec.dims[1] as usize
        } else {
            1
        };
        let row_bytes = spec
            .ty
            .nbytes(n_cols)
            .map_err(|e| format!("bad row_bytes for {}: {e}", spec.name))?;
        let expected = row_bytes
            .checked_mul(n_rows)
            .ok_or_else(|| format!("matrix byte overflow for {}", spec.name))?;
        if raw.len() != expected {
            return Err(format!(
                "matrix {} len {} != expected {expected}",
                spec.name,
                raw.len()
            ));
        }
        Ok(Self {
            ty: spec.ty,
            n_rows,
            n_cols,
            row_bytes,
            raw: raw.to_vec(),
        })
    }

    fn dequant_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row >= self.n_rows || dst.len() != self.n_cols {
            return Err(format!(
                "dequant_row out of bounds row={row}/{} dst={}/{}",
                self.n_rows,
                dst.len(),
                self.n_cols
            ));
        }
        let off = row * self.row_bytes;
        dequantize_row_f32_any(self.ty, &self.raw[off..off + self.row_bytes], dst);
        Ok(())
    }

    fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        if x.len() != self.n_cols || out.len() != self.n_rows {
            return Err(format!(
                "matvec shape mismatch x={} out={} mat={}x{}",
                x.len(),
                out.len(),
                self.n_rows,
                self.n_cols
            ));
        }
        let mut row_f32 = vec![0.0f32; self.n_cols];
        for r in 0..self.n_rows {
            let off = r * self.row_bytes;
            dequantize_row_f32_any(self.ty, &self.raw[off..off + self.row_bytes], &mut row_f32);
            let mut acc = 0.0f64;
            for j in 0..self.n_cols {
                acc += (row_f32[j] as f64) * (x[j] as f64);
            }
            out[r] = acc as f32;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct CpuExpertBank {
    ty: GgmlType,
    n_expert: usize,
    n_rows: usize,
    n_cols: usize,
    row_bytes: usize,
    expert_bytes: usize,
    raw: Vec<u8>,
}

impl CpuExpertBank {
    fn from_spec(m: &GgufModel, spec: &Qwen4TensorSpec) -> Result<Self, String> {
        if spec.dims.len() < 3 {
            return Err(format!("expert tensor {} expects 3D dims, got {:?}", spec.name, spec.dims));
        }
        let raw = read_tensor_bytes(m, spec)?;
        let n_cols = spec.dims[0] as usize;
        let n_rows = spec.dims[1] as usize;
        let n_expert = spec.dims[2] as usize;
        let row_bytes = spec
            .ty
            .nbytes(n_cols)
            .map_err(|e| format!("bad expert row_bytes for {}: {e}", spec.name))?;
        let expert_bytes = row_bytes
            .checked_mul(n_rows)
            .ok_or_else(|| format!("expert bytes overflow for {}", spec.name))?;
        let expected = expert_bytes
            .checked_mul(n_expert)
            .ok_or_else(|| format!("expert bank bytes overflow for {}", spec.name))?;
        if raw.len() != expected {
            return Err(format!(
                "expert bank {} len {} != expected {expected}",
                spec.name,
                raw.len()
            ));
        }
        Ok(Self {
            ty: spec.ty,
            n_expert,
            n_rows,
            n_cols,
            row_bytes,
            expert_bytes,
            raw: raw.to_vec(),
        })
    }

    fn matvec_expert(&self, eid: usize, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        if eid >= self.n_expert || x.len() != self.n_cols || out.len() != self.n_rows {
            return Err(format!(
                "matvec_expert invalid eid={eid}/{} x={} out={}",
                self.n_expert,
                x.len(),
                out.len()
            ));
        }
        let e_base = eid * self.expert_bytes;
        let mut row_f32 = vec![0.0f32; self.n_cols];
        for r in 0..self.n_rows {
            let off = e_base + r * self.row_bytes;
            dequantize_row_f32_any(self.ty, &self.raw[off..off + self.row_bytes], &mut row_f32);
            let mut acc = 0.0f64;
            for j in 0..self.n_cols {
                acc += (row_f32[j] as f64) * (x[j] as f64);
            }
            out[r] = acc as f32;
        }
        Ok(())
    }
}

enum CpuGdnQkvGate {
    Split { qkv: CpuMatrix, gate: CpuMatrix },
    Fused { qkv_gate: CpuMatrix },
}

enum CpuGdnBetaAlpha {
    Split { beta: CpuMatrix, alpha: CpuMatrix },
    Fused { beta_alpha: CpuMatrix },
}

struct CpuGdnLayer {
    gdn_slot: usize,
    qkv_gate: CpuGdnQkvGate,
    beta_alpha: CpuGdnBetaAlpha,
    ssm_conv1d: Vec<f32>,
    ssm_dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: CpuMatrix,
}

struct CpuFullAttnLayer {
    kv_slot: usize,
    attn_q: CpuMatrix,
    attn_k: CpuMatrix,
    attn_v: CpuMatrix,
    attn_output: CpuMatrix,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
}

enum CpuMixerLayer {
    Gdn(CpuGdnLayer),
    FullAttn(CpuFullAttnLayer),
}

struct CpuBlock {
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    mixer: CpuMixerLayer,
    ffn_gate_inp: CpuMatrix,
    ffn_gate_exps: CpuExpertBank,
    ffn_up_exps: CpuExpertBank,
    ffn_down_exps: CpuExpertBank,
    ffn_gate_inp_shexp: Vec<f32>,
    ffn_gate_shexp: CpuMatrix,
    ffn_up_shexp: CpuMatrix,
    ffn_down_shexp: CpuMatrix,
}

struct CpuMtp {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: CpuMatrix,
    shared_head_norm: Vec<f32>,
    block: CpuBlock,
}

pub struct Qwen35MoeCpuState {
    pub pos: usize,
    pub mtp_pos: usize,
    pub last_post_norm_h: Vec<f32>,
    gdn_conv: Vec<Vec<f32>>,
    gdn_s: Vec<Vec<f32>>,
    kv_k: Vec<Vec<Vec<f32>>>,
    kv_v: Vec<Vec<Vec<f32>>>,
}

pub struct Qwen35MoeCpuModel {
    cfg: Qwen4Config,
    tmap: Qwen4TensorMap,
    token_embd: CpuMatrix,
    output_norm: Vec<f32>,
    output: CpuMatrix,
    layers: Vec<CpuBlock>,
    mtp: Option<CpuMtp>,
}

fn load_cpu_block(
    m: &GgufModel,
    cfg: &Qwen4Config,
    spec: &Qwen4LayerTensors,
) -> Result<CpuBlock, String> {
    let (attn_norm, post_attention_norm) = match &spec.res {
        LayerResTensors::Standard {
            attn_norm,
            post_attention_norm,
        } => (
            decode_1d_f32(m, attn_norm)?,
            decode_1d_f32(m, post_attention_norm)?,
        ),
        LayerResTensors::Hc { .. } => {
            return Err("Qwen35MoeCpuModel requires Standard 1-stream residual layers".to_string());
        }
    };
    let il = spec.layer;
    let mixer = match &spec.mixer {
        Qwen4MixerTensors::Gdn(g) => {
            let gdn_slot = cfg
                .gdn_slot_index(il)
                .ok_or_else(|| format!("missing gdn_slot_index for layer {il}"))?;
            let qkv_gate = match &g.qkv_gate {
                GdnQkvGateLayout::Split { qkv, gate } => CpuGdnQkvGate::Split {
                    qkv: CpuMatrix::from_spec(m, qkv)?,
                    gate: CpuMatrix::from_spec(m, gate)?,
                },
                GdnQkvGateLayout::Fused { qkv_gate } => CpuGdnQkvGate::Fused {
                    qkv_gate: CpuMatrix::from_spec(m, qkv_gate)?,
                },
            };
            let beta_alpha = match &g.beta_alpha {
                GdnBetaAlphaLayout::Split { beta, alpha } => CpuGdnBetaAlpha::Split {
                    beta: CpuMatrix::from_spec(m, beta)?,
                    alpha: CpuMatrix::from_spec(m, alpha)?,
                },
                GdnBetaAlphaLayout::Fused { beta_alpha } => CpuGdnBetaAlpha::Fused {
                    beta_alpha: CpuMatrix::from_spec(m, beta_alpha)?,
                },
            };
            CpuMixerLayer::Gdn(CpuGdnLayer {
                gdn_slot,
                qkv_gate,
                beta_alpha,
                ssm_conv1d: decode_conv1d_f32(m, &g.ssm_conv1d, cfg.gdn_conv_ch(), cfg.ssm_conv_kernel)?,
                ssm_dt_bias: decode_1d_f32(m, &g.ssm_dt_bias)?,
                ssm_a: decode_1d_f32(m, &g.ssm_a)?,
                ssm_norm: decode_1d_f32(m, &g.ssm_norm)?,
                ssm_out: CpuMatrix::from_spec(m, &g.ssm_out)?,
            })
        }
        Qwen4MixerTensors::Qsa(q) => {
            let kv_slot = cfg
                .qsa_slot_index(il)
                .ok_or_else(|| format!("missing qsa_slot_index for layer {il}"))?;
            CpuMixerLayer::FullAttn(CpuFullAttnLayer {
                kv_slot,
                attn_q: CpuMatrix::from_spec(m, &q.attn_q)?,
                attn_k: CpuMatrix::from_spec(m, &q.attn_k)?,
                attn_v: CpuMatrix::from_spec(m, &q.attn_v)?,
                attn_output: CpuMatrix::from_spec(m, &q.attn_output)?,
                attn_q_norm: decode_1d_f32(m, &q.attn_q_norm)?,
                attn_k_norm: decode_1d_f32(m, &q.attn_k_norm)?,
            })
        }
    };
    let shexp_gate = decode_1d_f32(m, &spec.ffn_gate_inp_shexp)?;
    if shexp_gate.len() != cfg.n_embd {
        return Err(format!(
            "ffn_gate_inp_shexp len {} != n_embd {}",
            shexp_gate.len(),
            cfg.n_embd
        ));
    }
    Ok(CpuBlock {
        attn_norm,
        post_attention_norm,
        mixer,
        ffn_gate_inp: CpuMatrix::from_spec(m, &spec.ffn_gate_inp)?,
        ffn_gate_exps: CpuExpertBank::from_spec(m, &spec.ffn_gate_exps)?,
        ffn_up_exps: CpuExpertBank::from_spec(m, &spec.ffn_up_exps)?,
        ffn_down_exps: CpuExpertBank::from_spec(m, &spec.ffn_down_exps)?,
        ffn_gate_inp_shexp: shexp_gate,
        ffn_gate_shexp: CpuMatrix::from_spec(m, &spec.ffn_gate_shexp)?,
        ffn_up_shexp: CpuMatrix::from_spec(m, &spec.ffn_up_shexp)?,
        ffn_down_shexp: CpuMatrix::from_spec(m, &spec.ffn_down_shexp)?,
    })
}

impl Qwen35MoeCpuModel {
    pub fn from_gguf(m: &GgufModel) -> Result<Self, String> {
        let cfg = Qwen4Config::from_gguf(m).map_err(|e| e.to_string())?;
        let tmap = Qwen4TensorMap::from_gguf(m, &cfg).map_err(|e| e.to_string())?;
        if tmap.variant != Qwen4Variant::Qwen35Moe {
            return Err(format!(
                "Qwen35MoeCpuModel expects Qwen4Variant::Qwen35Moe, got {:?}",
                tmap.variant
            ));
        }
        let token_embd = CpuMatrix::from_spec(m, &tmap.token_embd)?;
        let output_norm = match &tmap.output_norm {
            OutputNormTensors::Standard { output_norm } => decode_1d_f32(m, output_norm)?,
            OutputNormTensors::Hc { .. } => {
                return Err("Qwen35MoeCpuModel requires Standard output_norm".to_string());
            }
        };
        let output = CpuMatrix::from_spec(m, &tmap.output)?;
        let mut layers = Vec::with_capacity(tmap.layers.len());
        for lspec in &tmap.layers {
            layers.push(load_cpu_block(m, &cfg, lspec)?);
        }
        let mtp = if let Some(mspec) = &tmap.mtp {
            let shared_head_norm = match &mspec.head_norm {
                MtpHeadNormTensors::Standard { shared_head_norm } => {
                    decode_1d_f32(m, shared_head_norm)?
                }
                MtpHeadNormTensors::Hc { .. } => {
                    return Err("Qwen35MoeCpuModel requires Standard MTP shared_head_norm".to_string());
                }
            };
            Some(CpuMtp {
                enorm: decode_1d_f32(m, &mspec.enorm)?,
                hnorm: decode_1d_f32(m, &mspec.hnorm)?,
                eh_proj: CpuMatrix::from_spec(m, &mspec.eh_proj)?,
                shared_head_norm,
                block: load_cpu_block(m, &cfg, &mspec.block)?,
            })
        } else {
            None
        };
        Ok(Self {
            cfg,
            tmap,
            token_embd,
            output_norm,
            output,
            layers,
            mtp,
        })
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.cfg
    }

    pub fn tensor_map(&self) -> &Qwen4TensorMap {
        &self.tmap
    }

    pub fn new_state(&self) -> Qwen35MoeCpuState {
        let n_gdn = self.cfg.n_gdn_trunk();
        let n_kv = self.cfg.n_qsa_total();
        let hist_len = self.cfg.ssm_conv_kernel.saturating_sub(1);
        let conv_ch = self.cfg.gdn_conv_ch();
        let s_elems = self.cfg.ssm_time_step_rank * self.cfg.ssm_state_size * self.cfg.ssm_state_size;
        Qwen35MoeCpuState {
            pos: 0,
            mtp_pos: 0,
            last_post_norm_h: vec![0.0f32; self.cfg.n_embd],
            gdn_conv: (0..n_gdn).map(|_| vec![0.0f32; hist_len * conv_ch]).collect(),
            gdn_s: (0..n_gdn).map(|_| vec![0.0f32; s_elems]).collect(),
            kv_k: (0..n_kv).map(|_| Vec::new()).collect(),
            kv_v: (0..n_kv).map(|_| Vec::new()).collect(),
        }
    }

    fn run_block(
        &self,
        blk: &CpuBlock,
        state: &mut Qwen35MoeCpuState,
        pos: usize,
        res: &mut [f32],
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let mut x_norm = vec![0.0f32; d];
        rms_norm_f32(res, &blk.attn_norm, eps, &mut x_norm);

        let mut mixer_out = vec![0.0f32; d];
        match &blk.mixer {
            CpuMixerLayer::Gdn(gdn) => {
                let h_k = self.cfg.ssm_group_count;
                let h_v = self.cfg.ssm_time_step_rank;
                let d_k = self.cfg.ssm_state_size;
                let conv_ch = self.cfg.gdn_conv_ch();
                let val_dim = self.cfg.gdn_val_dim();
                let k_len = self.cfg.ssm_conv_kernel;
                let hist = k_len.saturating_sub(1);

                let (qkv_in, z_in) = match &gdn.qkv_gate {
                    CpuGdnQkvGate::Split { qkv, gate } => {
                        let mut qv = vec![0.0f32; conv_ch];
                        let mut zv = vec![0.0f32; val_dim];
                        qkv.matvec(&x_norm, &mut qv)?;
                        gate.matvec(&x_norm, &mut zv)?;
                        (qv, zv)
                    }
                    CpuGdnQkvGate::Fused { qkv_gate } => {
                        let mut both = vec![0.0f32; conv_ch + val_dim];
                        qkv_gate.matvec(&x_norm, &mut both)?;
                        let zv = both.split_off(conv_ch);
                        (both, zv)
                    }
                };
                let (beta_raw, alpha_raw) = match &gdn.beta_alpha {
                    CpuGdnBetaAlpha::Split { beta, alpha } => {
                        let mut bv = vec![0.0f32; h_v];
                        let mut av = vec![0.0f32; h_v];
                        beta.matvec(&x_norm, &mut bv)?;
                        alpha.matvec(&x_norm, &mut av)?;
                        (bv, av)
                    }
                    CpuGdnBetaAlpha::Fused { beta_alpha } => {
                        let mut both = vec![0.0f32; 2 * h_v];
                        beta_alpha.matvec(&x_norm, &mut both)?;
                        let av = both.split_off(h_v);
                        (both, av)
                    }
                };

                let conv_st = &mut state.gdn_conv[gdn.gdn_slot];
                let mut qkv_silu = vec![0.0f32; conv_ch];
                for ch in 0..conv_ch {
                    let mut acc = 0.0f64;
                    for k in 0..hist {
                        acc += (conv_st[k * conv_ch + ch] as f64)
                            * (gdn.ssm_conv1d[ch * k_len + k] as f64);
                    }
                    acc += (qkv_in[ch] as f64) * (gdn.ssm_conv1d[ch * k_len + hist] as f64);
                    qkv_silu[ch] = silu_f32(acc as f32);
                    if hist > 0 {
                        for k in 0..(hist - 1) {
                            conv_st[k * conv_ch + ch] = conv_st[(k + 1) * conv_ch + ch];
                        }
                        conv_st[(hist - 1) * conv_ch + ch] = qkv_in[ch];
                    }
                }

                for is_k in 0..2 {
                    for hk in 0..h_k {
                        let off = (is_k * h_k + hk) * d_k;
                        let mut ss = 0.0f64;
                        for j in 0..d_k {
                            let v = qkv_silu[off + j] as f64;
                            ss += v * v;
                        }
                        let inv = (1.0f64 / (ss + eps as f64).sqrt()) as f32;
                        for j in 0..d_k {
                            qkv_silu[off + j] *= inv;
                        }
                    }
                }

                let q_scale = 1.0f32 / (d_k as f32).sqrt();
                let s_buf = &mut state.gdn_s[gdn.gdn_slot];
                let mut gated_o = vec![0.0f32; val_dim];
                let mut o_head = vec![0.0f32; d_k];
                let mut sk = vec![0.0f32; d_k];
                let mut delta = vec![0.0f32; d_k];
                let gate_silu = self.cfg.gdn_gate_silu();

                for hv in 0..h_v {
                    let hk = hv % h_k;
                    let q_off = hk * d_k;
                    let k_off = (h_k + hk) * d_k;
                    let v_off = (2 * h_k + hv) * d_k;
                    let beta = sigmoid_f32(beta_raw[hv]);
                    let g = softplus_f32(alpha_raw[hv] + gdn.ssm_dt_bias[hv]) * gdn.ssm_a[hv];
                    let decay = g.exp();
                    let s_base = hv * d_k * d_k;

                    for j in 0..d_k {
                        let mut acc = 0.0f64;
                        for i in 0..d_k {
                            let idx = s_base + i * d_k + j;
                            let sv = s_buf[idx] * decay;
                            s_buf[idx] = sv;
                            acc += (sv as f64) * (qkv_silu[k_off + i] as f64);
                        }
                        sk[j] = acc as f32;
                        delta[j] = (qkv_silu[v_off + j] - sk[j]) * beta;
                    }
                    for j in 0..d_k {
                        let dj = delta[j];
                        let mut o_acc = 0.0f64;
                        for i in 0..d_k {
                            let idx = s_base + i * d_k + j;
                            let sv = qkv_silu[k_off + i].mul_add(dj, s_buf[idx]);
                            s_buf[idx] = sv;
                            o_acc += (sv as f64) * (qkv_silu[q_off + i] as f64);
                        }
                        o_head[j] = (o_acc as f32) * q_scale;
                    }
                    gdn_gated_rmsnorm_step(
                        &o_head,
                        &z_in[hv * d_k..(hv + 1) * d_k],
                        &gdn.ssm_norm,
                        eps,
                        gate_silu,
                        &mut gated_o[hv * d_k..(hv + 1) * d_k],
                    );
                }
                gdn.ssm_out.matvec(&gated_o, &mut mixer_out)?;
            }
            CpuMixerLayer::FullAttn(attn) => {
                let h_q = self.cfg.n_head;
                let h_kv = self.cfg.n_head_kv;
                let hd = self.cfg.n_embd_head_k;
                let mut q_full = vec![0.0f32; h_q * 2 * hd];
                let mut k_vec = vec![0.0f32; h_kv * hd];
                let mut v_vec = vec![0.0f32; h_kv * hd];
                attn.attn_q.matvec(&x_norm, &mut q_full)?;
                attn.attn_k.matvec(&x_norm, &mut k_vec)?;
                attn.attn_v.matvec(&x_norm, &mut v_vec)?;

                let mut q_rot = vec![0.0f32; h_q * hd];
                let mut gate = vec![0.0f32; h_q * hd];
                for h in 0..h_q {
                    let q_src = &q_full[h * 2 * hd..h * 2 * hd + hd];
                    let g_src = &q_full[h * 2 * hd + hd..(h + 1) * 2 * hd];
                    rms_norm_f32(q_src, &attn.attn_q_norm, eps, &mut q_rot[h * hd..(h + 1) * hd]);
                    gate[h * hd..(h + 1) * hd].copy_from_slice(g_src);
                }
                let mut k_normed = vec![0.0f32; h_kv * hd];
                for h in 0..h_kv {
                    rms_norm_f32(
                        &k_vec[h * hd..(h + 1) * hd],
                        &attn.attn_k_norm,
                        eps,
                        &mut k_normed[h * hd..(h + 1) * hd],
                    );
                }
                apply_imrope_1d_neox(&mut q_rot, h_q, hd, self.cfg.n_rot, pos, self.cfg.rope_freq_base);
                apply_imrope_1d_neox(&mut k_normed, h_kv, hd, self.cfg.n_rot, pos, self.cfg.rope_freq_base);

                let kv_k = &mut state.kv_k[attn.kv_slot];
                let kv_v = &mut state.kv_v[attn.kv_slot];
                if pos == kv_k.len() {
                    kv_k.push(k_normed);
                    kv_v.push(v_vec);
                } else if pos < kv_k.len() {
                    kv_k[pos] = k_normed;
                    kv_v[pos] = v_vec;
                } else {
                    return Err(format!("kv cache pos {pos} > len {}", kv_k.len()));
                }

                let n_kv = pos + 1;
                let gqa_grp = h_q / h_kv;
                let scale = 1.0f64 / (hd as f64).sqrt();
                let mut attn_o = vec![0.0f32; h_q * hd];
                let mut scores = vec![0.0f64; n_kv];
                for h in 0..h_q {
                    let hkv = h / gqa_grp;
                    let qh = &q_rot[h * hd..(h + 1) * hd];
                    let mut max_s = f64::NEG_INFINITY;
                    for t in 0..n_kv {
                        let kh = &kv_k[t][hkv * hd..(hkv + 1) * hd];
                        let mut dot = 0.0f64;
                        for j in 0..hd {
                            dot += (qh[j] as f64) * (kh[j] as f64);
                        }
                        let s = dot * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_exp = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv_sum = 1.0f64 / sum_exp;
                    for j in 0..hd {
                        let mut acc = 0.0f64;
                        for t in 0..n_kv {
                            acc += (scores[t] * inv_sum) * (kv_v[t][hkv * hd + j] as f64);
                        }
                        let g = sigmoid_f32(gate[h * hd + j]);
                        attn_o[h * hd + j] = (acc as f32) * g;
                    }
                }
                attn.attn_output.matvec(&attn_o, &mut mixer_out)?;
            }
        }
        for i in 0..d {
            res[i] += mixer_out[i];
        }

        rms_norm_f32(res, &blk.post_attention_norm, eps, &mut x_norm);

        let n_exp = self.cfg.n_expert;
        let k_top = self.cfg.n_expert_used;
        let mut r_logits = vec![0.0f32; n_exp];
        blk.ffn_gate_inp.matvec(&x_norm, &mut r_logits)?;
        let mut max_r = f32::NEG_INFINITY;
        for &v in &r_logits {
            if v > max_r {
                max_r = v;
            }
        }
        let mut probs = vec![0.0f64; n_exp];
        let mut sum_p = 0.0f64;
        for (i, &v) in r_logits.iter().enumerate() {
            let e = ((v - max_r) as f64).exp();
            probs[i] = e;
            sum_p += e;
        }
        for p in &mut probs {
            *p /= sum_p;
        }
        let mut ranked: Vec<(usize, f64)> = probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k_top);
        let top_sum: f64 = ranked.iter().map(|&(_, w)| w).sum();
        let inv_top = if top_sum > 0.0 { 1.0 / top_sum } else { 1.0 };

        let ff = self.cfg.n_ff_exp;
        let mut moe_out = vec![0.0f64; d];
        let mut g_buf = vec![0.0f32; ff];
        let mut u_buf = vec![0.0f32; ff];
        let mut dn_buf = vec![0.0f32; d];
        for (eid, raw_w) in ranked {
            let w = raw_w * inv_top;
            blk.ffn_gate_exps.matvec_expert(eid, &x_norm, &mut g_buf)?;
            blk.ffn_up_exps.matvec_expert(eid, &x_norm, &mut u_buf)?;
            for j in 0..ff {
                g_buf[j] = silu_f32(g_buf[j]) * u_buf[j];
            }
            blk.ffn_down_exps.matvec_expert(eid, &g_buf, &mut dn_buf)?;
            for j in 0..d {
                moe_out[j] += w * (dn_buf[j] as f64);
            }
        }

        let ff_sh = self.cfg.n_ff_shexp;
        let mut sh_dot = 0.0f64;
        for j in 0..d {
            sh_dot += (blk.ffn_gate_inp_shexp[j] as f64) * (x_norm[j] as f64);
        }
        let sh_scale = sigmoid_f32(sh_dot as f32) as f64;
        let mut sh_g = vec![0.0f32; ff_sh];
        let mut sh_u = vec![0.0f32; ff_sh];
        let mut sh_dn = vec![0.0f32; d];
        blk.ffn_gate_shexp.matvec(&x_norm, &mut sh_g)?;
        blk.ffn_up_shexp.matvec(&x_norm, &mut sh_u)?;
        for j in 0..ff_sh {
            sh_g[j] = silu_f32(sh_g[j]) * sh_u[j];
        }
        blk.ffn_down_shexp.matvec(&sh_g, &mut sh_dn)?;
        for j in 0..d {
            res[j] += (moe_out[j] + sh_scale * (sh_dn[j] as f64)) as f32;
        }
        Ok(())
    }

    pub fn forward_token(
        &self,
        state: &mut Qwen35MoeCpuState,
        tok: i32,
    ) -> Result<Vec<f32>, String> {
        if tok < 0 || (tok as usize) >= self.cfg.vocab_size {
            return Err(format!("token {tok} out of range 0..{}", self.cfg.vocab_size));
        }
        let d = self.cfg.n_embd;
        let mut res = vec![0.0f32; d];
        self.token_embd.dequant_row(tok as usize, &mut res)?;
        let pos = state.pos;
        for blk in &self.layers {
            self.run_block(blk, state, pos, &mut res)?;
        }
        let mut h_post = vec![0.0f32; d];
        rms_norm_f32(&res, &self.output_norm, self.cfg.rms_eps, &mut h_post);
        state.last_post_norm_h.copy_from_slice(&h_post);
        state.pos += 1;

        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.output.matvec(&h_post, &mut logits)?;
        Ok(logits)
    }

    pub fn forward_mtp_step(
        &self,
        state: &mut Qwen35MoeCpuState,
        seed_tok: i32,
    ) -> Result<Vec<f32>, String> {
        let Some(mtp) = &self.mtp else {
            return Err("model has no built-in MTP block".to_string());
        };
        if seed_tok < 0 || (seed_tok as usize) >= self.cfg.vocab_size {
            return Err(format!(
                "MTP seed token {seed_tok} out of range 0..{}",
                self.cfg.vocab_size
            ));
        }
        let d = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let mut tok_emb = vec![0.0f32; d];
        self.token_embd.dequant_row(seed_tok as usize, &mut tok_emb)?;

        let mut eh = vec![0.0f32; 2 * d];
        rms_norm_f32(&tok_emb, &mtp.enorm, eps, &mut eh[0..d]);
        rms_norm_f32(&state.last_post_norm_h, &mtp.hnorm, eps, &mut eh[d..2 * d]);

        let mut mtp_res = vec![0.0f32; d];
        mtp.eh_proj.matvec(&eh, &mut mtp_res)?;
        let mpos = state.mtp_pos;
        self.run_block(&mtp.block, state, mpos, &mut mtp_res)?;
        state.mtp_pos += 1;

        let mut h_mtp = vec![0.0f32; d];
        rms_norm_f32(&mtp_res, &mtp.shared_head_norm, eps, &mut h_mtp);
        state.last_post_norm_h.copy_from_slice(&h_mtp);

        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.output.matvec(&h_mtp, &mut logits)?;
        Ok(logits)
    }
}
