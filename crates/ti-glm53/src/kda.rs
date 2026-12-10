use crate::quants::{l2_norm_fla_inplace_f32, rmsnorm_inplace_f32, sigmoid_f32, silu_f32, softplus_f32};
use crate::repack_r4::R4Matrix;

pub const KDA_L2_NORM_EPS: f32 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct KdaLayerSnapshot {
    pub conv_q: Vec<f32>,
    pub conv_k: Vec<f32>,
    pub conv_v: Vec<f32>,
    pub s_mat: Vec<f32>,
    pub tokens_seen: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KdaLayerState {
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub conv_q: Vec<f32>,
    pub conv_k: Vec<f32>,
    pub conv_v: Vec<f32>,
    pub s_mat: Vec<f32>,
    pub tokens_seen: usize,
}

impl KdaLayerState {
    pub fn new(n_heads: usize, head_dim: usize, d_conv: usize) -> Result<Self, String> {
        if n_heads == 0 || head_dim == 0 || d_conv < 2 {
            return Err(format!(
                "invalid KdaLayerState dims: n_heads={n_heads} head_dim={head_dim} d_conv={d_conv}"
            ));
        }
        let d_inner = n_heads * head_dim;
        let conv_hist = (d_conv - 1) * d_inner;
        let s_elems = n_heads * head_dim * head_dim;
        Ok(Self {
            n_heads,
            head_dim,
            d_conv,
            conv_q: vec![0.0f32; conv_hist],
            conv_k: vec![0.0f32; conv_hist],
            conv_v: vec![0.0f32; conv_hist],
            s_mat: vec![0.0f32; s_elems],
            tokens_seen: 0,
        })
    }

    pub fn reset(&mut self) {
        self.conv_q.fill(0.0);
        self.conv_k.fill(0.0);
        self.conv_v.fill(0.0);
        self.s_mat.fill(0.0);
        self.tokens_seen = 0;
    }

    pub fn snapshot(&self) -> KdaLayerSnapshot {
        KdaLayerSnapshot {
            conv_q: self.conv_q.clone(),
            conv_k: self.conv_k.clone(),
            conv_v: self.conv_v.clone(),
            s_mat: self.s_mat.clone(),
            tokens_seen: self.tokens_seen,
        }
    }

    pub fn restore(&mut self, snap: &KdaLayerSnapshot) -> Result<(), String> {
        if snap.conv_q.len() != self.conv_q.len()
            || snap.conv_k.len() != self.conv_k.len()
            || snap.conv_v.len() != self.conv_v.len()
            || snap.s_mat.len() != self.s_mat.len()
        {
            return Err("KdaLayerSnapshot dimension mismatch".to_string());
        }
        self.conv_q.copy_from_slice(&snap.conv_q);
        self.conv_k.copy_from_slice(&snap.conv_k);
        self.conv_v.copy_from_slice(&snap.conv_v);
        self.s_mat.copy_from_slice(&snap.s_mat);
        self.tokens_seen = snap.tokens_seen;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct KdaModelSnapshot {
    pub layers: Vec<KdaLayerSnapshot>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KdaModelState {
    pub layers: Vec<KdaLayerState>,
}

impl KdaModelState {
    pub fn new(n_kda_layers: usize, n_heads: usize, head_dim: usize, d_conv: usize) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(n_kda_layers);
        for _ in 0..n_kda_layers {
            layers.push(KdaLayerState::new(n_heads, head_dim, d_conv)?);
        }
        Ok(Self { layers })
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
    }

    pub fn snapshot(&self) -> KdaModelSnapshot {
        KdaModelSnapshot {
            layers: self.layers.iter().map(KdaLayerState::snapshot).collect(),
        }
    }

    pub fn restore(&mut self, snap: &KdaModelSnapshot) -> Result<(), String> {
        if snap.layers.len() != self.layers.len() {
            return Err(format!(
                "KdaModelSnapshot layer count {} != {}",
                snap.layers.len(),
                self.layers.len()
            ));
        }
        for (dst, src) in self.layers.iter_mut().zip(snap.layers.iter()) {
            dst.restore(src)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct KdaLayerWeights {
    pub n_embd: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub w_q: R4Matrix,
    pub w_k: R4Matrix,
    pub w_v: R4Matrix,
    pub w_o: R4Matrix,
    pub conv_q: Vec<f32>,
    pub conv_k: Vec<f32>,
    pub conv_v: Vec<f32>,
    pub w_f_a: R4Matrix,
    pub w_f_b: R4Matrix,
    pub dt_bias: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub w_beta: R4Matrix,
    pub w_g_a: R4Matrix,
    pub w_g_b: R4Matrix,
    pub o_norm: Vec<f32>,
}

#[inline]
pub fn kda_compute_log_decay(f_val: f32, ssm_a_h: f32, gate_lower_bound: f32) -> f32 {
    if gate_lower_bound.is_finite() {
        let z = -(ssm_a_h as f64) * (f_val as f64);
        let sig = 1.0f64 / (1.0f64 + (-z).exp());
        ((gate_lower_bound as f64) * sig) as f32
    } else {
        ((ssm_a_h as f64) * (softplus_f32(f_val) as f64)) as f32
    }
}

fn causal_conv1d_silu_step(
    raw: &[f32],
    conv_w: &[f32],
    hist: &mut [f32],
    d_inner: usize,
    d_conv: usize,
    out: &mut [f32],
) {
    let hist_len = d_conv - 1;
    assert_eq!(raw.len(), d_inner);
    assert_eq!(conv_w.len(), d_inner * d_conv);
    assert_eq!(hist.len(), hist_len * d_inner);
    assert_eq!(out.len(), d_inner);

    for ch in 0..d_inner {
        let mut acc = 0.0f64;
        for t in 0..hist_len {
            acc += (conv_w[ch * d_conv + t] as f64) * (hist[t * d_inner + ch] as f64);
        }
        acc += (conv_w[ch * d_conv + hist_len] as f64) * (raw[ch] as f64);
        out[ch] = silu_f32(acc as f32);
    }
    if hist_len > 1 {
        hist.copy_within(d_inner..hist_len * d_inner, 0);
    }
    if hist_len > 0 {
        hist[(hist_len - 1) * d_inner..hist_len * d_inner].copy_from_slice(raw);
    }
}

pub fn kda_step_layer(
    w: &KdaLayerWeights,
    st: &mut KdaLayerState,
    x: &[f32],
    rms_eps: f32,
    gate_lower_bound: f32,
    out: &mut [f32],
) -> Result<(), String> {
    let d_inner = w.n_heads * w.head_dim;
    if x.len() != w.n_embd || out.len() != w.n_embd {
        return Err(format!(
            "kda_step_layer dim mismatch: x={} out={} expected {}",
            x.len(),
            out.len(),
            w.n_embd
        ));
    }
    if st.n_heads != w.n_heads || st.head_dim != w.head_dim || st.d_conv != w.d_conv {
        return Err("kda_step_layer state/weight dimension mismatch".to_string());
    }

    let mut q_raw = vec![0.0f32; d_inner];
    let mut k_raw = vec![0.0f32; d_inner];
    let mut v_raw = vec![0.0f32; d_inner];
    w.w_q.matvec(x, &mut q_raw);
    w.w_k.matvec(x, &mut k_raw);
    w.w_v.matvec(x, &mut v_raw);

    let mut q_conv = vec![0.0f32; d_inner];
    let mut k_conv = vec![0.0f32; d_inner];
    let mut v_conv = vec![0.0f32; d_inner];
    causal_conv1d_silu_step(&q_raw, &w.conv_q, &mut st.conv_q, d_inner, w.d_conv, &mut q_conv);
    causal_conv1d_silu_step(&k_raw, &w.conv_k, &mut st.conv_k, d_inner, w.d_conv, &mut k_conv);
    causal_conv1d_silu_step(&v_raw, &w.conv_v, &mut st.conv_v, d_inner, w.d_conv, &mut v_conv);

    let mut f_a = vec![0.0f32; w.head_dim];
    let mut f_b = vec![0.0f32; d_inner];
    w.w_f_a.matvec(x, &mut f_a);
    w.w_f_b.matvec(&f_a, &mut f_b);

    let mut beta = vec![0.0f32; w.n_heads];
    w.w_beta.matvec(x, &mut beta);
    for b in &mut beta {
        *b = sigmoid_f32(*b);
    }

    let mut g_a = vec![0.0f32; w.head_dim];
    let mut g2 = vec![0.0f32; d_inner];
    w.w_g_a.matvec(x, &mut g_a);
    w.w_g_b.matvec(&g_a, &mut g2);

    let s = w.head_dim;
    let q_scale = 1.0f64 / (s as f64).sqrt();
    let mut gated = vec![0.0f32; d_inner];
    let mut delta = vec![0.0f64; s];
    let mut o_head = vec![0.0f32; s];

    for h in 0..w.n_heads {
        let base = h * s;
        l2_norm_fla_inplace_f32(&mut q_conv[base..base + s], KDA_L2_NORM_EPS);
        l2_norm_fla_inplace_f32(&mut k_conv[base..base + s], KDA_L2_NORM_EPS);

        let qh = &q_conv[base..base + s];
        let kh = &k_conv[base..base + s];
        let vh = &v_conv[base..base + s];
        let sm = &mut st.s_mat[h * s * s..(h + 1) * s * s];
        let a_h = w.ssm_a[h];
        let b_h = beta[h] as f64;

        for i in 0..s {
            let log_g = kda_compute_log_decay(f_b[base + i] + w.dt_bias[base + i], a_h, gate_lower_bound);
            let decay = (log_g as f64).exp();
            let row_off = i * s;
            for j in 0..s {
                sm[row_off + j] = ((sm[row_off + j] as f64) * decay) as f32;
            }
        }

        for j in 0..s {
            let mut sk = 0.0f64;
            for i in 0..s {
                sk += (sm[i * s + j] as f64) * (kh[i] as f64);
            }
            delta[j] = ((vh[j] as f64) - sk) * b_h;
        }

        for i in 0..s {
            let ki = kh[i] as f64;
            let row_off = i * s;
            for j in 0..s {
                sm[row_off + j] = ((sm[row_off + j] as f64) + ki * delta[j]) as f32;
            }
        }

        for j in 0..s {
            let mut acc = 0.0f64;
            for i in 0..s {
                acc += (sm[i * s + j] as f64) * (qh[i] as f64);
            }
            o_head[j] = (acc * q_scale) as f32;
        }

        rmsnorm_inplace_f32(&mut o_head, &w.o_norm, rms_eps);
        for j in 0..s {
            gated[base + j] = o_head[j] * sigmoid_f32(g2[base + j]);
        }
    }

    st.tokens_seen += 1;
    w.w_o.matvec(&gated, out);
    Ok(())
}
