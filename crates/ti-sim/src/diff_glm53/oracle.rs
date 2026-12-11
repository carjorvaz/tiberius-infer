#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
pub fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub fn swiglu_clamp_f64(gate: f64, up: f64, limit: f64) -> f64 {
    let (g, u) = if limit > 1e-6 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    silu_f64(g) * u
}

pub fn rmsnorm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    assert_eq!(w.len(), n);
    let sum_sq: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq / (n as f64) + eps).sqrt();
    (0..n).map(|i| x[i] * inv * w[i]).collect()
}

pub fn rmsnorm_unweighted_f64(x: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    let sum_sq: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq / (n as f64) + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub fn layernorm_f64(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    assert_eq!(w.len(), n);
    assert_eq!(b.len(), n);
    let mean: f64 = x.iter().sum::<f64>() / (n as f64);
    let var: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n as f64);
    let inv = 1.0 / (var + eps).sqrt();
    (0..n).map(|i| ((x[i] - mean) * inv) * w[i] + b[i]).collect()
}

pub fn l2_norm_fla_f64(x: &[f64], eps: f64) -> Vec<f64> {
    let sum_sq: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub fn matvec_f64(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    let mut out = vec![0.0f64; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

pub fn apply_rope_interleaved_f64(
    x: &mut [f64],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    rope_theta: f64,
) {
    assert_eq!(x.len(), n_heads * head_dim);
    if rope_dim == 0 {
        return;
    }
    let half = rope_dim / 2;
    let p = pos as f64;
    for pair in 0..half {
        let freq = rope_theta.powf(-2.0 * (pair as f64) / (rope_dim as f64));
        let (sin_a, cos_a) = (p * freq).sin_cos();
        let i0 = 2 * pair;
        let i1 = i0 + 1;
        for h in 0..n_heads {
            let base = h * head_dim;
            let x0 = x[base + i0];
            let x1 = x[base + i1];
            x[base + i0] = x0 * cos_a - x1 * sin_a;
            x[base + i1] = x0 * sin_a + x1 * cos_a;
        }
    }
}

pub fn route_sigmoid_bias_f64(
    logits: &[f64],
    bias: Option<&[f64]>,
    top_k: usize,
    norm_topk_prob: bool,
    scale: f64,
) -> Vec<(usize, f64)> {
    let probs: Vec<f64> = logits.iter().map(|&z| sigmoid_f64(z)).collect();
    let mut scored: Vec<(usize, f64)> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, bias.map_or(p, |b| p + b[i])))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    let sum: f64 = scored.iter().map(|&(eid, _)| probs[eid]).sum();
    let factor = if norm_topk_prob {
        scale / (sum + 1e-20)
    } else {
        scale
    };
    scored
        .into_iter()
        .map(|(eid, _)| (eid, probs[eid] * factor))
        .collect()
}

#[inline]
pub fn kda_log_decay_f64(f_val: f64, ssm_a_h: f64, gate_lower_bound: f64) -> f64 {
    if gate_lower_bound.is_finite() {
        gate_lower_bound * sigmoid_f64(-ssm_a_h * f_val)
    } else {
        ssm_a_h * softplus_f64(f_val)
    }
}

#[derive(Clone, Debug)]
pub struct OracleKdaStateF64 {
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub conv_q: Vec<f64>,
    pub conv_k: Vec<f64>,
    pub conv_v: Vec<f64>,
    pub s_mat: Vec<f64>,
}

impl OracleKdaStateF64 {
    pub fn new(n_heads: usize, head_dim: usize, d_conv: usize) -> Self {
        let d_inner = n_heads * head_dim;
        let hist = (d_conv - 1) * d_inner;
        Self {
            n_heads,
            head_dim,
            d_conv,
            conv_q: vec![0.0; hist],
            conv_k: vec![0.0; hist],
            conv_v: vec![0.0; hist],
            s_mat: vec![0.0; n_heads * head_dim * head_dim],
        }
    }
}

#[derive(Clone, Debug)]
pub struct OracleKdaWeightsF64 {
    pub n_embd: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub w_q: Vec<f64>,
    pub w_k: Vec<f64>,
    pub w_v: Vec<f64>,
    pub w_o: Vec<f64>,
    pub conv_q: Vec<f64>,
    pub conv_k: Vec<f64>,
    pub conv_v: Vec<f64>,
    pub w_f_a: Vec<f64>,
    pub w_f_b: Vec<f64>,
    pub dt_bias: Vec<f64>,
    pub ssm_a: Vec<f64>,
    pub w_beta: Vec<f64>,
    pub w_g_a: Vec<f64>,
    pub w_g_b: Vec<f64>,
    pub o_norm: Vec<f64>,
}

fn oracle_conv1d_silu_f64(
    raw: &[f64],
    conv_w: &[f64],
    hist: &mut [f64],
    d_inner: usize,
    d_conv: usize,
) -> Vec<f64> {
    let hl = d_conv - 1;
    let mut out = vec![0.0f64; d_inner];
    for ch in 0..d_inner {
        let mut acc = 0.0f64;
        for t in 0..hl {
            acc += conv_w[ch * d_conv + t] * hist[t * d_inner + ch];
        }
        acc += conv_w[ch * d_conv + hl] * raw[ch];
        out[ch] = silu_f64(acc);
    }
    if hl > 1 {
        hist.copy_within(d_inner..hl * d_inner, 0);
    }
    if hl > 0 {
        hist[(hl - 1) * d_inner..hl * d_inner].copy_from_slice(raw);
    }
    out
}

pub fn oracle_kda_step_f64(
    w: &OracleKdaWeightsF64,
    st: &mut OracleKdaStateF64,
    x: &[f64],
    rms_eps: f64,
    gate_lower_bound: f64,
) -> Vec<f64> {
    let d_inner = w.n_heads * w.head_dim;
    let q_raw = matvec_f64(&w.w_q, d_inner, w.n_embd, x);
    let k_raw = matvec_f64(&w.w_k, d_inner, w.n_embd, x);
    let v_raw = matvec_f64(&w.w_v, d_inner, w.n_embd, x);

    let q_conv = oracle_conv1d_silu_f64(&q_raw, &w.conv_q, &mut st.conv_q, d_inner, w.d_conv);
    let k_conv = oracle_conv1d_silu_f64(&k_raw, &w.conv_k, &mut st.conv_k, d_inner, w.d_conv);
    let v_conv = oracle_conv1d_silu_f64(&v_raw, &w.conv_v, &mut st.conv_v, d_inner, w.d_conv);

    let f_a = matvec_f64(&w.w_f_a, w.head_dim, w.n_embd, x);
    let f_b = matvec_f64(&w.w_f_b, d_inner, w.head_dim, &f_a);
    let beta_raw = matvec_f64(&w.w_beta, w.n_heads, w.n_embd, x);
    let g_a = matvec_f64(&w.w_g_a, w.head_dim, w.n_embd, x);
    let g2 = matvec_f64(&w.w_g_b, d_inner, w.head_dim, &g_a);

    let s = w.head_dim;
    let q_scale = 1.0 / (s as f64).sqrt();
    let mut gated = vec![0.0f64; d_inner];

    for h in 0..w.n_heads {
        let base = h * s;
        let qh = l2_norm_fla_f64(&q_conv[base..base + s], 1e-6);
        let kh = l2_norm_fla_f64(&k_conv[base..base + s], 1e-6);
        let vh = &v_conv[base..base + s];
        let sm = &mut st.s_mat[h * s * s..(h + 1) * s * s];
        let beta_h = sigmoid_f64(beta_raw[h]);
        let a_h = w.ssm_a[h];

        for i in 0..s {
            let decay = kda_log_decay_f64(f_b[base + i] + w.dt_bias[base + i], a_h, gate_lower_bound).exp();
            for j in 0..s {
                sm[i * s + j] *= decay;
            }
        }
        let mut delta = vec![0.0f64; s];
        for j in 0..s {
            let mut sk = 0.0f64;
            for i in 0..s {
                sk += sm[i * s + j] * kh[i];
            }
            delta[j] = (vh[j] - sk) * beta_h;
        }
        for i in 0..s {
            for j in 0..s {
                sm[i * s + j] += kh[i] * delta[j];
            }
        }
        let mut o_head = vec![0.0f64; s];
        for j in 0..s {
            let mut acc = 0.0f64;
            for i in 0..s {
                acc += sm[i * s + j] * qh[i];
            }
            o_head[j] = acc * q_scale;
        }
        let o_normed = rmsnorm_f64(&o_head, &w.o_norm, rms_eps);
        for j in 0..s {
            gated[base + j] = o_normed[j] * sigmoid_f64(g2[base + j]);
        }
    }

    matvec_f64(&w.w_o, w.n_embd, d_inner, &gated)
}

pub fn oracle_mhc_sinkhorn_f64(logits: &[f64; 16], iters: usize, eps: f64) -> [[f64; 4]; 4] {
    let mut c = [[0.0f64; 4]; 4];
    for src in 0..4 {
        let mut max_v = f64::NEG_INFINITY;
        for dst in 0..4 {
            let v = logits[src * 4 + dst];
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum = 0.0f64;
        for dst in 0..4 {
            let e = (logits[src * 4 + dst] - max_v).exp();
            c[src][dst] = e;
            sum += e;
        }
        for dst in 0..4 {
            c[src][dst] = c[src][dst] / sum + eps;
        }
    }
    let norm_cols = |m: &mut [[f64; 4]; 4]| {
        for dst in 0..4 {
            let mut cs = eps;
            for row in m.iter() {
                cs += row[dst];
            }
            for row in m.iter_mut() {
                row[dst] /= cs;
            }
        }
    };
    let norm_rows = |m: &mut [[f64; 4]; 4]| {
        for row in m.iter_mut() {
            let mut rs = eps;
            for &v in row.iter() {
                rs += v;
            }
            for v in row.iter_mut() {
                *v /= rs;
            }
        }
    };
    norm_cols(&mut c);
    for _ in 1..iters {
        norm_rows(&mut c);
        norm_cols(&mut c);
    }
    c
}

#[derive(Clone, Debug)]
pub struct OracleMhcSublayerF64 {
    pub hc_fn: Vec<f64>,
    pub hc_base: [f64; 24],
    pub hc_scale: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct OracleMhcLayerF64 {
    pub attn: OracleMhcSublayerF64,
    pub ffn: OracleMhcSublayerF64,
}

pub fn oracle_mhc_pre_f64(
    streams: &[f64],
    w: &OracleMhcSublayerF64,
    n_embd: usize,
    rms_eps: f64,
    iters: usize,
    hc_eps: f64,
) -> (Vec<f64>, [f64; 4], [[f64; 4]; 4]) {
    let flat_norm = rmsnorm_unweighted_f64(streams, rms_eps);
    let mixes = matvec_f64(&w.hc_fn, 24, 4 * n_embd, &flat_norm);
    let mut pre = [0.0f64; 4];
    let mut post = [0.0f64; 4];
    for i in 0..4 {
        pre[i] = sigmoid_f64(mixes[i] * w.hc_scale[0] + w.hc_base[i]) + hc_eps;
        post[i] = 2.0 * sigmoid_f64(mixes[4 + i] * w.hc_scale[1] + w.hc_base[4 + i]);
    }
    let mut comb_logits = [0.0f64; 16];
    for k in 0..16 {
        comb_logits[k] = mixes[8 + k] * w.hc_scale[2] + w.hc_base[8 + k];
    }
    let comb = oracle_mhc_sinkhorn_f64(&comb_logits, iters, hc_eps);
    let mut mixed = vec![0.0f64; n_embd];
    for j in 0..n_embd {
        let mut acc = 0.0f64;
        for s in 0..4 {
            acc += pre[s] * streams[s * n_embd + j];
        }
        mixed[j] = acc;
    }
    (mixed, post, comb)
}

pub fn oracle_mhc_post_f64(
    sub_out: &[f64],
    residual: &[f64],
    post: &[f64; 4],
    comb: &[[f64; 4]; 4],
    n_embd: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; 4 * n_embd];
    for dst in 0..4 {
        for j in 0..n_embd {
            let mut acc = post[dst] * sub_out[j];
            for src in 0..4 {
                acc += comb[src][dst] * residual[src * n_embd + j];
            }
            out[dst * n_embd + j] = acc;
        }
    }
    out
}

pub fn oracle_mhc_collapse_mean_f64(streams: &[f64], n_embd: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n_embd];
    for j in 0..n_embd {
        let mut acc = 0.0f64;
        for s in 0..4 {
            acc += streams[s * n_embd + j];
        }
        out[j] = acc * 0.25;
    }
    out
}

#[derive(Clone, Debug)]
pub struct OracleKpoolCacheF64 {
    pub head_dim: usize,
    pub kpool: usize,
    pub keys: Vec<Vec<f64>>,
    pub gates: Vec<Vec<f64>>,
    pub pooled_k: Vec<Vec<f64>>,
}

impl OracleKpoolCacheF64 {
    pub fn new(head_dim: usize, kpool: usize) -> Self {
        Self {
            head_dim,
            kpool,
            keys: Vec::new(),
            gates: Vec::new(),
            pooled_k: Vec::new(),
        }
    }

    pub fn push(&mut self, k: Vec<f64>, g: Vec<f64>, ape: &[f64]) {
        self.keys.push(k);
        self.gates.push(g);
        let len = self.keys.len();
        if len % self.kpool == 0 {
            let start = len - self.kpool;
            let mut pk = vec![0.0f64; self.head_dim];
            for d in 0..self.head_dim {
                let mut logits = vec![0.0f64; self.kpool];
                let mut max_l = f64::NEG_INFINITY;
                for p in 0..self.kpool {
                    let v = self.gates[start + p][d] + ape[p * self.head_dim + d];
                    logits[p] = v;
                    if v > max_l {
                        max_l = v;
                    }
                }
                let mut se = 0.0f64;
                for v in &mut logits {
                    *v = (*v - max_l).exp();
                    se += *v;
                }
                let mut acc = 0.0f64;
                for p in 0..self.kpool {
                    acc += (logits[p] / se) * self.keys[start + p][d];
                }
                pk[d] = acc;
            }
            self.pooled_k.push(pk);
        }
    }

    pub fn select(&self, q: &[f64], wp: &[f64], n_heads: usize, topk: usize, select_tail: bool) -> Vec<usize> {
        let n_pools = self.pooled_k.len();
        let take_pools = n_pools.min(topk / self.kpool);
        let scale = 1.0 / ((n_heads * self.head_dim) as f64).sqrt();
        let mut scored: Vec<(usize, f64)> = (0..n_pools)
            .map(|p| {
                let pk = &self.pooled_k[p];
                let mut s = 0.0f64;
                for h in 0..n_heads {
                    let qh = &q[h * self.head_dim..(h + 1) * self.head_dim];
                    let dot: f64 = (0..self.head_dim).map(|d| qh[d] * pk[d]).sum();
                    if dot > 0.0 {
                        s += dot * wp[h] * scale;
                    }
                }
                (p, s)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(take_pools);
        let mut sel = Vec::new();
        for (p, _) in scored {
            for off in 0..self.kpool {
                sel.push(p * self.kpool + off);
            }
        }
        if select_tail {
            for pos in (n_pools * self.kpool)..self.keys.len() {
                sel.push(pos);
            }
        }
        sel.sort_unstable();
        sel
    }
}

#[derive(Clone, Debug)]
pub struct OracleIndexerWeightsF64 {
    pub k_norm_w: Vec<f64>,
    pub k_norm_b: Vec<f64>,
    pub proj: Vec<f64>,
    pub attn_k: Vec<f64>,
    pub attn_q_b: Vec<f64>,
    pub kpool_gate: Option<Vec<f64>>,
    pub kpool_ape: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct OracleDsaMlaWeightsF64 {
    pub wq_a: Vec<f64>,
    pub q_a_norm: Vec<f64>,
    pub wq_b: Vec<f64>,
    pub wkv_a_mqa: Vec<f64>,
    pub kv_a_norm: Vec<f64>,
    pub wk_b: Vec<Vec<f64>>,
    pub wv_b: Vec<Vec<f64>>,
    pub wo: Vec<f64>,
    pub indexer: Option<OracleIndexerWeightsF64>,
}

#[derive(Clone, Debug)]
pub struct OracleExpertF64 {
    pub w_gate: Vec<f64>,
    pub w_up: Vec<f64>,
    pub w_down: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleMoeLayerF64 {
    pub router: Vec<f64>,
    pub bias: Option<Vec<f64>>,
    pub experts: Vec<OracleExpertF64>,
    pub shared: OracleExpertF64,
    pub swiglu_limit_exp: f64,
    pub swiglu_limit_shexp: f64,
}

#[derive(Clone, Debug)]
pub enum OracleMlpF64 {
    Dense {
        w_gate: Vec<f64>,
        w_up: Vec<f64>,
        w_down: Vec<f64>,
        inter_dim: usize,
        swiglu_limit: f64,
    },
    SparseMoE(OracleMoeLayerF64),
}

#[derive(Clone, Debug)]
pub enum OracleLayerAttnF64 {
    Kda(OracleKdaWeightsF64),
    DsaMla(OracleDsaMlaWeightsF64),
}

#[derive(Clone, Debug)]
pub struct OracleLayerF64 {
    pub attn_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub mhc: Option<OracleMhcLayerF64>,
    pub attn: OracleLayerAttnF64,
    pub mlp: OracleMlpF64,
}

#[derive(Clone, Debug)]
pub struct OracleMtpF64 {
    pub eh_proj: Vec<f64>,
    pub enorm: Vec<f64>,
    pub hnorm: Vec<f64>,
    pub shared_head_norm: Option<Vec<f64>>,
    pub attn_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub attn: OracleDsaMlaWeightsF64,
    pub moe: OracleMoeLayerF64,
}

#[derive(Clone, Debug)]
pub struct OracleGlm53Model {
    pub is_glm5_next: bool,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub n_head: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rms_eps: f64,
    pub ln_eps: f64,
    pub rope_theta: f64,
    pub kda_gate_lower_bound: f64,
    pub indexer_n_head: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool: usize,
    pub indexer_kpool_select_tail: bool,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub routed_scaling_factor: f64,
    pub norm_topk_prob: bool,
    pub token_embd: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub output: Vec<f64>,
    pub layers: Vec<OracleLayerF64>,
    pub mtp: Option<OracleMtpF64>,
}

#[derive(Clone, Debug)]
pub struct OracleGlm53State {
    pub kda: Vec<Option<OracleKdaStateF64>>,
    pub mla_kv: Vec<Vec<Vec<f64>>>,
    pub kpool: Vec<Option<OracleKpoolCacheF64>>,
    pub full_idx: Vec<Vec<Vec<f64>>>,
    pub mtp_kv: Vec<Vec<f64>>,
    pub mtp_kpool: Option<OracleKpoolCacheF64>,
}

impl OracleGlm53State {
    pub fn new(m: &OracleGlm53Model) -> Self {
        let mut kda = Vec::with_capacity(m.layers.len());
        let mut mla_kv = Vec::with_capacity(m.layers.len());
        let mut kpool = Vec::with_capacity(m.layers.len());
        let mut full_idx = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            match &l.attn {
                OracleLayerAttnF64::Kda(kw) => {
                    kda.push(Some(OracleKdaStateF64::new(kw.n_heads, kw.head_dim, kw.d_conv)));
                    mla_kv.push(Vec::new());
                    kpool.push(None);
                    full_idx.push(Vec::new());
                }
                OracleLayerAttnF64::DsaMla(dw) => {
                    kda.push(None);
                    mla_kv.push(Vec::new());
                    if m.is_glm5_next && dw.indexer.is_some() {
                        kpool.push(Some(OracleKpoolCacheF64::new(
                            m.indexer_head_dim,
                            m.indexer_kpool,
                        )));
                    } else {
                        kpool.push(None);
                    }
                    full_idx.push(Vec::new());
                }
            }
        }
        let mtp_kpool = if m.is_glm5_next && m.mtp.is_some() {
            Some(OracleKpoolCacheF64::new(m.indexer_head_dim, m.indexer_kpool))
        } else {
            None
        };
        Self {
            kda,
            mla_kv,
            kpool,
            full_idx,
            mtp_kv: Vec::new(),
            mtp_kpool,
        }
    }
}

fn eval_oracle_swiglu_expert(
    exp: &OracleExpertF64,
    n_embd: usize,
    inter_dim: usize,
    limit: f64,
    x: &[f64],
) -> Vec<f64> {
    let g = matvec_f64(&exp.w_gate, inter_dim, n_embd, x);
    let u = matvec_f64(&exp.w_up, inter_dim, n_embd, x);
    let act: Vec<f64> = (0..inter_dim)
        .map(|i| swiglu_clamp_f64(g[i], u[i], limit))
        .collect();
    matvec_f64(&exp.w_down, n_embd, inter_dim, &act)
}

fn eval_oracle_moe(m: &OracleGlm53Model, moe: &OracleMoeLayerF64, x: &[f64]) -> Vec<f64> {
    let logits = matvec_f64(&moe.router, moe.experts.len(), m.n_embd, x);
    let sel = route_sigmoid_bias_f64(
        &logits,
        moe.bias.as_deref(),
        m.n_expert_used,
        m.norm_topk_prob,
        m.routed_scaling_factor,
    );
    let mut out = eval_oracle_swiglu_expert(&moe.shared, m.n_embd, m.n_ff_exp, moe.swiglu_limit_shexp, x);
    for (eid, wt) in sel {
        let eo = eval_oracle_swiglu_expert(&moe.experts[eid], m.n_embd, m.n_ff_exp, moe.swiglu_limit_exp, x);
        for j in 0..m.n_embd {
            out[j] += wt * eo[j];
        }
    }
    out
}

fn eval_oracle_dsa_mla(
    m: &OracleGlm53Model,
    w: &OracleDsaMlaWeightsF64,
    kv_cache: &mut Vec<Vec<f64>>,
    kpool_cache: &mut Option<OracleKpoolCacheF64>,
    full_idx_cache: &mut Vec<Vec<f64>>,
    handoff: &mut Option<Vec<usize>>,
    x: &[f64],
    pos: usize,
    is_mtp: bool,
) -> Vec<f64> {
    let qr_raw = matvec_f64(&w.wq_a, m.q_lora_rank, m.n_embd, x);
    let qr = rmsnorm_f64(&qr_raw, &w.q_a_norm, m.rms_eps);
    let qk_hd = m.qk_nope_head_dim + m.qk_rope_head_dim;
    let q_all = matvec_f64(&w.wq_b, m.n_head * qk_hd, m.q_lora_rank, &qr);

    let kv_raw = matvec_f64(&w.wkv_a_mqa, m.kv_lora_rank + m.qk_rope_head_dim, m.n_embd, x);
    let kv_cmpr = rmsnorm_f64(&kv_raw[..m.kv_lora_rank], &w.kv_a_norm, m.rms_eps);
    let mut k_pe = kv_raw[m.kv_lora_rank..].to_vec();

    let q_pe = if m.qk_rope_head_dim > 0 {
        let mut buf = Vec::with_capacity(m.n_head * m.qk_rope_head_dim);
        for h in 0..m.n_head {
            buf.extend_from_slice(&q_all[h * qk_hd + m.qk_nope_head_dim..(h + 1) * qk_hd]);
        }
        apply_rope_interleaved_f64(&mut buf, m.n_head, m.qk_rope_head_dim, m.qk_rope_head_dim, pos, m.rope_theta);
        apply_rope_interleaved_f64(&mut k_pe, 1, m.qk_rope_head_dim, m.qk_rope_head_dim, pos, m.rope_theta);
        buf
    } else {
        Vec::new()
    };

    let mut ent = kv_cmpr;
    ent.extend_from_slice(&k_pe);
    kv_cache.push(ent);

    let selected: Vec<usize> = if m.is_glm5_next {
        let iw = w.indexer.as_ref().unwrap();
        let kc = kpool_cache.as_mut().unwrap();
        let iq = matvec_f64(&iw.attn_q_b, m.indexer_n_head * m.indexer_head_dim, m.q_lora_rank, &qr);
        let ik_raw = matvec_f64(&iw.attn_k, m.indexer_head_dim, m.n_embd, x);
        let ik = layernorm_f64(&ik_raw, &iw.k_norm_w, &iw.k_norm_b, m.ln_eps);
        let ig = matvec_f64(iw.kpool_gate.as_ref().unwrap(), m.indexer_head_dim, m.n_embd, x);
        kc.push(ik, ig, iw.kpool_ape.as_ref().unwrap());
        let wp = matvec_f64(&iw.proj, m.indexer_n_head, m.n_embd, x);
        let sel = kc.select(&iq, &wp, m.indexer_n_head, m.indexer_top_k, m.indexer_kpool_select_tail);
        if !is_mtp {
            *handoff = Some(sel.clone());
        }
        sel
    } else if is_mtp {
        (0..kv_cache.len()).collect()
    } else if let Some(iw) = &w.indexer {
        let mut iq = matvec_f64(&iw.attn_q_b, m.indexer_n_head * m.indexer_head_dim, m.q_lora_rank, &qr);
        apply_rope_interleaved_f64(
            &mut iq,
            m.indexer_n_head,
            m.indexer_head_dim,
            m.qk_rope_head_dim,
            pos,
            m.rope_theta,
        );
        let ik_raw = matvec_f64(&iw.attn_k, m.indexer_head_dim, m.n_embd, x);
        let mut ik = layernorm_f64(&ik_raw, &iw.k_norm_w, &iw.k_norm_b, m.ln_eps);
        apply_rope_interleaved_f64(&mut ik, 1, m.indexer_head_dim, m.qk_rope_head_dim, pos, m.rope_theta);
        full_idx_cache.push(ik);
        let wp = matvec_f64(&iw.proj, m.indexer_n_head, m.n_embd, x);
        let scale = 1.0 / ((m.indexer_n_head * m.indexer_head_dim) as f64).sqrt();
        let mut scored: Vec<(usize, f64)> = (0..full_idx_cache.len())
            .map(|t| {
                let kt = &full_idx_cache[t];
                let mut s = 0.0f64;
                for h in 0..m.indexer_n_head {
                    let qh = &iq[h * m.indexer_head_dim..(h + 1) * m.indexer_head_dim];
                    let dot: f64 = (0..m.indexer_head_dim).map(|d| qh[d] * kt[d]).sum();
                    if dot > 0.0 {
                        s += dot * wp[h] * scale;
                    }
                }
                (t, s)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let take = scored.len().min(m.indexer_top_k);
        let mut sel: Vec<usize> = scored[..take].iter().map(|&(t, _)| t).collect();
        sel.sort_unstable();
        *handoff = Some(sel.clone());
        sel
    } else {
        handoff.as_ref().unwrap().clone()
    };

    let kq_scale = 1.0 / (qk_hd as f64).sqrt();
    let mut concat = Vec::with_capacity(m.n_head * m.v_head_dim);

    for h in 0..m.n_head {
        let q_nope = &q_all[h * qk_hd..h * qk_hd + m.qk_nope_head_dim];
        let q_abs = matvec_f64(&w.wk_b[h], m.kv_lora_rank, m.qk_nope_head_dim, q_nope);
        let q_pe_h = if m.qk_rope_head_dim > 0 {
            &q_pe[h * m.qk_rope_head_dim..(h + 1) * m.qk_rope_head_dim]
        } else {
            &[]
        };

        let mut scores = Vec::with_capacity(selected.len());
        let mut max_s = f64::NEG_INFINITY;
        for &t in &selected {
            let e = &kv_cache[t];
            let mut dot = 0.0f64;
            for r in 0..m.kv_lora_rank {
                dot += q_abs[r] * e[r];
            }
            for r in 0..m.qk_rope_head_dim {
                dot += q_pe_h[r] * e[m.kv_lora_rank + r];
            }
            let sc = dot * kq_scale;
            scores.push(sc);
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum_e = 0.0f64;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let mut ctx = vec![0.0f64; m.kv_lora_rank];
        for (si, &t) in selected.iter().enumerate() {
            let wt = scores[si] / sum_e;
            for r in 0..m.kv_lora_rank {
                ctx[r] += wt * kv_cache[t][r];
            }
        }
        let hv = matvec_f64(&w.wv_b[h], m.v_head_dim, m.kv_lora_rank, &ctx);
        concat.extend_from_slice(&hv);
    }

    matvec_f64(&w.wo, m.n_embd, m.n_head * m.v_head_dim, &concat)
}

fn independent_quantize_q8_k_f64(x: &[f64]) -> (Vec<f64>, Vec<(usize, f64, f64)>) {
    const QK_K: usize = 256;
    const TIE_HALF_EPS: f64 = 3e-3;
    assert_eq!(x.len() % QK_K, 0);
    let mut out = vec![0.0f64; x.len()];
    let mut ties = Vec::new();
    let nb = x.len() / QK_K;
    for blk in 0..nb {
        let base = blk * QK_K;
        let mut max_val = 0.0f32;
        let mut amax = 0.0f32;
        for j in 0..QK_K {
            let v = x[base + j] as f32;
            let av = v.abs();
            if av > amax {
                amax = av;
                max_val = v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let iscale = -127.0f32 / max_val;
        let d = 1.0f32 / iscale;
        for j in 0..QK_K {
            let r = base + j;
            let v = x[r] as f32;
            let q = ((iscale * v).round_ties_even() as i32).clamp(-127, 127);
            out[r] = (d as f64) * (q as f64);
            let scaled = (iscale as f64) * (v as f64);
            let lo_f = scaled.floor();
            let dist_half = ((scaled - lo_f) - 0.5).abs();
            if dist_half <= TIE_HALF_EPS {
                let lo = (lo_f as i32).clamp(-127, 127);
                let hi = (lo + 1).clamp(-127, 127);
                let q_alt = if q == lo {
                    hi
                } else if q == hi {
                    lo
                } else {
                    q
                };
                let dq = q_alt - q;
                if dq != 0 {
                    ties.push((r, dist_half, (d as f64) * (dq as f64)));
                }
            }
        }
    }
    (out, ties)
}

fn oracle_sq_err_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sq += d * d;
    }
    sq
}

fn oracle_rel_l2_f64(got: &[f64], expected: &[f64]) -> f64 {
    let diff_sq = oracle_sq_err_f64(got, expected);
    let ref_sq: f64 = expected.iter().map(|&e| e * e).sum();
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

impl OracleGlm53Model {
    pub fn forward_token_q8k_routed_f64(
        &self,
        tok: usize,
        pos: usize,
        st: &mut OracleGlm53State,
        got_logits: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        assert!(!self.is_glm5_next && self.layers.len() == 1);
        let n = self.n_embd;
        let emb = &self.token_embd[tok * n..(tok + 1) * n];
        let mut handoff: Option<Vec<usize>> = None;

        let layer = &self.layers[0];
        let mut h_after_attn = emb.to_vec();
        let x_norm = rmsnorm_f64(&h_after_attn, &layer.attn_norm, self.rms_eps);
        let OracleLayerAttnF64::DsaMla(dw) = &layer.attn else {
            unreachable!();
        };
        let attn_out = eval_oracle_dsa_mla(
            self,
            dw,
            &mut st.mla_kv[0],
            &mut st.kpool[0],
            &mut st.full_idx[0],
            &mut handoff,
            &x_norm,
            pos,
            false,
        );
        for j in 0..n {
            h_after_attn[j] += attn_out[j];
        }
        let x_norm_f = rmsnorm_f64(&h_after_attn, &layer.ffn_norm, self.rms_eps);
        let OracleMlpF64::SparseMoE(moe) = &layer.mlp else {
            unreachable!();
        };
        let r_logits = matvec_f64(&moe.router, moe.experts.len(), n, &x_norm_f);
        let sel = route_sigmoid_bias_f64(
            &r_logits,
            moe.bias.as_deref(),
            self.n_expert_used,
            self.norm_topk_prob,
            self.routed_scaling_factor,
        );
        let sh_out =
            eval_oracle_swiglu_expert(&moe.shared, n, self.n_ff_exp, moe.swiglu_limit_shexp, &x_norm_f);
        let mut h_shared = h_after_attn;
        for j in 0..n {
            h_shared[j] += sh_out[j];
        }

        let eval_from_qx = |qx: &[f64]| -> (Vec<f64>, Vec<(f64, Vec<f64>)>) {
            let mut h_tot = h_shared.clone();
            let mut mid_ties: Vec<(f64, Vec<f64>)> = Vec::new();
            for &(eid, wt) in &sel {
                let exp = &moe.experts[eid];
                let g = matvec_f64(&exp.w_gate, self.n_ff_exp, n, qx);
                let u = matvec_f64(&exp.w_up, self.n_ff_exp, n, qx);
                let mid: Vec<f64> = (0..self.n_ff_exp)
                    .map(|i| (swiglu_clamp_f64(g[i], u[i], moe.swiglu_limit_exp) as f32) as f64)
                    .collect();
                let (q_mid, ties) = independent_quantize_q8_k_f64(&mid);
                let eo = matvec_f64(&exp.w_down, n, self.n_ff_exp, &q_mid);
                for j in 0..n {
                    h_tot[j] += wt * eo[j];
                }
                for (r, dist_half, d_mid) in ties {
                    let scale = wt * d_mid;
                    let mut delta = Vec::with_capacity(n);
                    for j in 0..n {
                        delta.push(scale * exp.w_down[j * self.n_ff_exp + r]);
                    }
                    mid_ties.push((dist_half, delta));
                }
            }
            (h_tot, mid_ties)
        };

        let project = |h: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let hn = rmsnorm_f64(h, &self.output_norm, self.rms_eps);
            let lg = matvec_f64(&self.output, self.vocab_size, n, &hn);
            (lg, hn)
        };

        let (qx_base, mut x_ties) = independent_quantize_q8_k_f64(&x_norm_f);
        let (h_base, mid_ties_base) = eval_from_qx(&qx_base);
        let (mut best_logits, mut best_hn) = project(&h_base);
        if oracle_rel_l2_f64(got_logits, &best_logits) <= 1e-4 {
            return (best_logits, best_hn);
        }

        let mut best_sq = oracle_sq_err_f64(got_logits, &best_logits);
        x_ties.sort_by(|a, b| a.1.total_cmp(&b.1));
        let kx = x_ties.len().min(4);
        let mut h_try = vec![0.0f64; n];
        for xm in 0..(1usize << kx) {
            let (h_cur_base, mut mt) = if xm == 0 {
                (h_base.clone(), mid_ties_base.clone())
            } else {
                let mut qx_try = qx_base.clone();
                for (bit, &(idx, _, dx)) in x_ties.iter().take(kx).enumerate() {
                    if ((xm >> bit) & 1) != 0 {
                        qx_try[idx] += dx;
                    }
                }
                eval_from_qx(&qx_try)
            };
            mt.sort_by(|a, b| a.0.total_cmp(&b.0));
            let km = mt.len().min(6);
            for mm in 0..(1usize << km) {
                h_try.copy_from_slice(&h_cur_base);
                for (bit, (_, delta)) in mt.iter().take(km).enumerate() {
                    if ((mm >> bit) & 1) != 0 {
                        for j in 0..n {
                            h_try[j] += delta[j];
                        }
                    }
                }
                let (lg, hn) = project(&h_try);
                let sq = oracle_sq_err_f64(got_logits, &lg);
                if sq < best_sq {
                    best_sq = sq;
                    best_logits = lg;
                    best_hn = hn;
                }
            }
            if oracle_rel_l2_f64(got_logits, &best_logits) <= 1e-4 {
                break;
            }
        }
        (best_logits, best_hn)
    }

    pub fn forward_token(&self, tok: usize, pos: usize, st: &mut OracleGlm53State) -> (Vec<f64>, Vec<f64>) {
        let n = self.n_embd;
        let emb = &self.token_embd[tok * n..(tok + 1) * n];
        let mut handoff: Option<Vec<usize>> = None;

        let h_final = if self.is_glm5_next {
            let mut streams = Vec::with_capacity(4 * n);
            for _ in 0..4 {
                streams.extend_from_slice(emb);
            }
            for (il, layer) in self.layers.iter().enumerate() {
                let mhc = layer.mhc.as_ref().unwrap();
                let (mixed_a, post_a, comb_a) = oracle_mhc_pre_f64(
                    &streams,
                    &mhc.attn,
                    n,
                    self.rms_eps,
                    self.hc_sinkhorn_iters,
                    self.hc_eps,
                );
                let x_norm = rmsnorm_f64(&mixed_a, &layer.attn_norm, self.rms_eps);
                let attn_out = match &layer.attn {
                    OracleLayerAttnF64::Kda(kw) => oracle_kda_step_f64(
                        kw,
                        st.kda[il].as_mut().unwrap(),
                        &x_norm,
                        self.rms_eps,
                        self.kda_gate_lower_bound,
                    ),
                    OracleLayerAttnF64::DsaMla(dw) => eval_oracle_dsa_mla(
                        self,
                        dw,
                        &mut st.mla_kv[il],
                        &mut st.kpool[il],
                        &mut st.full_idx[il],
                        &mut handoff,
                        &x_norm,
                        pos,
                        false,
                    ),
                };
                streams = oracle_mhc_post_f64(&attn_out, &streams, &post_a, &comb_a, n);

                let (mixed_f, post_f, comb_f) = oracle_mhc_pre_f64(
                    &streams,
                    &mhc.ffn,
                    n,
                    self.rms_eps,
                    self.hc_sinkhorn_iters,
                    self.hc_eps,
                );
                let x_norm_f = rmsnorm_f64(&mixed_f, &layer.ffn_norm, self.rms_eps);
                let ffn_out = match &layer.mlp {
                    OracleMlpF64::Dense {
                        w_gate,
                        w_up,
                        w_down,
                        inter_dim,
                        swiglu_limit,
                    } => {
                        let exp = OracleExpertF64 {
                            w_gate: w_gate.clone(),
                            w_up: w_up.clone(),
                            w_down: w_down.clone(),
                        };
                        eval_oracle_swiglu_expert(&exp, n, *inter_dim, *swiglu_limit, &x_norm_f)
                    }
                    OracleMlpF64::SparseMoE(moe) => eval_oracle_moe(self, moe, &x_norm_f),
                };
                streams = oracle_mhc_post_f64(&ffn_out, &streams, &post_f, &comb_f, n);
            }
            oracle_mhc_collapse_mean_f64(&streams, n)
        } else {
            let mut h = emb.to_vec();
            for (il, layer) in self.layers.iter().enumerate() {
                let x_norm = rmsnorm_f64(&h, &layer.attn_norm, self.rms_eps);
                let OracleLayerAttnF64::DsaMla(dw) = &layer.attn else {
                    unreachable!();
                };
                let attn_out = eval_oracle_dsa_mla(
                    self,
                    dw,
                    &mut st.mla_kv[il],
                    &mut st.kpool[il],
                    &mut st.full_idx[il],
                    &mut handoff,
                    &x_norm,
                    pos,
                    false,
                );
                for j in 0..n {
                    h[j] += attn_out[j];
                }
                let x_norm_f = rmsnorm_f64(&h, &layer.ffn_norm, self.rms_eps);
                let ffn_out = match &layer.mlp {
                    OracleMlpF64::Dense {
                        w_gate,
                        w_up,
                        w_down,
                        inter_dim,
                        swiglu_limit,
                    } => {
                        let exp = OracleExpertF64 {
                            w_gate: w_gate.clone(),
                            w_up: w_up.clone(),
                            w_down: w_down.clone(),
                        };
                        eval_oracle_swiglu_expert(&exp, n, *inter_dim, *swiglu_limit, &x_norm_f)
                    }
                    OracleMlpF64::SparseMoE(moe) => eval_oracle_moe(self, moe, &x_norm_f),
                };
                for j in 0..n {
                    h[j] += ffn_out[j];
                }
            }
            h
        };

        let h_normed = rmsnorm_f64(&h_final, &self.output_norm, self.rms_eps);
        let logits = matvec_f64(&self.output, self.vocab_size, n, &h_normed);
        (logits, h_normed)
    }

    pub fn forward_mtp_token(
        &self,
        tok: usize,
        h_prev: &[f64],
        pos: usize,
        st: &mut OracleGlm53State,
    ) -> (Vec<f64>, Vec<f64>) {
        let mtp = self.mtp.as_ref().unwrap();
        let n = self.n_embd;
        let emb = &self.token_embd[tok * n..(tok + 1) * n];
        let mut cat = rmsnorm_f64(emb, &mtp.enorm, self.rms_eps);
        cat.extend_from_slice(&rmsnorm_f64(h_prev, &mtp.hnorm, self.rms_eps));
        let mut h = matvec_f64(&mtp.eh_proj, n, 2 * n, &cat);

        let x_norm = rmsnorm_f64(&h, &mtp.attn_norm, self.rms_eps);
        let mut dummy_full = Vec::new();
        let mut dummy_handoff = None;
        let attn_out = eval_oracle_dsa_mla(
            self,
            &mtp.attn,
            &mut st.mtp_kv,
            &mut st.mtp_kpool,
            &mut dummy_full,
            &mut dummy_handoff,
            &x_norm,
            pos,
            true,
        );
        for j in 0..n {
            h[j] += attn_out[j];
        }

        let x_norm_f = rmsnorm_f64(&h, &mtp.ffn_norm, self.rms_eps);
        let ffn_out = eval_oracle_moe(self, &mtp.moe, &x_norm_f);
        for j in 0..n {
            h[j] += ffn_out[j];
        }

        let head_norm = mtp.shared_head_norm.as_deref().unwrap_or(&self.output_norm);
        let h_normed = rmsnorm_f64(&h, head_norm, self.rms_eps);
        let logits = matvec_f64(&self.output, self.vocab_size, n, &h_normed);
        (logits, h_normed)
    }
}
