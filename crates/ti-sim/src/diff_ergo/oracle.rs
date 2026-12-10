pub fn rmsnorm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    assert_eq!(w.len(), n);
    let mut sum_sq = 0.0f64;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0f64 / ((sum_sq / (n as f64)) + eps).sqrt();
    (0..n).map(|i| x[i] * inv * w[i]).collect()
}

pub fn gated_residual_f64(h: &mut [f64], post_x: &[f64], gate_s: &[f64]) {
    let n = h.len();
    assert_eq!(post_x.len(), n);
    assert_eq!(gate_s.len(), n);
    for i in 0..n {
        let sig = 1.0f64 / (1.0f64 + (-gate_s[i]).exp());
        let keep = (1.0f64 - sig * sig).max(0.0f64).sqrt();
        h[i] = sig * post_x[i] + keep * h[i];
    }
}

pub fn qk_norm_heads_f64(x: &mut [f64], w: &[f64], n_heads: usize, head_dim: usize, eps: f64) {
    for h in 0..n_heads {
        let sl = &x[h * head_dim..(h + 1) * head_dim];
        let normed = rmsnorm_f64(sl, w, eps);
        x[h * head_dim..(h + 1) * head_dim].copy_from_slice(&normed);
    }
}

pub fn rope_heads_f64(x: &mut [f64], n_heads: usize, head_dim: usize, pos: usize, theta: f64) {
    let half = head_dim / 2;
    let p = pos as f64;
    for pair in 0..half {
        let freq = theta.powf(-2.0 * (pair as f64) / (head_dim as f64));
        let (s, c) = (p * freq).sin_cos();
        for h in 0..n_heads {
            let base = h * head_dim;
            let x0 = x[base + pair];
            let x1 = x[base + pair + half];
            x[base + pair] = x0 * c - x1 * s;
            x[base + pair + half] = x0 * s + x1 * c;
        }
    }
}

pub fn matvec_f64(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    let mut out = vec![0.0f64; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0f64;
        for c in 0..cols {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
    out
}

pub fn relu2_vec_f64(x: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&v| if v > 0.0 { v * v } else { 0.0 })
        .collect()
}

pub fn route_sigmoid_bias_f64(
    logits: &[f64],
    bias: Option<&[f64]>,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
) -> Vec<(usize, f64)> {
    let n = logits.len();
    let mut scored: Vec<(usize, f64, f64)> = (0..n)
        .map(|e| {
            let sig = 1.0f64 / (1.0f64 + (-logits[e]).exp());
            let sel = sig + bias.map_or(0.0, |b| b[e]);
            (e, sel, sig)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    let sum_sig: f64 = scored.iter().map(|&(_, _, s)| s).sum();
    let denom = if norm_topk_prob { sum_sig + 1e-20 } else { 1.0 };
    let scale = routed_scaling_factor / denom;
    scored
        .into_iter()
        .map(|(eid, _, sig)| (eid, sig * scale))
        .collect()
}

pub fn markov_bias_f64(
    w1: &[f64],
    w2: &[f64],
    vocab_size: usize,
    rank: usize,
    alpha: f64,
    prev_token: usize,
    base_logits: &[f64],
) -> (Vec<f64>, usize, f64) {
    let w1_row = &w1[prev_token * rank..(prev_token + 1) * rank];
    let mut out = vec![0.0f64; vocab_size];
    let mut best_id = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for v in 0..vocab_size {
        let w2_row = &w2[v * rank..(v + 1) * rank];
        let mut dot = 0.0f64;
        for r in 0..rank {
            dot += w1_row[r] * w2_row[r];
        }
        let val = base_logits[v] + alpha * dot;
        out[v] = val;
        if val > best_val {
            best_val = val;
            best_id = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &l in &out {
        sum_exp += (l - best_val).exp();
    }
    let conf = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    (out, best_id, conf)
}

pub struct OracleExpertF64 {
    pub w_up: Vec<f64>,
    pub w_down: Vec<f64>,
    pub post_norm: Option<Vec<f64>>,
}

pub enum OracleMlpF64 {
    Dense {
        w_up: Vec<f64>,
        w_down: Vec<f64>,
        inter_dim: usize,
    },
    SparseMoE {
        router_w: Vec<f64>,
        router_b: Option<Vec<f64>>,
        experts: Vec<OracleExpertF64>,
        shared: OracleExpertF64,
        n_ff_exp: usize,
        n_ff_shexp: usize,
        top_k: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f64,
    },
}

pub struct OracleLayerF64 {
    pub is_swa: bool,
    pub attn_norm: Vec<f64>,
    pub attn_post_norm: Vec<f64>,
    pub attn_res_gate: Vec<f64>,
    pub attn_q: Vec<f64>,
    pub attn_k: Vec<f64>,
    pub attn_v: Vec<f64>,
    pub attn_output: Vec<f64>,
    pub attn_q_norm: Vec<f64>,
    pub attn_k_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub ffn_post_norm: Vec<f64>,
    pub ffn_res_gate: Vec<f64>,
    pub mlp: OracleMlpF64,
}

pub struct OracleErgoModel {
    pub n_embd: usize,
    pub vocab_size: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub token_embd: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub output: Vec<f64>,
    pub layers: Vec<OracleLayerF64>,
}

pub struct OracleErgoKvCache {
    pub k: Vec<Vec<Vec<f64>>>,
    pub v: Vec<Vec<Vec<f64>>>,
}

impl OracleErgoKvCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
        }
    }
}

impl OracleErgoModel {
    pub fn forward_token(
        &self,
        token_id: usize,
        pos: usize,
        kv: &mut OracleErgoKvCache,
    ) -> Vec<f64> {
        let d = self.n_embd;
        let q_dim = self.n_head * self.head_dim;
        let kv_dim = self.n_head_kv * self.head_dim;
        let g = self.n_head / self.n_head_kv;
        let scale = 1.0f64 / (self.head_dim as f64).sqrt();

        let mut h = self.token_embd[token_id * d..(token_id + 1) * d].to_vec();

        for (il, layer) in self.layers.iter().enumerate() {
            let x_norm = rmsnorm_f64(&h, &layer.attn_norm, self.rms_eps);
            let mut q = matvec_f64(&layer.attn_q, q_dim, d, &x_norm);
            let mut k = matvec_f64(&layer.attn_k, kv_dim, d, &x_norm);
            let v = matvec_f64(&layer.attn_v, kv_dim, d, &x_norm);

            qk_norm_heads_f64(&mut q, &layer.attn_q_norm, self.n_head, self.head_dim, self.rms_eps);
            qk_norm_heads_f64(&mut k, &layer.attn_k_norm, self.n_head_kv, self.head_dim, self.rms_eps);

            if layer.is_swa {
                rope_heads_f64(&mut q, self.n_head, self.head_dim, pos, self.rope_theta);
                rope_heads_f64(&mut k, self.n_head_kv, self.head_dim, pos, self.rope_theta);
            }

            kv.k[il].push(k);
            kv.v[il].push(v);

            let start_t = if layer.is_swa {
                pos.saturating_sub(self.sliding_window - 1)
            } else {
                0
            };

            let mut attn_ctx = vec![0.0f64; q_dim];
            for qh in 0..self.n_head {
                let kvh = qh / g;
                let q_sl = &q[qh * self.head_dim..(qh + 1) * self.head_dim];
                let mut scores = Vec::with_capacity(pos - start_t + 1);
                let mut max_s = f64::NEG_INFINITY;
                for t in start_t..=pos {
                    let k_sl = &kv.k[il][t][kvh * self.head_dim..(kvh + 1) * self.head_dim];
                    let mut dot = 0.0f64;
                    for j in 0..self.head_dim {
                        dot += q_sl[j] * k_sl[j];
                    }
                    let sc = dot * scale;
                    scores.push(sc);
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                for (si, t) in (start_t..=pos).enumerate() {
                    let w = scores[si] / denom;
                    let v_sl = &kv.v[il][t][kvh * self.head_dim..(kvh + 1) * self.head_dim];
                    for j in 0..self.head_dim {
                        attn_ctx[qh * self.head_dim + j] += w * v_sl[j];
                    }
                }
            }

            let attn_proj = matvec_f64(&layer.attn_output, d, q_dim, &attn_ctx);
            let attn_post = rmsnorm_f64(&attn_proj, &layer.attn_post_norm, self.rms_eps);
            gated_residual_f64(&mut h, &attn_post, &layer.attn_res_gate);

            let ffn_in = rmsnorm_f64(&h, &layer.ffn_norm, self.rms_eps);
            let ffn_raw = match &layer.mlp {
                OracleMlpF64::Dense {
                    w_up,
                    w_down,
                    inter_dim,
                } => {
                    let up = matvec_f64(w_up, *inter_dim, d, &ffn_in);
                    let act = relu2_vec_f64(&up);
                    matvec_f64(w_down, d, *inter_dim, &act)
                }
                OracleMlpF64::SparseMoE {
                    router_w,
                    router_b,
                    experts,
                    shared,
                    n_ff_exp,
                    n_ff_shexp,
                    top_k,
                    norm_topk_prob,
                    routed_scaling_factor,
                } => {
                    let logits = matvec_f64(router_w, experts.len(), d, &ffn_in);
                    let picked = route_sigmoid_bias_f64(
                        &logits,
                        router_b.as_deref(),
                        *top_k,
                        *norm_topk_prob,
                        *routed_scaling_factor,
                    );
                    let sh_up = matvec_f64(&shared.w_up, *n_ff_shexp, d, &ffn_in);
                    let sh_act = relu2_vec_f64(&sh_up);
                    let mut sh_out = matvec_f64(&shared.w_down, d, *n_ff_shexp, &sh_act);
                    if let Some(nw) = &shared.post_norm {
                        sh_out = rmsnorm_f64(&sh_out, nw, self.rms_eps);
                    }
                    let mut acc = sh_out;
                    for (eid, wt) in picked {
                        let exp = &experts[eid];
                        let up = matvec_f64(&exp.w_up, *n_ff_exp, d, &ffn_in);
                        let act = relu2_vec_f64(&up);
                        let mut eo = matvec_f64(&exp.w_down, d, *n_ff_exp, &act);
                        if let Some(nw) = &exp.post_norm {
                            eo = rmsnorm_f64(&eo, nw, self.rms_eps);
                        }
                        for j in 0..d {
                            acc[j] += wt * eo[j];
                        }
                    }
                    acc
                }
            };
            let ffn_post = rmsnorm_f64(&ffn_raw, &layer.ffn_post_norm, self.rms_eps);
            gated_residual_f64(&mut h, &ffn_post, &layer.ffn_res_gate);
        }

        let final_norm = rmsnorm_f64(&h, &self.output_norm, self.rms_eps);
        matvec_f64(&self.output, self.vocab_size, d, &final_norm)
    }
}
