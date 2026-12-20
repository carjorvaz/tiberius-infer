pub fn rmsnorm_nogamma_f64(x: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    let mut sq = 0.0f64;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0f64 / ((sq / (n as f64)) + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub fn rmsnorm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    assert_eq!(w.len(), n);
    let mut sq = 0.0f64;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0f64 / ((sq / (n as f64)) + eps).sqrt();
    (0..n).map(|i| x[i] * inv * w[i]).collect()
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

pub fn l2_clip_heads_f64(
    x: &mut [f64],
    scale: Option<&[f64]>,
    n_heads: usize,
    head_dim: usize,
    threshold: f64,
) {
    for h in 0..n_heads {
        let base = h * head_dim;
        if let Some(sc) = scale {
            for d in 0..head_dim {
                x[base + d] *= sc[base + d];
            }
        }
        let mut sq = 0.0f64;
        for d in 0..head_dim {
            sq += x[base + d] * x[base + d];
        }
        let norm = sq.sqrt();
        if norm > threshold && norm > 0.0 {
            let f = threshold / norm;
            for d in 0..head_dim {
                x[base + d] *= f;
            }
        }
    }
}

pub fn log_pos_scale_f64(pos: usize, floor: usize, alpha: f64) -> f64 {
    let ratio = (((pos as f64) + 1.0) / (floor as f64)).max(1.0);
    1.0 + alpha * ratio.ln()
}

pub fn situ_f64(gate: f64, up: f64, beta: f64, linear_beta: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-gate).exp());
    let act = beta * (gate / beta).tanh() * sig;
    let u = if linear_beta > 0.0 {
        linear_beta * (up / linear_beta).tanh()
    } else {
        up
    };
    act * u
}

pub fn attn_res_mix_f64(
    blocks: &[Vec<f64>],
    cur: &[f64],
    queries: &[f64],
    n_queries: usize,
    eps: f64,
) -> Vec<Vec<f64>> {
    let h = cur.len();
    let mut states = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().rev() {
        states.push(rmsnorm_nogamma_f64(b, eps));
    }
    states.push(rmsnorm_nogamma_f64(cur, eps));

    let scale = 1.0 / (h as f64).sqrt();
    let mut out = Vec::with_capacity(n_queries);
    for qi in 0..n_queries {
        let q = &queries[qi * h..(qi + 1) * h];
        let mut sc = vec![0.0f64; states.len()];
        let mut max_s = f64::NEG_INFINITY;
        for (si, st) in states.iter().enumerate() {
            let mut dot = 0.0f64;
            for j in 0..h {
                dot += st[j] * q[j];
            }
            sc[si] = dot * scale;
            if sc[si] > max_s {
                max_s = sc[si];
            }
        }
        let mut sum = 0.0f64;
        for v in &mut sc {
            *v = (*v - max_s).exp();
            sum += *v;
        }
        let mut mixed = vec![0.0f64; h];
        for j in 0..h {
            let mut acc = 0.0f64;
            for si in 0..states.len() {
                acc += (sc[si] / sum) * states[si][j];
            }
            mixed[j] = acc;
        }
        out.push(mixed);
    }
    out
}

pub fn loop_control_f64(
    cur: &[f64],
    msg: &[f64],
    ctrl_down: &[f64],
    ctrl_gain: &[f64],
    ctrl_forget: &[f64],
    n_embd: usize,
    gate_rank: usize,
    eps: f64,
) -> Vec<f64> {
    let mut gate_in = rmsnorm_nogamma_f64(cur, eps);
    gate_in.extend_from_slice(&rmsnorm_nogamma_f64(msg, eps));
    let z = matvec_f64(ctrl_down, gate_rank, 2 * n_embd, &gate_in);
    let g_raw = matvec_f64(ctrl_gain, n_embd, gate_rank, &z);
    let f_raw = matvec_f64(ctrl_forget, n_embd, gate_rank, &z);
    (0..n_embd)
        .map(|i| (1.0 - f_raw[i].tanh()) * cur[i] + g_raw[i].tanh() * msg[i])
        .collect()
}

pub fn route_sigmoid_bias_f64(
    logits: &[f64],
    bias: Option<&[f64]>,
    top_k: usize,
    route_scale: f64,
    norm_eps: f64,
) -> Vec<(usize, f64)> {
    let probs: Vec<f64> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    let mut scored: Vec<(usize, f64)> = probs
        .iter()
        .enumerate()
        .map(|(e, &p)| (e, p + bias.map_or(0.0, |b| b[e])))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    let sum: f64 = scored.iter().map(|&(e, _)| probs[e]).sum::<f64>() + norm_eps;
    scored
        .into_iter()
        .map(|(e, _)| (e, (probs[e] / sum) * route_scale))
        .collect()
}

#[derive(Clone, Debug)]
pub struct OracleSConvBankF64 {
    pub k: usize,
    pub channels: usize,
    pub slots: Vec<Vec<f64>>,
}

impl OracleSConvBankF64 {
    pub fn new(n_slots: usize, k: usize, channels: usize) -> Self {
        Self {
            k,
            channels,
            slots: vec![vec![0.0f64; (k - 1) * channels]; n_slots],
        }
    }

    pub fn step_slice(
        &mut self,
        slot: usize,
        offset: usize,
        cur: &[f64],
        static_w: &[f64],
        dyn_taps: Option<(&[f64], usize)>,
    ) -> Vec<f64> {
        let n_ch = cur.len();
        let k = self.k;
        let past_len = k - 1;
        let has_dyn = dyn_taps.is_some();
        let denom = (((if has_dyn { 2 } else { 1 }) * k + 1) as f64).sqrt();
        let head_dim = dyn_taps.map_or(0, |(_, nh)| n_ch / nh);
        let hist = &mut self.slots[slot];
        let mut out = vec![0.0f64; n_ch];

        for c in 0..n_ch {
            let hoff = (offset + c) * past_len;
            let woff = c * k;
            let mut acc = 0.0f64;
            for i in 0..past_len {
                acc += hist[hoff + i] * static_w[woff + i];
            }
            acc += cur[c] * static_w[woff + past_len];

            if let Some((dt, _)) = dyn_taps {
                let h = c / head_dim;
                let base = h * k;
                acc += dt[base] * cur[c];
                for lag in 1..k {
                    acc += dt[base + lag] * hist[hoff + past_len - lag];
                }
            }
            out[c] = (cur[c] + acc) / denom;
            for i in 0..(past_len - 1) {
                hist[hoff + i] = hist[hoff + i + 1];
            }
            hist[hoff + past_len - 1] = cur[c];
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct OracleLoopCtrlF64 {
    pub msg_query: Vec<f64>,
    pub ctrl_down: [Vec<f64>; 4],
    pub ctrl_gain: [Vec<f64>; 4],
    pub ctrl_forget: [Vec<f64>; 4],
}

#[derive(Clone, Debug)]
pub struct OracleExpertF64 {
    pub w_gate: Vec<f64>,
    pub w_up: Vec<f64>,
    pub w_down: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleInkling2LayerF64 {
    pub is_swa: bool,
    pub attn_norm: Option<Vec<f64>>,
    pub attn_q_inp_norm: Option<Vec<f64>>,
    pub attn_k_inp_norm: Option<Vec<f64>>,
    pub attn_v_inp_norm: Option<Vec<f64>>,
    pub attn_res_query: Option<Vec<f64>>,
    pub attn_q: Vec<f64>,
    pub attn_k: Vec<f64>,
    pub attn_v: Vec<f64>,
    pub attn_output: Vec<f64>,
    pub attn_gate: Vec<f64>,
    pub attn_q_clip: Vec<f64>,
    pub attn_sink_proj: Vec<f64>,
    pub attn_rel: Vec<f64>,
    pub attn_rel_bias: Vec<f64>,
    pub attn_rel_clip: Vec<f64>,
    pub attn_k_conv: Vec<f64>,
    pub attn_v_conv: Vec<f64>,
    pub attn_k_conv_proj: Option<Vec<f64>>,
    pub attn_v_conv_proj: Option<Vec<f64>>,
    pub attn_post_conv: Vec<f64>,
    pub ffn_res_query: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub ffn_gate_inp: Vec<f64>,
    pub exp_probs_b: Vec<f64>,
    pub experts: Vec<OracleExpertF64>,
    pub ffn_post_conv: Vec<f64>,
    pub loop_ctrl: Option<OracleLoopCtrlF64>,
}

#[derive(Clone, Debug)]
pub struct OracleInkling2StateF64 {
    pub kv_k: Vec<Vec<Vec<f64>>>,
    pub kv_v: Vec<Vec<Vec<f64>>>,
    pub sconv: OracleSConvBankF64,
}

impl OracleInkling2StateF64 {
    pub fn new(n_logical: usize, sconv_k: usize, sconv_ch: usize) -> Self {
        Self {
            kv_k: vec![Vec::new(); n_logical],
            kv_v: vec![Vec::new(); n_logical],
            sconv: OracleSConvBankF64::new(n_logical, sconv_k, sconv_ch),
        }
    }
}

#[derive(Clone, Debug)]
pub struct OracleInkling2Model {
    pub n_phys: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub attn_res_block_size: usize,
    pub n_embd: usize,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window: usize,
    pub rms_eps: f64,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f64,
    pub sconv_k: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub route_scale: f64,
    pub situ_beta: f64,
    pub situ_linear_beta: f64,
    pub final_softcap: f64,
    pub token_embd: Vec<f64>,
    pub token_embd_norm: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub output_res_query: Vec<f64>,
    pub output: Vec<f64>,
    pub layers: Vec<OracleInkling2LayerF64>,
}

impl OracleInkling2Model {
    pub fn n_logical(&self) -> usize {
        self.n_phys + (self.num_passes - 1) * (self.core_end - self.core_start)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        slot: usize,
        ip: usize,
        cur: &[f64],
        blocks: &mut Vec<Vec<f64>>,
        msgs: Option<&[Vec<f64>]>,
        lc: Option<&OracleLoopCtrlF64>,
        pos: usize,
        tau: f64,
        st: &mut OracleInkling2StateF64,
    ) -> Vec<f64> {
        let l = &self.layers[ip];
        let h = self.n_embd;
        let qd = self.n_head * self.head_dim;
        let kvd = self.n_head_kv * self.head_dim;
        let rd = self.n_head * self.d_rel;
        let extent = if l.is_swa {
            self.sliding_window
        } else {
            self.rel_extent
        };

        let inp_sa = cur.to_vec();
        let mut inputs = [cur.to_vec(), cur.to_vec(), cur.to_vec()];
        if let Some(ref rq) = l.attn_res_query {
            let nq = if l.is_swa { 1 } else { 3 };
            let m = attn_res_mix_f64(blocks, cur, rq, nq, self.rms_eps);
            if l.is_swa {
                inputs[0] = m[0].clone();
                inputs[1] = m[0].clone();
                inputs[2] = m[0].clone();
            } else {
                inputs[0] = m[0].clone();
                inputs[1] = m[1].clone();
                inputs[2] = m[2].clone();
            }
        }

        if let (Some(ms), Some(c)) = (msgs, lc) {
            for j in 0..3 {
                inputs[j] = loop_control_f64(
                    &inputs[j],
                    &ms[j],
                    &c.ctrl_down[j],
                    &c.ctrl_gain[j],
                    &c.ctrl_forget[j],
                    h,
                    self.gate_rank,
                    self.rms_eps,
                );
            }
        }

        if l.is_swa && msgs.is_some() {
            let w = l.attn_norm.as_ref().unwrap();
            for j in 0..3 {
                inputs[j] = rmsnorm_f64(&inputs[j], w, self.rms_eps);
            }
        } else if l.is_swa {
            let w = l.attn_norm.as_ref().unwrap();
            let n0 = rmsnorm_f64(&inputs[0], w, self.rms_eps);
            inputs[0] = n0.clone();
            inputs[1] = n0.clone();
            inputs[2] = n0;
        } else {
            inputs[0] = rmsnorm_f64(&inputs[0], l.attn_q_inp_norm.as_ref().unwrap(), self.rms_eps);
            inputs[1] = rmsnorm_f64(&inputs[1], l.attn_k_inp_norm.as_ref().unwrap(), self.rms_eps);
            inputs[2] = rmsnorm_f64(&inputs[2], l.attn_v_inp_norm.as_ref().unwrap(), self.rms_eps);
        }

        let mut q = matvec_f64(&l.attn_q, qd, h, &inputs[0]);
        let k_raw = matvec_f64(&l.attn_k, kvd, h, &inputs[1]);
        let v_raw = matvec_f64(&l.attn_v, kvd, h, &inputs[2]);
        let mut r = matvec_f64(&l.attn_rel, rd, h, &inputs[0]);

        let k_dyn = l
            .attn_k_conv_proj
            .as_ref()
            .map(|p| matvec_f64(p, self.n_head_kv * self.sconv_k, h, &inputs[1]));
        let v_dyn = l
            .attn_v_conv_proj
            .as_ref()
            .map(|p| matvec_f64(p, self.n_head_kv * self.sconv_k, h, &inputs[2]));

        let mut k = st.sconv.step_slice(
            slot,
            0,
            &k_raw,
            &l.attn_k_conv,
            k_dyn.as_deref().map(|d| (d, self.n_head_kv)),
        );
        let mut v = st.sconv.step_slice(
            slot,
            kvd,
            &v_raw,
            &l.attn_v_conv,
            v_dyn.as_deref().map(|d| (d, self.n_head_kv)),
        );

        l2_clip_heads_f64(&mut q, Some(&l.attn_q_clip), self.n_head, self.head_dim, self.qk_clip);
        l2_clip_heads_f64(&mut k, None, self.n_head_kv, self.head_dim, self.qk_clip);
        for kh in 0..self.n_head_kv {
            let off = kh * self.head_dim;
            let vn = rmsnorm_nogamma_f64(&v[off..off + self.head_dim], self.rms_eps);
            v[off..off + self.head_dim].copy_from_slice(&vn);
        }
        l2_clip_heads_f64(&mut r, Some(&l.attn_rel_clip), self.n_head, self.d_rel, self.rel_clip);

        if !l.is_swa {
            for val in &mut q {
                *val *= tau;
            }
            for val in &mut r {
                *val *= tau;
            }
        }

        let sinks = matvec_f64(&l.attn_sink_proj, self.n_head, h, &inputs[0]);
        st.kv_k[slot].push(k);
        st.kv_v[slot].push(v);

        let group = self.n_head / self.n_head_kv;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let start_t = if l.is_swa && pos >= self.sliding_window {
            pos - self.sliding_window + 1
        } else {
            0
        };
        let mut attn_v = vec![0.0f64; qd];
        for qh in 0..self.n_head {
            let kvh = qh / group;
            let qvec = &q[qh * self.head_dim..(qh + 1) * self.head_dim];
            let rvec = &r[qh * self.d_rel..(qh + 1) * self.d_rel];
            let sink = sinks[qh];

            let mut scores = Vec::with_capacity(pos - start_t + 1);
            let mut max_s = 0.0f64;
            for t in start_t..=pos {
                let kvec = &st.kv_k[slot][t][kvh * self.head_dim..(kvh + 1) * self.head_dim];
                let mut dot = 0.0f64;
                for d in 0..self.head_dim {
                    dot += qvec[d] * kvec[d];
                }
                let dist = pos - t;
                let rel_b = if dist < extent {
                    let brow = &l.attn_rel_bias[dist * self.d_rel..(dist + 1) * self.d_rel];
                    let mut bd = 0.0f64;
                    for j in 0..self.d_rel {
                        bd += brow[j] * rvec[j];
                    }
                    bd - sink
                } else {
                    -sink
                };
                let sc = dot * scale + rel_b;
                scores.push(sc);
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = (-max_s).exp();
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                denom += *sc;
            }
            for d in 0..self.head_dim {
                let mut acc = 0.0f64;
                for (ki, t) in (start_t..=pos).enumerate() {
                    let vvec = &st.kv_v[slot][t][kvh * self.head_dim..(kvh + 1) * self.head_dim];
                    acc += (scores[ki] / denom) * vvec[d];
                }
                attn_v[qh * self.head_dim + d] = acc;
            }
        }

        let gate_l = matvec_f64(&l.attn_gate, qd, h, &inputs[0]);
        for i in 0..qd {
            attn_v[i] *= 1.0 / (1.0 + (-gate_l[i]).exp());
        }
        let wo = matvec_f64(&l.attn_output, h, qd, &attn_v);
        let attn_out = st.sconv.step_slice(slot, 2 * kvd, &wo, &l.attn_post_conv, None);

        let ffn_inp = if ip % self.attn_res_block_size == 0 {
            blocks.push(inp_sa);
            attn_out
        } else {
            (0..h).map(|i| inp_sa[i] + attn_out[i]).collect()
        };

        let mut ffn_cur = attn_res_mix_f64(blocks, &ffn_inp, &l.ffn_res_query, 1, self.rms_eps)
            .pop()
            .unwrap();
        if let (Some(ms), Some(c)) = (msgs, lc) {
            ffn_cur = loop_control_f64(
                &ffn_cur,
                &ms[3],
                &c.ctrl_down[3],
                &c.ctrl_gain[3],
                &c.ctrl_forget[3],
                h,
                self.gate_rank,
                self.rms_eps,
            );
        }
        let ffn_normed = rmsnorm_f64(&ffn_cur, &l.ffn_norm, self.rms_eps);
        let r_logits = matvec_f64(&l.ffn_gate_inp, l.experts.len(), h, &ffn_normed);
        let sel = route_sigmoid_bias_f64(
            &r_logits,
            Some(&l.exp_probs_b),
            self.n_expert_used,
            self.route_scale,
            1e-20,
        );
        let mut moe_raw = vec![0.0f64; h];
        for (eid, w) in sel {
            let ex = &l.experts[eid];
            let g = matvec_f64(&ex.w_gate, self.n_ff_exp, h, &ffn_normed);
            let u = matvec_f64(&ex.w_up, self.n_ff_exp, h, &ffn_normed);
            let mid: Vec<f64> = (0..self.n_ff_exp)
                .map(|j| situ_f64(g[j], u[j], self.situ_beta, self.situ_linear_beta))
                .collect();
            let d_out = matvec_f64(&ex.w_down, h, self.n_ff_exp, &mid);
            for i in 0..h {
                moe_raw[i] += w * d_out[i];
            }
        }
        let ffn_out = st
            .sconv
            .step_slice(slot, 2 * kvd + h, &moe_raw, &l.ffn_post_conv, None);
        (0..h).map(|i| ffn_inp[i] + ffn_out[i]).collect()
    }

    pub fn forward_token(
        &self,
        tok: usize,
        pos: usize,
        st: &mut OracleInkling2StateF64,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let h = self.n_embd;
        let mut cur = rmsnorm_f64(
            &self.token_embd[tok * h..(tok + 1) * h],
            &self.token_embd_norm,
            self.rms_eps,
        );
        let tau = log_pos_scale_f64(pos, self.log_scale_floor, self.log_scale_alpha);

        let mut blocks: Vec<Vec<f64>> = Vec::new();
        let mut taps = Vec::with_capacity(self.n_logical() + 1);

        for il in 0..self.core_start {
            taps.push(cur.clone());
            cur = self.run_layer(il, il, &cur, &mut blocks, None, None, pos, tau, st);
        }

        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        let core_len = self.core_end - self.core_start;

        for pass in 0..self.num_passes {
            let mut bank = Vec::new();
            let mut bank_out = Vec::new();
            if pass > 0 {
                let skip = prelude_blocks.len() + 1;
                if blocks.len() > skip {
                    bank = blocks[skip..].to_vec();
                }
                bank_out = cur.clone();
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for ip in self.core_start..self.core_end {
                let slot = if pass == 0 {
                    ip
                } else {
                    self.n_phys + (pass - 1) * core_len + (ip - self.core_start)
                };
                taps.push(cur.clone());
                if pass == 0 {
                    cur = self.run_layer(slot, ip, &cur, &mut blocks, None, None, pos, tau, st);
                } else {
                    let lc = self.layers[ip].loop_ctrl.as_ref().unwrap();
                    let msgs = attn_res_mix_f64(&bank, &bank_out, &lc.msg_query, 4, self.rms_eps);
                    cur = self.run_layer(
                        slot,
                        ip,
                        &cur,
                        &mut blocks,
                        Some(&msgs),
                        Some(lc),
                        pos,
                        tau,
                        st,
                    );
                }
            }
        }

        for il in self.core_end..self.n_phys {
            taps.push(cur.clone());
            cur = self.run_layer(il, il, &cur, &mut blocks, None, None, pos, tau, st);
        }

        let mixed = attn_res_mix_f64(&blocks, &cur, &self.output_res_query, 1, self.rms_eps)
            .pop()
            .unwrap();
        let final_norm = rmsnorm_f64(&mixed, &self.output_norm, self.rms_eps);
        taps.push(final_norm.clone());

        let mut logits = matvec_f64(
            &self.output[..self.vocab_unpadded * h],
            self.vocab_unpadded,
            h,
            &final_norm,
        );
        if self.final_softcap > 0.0 {
            for v in &mut logits {
                *v = self.final_softcap * (*v / self.final_softcap).tanh();
            }
        }
        (logits, taps)
    }
}

pub fn apply_rope_f64(x: &mut [f64], n_heads: usize, head_dim: usize, pos: usize, theta: f64) {
    let half = head_dim / 2;
    let p = pos as f64;
    for pair in 0..half {
        let freq = theta.powf(-2.0 * (pair as f64) / (head_dim as f64));
        let (s, c) = (p * freq).sin_cos();
        for h in 0..n_heads {
            let b = h * head_dim;
            let x0 = x[b + pair];
            let x1 = x[b + pair + half];
            x[b + pair] = x0 * c - x1 * s;
            x[b + pair + half] = x0 * s + x1 * c;
        }
    }
}

#[derive(Clone, Debug)]
pub struct OracleDsparkLayerF64 {
    pub is_swa: bool,
    pub ctx_mix: Vec<f64>,
    pub ctx_norm: Vec<f64>,
    pub attn_k_ctx: Vec<f64>,
    pub attn_v_ctx: Vec<f64>,
    pub attn_k_ctx_norm: Vec<f64>,
    pub attn_norm: Vec<f64>,
    pub attn_q: Vec<f64>,
    pub attn_k: Vec<f64>,
    pub attn_v: Vec<f64>,
    pub attn_output: Vec<f64>,
    pub attn_q_norm: Vec<f64>,
    pub attn_k_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub ffn_gate: Vec<f64>,
    pub ffn_up: Vec<f64>,
    pub ffn_down: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleDsparkModel {
    pub hidden_size: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub sliding_window: usize,
    pub markov_rank: usize,
    pub vocab_unpadded: usize,
    pub final_softcap: f64,
    pub target_tok_embd: Vec<f64>,
    pub target_unembed: Vec<f64>,
    pub tok_norm: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub mask_embd: Vec<f64>,
    pub markov_ctx_mix: Vec<f64>,
    pub markov_ctx_norm: Vec<f64>,
    pub markov_w1: Vec<f64>,
    pub markov_w2: Vec<f64>,
    pub markov_w2_b: Vec<f64>,
    pub joint_proj_w: Vec<f64>,
    pub joint_proj_b: Vec<f64>,
    pub layers: Vec<OracleDsparkLayerF64>,
}

#[derive(Clone, Debug)]
pub struct OracleDsparkKvF64 {
    pub ctx_k: Vec<Vec<Vec<f64>>>,
    pub ctx_v: Vec<Vec<Vec<f64>>>,
    pub ctx_pos: Vec<usize>,
}

impl OracleDsparkKvF64 {
    pub fn new(n_layers: usize) -> Self {
        Self {
            ctx_k: vec![Vec::new(); n_layers],
            ctx_v: vec![Vec::new(); n_layers],
            ctx_pos: Vec::new(),
        }
    }
}

impl OracleDsparkModel {
    fn fuse_taps(&self, taps: &[&[f64]], mix: &[f64], norm: &[f64]) -> Vec<f64> {
        let h = self.hidden_size;
        let mut m = vec![0.0f64; h];
        for j in 0..h {
            for (ti, &a) in mix.iter().enumerate() {
                m[j] += a * taps[ti][j];
            }
        }
        rmsnorm_f64(&m, norm, self.rms_eps)
    }

    pub fn inject_context(
        &self,
        kv: &mut OracleDsparkKvF64,
        pos: usize,
        taps: &[&[f64]],
    ) -> Vec<f64> {
        let h = self.hidden_size;
        let kvd = self.n_head_kv * self.head_dim;
        let f_rnn = self.fuse_taps(taps, &self.markov_ctx_mix, &self.markov_ctx_norm);
        for (il, l) in self.layers.iter().enumerate() {
            let c = self.fuse_taps(taps, &l.ctx_mix, &l.ctx_norm);
            let mut kc = matvec_f64(&l.attn_k_ctx, kvd, h, &c);
            let vc = matvec_f64(&l.attn_v_ctx, kvd, h, &c);
            for kh in 0..self.n_head_kv {
                let off = kh * self.head_dim;
                let kn = rmsnorm_f64(&kc[off..off + self.head_dim], &l.attn_k_ctx_norm, self.rms_eps);
                kc[off..off + self.head_dim].copy_from_slice(&kn);
            }
            apply_rope_f64(&mut kc, self.n_head_kv, self.head_dim, pos, self.rope_theta);
            kv.ctx_k[il].push(kc);
            kv.ctx_v[il].push(vc);
        }
        kv.ctx_pos.push(pos);
        f_rnn
    }

    pub fn draft_block_greedy(
        &self,
        kv: &OracleDsparkKvF64,
        anchor_tok: usize,
        anchor_pos: usize,
        f_rnn: &[f64],
        block_len: usize,
    ) -> (Vec<usize>, Vec<Vec<f64>>) {
        let h = self.hidden_size;
        let qd = self.n_head * self.head_dim;
        let kvd = self.n_head_kv * self.head_dim;
        let group = self.n_head / self.n_head_kv;
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        let mut block = Vec::with_capacity(block_len);
        block.push(rmsnorm_f64(
            &self.target_tok_embd[anchor_tok * h..(anchor_tok + 1) * h],
            &self.tok_norm,
            self.rms_eps,
        ));
        for s in 1..block_len {
            block.push(self.mask_embd[(s - 1) * h..s * h].to_vec());
        }

        for (il, l) in self.layers.iter().enumerate() {
            let mut qs = Vec::with_capacity(block_len);
            let mut ks = Vec::with_capacity(block_len);
            let mut vs = Vec::with_capacity(block_len);
            for s in 0..block_len {
                let n = rmsnorm_f64(&block[s], &l.attn_norm, self.rms_eps);
                let mut q = matvec_f64(&l.attn_q, qd, h, &n);
                let mut k = matvec_f64(&l.attn_k, kvd, h, &n);
                let v = matvec_f64(&l.attn_v, kvd, h, &n);
                for qh in 0..self.n_head {
                    let off = qh * self.head_dim;
                    let qn = rmsnorm_f64(&q[off..off + self.head_dim], &l.attn_q_norm, self.rms_eps);
                    q[off..off + self.head_dim].copy_from_slice(&qn);
                }
                for kh in 0..self.n_head_kv {
                    let off = kh * self.head_dim;
                    let kn = rmsnorm_f64(&k[off..off + self.head_dim], &l.attn_k_norm, self.rms_eps);
                    k[off..off + self.head_dim].copy_from_slice(&kn);
                }
                apply_rope_f64(&mut q, self.n_head, self.head_dim, anchor_pos + s, self.rope_theta);
                apply_rope_f64(&mut k, self.n_head_kv, self.head_dim, anchor_pos + s, self.rope_theta);
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            let min_pos = if l.is_swa {
                anchor_pos.saturating_sub(self.sliding_window)
            } else {
                0
            };
            let vis: Vec<usize> = kv
                .ctx_pos
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| {
                    if p <= anchor_pos && (!l.is_swa || p >= min_pos) {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();

            for s in 0..block_len {
                let mut attn_cat = vec![0.0f64; qd];
                for qh in 0..self.n_head {
                    let kvh = qh / group;
                    let qv = &qs[s][qh * self.head_dim..(qh + 1) * self.head_dim];
                    let mut sc = Vec::with_capacity(vis.len() + block_len);
                    let mut max_s = f64::NEG_INFINITY;
                    for &ci in &vis {
                        let kv_k = &kv.ctx_k[il][ci][kvh * self.head_dim..(kvh + 1) * self.head_dim];
                        let mut dot = 0.0f64;
                        for d in 0..self.head_dim {
                            dot += qv[d] * kv_k[d];
                        }
                        let v = dot * scale;
                        sc.push(v);
                        if v > max_s {
                            max_s = v;
                        }
                    }
                    for bs in 0..block_len {
                        let kv_k = &ks[bs][kvh * self.head_dim..(kvh + 1) * self.head_dim];
                        let mut dot = 0.0f64;
                        for d in 0..self.head_dim {
                            dot += qv[d] * kv_k[d];
                        }
                        let v = dot * scale;
                        sc.push(v);
                        if v > max_s {
                            max_s = v;
                        }
                    }
                    let mut sum = 0.0f64;
                    for v in &mut sc {
                        *v = (*v - max_s).exp();
                        sum += *v;
                    }
                    for d in 0..self.head_dim {
                        let mut acc = 0.0f64;
                        for (idx, &ci) in vis.iter().enumerate() {
                            acc += (sc[idx] / sum) * kv.ctx_v[il][ci][kvh * self.head_dim + d];
                        }
                        for bs in 0..block_len {
                            acc += (sc[vis.len() + bs] / sum) * vs[bs][kvh * self.head_dim + d];
                        }
                        attn_cat[qh * self.head_dim + d] = acc;
                    }
                }
                let proj = matvec_f64(&l.attn_output, h, qd, &attn_cat);
                for j in 0..h {
                    block[s][j] += proj[j];
                }
                let fn_in = rmsnorm_f64(&block[s], &l.ffn_norm, self.rms_eps);
                let g = matvec_f64(&l.ffn_gate, self.intermediate_size, h, &fn_in);
                let u = matvec_f64(&l.ffn_up, self.intermediate_size, h, &fn_in);
                let mid: Vec<f64> = (0..self.intermediate_size)
                    .map(|j| (g[j] / (1.0 + (-g[j]).exp())) * u[j])
                    .collect();
                let fout = matvec_f64(&l.ffn_down, h, self.intermediate_size, &mid);
                for j in 0..h {
                    block[s][j] += fout[j];
                }
            }
        }

        let hidden: Vec<Vec<f64>> = block
            .iter()
            .map(|b| rmsnorm_f64(b, &self.output_norm, self.rms_eps))
            .collect();

        let r = self.markov_rank;
        let nj = 2 * r + 2 * h;
        let mut state = vec![0.0f64; r];
        let mut prev = anchor_tok;
        let mut toks = Vec::with_capacity(block_len - 1);
        let mut logits_all = Vec::with_capacity(block_len - 1);

        for i in 1..block_len {
            let mut base = matvec_f64(
                &self.target_unembed[..self.vocab_unpadded * h],
                self.vocab_unpadded,
                h,
                &hidden[i],
            );
            let mut jin = Vec::with_capacity(nj);
            jin.extend_from_slice(&state);
            jin.extend_from_slice(&self.markov_w1[prev * r..(prev + 1) * r]);
            jin.extend_from_slice(&hidden[i]);
            jin.extend_from_slice(f_rnn);

            let mut z = matvec_f64(&self.joint_proj_w, 3 * r, nj, &jin);
            for k in 0..(3 * r) {
                z[k] += self.joint_proj_b[k];
            }
            let mut markov = vec![0.0f64; r];
            for j in 0..r {
                let gate = 1.0 / (1.0 + (-z[j]).exp());
                let cand = z[r + j].tanh();
                state[j] = gate * state[j] + (1.0 - gate) * cand;
                markov[j] = z[2 * r + j].tanh();
            }
            let bias = matvec_f64(&self.markov_w2, self.vocab_unpadded, r, &markov);
            for v in 0..self.vocab_unpadded {
                let mut val = base[v] + bias[v] + self.markov_w2_b[v];
                if self.final_softcap > 0.0 {
                    val = self.final_softcap * (val / self.final_softcap).tanh();
                }
                base[v] = val;
            }
            let best = base
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            toks.push(best);
            logits_all.push(base);
            prev = best;
        }

        (toks, logits_all)
    }
}

pub fn oracle_f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * 2.0f64.powi(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

pub fn oracle_dequant_q2_0_f64(raw: &[u8], k_cols: usize) -> Vec<f64> {
    assert_eq!(k_cols % 64, 0);
    let nb = k_cols / 64;
    assert_eq!(raw.len(), nb * 18);
    let mut out = vec![0.0f64; k_cols];
    for bi in 0..nb {
        let blk = &raw[bi * 18..(bi + 1) * 18];
        let d = oracle_f16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let base = bi * 64;
        for b in 0..16 {
            let byte = qs[b];
            for lane in 0..4 {
                let code = ((byte >> (2 * lane)) & 3) as i32;
                let signed_q = (code - 1) as f64;
                out[base + b * 4 + lane] = d * signed_q;
            }
        }
    }
    out
}

pub fn oracle_dot_q2_0_f64(raw_row: &[u8], x: &[f64]) -> f64 {
    let w = oracle_dequant_q2_0_f64(raw_row, x.len());
    let mut acc = 0.0f64;
    for (&wi, &xi) in w.iter().zip(x.iter()) {
        acc += wi * xi;
    }
    acc
}

pub fn oracle_eval_expert_f64(
    w_gate: &[f64],
    w_up: &[f64],
    w_down: &[f64],
    n_embd: usize,
    n_ff_exp: usize,
    x: &[f64],
    situ_beta: f64,
    situ_linear_beta: f64,
) -> Vec<f64> {
    let gate = matvec_f64(w_gate, n_ff_exp, n_embd, x);
    let up = matvec_f64(w_up, n_ff_exp, n_embd, x);
    let mut hidden = vec![0.0f64; n_ff_exp];
    for j in 0..n_ff_exp {
        hidden[j] = situ_f64(gate[j], up[j], situ_beta, situ_linear_beta);
    }
    matvec_f64(w_down, n_embd, n_ff_exp, &hidden)
}

pub fn oracle_eval_routed_moe_f64(
    experts: &[OracleExpertF64],
    selected: &[(usize, f64)],
    n_embd: usize,
    n_ff_exp: usize,
    x: &[f64],
    situ_beta: f64,
    situ_linear_beta: f64,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_embd];
    for &(eid, w) in selected {
        let e = &experts[eid];
        let y = oracle_eval_expert_f64(
            &e.w_gate,
            &e.w_up,
            &e.w_down,
            n_embd,
            n_ff_exp,
            x,
            situ_beta,
            situ_linear_beta,
        );
        for r in 0..n_embd {
            out[r] += w * y[r];
        }
    }
    out
}
