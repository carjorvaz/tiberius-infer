use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_inkling2::config::{
    Inkling2Config, Inkling2KvQuant, Inkling2RuntimeConfig, Inkling2TensorMap,
    INKLING2_DEFAULT_FINAL_SOFTCAP, INKLING2_DEFAULT_RMS_EPS, INKLING2_DEFAULT_ROUTE_SCALE,
    INKLING2_DEFAULT_SITU_BETA, INKLING2_DEFAULT_SITU_LINEAR_BETA,
};
use ti_inkling2::dspark::{Inkling2DsparkCpuModel, Inkling2DsparkKvCache};
use ti_inkling2::loop_state::Inkling2LoopState;
use ti_inkling2::runtime::{Inkling2CpuModel, Inkling2Runtime};

use crate::harness::{check_invariant, SimFailure, SimRng, TempFileGuard};

use super::oracle::{
    oracle_dequant_q2_0_f64, OracleDsparkKvF64, OracleDsparkLayerF64, OracleDsparkModel,
    OracleExpertF64, OracleInkling2LayerF64, OracleInkling2Model, OracleInkling2StateF64,
    OracleLoopCtrlF64,
};
use super::{fill_valid_quant_bytes, rel_l2_f64, SUITE};

struct SynthGgufBuilder {
    kv_buf: Vec<u8>,
    kv_count: u64,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl SynthGgufBuilder {
    fn new() -> Self {
        Self {
            kv_buf: Vec::new(),
            kv_count: 0,
            tensors: Vec::new(),
        }
    }

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(&mut self, k: &str, v: &str) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&8u32.to_le_bytes());
        Self::write_str(&mut self.kv_buf, v);
        self.kv_count += 1;
    }

    fn kv_u32(&mut self, k: &str, v: u32) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&4u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&v.to_le_bytes());
        self.kv_count += 1;
    }

    fn kv_f32(&mut self, k: &str, v: f32) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&6u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&v.to_le_bytes());
        self.kv_count += 1;
    }

    fn kv_bool(&mut self, k: &str, v: bool) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&7u32.to_le_bytes());
        self.kv_buf.push(u8::from(v));
        self.kv_count += 1;
    }

    fn kv_bool_arr(&mut self, k: &str, vals: &[bool]) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&9u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&7u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.kv_buf.push(u8::from(v));
        }
        self.kv_count += 1;
    }

    fn kv_u32_arr(&mut self, k: &str, vals: &[u32]) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&9u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&4u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.kv_buf.extend_from_slice(&v.to_le_bytes());
        }
        self.kv_count += 1;
    }

    fn add_f32_tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.into(), dims, GgmlType::F32, bytes));
    }

    fn add_raw_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ty: GgmlType,
        bytes: Vec<u8>,
    ) {
        self.tensors.push((name.into(), dims, ty, bytes));
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.kv_count.to_le_bytes());
        out.extend_from_slice(&self.kv_buf);

        let mut rel_off = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (name, dims, ty, data) in &self.tensors {
            Self::write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&(rel_off as u64).to_le_bytes());
            offsets.push(rel_off);
            let aligned = (data.len() + 31) & !31;
            rel_off += aligned;
        }

        let data_start = (out.len() + 31) & !31;
        out.resize(data_start, 0);
        for ((_, _, _, data), off) in self.tensors.into_iter().zip(offsets) {
            let start = data_start + off;
            let end = start + data.len();
            if out.len() < end {
                out.resize(end, 0);
            }
            out[start..end].copy_from_slice(&data);
            let aligned_end = (end + 31) & !31;
            if out.len() < aligned_end {
                out.resize(aligned_end, 0);
            }
        }
        out
    }
}

fn rand_f32_vec(rng: &mut SimRng, n: usize, scale: f32) -> (Vec<f32>, Vec<f64>) {
    let mut f32v = Vec::with_capacity(n);
    let mut f64v = Vec::with_capacity(n);
    for _ in 0..n {
        let v = rng.signed_f32(scale);
        f32v.push(v);
        f64v.push(v as f64);
    }
    (f32v, f64v)
}

fn rand_pos_norm(rng: &mut SimRng, n: usize) -> (Vec<f32>, Vec<f64>) {
    let mut f32v = Vec::with_capacity(n);
    let mut f64v = Vec::with_capacity(n);
    for _ in 0..n {
        let v = 0.7 + 0.6 * rng.next_f32();
        f32v.push(v);
        f64v.push(v as f64);
    }
    (f32v, f64v)
}

fn softmax_row_f32(vals: &[f32]) -> (Vec<f32>, Vec<f64>) {
    let m = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = vals.iter().map(|&v| ((v as f64) - m).exp()).collect();
    let s: f64 = exps.iter().sum();
    let f32v: Vec<f32> = exps.iter().map(|&e| (e / s) as f32).collect();
    let f64v: Vec<f64> = f32v.iter().map(|&v| v as f64).collect();
    (f32v, f64v)
}

fn build_synth_inkling2_loop_8l(seed: u64) -> (Vec<u8>, OracleInkling2Model) {
    let mut rng = SimRng::new(seed ^ 0x1A2B_8100_4444);
    let n_phys = 8usize;
    let core_start = 2usize;
    let core_end = 6usize;
    let num_passes = 3usize;
    let gate_rank = 8usize;
    let attn_res_block_size = 2usize;
    let n_embd = 32usize;
    let vocab_padded = 36usize;
    let vocab_unpadded = 32usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 8usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let d_rel = 4usize;
    let rel_dim = n_head * d_rel;
    let rel_extent = 4usize;
    let sliding_window = 4usize;
    let sconv_k = 4usize;
    let n_expert = 6usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 16usize;
    let qk_clip = 1.5f32;
    let rel_clip = 1.0f32;
    let log_scale_floor = 2usize;
    let log_scale_alpha = 0.1f32;
    let is_swa = [true, false, true, false, true, false, true, false];

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "inkling2_loop");
    b.kv_u32("inkling2_loop.block_count", n_phys as u32);
    b.kv_u32("inkling2_loop.embedding_length", n_embd as u32);
    b.kv_u32("inkling2_loop.context_length", 64);
    b.kv_u32("inkling2_loop.vocab_size", vocab_padded as u32);
    b.kv_u32("inkling2_loop.vocab_size_unpadded", vocab_unpadded as u32);
    b.kv_u32_arr("inkling2_loop.attention.head_count", &[n_head as u32; 8]);
    b.kv_u32_arr("inkling2_loop.attention.head_count_kv", &[n_head_kv as u32; 8]);
    b.kv_u32("inkling2_loop.attention.key_length", head_dim as u32);
    b.kv_u32("inkling2_loop.attention.value_length", head_dim as u32);
    b.kv_u32("inkling2_loop.attention.key_length_swa", head_dim as u32);
    b.kv_u32("inkling2_loop.attention.value_length_swa", head_dim as u32);
    b.kv_u32("inkling2_loop.rope.dimension_count", 0);
    b.kv_f32(
        "inkling2_loop.attention.layer_norm_rms_epsilon",
        INKLING2_DEFAULT_RMS_EPS,
    );
    b.kv_u32("inkling2_loop.attention.sliding_window", sliding_window as u32);
    b.kv_bool_arr("inkling2_loop.attention.sliding_window_pattern", &is_swa);
    b.kv_u32("inkling2_loop.attention.relative_length", d_rel as u32);
    b.kv_u32("inkling2_loop.attention.relative_extent", rel_extent as u32);
    b.kv_f32("inkling2_loop.attention.qk_clip", qk_clip);
    b.kv_f32("inkling2_loop.attention.relative_clip", rel_clip);
    b.kv_u32("inkling2_loop.attention.log_scale_floor", log_scale_floor as u32);
    b.kv_f32("inkling2_loop.attention.log_scale_alpha", log_scale_alpha);
    b.kv_u32("inkling2_loop.shortconv.l_cache", sconv_k as u32);
    b.kv_u32("inkling2_loop.attn_res.block_size", attn_res_block_size as u32);
    b.kv_u32("inkling2_loop.expert_count", n_expert as u32);
    b.kv_u32("inkling2_loop.expert_used_count", n_expert_used as u32);
    b.kv_u32("inkling2_loop.expert_feed_forward_length", n_ff_exp as u32);
    b.kv_f32("inkling2_loop.expert_weights_scale", INKLING2_DEFAULT_ROUTE_SCALE);
    b.kv_f32("inkling2_loop.activation.situ_beta", INKLING2_DEFAULT_SITU_BETA);
    b.kv_f32(
        "inkling2_loop.activation.situ_linear_beta",
        INKLING2_DEFAULT_SITU_LINEAR_BETA,
    );
    b.kv_f32(
        "inkling2_loop.final_logit_softcapping",
        INKLING2_DEFAULT_FINAL_SOFTCAP,
    );
    b.kv_u32("inkling2_loop.loop.start", core_start as u32);
    b.kv_u32("inkling2_loop.loop.end", core_end as u32);
    b.kv_u32("inkling2_loop.loop.count", num_passes as u32);
    b.kv_u32("inkling2_loop.loop.gate_rank", gate_rank as u32);
    b.kv_bool("inkling2_loop.loop.varying", false);

    let (emb32, emb64) = rand_f32_vec(&mut rng, vocab_padded * n_embd, 0.35);
    let (en32, en64) = rand_pos_norm(&mut rng, n_embd);
    let (on32, on64) = rand_pos_norm(&mut rng, n_embd);
    let (orq32, orq64) = rand_f32_vec(&mut rng, n_embd, 0.4);
    let (out32, out64) = rand_f32_vec(&mut rng, vocab_padded * n_embd, 0.3);

    b.add_f32_tensor("token_embd.weight", vec![n_embd as u64, vocab_padded as u64], &emb32);
    b.add_f32_tensor("token_embd_norm.weight", vec![n_embd as u64], &en32);
    b.add_f32_tensor("output_norm.weight", vec![n_embd as u64], &on32);
    b.add_f32_tensor("output_res_query.weight", vec![n_embd as u64], &orq32);
    b.add_f32_tensor("output.weight", vec![n_embd as u64, vocab_padded as u64], &out32);

    let mut layers = Vec::with_capacity(n_phys);
    for il in 0..n_phys {
        let swa = is_swa[il];
        let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm) = if swa {
            let (n32, n64) = rand_pos_norm(&mut rng, n_embd);
            b.add_f32_tensor(format!("blk.{il}.attn_norm.weight"), vec![n_embd as u64], &n32);
            (Some(n64), None, None, None)
        } else {
            let (q32, q64) = rand_pos_norm(&mut rng, n_embd);
            let (k32, k64) = rand_pos_norm(&mut rng, n_embd);
            let (v32, v64) = rand_pos_norm(&mut rng, n_embd);
            b.add_f32_tensor(format!("blk.{il}.attn_q_inp_norm.weight"), vec![n_embd as u64], &q32);
            b.add_f32_tensor(format!("blk.{il}.attn_k_inp_norm.weight"), vec![n_embd as u64], &k32);
            b.add_f32_tensor(format!("blk.{il}.attn_v_inp_norm.weight"), vec![n_embd as u64], &v32);
            (None, Some(q64), Some(k64), Some(v64))
        };

        let attn_res_query = if il > 0 {
            let nq = if swa { 1 } else { 3 };
            let (rq32, rq64) = rand_f32_vec(&mut rng, nq * n_embd, 0.4);
            b.add_f32_tensor(
                format!("blk.{il}.attn_res_query.weight"),
                vec![n_embd as u64, nq as u64],
                &rq32,
            );
            Some(rq64)
        } else {
            None
        };

        let (wq32, wq64) = rand_f32_vec(&mut rng, q_dim * n_embd, 0.35);
        let (wk32, wk64) = rand_f32_vec(&mut rng, kv_dim * n_embd, 0.35);
        let (wv32, wv64) = rand_f32_vec(&mut rng, kv_dim * n_embd, 0.35);
        let (wo32, wo64) = rand_f32_vec(&mut rng, n_embd * q_dim, 0.25);
        let (wg32, wg64) = rand_f32_vec(&mut rng, q_dim * n_embd, 0.25);
        let (qc32, qc64) = rand_pos_norm(&mut rng, q_dim);
        let (sp32, sp64) = rand_f32_vec(&mut rng, n_head * n_embd, 0.25);
        let (wr32, wr64) = rand_f32_vec(&mut rng, rel_dim * n_embd, 0.35);
        let (rb32, rb64) = rand_f32_vec(&mut rng, rel_extent * d_rel, 0.3);
        let (rc32, rc64) = rand_pos_norm(&mut rng, rel_dim);
        let (kc32, kc64) = rand_f32_vec(&mut rng, kv_dim * sconv_k, 0.25);
        let (vc32, vc64) = rand_f32_vec(&mut rng, kv_dim * sconv_k, 0.25);
        let (apc32, apc64) = rand_f32_vec(&mut rng, n_embd * sconv_k, 0.25);
        let (fpc32, fpc64) = rand_f32_vec(&mut rng, n_embd * sconv_k, 0.25);

        b.add_f32_tensor(format!("blk.{il}.attn_q.weight"), vec![n_embd as u64, q_dim as u64], &wq32);
        b.add_f32_tensor(format!("blk.{il}.attn_k.weight"), vec![n_embd as u64, kv_dim as u64], &wk32);
        b.add_f32_tensor(format!("blk.{il}.attn_v.weight"), vec![n_embd as u64, kv_dim as u64], &wv32);
        b.add_f32_tensor(format!("blk.{il}.attn_output.weight"), vec![q_dim as u64, n_embd as u64], &wo32);
        b.add_f32_tensor(format!("blk.{il}.attn_gate.weight"), vec![n_embd as u64, q_dim as u64], &wg32);
        b.add_f32_tensor(format!("blk.{il}.attn_q_clip.weight"), vec![head_dim as u64, n_head as u64], &qc32);
        b.add_f32_tensor(format!("blk.{il}.attn_sink_proj.weight"), vec![n_embd as u64, n_head as u64], &sp32);
        b.add_f32_tensor(format!("blk.{il}.attn_rel.weight"), vec![n_embd as u64, rel_dim as u64], &wr32);
        b.add_f32_tensor(format!("blk.{il}.attn_rel_bias.weight"), vec![d_rel as u64, rel_extent as u64], &rb32);
        b.add_f32_tensor(format!("blk.{il}.attn_rel_clip.weight"), vec![d_rel as u64, n_head as u64], &rc32);
        b.add_f32_tensor(format!("blk.{il}.attn_k_conv.weight"), vec![sconv_k as u64, kv_dim as u64], &kc32);
        b.add_f32_tensor(format!("blk.{il}.attn_v_conv.weight"), vec![sconv_k as u64, kv_dim as u64], &vc32);
        b.add_f32_tensor(format!("blk.{il}.attn_post_conv.weight"), vec![sconv_k as u64, n_embd as u64], &apc32);
        b.add_f32_tensor(format!("blk.{il}.ffn_post_conv.weight"), vec![sconv_k as u64, n_embd as u64], &fpc32);

        let (kcp, vcp) = if swa {
            (None, None)
        } else {
            let (kp32, kp64) = rand_f32_vec(&mut rng, (n_head_kv * sconv_k) * n_embd, 0.25);
            let (vp32, vp64) = rand_f32_vec(&mut rng, (n_head_kv * sconv_k) * n_embd, 0.25);
            b.add_f32_tensor(
                format!("blk.{il}.attn_k_conv_proj.weight"),
                vec![n_embd as u64, (n_head_kv * sconv_k) as u64],
                &kp32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.attn_v_conv_proj.weight"),
                vec![n_embd as u64, (n_head_kv * sconv_k) as u64],
                &vp32,
            );
            (Some(kp64), Some(vp64))
        };

        let (frq32, frq64) = rand_f32_vec(&mut rng, n_embd, 0.4);
        let (fn32, fn64) = rand_pos_norm(&mut rng, n_embd);
        let (rw32, rw64) = rand_f32_vec(&mut rng, n_expert * n_embd, 0.3);
        let (rbias32, rbias64) = rand_f32_vec(&mut rng, n_expert, 0.15);
        b.add_f32_tensor(format!("blk.{il}.ffn_res_query.weight"), vec![n_embd as u64], &frq32);
        b.add_f32_tensor(format!("blk.{il}.ffn_norm.weight"), vec![n_embd as u64], &fn32);
        b.add_f32_tensor(format!("blk.{il}.ffn_gate_inp.weight"), vec![n_embd as u64, n_expert as u64], &rw32);
        b.add_f32_tensor(format!("blk.{il}.exp_probs_b.bias"), vec![n_expert as u64], &rbias32);

        let mut gu_all = Vec::with_capacity(n_expert * 2 * n_ff_exp * n_embd);
        let mut dn_all = Vec::with_capacity(n_expert * n_embd * n_ff_exp);
        let mut experts = Vec::with_capacity(n_expert);
        for _ in 0..n_expert {
            let (eg32, eg64) = rand_f32_vec(&mut rng, n_ff_exp * n_embd, 0.25);
            let (eu32, eu64) = rand_f32_vec(&mut rng, n_ff_exp * n_embd, 0.25);
            let (ed32, ed64) = rand_f32_vec(&mut rng, n_embd * n_ff_exp, 0.25);
            gu_all.extend_from_slice(&eg32);
            gu_all.extend_from_slice(&eu32);
            dn_all.extend_from_slice(&ed32);
            experts.push(OracleExpertF64 {
                w_gate: eg64,
                w_up: eu64,
                w_down: ed64,
            });
        }
        b.add_f32_tensor(
            format!("blk.{il}.ffn_gate_up_exps.weight"),
            vec![n_embd as u64, (2 * n_ff_exp) as u64, n_expert as u64],
            &gu_all,
        );
        b.add_f32_tensor(
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
            &dn_all,
        );

        let loop_ctrl = if il >= core_start && il < core_end {
            let (mq32, mq64) = rand_f32_vec(&mut rng, 4 * n_embd, 0.35);
            b.add_f32_tensor(
                format!("blk.{il}.loop_msg_query.weight"),
                vec![n_embd as u64, 4],
                &mq32,
            );
            let names = ["q", "k", "v", "ffn"];
            let mut down64: Vec<Vec<f64>> = Vec::with_capacity(4);
            let mut gain64: Vec<Vec<f64>> = Vec::with_capacity(4);
            let mut forget64: Vec<Vec<f64>> = Vec::with_capacity(4);
            for cname in names {
                let (d32, d64) = rand_f32_vec(&mut rng, gate_rank * 2 * n_embd, 0.22);
                let (g32, g64) = rand_f32_vec(&mut rng, n_embd * gate_rank, 0.22);
                let (f32v, f64v) = rand_f32_vec(&mut rng, n_embd * gate_rank, 0.22);
                b.add_f32_tensor(
                    format!("blk.{il}.loop_{cname}_ctrl_down.weight"),
                    vec![(2 * n_embd) as u64, gate_rank as u64],
                    &d32,
                );
                b.add_f32_tensor(
                    format!("blk.{il}.loop_{cname}_ctrl_gain.weight"),
                    vec![gate_rank as u64, n_embd as u64],
                    &g32,
                );
                b.add_f32_tensor(
                    format!("blk.{il}.loop_{cname}_ctrl_forget.weight"),
                    vec![gate_rank as u64, n_embd as u64],
                    &f32v,
                );
                down64.push(d64);
                gain64.push(g64);
                forget64.push(f64v);
            }
            Some(OracleLoopCtrlF64 {
                msg_query: mq64,
                ctrl_down: down64.try_into().unwrap(),
                ctrl_gain: gain64.try_into().unwrap(),
                ctrl_forget: forget64.try_into().unwrap(),
            })
        } else {
            None
        };

        layers.push(OracleInkling2LayerF64 {
            is_swa: swa,
            attn_norm,
            attn_q_inp_norm,
            attn_k_inp_norm,
            attn_v_inp_norm,
            attn_res_query,
            attn_q: wq64,
            attn_k: wk64,
            attn_v: wv64,
            attn_output: wo64,
            attn_gate: wg64,
            attn_q_clip: qc64,
            attn_sink_proj: sp64,
            attn_rel: wr64,
            attn_rel_bias: rb64,
            attn_rel_clip: rc64,
            attn_k_conv: kc64,
            attn_v_conv: vc64,
            attn_k_conv_proj: kcp,
            attn_v_conv_proj: vcp,
            attn_post_conv: apc64,
            ffn_res_query: frq64,
            ffn_norm: fn64,
            ffn_gate_inp: rw64,
            exp_probs_b: rbias64,
            experts,
            ffn_post_conv: fpc64,
            loop_ctrl,
        });
    }

    let oracle = OracleInkling2Model {
        n_phys,
        core_start,
        core_end,
        num_passes,
        gate_rank,
        attn_res_block_size,
        n_embd,
        vocab_padded,
        vocab_unpadded,
        n_head,
        n_head_kv,
        head_dim,
        d_rel,
        rel_extent,
        sliding_window,
        rms_eps: INKLING2_DEFAULT_RMS_EPS as f64,
        qk_clip: qk_clip as f64,
        rel_clip: rel_clip as f64,
        log_scale_floor,
        log_scale_alpha: log_scale_alpha as f64,
        sconv_k,
        n_expert_used,
        n_ff_exp,
        route_scale: INKLING2_DEFAULT_ROUTE_SCALE as f64,
        situ_beta: INKLING2_DEFAULT_SITU_BETA as f64,
        situ_linear_beta: INKLING2_DEFAULT_SITU_LINEAR_BETA as f64,
        final_softcap: INKLING2_DEFAULT_FINAL_SOFTCAP as f64,
        token_embd: emb64,
        token_embd_norm: en64,
        output_norm: on64,
        output_res_query: orq64,
        output: out64,
        layers,
    };

    (b.finish(), oracle)
}

fn build_synth_dspark_3l(
    seed: u64,
    target_oracle: &OracleInkling2Model,
) -> (Vec<u8>, OracleDsparkModel, Vec<usize>) {
    let mut rng = SimRng::new(seed ^ 0x1A2B_D59A_5555);
    let nl = 3usize;
    let h = target_oracle.n_embd;
    let nh = target_oracle.n_head;
    let nkv = target_oracle.n_head_kv;
    let hd = target_oracle.head_dim;
    let qd = nh * hd;
    let kvd = nkv * hd;
    let inter = 48usize;
    let block_size = 5usize;
    let rank = 8usize;
    let vocab = target_oracle.vocab_unpadded;
    let is_swa = [true, false, true];
    let swa_window = 4usize;
    let target_layer_ids = vec![1usize, 7, 13, target_oracle.n_logical()];
    let n_taps = target_layer_ids.len();

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "dflash");
    b.kv_u32("dflash.block_count", nl as u32);
    b.kv_u32("dflash.context_length", 64);
    b.kv_u32("dflash.embedding_length", h as u32);
    b.kv_u32("dflash.feed_forward_length", inter as u32);
    b.kv_u32("dflash.attention.head_count", nh as u32);
    b.kv_u32("dflash.attention.head_count_kv", nkv as u32);
    b.kv_u32("dflash.attention.key_length", hd as u32);
    b.kv_u32("dflash.attention.value_length", hd as u32);
    b.kv_u32("dflash.rope.dimension_count", hd as u32);
    b.kv_f32("dflash.rope.freq_base", 1_000_000.0);
    b.kv_f32("dflash.attention.layer_norm_rms_epsilon", INKLING2_DEFAULT_RMS_EPS);
    b.kv_u32("dflash.attention.sliding_window", (swa_window + 1) as u32);
    b.kv_bool_arr("dflash.attention.sliding_window_pattern", &is_swa);
    b.kv_f32("dflash.final_logit_softcapping", INKLING2_DEFAULT_FINAL_SOFTCAP);
    b.kv_u32("dflash.block_size", block_size as u32);
    let tids_u32: Vec<u32> = target_layer_ids.iter().map(|&x| x as u32).collect();
    b.kv_u32_arr("dflash.target_layers", &tids_u32);
    b.kv_bool("dflash.sample_from_anchor", false);
    b.kv_bool("dflash.has_confidence_head", false);
    b.kv_bool("dflash.has_markov_context", true);

    let (tn32, tn64) = rand_pos_norm(&mut rng, h);
    let (on32, on64) = rand_pos_norm(&mut rng, h);
    let (me32, me64) = rand_f32_vec(&mut rng, (block_size - 1) * h, 0.3);
    let (raw_mm, _) = rand_f32_vec(&mut rng, n_taps, 0.5);
    let (mm32, mm64) = softmax_row_f32(&raw_mm);
    let (mn32, mn64) = rand_pos_norm(&mut rng, h);
    let (w1_32, w1_64) = rand_f32_vec(&mut rng, vocab * rank, 0.25);
    let (w2_32, w2_64) = rand_f32_vec(&mut rng, vocab * rank, 0.25);
    let (w2b_32, w2b_64) = rand_f32_vec(&mut rng, vocab, 0.1);
    let nj = 2 * rank + 2 * h;
    let (jpw32, jpw64) = rand_f32_vec(&mut rng, 3 * rank * nj, 0.2);
    let (jpb32, jpb64) = rand_f32_vec(&mut rng, 3 * rank, 0.1);

    b.add_f32_tensor("token_embd_norm.weight", vec![h as u64], &tn32);
    b.add_f32_tensor("output_norm.weight", vec![h as u64], &on32);
    b.add_f32_tensor("mask_embd.weight", vec![h as u64, (block_size - 1) as u64], &me32);
    b.add_f32_tensor("markov_ctx_mix.weight", vec![n_taps as u64], &mm32);
    b.add_f32_tensor("markov_ctx_norm.weight", vec![h as u64], &mn32);
    b.add_f32_tensor("markov_w1.weight", vec![rank as u64, vocab as u64], &w1_32);
    b.add_f32_tensor("markov_w2.weight", vec![rank as u64, vocab as u64], &w2_32);
    b.add_f32_tensor("markov_w2.bias", vec![vocab as u64], &w2b_32);
    b.add_f32_tensor("joint_proj.weight", vec![nj as u64, (3 * rank) as u64], &jpw32);
    b.add_f32_tensor("joint_proj.bias", vec![(3 * rank) as u64], &jpb32);

    let mut layers = Vec::with_capacity(nl);
    for il in 0..nl {
        let (raw_cm, _) = rand_f32_vec(&mut rng, n_taps, 0.5);
        let (cm32, cm64) = softmax_row_f32(&raw_cm);
        let (cn32, cn64) = rand_pos_norm(&mut rng, h);
        let (kctx32, kctx64) = rand_f32_vec(&mut rng, kvd * h, 0.25);
        let (vctx32, vctx64) = rand_f32_vec(&mut rng, kvd * h, 0.25);
        let (kcn32, kcn64) = rand_pos_norm(&mut rng, hd);
        let (an32, an64) = rand_pos_norm(&mut rng, h);
        let (q32, q64) = rand_f32_vec(&mut rng, qd * h, 0.25);
        let (k32, k64) = rand_f32_vec(&mut rng, kvd * h, 0.25);
        let (v32, v64) = rand_f32_vec(&mut rng, kvd * h, 0.25);
        let (o32, o64) = rand_f32_vec(&mut rng, h * qd, 0.25);
        let (qn32, qn64) = rand_pos_norm(&mut rng, hd);
        let (kn32, kn64) = rand_pos_norm(&mut rng, hd);
        let (fn32, fn64) = rand_pos_norm(&mut rng, h);
        let (fg32, fg64) = rand_f32_vec(&mut rng, inter * h, 0.25);
        let (fu32, fu64) = rand_f32_vec(&mut rng, inter * h, 0.25);
        let (fd32, fd64) = rand_f32_vec(&mut rng, h * inter, 0.25);

        b.add_f32_tensor(format!("blk.{il}.ctx_mix.weight"), vec![n_taps as u64], &cm32);
        b.add_f32_tensor(format!("blk.{il}.ctx_norm.weight"), vec![h as u64], &cn32);
        b.add_f32_tensor(format!("blk.{il}.attn_k_ctx.weight"), vec![h as u64, kvd as u64], &kctx32);
        b.add_f32_tensor(format!("blk.{il}.attn_v_ctx.weight"), vec![h as u64, kvd as u64], &vctx32);
        b.add_f32_tensor(format!("blk.{il}.attn_k_ctx_norm.weight"), vec![hd as u64], &kcn32);
        b.add_f32_tensor(format!("blk.{il}.attn_norm.weight"), vec![h as u64], &an32);
        b.add_f32_tensor(format!("blk.{il}.attn_q.weight"), vec![h as u64, qd as u64], &q32);
        b.add_f32_tensor(format!("blk.{il}.attn_k.weight"), vec![h as u64, kvd as u64], &k32);
        b.add_f32_tensor(format!("blk.{il}.attn_v.weight"), vec![h as u64, kvd as u64], &v32);
        b.add_f32_tensor(format!("blk.{il}.attn_output.weight"), vec![qd as u64, h as u64], &o32);
        b.add_f32_tensor(format!("blk.{il}.attn_q_norm.weight"), vec![hd as u64], &qn32);
        b.add_f32_tensor(format!("blk.{il}.attn_k_norm.weight"), vec![hd as u64], &kn32);
        b.add_f32_tensor(format!("blk.{il}.ffn_norm.weight"), vec![h as u64], &fn32);
        b.add_f32_tensor(format!("blk.{il}.ffn_gate.weight"), vec![h as u64, inter as u64], &fg32);
        b.add_f32_tensor(format!("blk.{il}.ffn_up.weight"), vec![h as u64, inter as u64], &fu32);
        b.add_f32_tensor(format!("blk.{il}.ffn_down.weight"), vec![inter as u64, h as u64], &fd32);

        layers.push(OracleDsparkLayerF64 {
            is_swa: is_swa[il],
            ctx_mix: cm64,
            ctx_norm: cn64,
            attn_k_ctx: kctx64,
            attn_v_ctx: vctx64,
            attn_k_ctx_norm: kcn64,
            attn_norm: an64,
            attn_q: q64,
            attn_k: k64,
            attn_v: v64,
            attn_output: o64,
            attn_q_norm: qn64,
            attn_k_norm: kn64,
            ffn_norm: fn64,
            ffn_gate: fg64,
            ffn_up: fu64,
            ffn_down: fd64,
        });
    }

    let oracle = OracleDsparkModel {
        hidden_size: h,
        n_head: nh,
        n_head_kv: nkv,
        head_dim: hd,
        intermediate_size: inter,
        rms_eps: INKLING2_DEFAULT_RMS_EPS as f64,
        rope_theta: 1_000_000.0,
        sliding_window: swa_window,
        markov_rank: rank,
        vocab_unpadded: vocab,
        final_softcap: INKLING2_DEFAULT_FINAL_SOFTCAP as f64,
        target_tok_embd: target_oracle.token_embd.clone(),
        target_unembed: target_oracle.output.clone(),
        tok_norm: tn64,
        output_norm: on64,
        mask_embd: me64,
        markov_ctx_mix: mm64,
        markov_ctx_norm: mn64,
        markov_w1: w1_64,
        markov_w2: w2_64,
        markov_w2_b: w2b_64,
        joint_proj_w: jpw64,
        joint_proj_b: jpb64,
        layers,
    };

    (b.finish(), oracle, target_layer_ids)
}

fn argmax_f32(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn argmax_f64(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

pub fn run_synth_gguf_e2e_diff(seed: u64, pool: &PinnedWorkerPool) -> Result<u64, SimFailure> {
    let scenario = "inkling2_synth_gguf_8l_loop_and_dspark_e2e";
    let (gguf_bytes, oracle) = build_synth_inkling2_loop_8l(seed);
    let tmp = TempFileGuard::new("inkling2_8l", seed, "gguf");
    std::fs::write(tmp.path(), &gguf_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write synth GGUF", e.to_string()))?;

    let gguf = GgufModel::open(tmp.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "GgufModel::open", e.to_string()))?;
    let cfg = Inkling2Config::from_gguf(&gguf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "Inkling2Config::from_gguf", e.to_string()))?;
    let tmap = Inkling2TensorMap::from_gguf(&gguf, &cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "Inkling2TensorMap::from_gguf", e.to_string()))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        cfg.n_layer_phys == 8
            && cfg.n_logical_layers() == 16
            && cfg.n_swa_logical() == 8
            && cfg.n_global_logical() == 8
            && tmap.total_trunk_bytes > 0
            && tmap.total_expert_bytes > 0
            && tmap.total_loop_ctrl_bytes > 0,
        "synthetic 8L looped GGUF parses exact 16-slot schedule, experts, and loop controllers",
        || format!("cfg={cfg:?}"),
    )?;

    let model = Inkling2CpuModel::from_gguf(&gguf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "Inkling2CpuModel::from_gguf", e))?;
    let (ds_bytes, ds_oracle, tap_ids) = build_synth_dspark_3l(seed, &oracle);
    let ds_tmp = TempFileGuard::new("inkling2_dspark_3l", seed, "gguf");
    std::fs::write(ds_tmp.path(), &ds_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "write dspark GGUF", e.to_string()))?;
    let ds_gguf = GgufModel::open(ds_tmp.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "open dspark GGUF", e.to_string()))?;
    let dspark = Inkling2DsparkCpuModel::from_gguf(
        &ds_gguf,
        cfg.n_logical_layers(),
        model.token_embd.clone(),
        model.output.clone(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "Inkling2DsparkCpuModel::from_gguf", e))?;

    let mut st_prod = Inkling2LoopState::new(&cfg, 16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "Inkling2LoopState::new", e))?;
    let mut st_par = Inkling2LoopState::new(&cfg, 16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "Inkling2LoopState::new par", e))?;
    let mut st_ref = OracleInkling2StateF64::new(oracle.n_logical(), oracle.sconv_k, cfg.sconv_channels());
    let mut ds_kv_prod = Inkling2DsparkKvCache::new(&dspark.cfg);
    let mut ds_kv_ref = OracleDsparkKvF64::new(ds_oracle.layers.len());

    let mut cur_tok = (seed as usize) % oracle.vocab_unpadded;
    let tok0_orig = cur_tok;
    let mut logits0_orig = Vec::new();
    let mut checks = 1u64;

    for pos in 0..7usize {
        if pos == 3 {
            st_prod
                .begin_speculate(2)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "begin_speculate", e))?;
            let (spec_l0, _, _) = model
                .forward_token(cur_tok, 3, &mut st_prod, None)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "spec step 0", e))?;
            let _ = model
                .forward_token((cur_tok + 1) % oracle.vocab_unpadded, 4, &mut st_prod, None)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "spec step 1", e))?;
            let rolled = st_prod
                .rollback_speculate()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "rollback_speculate", e))?;
            let snap_before_replay = st_prod.snapshot();
            let (replay_l0, _, _) = model
                .forward_token(cur_tok, 3, &mut st_prod, None)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "replay step 0", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                20,
                rolled == 3 && replay_l0 == spec_l0,
                "Inkling2LoopState rollback + replay across 16 KV/SConv slots produces bit-exact logits",
                || format!("rolled={rolled} replay diverged"),
            )?;
            st_prod
                .restore(&snap_before_replay)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "restore before main pos=3", e))?;
            checks += 1;
        }

        let (logits_prod, tel, taps_prod) = model
            .forward_token(cur_tok, pos, &mut st_prod, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, pos as u64, "forward_token", e))?;
        let (logits_par, _, _) = model
            .forward_token(cur_tok, pos, &mut st_par, Some(pool))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, pos as u64, "forward_token par", e))?;
        let (logits_ref, taps_ref) = oracle.forward_token(cur_tok, pos, &mut st_ref);

        if pos == 0 {
            logits0_orig = logits_prod.clone();
        }

        let prod_f64: Vec<f64> = logits_prod.iter().map(|&v| v as f64).collect();
        let par_f64: Vec<f64> = logits_par.iter().map(|&v| v as f64).collect();
        let rel = rel_l2_f64(&prod_f64, &logits_ref);
        let par_rel = rel_l2_f64(&par_f64, &prod_f64);
        let top1_prod = argmax_f32(&logits_prod);
        let top1_ref = argmax_f64(&logits_ref);

        check_invariant(
            SUITE,
            scenario,
            seed,
            pos as u64,
            rel <= 1e-4
                && par_rel <= 1e-6
                && top1_prod == top1_ref
                && tel.visits_executed == 16
                && tel.cross_pass_controls == 32
                && tel.sconv_ops == 64
                && tel.routed_expert_evals == 32
                && taps_prod.len() == 17,
            "synthetic 8L looped Inkling-2-Mini matches pure-f64 oracle (rel_l2 <= 1e-4, exact greedy top-1)",
            || {
                format!(
                    "pos={pos} rel={rel:.3e} par_rel={par_rel:.3e} top1={top1_prod}/{top1_ref} tel={tel:?}"
                )
            },
        )?;

        let sel_taps_prod: Vec<&[f32]> = tap_ids.iter().map(|&id| taps_prod[id].as_slice()).collect();
        let sel_taps_ref: Vec<&[f64]> = tap_ids.iter().map(|&id| taps_ref[id].as_slice()).collect();
        for (ti, (&tp, &tr)) in sel_taps_prod.iter().zip(sel_taps_ref.iter()).enumerate() {
            let tp64: Vec<f64> = tp.iter().map(|&v| v as f64).collect();
            let tap_err = rel_l2_f64(&tp64, tr);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (100 + pos * 4 + ti) as u64,
                tap_err <= 1e-4,
                "DSpark target layer taps match pure-f64 oracle",
                || format!("pos={pos} tap={ti} err={tap_err:.3e}"),
            )?;
        }

        let f_rnn_prod = dspark
            .inject_context(&mut ds_kv_prod, pos, &sel_taps_prod)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, pos as u64, "dspark inject", e))?;
        let f_rnn_ref = ds_oracle.inject_context(&mut ds_kv_ref, pos, &sel_taps_ref);

        let anchor = top1_ref;
        let (draft_toks_prod, draft_logits_prod) = dspark
            .draft_block_greedy(&ds_kv_prod, anchor, pos, &f_rnn_prod, dspark.cfg.block_size)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, pos as u64, "dspark draft", e))?;
        let (draft_toks_ref, draft_logits_ref) = ds_oracle.draft_block_greedy(
            &ds_kv_ref,
            anchor,
            pos,
            &f_rnn_ref,
            dspark.cfg.block_size,
        );

        for (di, (lp, lr)) in draft_logits_prod
            .iter()
            .zip(draft_logits_ref.iter())
            .enumerate()
        {
            let lp64: Vec<f64> = lp.iter().map(|&v| v as f64).collect();
            let dl_err = rel_l2_f64(&lp64, lr);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (200 + pos * 4 + di) as u64,
                dl_err <= 1e-4 && draft_toks_prod[di] == draft_toks_ref[di],
                "Inkling2 3L DSpark + RNN-Markov draft matches pure-f64 oracle (rel_l2 <= 1e-4, exact greedy)",
                || {
                    format!(
                        "pos={pos} draft_i={di} err={dl_err:.3e} tok={}/{}",
                        draft_toks_prod[di], draft_toks_ref[di]
                    )
                },
            )?;
        }

        cur_tok = top1_ref;
        checks += 1 + tap_ids.len() as u64 + (dspark.cfg.block_size - 1) as u64;
    }

    st_prod.reset();
    let (logits_reset0, _, _) = model
        .forward_token(tok0_orig, 0, &mut st_prod, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 300, "reset replay", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        300,
        logits_reset0 == logits0_orig,
        "Inkling2LoopState::reset + replay produces bit-exact step-0 logits",
        || "reset replay diverged".to_string(),
    )?;
    checks += 1;

    Ok(checks)
}

fn build_synth_inkling2_q2_0_loop_8l(seed: u64) -> (Vec<u8>, OracleInkling2Model) {
    let mut rng = SimRng::new(seed ^ 0x1A2B_0200_8888);
    let n_phys = 8usize;
    let core_start = 2usize;
    let core_end = 6usize;
    let num_passes = 3usize;
    let gate_rank = 8usize;
    let attn_res_block_size = 2usize;
    let n_embd = 64usize;
    let vocab_padded = 36usize;
    let vocab_unpadded = 32usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 16usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let d_rel = 4usize;
    let rel_dim = n_head * d_rel;
    let rel_extent = 4usize;
    let sliding_window = 4usize;
    let sconv_k = 4usize;
    let n_expert = 4usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 64usize;
    let qk_clip = 1.5f32;
    let rel_clip = 1.0f32;
    let log_scale_floor = 2usize;
    let log_scale_alpha = 0.1f32;
    let is_swa = [true, false, true, false, true, false, true, false];

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "inkling2_loop");
    b.kv_u32("inkling2_loop.block_count", n_phys as u32);
    b.kv_u32("inkling2_loop.embedding_length", n_embd as u32);
    b.kv_u32("inkling2_loop.context_length", 64);
    b.kv_u32("inkling2_loop.vocab_size", vocab_padded as u32);
    b.kv_u32("inkling2_loop.vocab_size_unpadded", vocab_unpadded as u32);
    b.kv_u32_arr("inkling2_loop.attention.head_count", &[n_head as u32; 8]);
    b.kv_u32_arr("inkling2_loop.attention.head_count_kv", &[n_head_kv as u32; 8]);
    b.kv_u32("inkling2_loop.attention.key_length", head_dim as u32);
    b.kv_u32("inkling2_loop.attention.value_length", head_dim as u32);
    b.kv_u32("inkling2_loop.attention.key_length_swa", head_dim as u32);
    b.kv_u32("inkling2_loop.attention.value_length_swa", head_dim as u32);
    b.kv_u32("inkling2_loop.rope.dimension_count", 0);
    b.kv_f32(
        "inkling2_loop.attention.layer_norm_rms_epsilon",
        INKLING2_DEFAULT_RMS_EPS,
    );
    b.kv_u32("inkling2_loop.attention.sliding_window", sliding_window as u32);
    b.kv_bool_arr("inkling2_loop.attention.sliding_window_pattern", &is_swa);
    b.kv_u32("inkling2_loop.attention.relative_length", d_rel as u32);
    b.kv_u32("inkling2_loop.attention.relative_extent", rel_extent as u32);
    b.kv_f32("inkling2_loop.attention.qk_clip", qk_clip);
    b.kv_f32("inkling2_loop.attention.relative_clip", rel_clip);
    b.kv_u32("inkling2_loop.attention.log_scale_floor", log_scale_floor as u32);
    b.kv_f32("inkling2_loop.attention.log_scale_alpha", log_scale_alpha);
    b.kv_u32("inkling2_loop.shortconv.l_cache", sconv_k as u32);
    b.kv_u32("inkling2_loop.attn_res.block_size", attn_res_block_size as u32);
    b.kv_u32("inkling2_loop.expert_count", n_expert as u32);
    b.kv_u32("inkling2_loop.expert_used_count", n_expert_used as u32);
    b.kv_u32("inkling2_loop.expert_feed_forward_length", n_ff_exp as u32);
    b.kv_f32("inkling2_loop.expert_weights_scale", INKLING2_DEFAULT_ROUTE_SCALE);
    b.kv_f32("inkling2_loop.activation.situ_beta", INKLING2_DEFAULT_SITU_BETA);
    b.kv_f32(
        "inkling2_loop.activation.situ_linear_beta",
        INKLING2_DEFAULT_SITU_LINEAR_BETA,
    );
    b.kv_f32(
        "inkling2_loop.final_logit_softcapping",
        INKLING2_DEFAULT_FINAL_SOFTCAP,
    );
    b.kv_u32("inkling2_loop.loop.start", core_start as u32);
    b.kv_u32("inkling2_loop.loop.end", core_end as u32);
    b.kv_u32("inkling2_loop.loop.count", num_passes as u32);
    b.kv_u32("inkling2_loop.loop.gate_rank", gate_rank as u32);
    b.kv_bool("inkling2_loop.loop.varying", false);

    let (emb32, emb64) = rand_f32_vec(&mut rng, vocab_padded * n_embd, 0.25);
    let (en32, en64) = rand_pos_norm(&mut rng, n_embd);
    let (on32, on64) = rand_pos_norm(&mut rng, n_embd);
    let (orq32, orq64) = rand_f32_vec(&mut rng, n_embd, 0.3);
    let (out32, out64) = rand_f32_vec(&mut rng, vocab_padded * n_embd, 0.22);

    b.add_f32_tensor("token_embd.weight", vec![n_embd as u64, vocab_padded as u64], &emb32);
    b.add_f32_tensor("token_embd_norm.weight", vec![n_embd as u64], &en32);
    b.add_f32_tensor("output_norm.weight", vec![n_embd as u64], &on32);
    b.add_f32_tensor("output_res_query.weight", vec![n_embd as u64], &orq32);
    b.add_f32_tensor("output.weight", vec![n_embd as u64, vocab_padded as u64], &out32);

    let gu_rb = GgmlType::Q2_0.nbytes(n_embd).unwrap();
    let dn_rb = GgmlType::Q2_0.nbytes(n_ff_exp).unwrap();
    let mut layers = Vec::with_capacity(n_phys);
    for il in 0..n_phys {
        let swa = is_swa[il];
        let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm) = if swa {
            let (n32, n64) = rand_pos_norm(&mut rng, n_embd);
            b.add_f32_tensor(format!("blk.{il}.attn_norm.weight"), vec![n_embd as u64], &n32);
            (Some(n64), None, None, None)
        } else {
            let (q32, q64) = rand_pos_norm(&mut rng, n_embd);
            let (k32, k64) = rand_pos_norm(&mut rng, n_embd);
            let (v32, v64) = rand_pos_norm(&mut rng, n_embd);
            b.add_f32_tensor(format!("blk.{il}.attn_q_inp_norm.weight"), vec![n_embd as u64], &q32);
            b.add_f32_tensor(format!("blk.{il}.attn_k_inp_norm.weight"), vec![n_embd as u64], &k32);
            b.add_f32_tensor(format!("blk.{il}.attn_v_inp_norm.weight"), vec![n_embd as u64], &v32);
            (None, Some(q64), Some(k64), Some(v64))
        };

        let attn_res_query = if il > 0 {
            let nq = if swa { 1 } else { 3 };
            let (rq32, rq64) = rand_f32_vec(&mut rng, nq * n_embd, 0.3);
            b.add_f32_tensor(
                format!("blk.{il}.attn_res_query.weight"),
                vec![n_embd as u64, nq as u64],
                &rq32,
            );
            Some(rq64)
        } else {
            None
        };

        let (wq32, wq64) = rand_f32_vec(&mut rng, q_dim * n_embd, 0.25);
        let (wk32, wk64) = rand_f32_vec(&mut rng, kv_dim * n_embd, 0.25);
        let (wv32, wv64) = rand_f32_vec(&mut rng, kv_dim * n_embd, 0.25);
        let (wo32, wo64) = rand_f32_vec(&mut rng, n_embd * q_dim, 0.2);
        let (wg32, wg64) = rand_f32_vec(&mut rng, q_dim * n_embd, 0.2);
        let (qc32, qc64) = rand_pos_norm(&mut rng, q_dim);
        let (sp32, sp64) = rand_f32_vec(&mut rng, n_head * n_embd, 0.2);
        let (wr32, wr64) = rand_f32_vec(&mut rng, rel_dim * n_embd, 0.25);
        let (rb32, rb64) = rand_f32_vec(&mut rng, rel_extent * d_rel, 0.25);
        let (rc32, rc64) = rand_pos_norm(&mut rng, rel_dim);
        let (kc32, kc64) = rand_f32_vec(&mut rng, kv_dim * sconv_k, 0.2);
        let (vc32, vc64) = rand_f32_vec(&mut rng, kv_dim * sconv_k, 0.2);
        let (apc32, apc64) = rand_f32_vec(&mut rng, n_embd * sconv_k, 0.2);
        let (fpc32, fpc64) = rand_f32_vec(&mut rng, n_embd * sconv_k, 0.2);

        b.add_f32_tensor(format!("blk.{il}.attn_q.weight"), vec![n_embd as u64, q_dim as u64], &wq32);
        b.add_f32_tensor(format!("blk.{il}.attn_k.weight"), vec![n_embd as u64, kv_dim as u64], &wk32);
        b.add_f32_tensor(format!("blk.{il}.attn_v.weight"), vec![n_embd as u64, kv_dim as u64], &wv32);
        b.add_f32_tensor(format!("blk.{il}.attn_output.weight"), vec![q_dim as u64, n_embd as u64], &wo32);
        b.add_f32_tensor(format!("blk.{il}.attn_gate.weight"), vec![n_embd as u64, q_dim as u64], &wg32);
        b.add_f32_tensor(format!("blk.{il}.attn_q_clip.weight"), vec![head_dim as u64, n_head as u64], &qc32);
        b.add_f32_tensor(format!("blk.{il}.attn_sink_proj.weight"), vec![n_embd as u64, n_head as u64], &sp32);
        b.add_f32_tensor(format!("blk.{il}.attn_rel.weight"), vec![n_embd as u64, rel_dim as u64], &wr32);
        b.add_f32_tensor(format!("blk.{il}.attn_rel_bias.weight"), vec![d_rel as u64, rel_extent as u64], &rb32);
        b.add_f32_tensor(format!("blk.{il}.attn_rel_clip.weight"), vec![d_rel as u64, n_head as u64], &rc32);
        b.add_f32_tensor(format!("blk.{il}.attn_k_conv.weight"), vec![sconv_k as u64, kv_dim as u64], &kc32);
        b.add_f32_tensor(format!("blk.{il}.attn_v_conv.weight"), vec![sconv_k as u64, kv_dim as u64], &vc32);
        b.add_f32_tensor(format!("blk.{il}.attn_post_conv.weight"), vec![sconv_k as u64, n_embd as u64], &apc32);
        b.add_f32_tensor(format!("blk.{il}.ffn_post_conv.weight"), vec![sconv_k as u64, n_embd as u64], &fpc32);

        let (kcp, vcp) = if swa {
            (None, None)
        } else {
            let (kp32, kp64) = rand_f32_vec(&mut rng, (n_head_kv * sconv_k) * n_embd, 0.2);
            let (vp32, vp64) = rand_f32_vec(&mut rng, (n_head_kv * sconv_k) * n_embd, 0.2);
            b.add_f32_tensor(
                format!("blk.{il}.attn_k_conv_proj.weight"),
                vec![n_embd as u64, (n_head_kv * sconv_k) as u64],
                &kp32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.attn_v_conv_proj.weight"),
                vec![n_embd as u64, (n_head_kv * sconv_k) as u64],
                &vp32,
            );
            (Some(kp64), Some(vp64))
        };

        let (frq32, frq64) = rand_f32_vec(&mut rng, n_embd, 0.3);
        let (fn32, fn64) = rand_pos_norm(&mut rng, n_embd);
        let (rw32, rw64) = rand_f32_vec(&mut rng, n_expert * n_embd, 0.25);
        let (rbias32, rbias64) = rand_f32_vec(&mut rng, n_expert, 0.15);
        b.add_f32_tensor(format!("blk.{il}.ffn_res_query.weight"), vec![n_embd as u64], &frq32);
        b.add_f32_tensor(format!("blk.{il}.ffn_norm.weight"), vec![n_embd as u64], &fn32);
        b.add_f32_tensor(format!("blk.{il}.ffn_gate_inp.weight"), vec![n_embd as u64, n_expert as u64], &rw32);
        b.add_f32_tensor(format!("blk.{il}.exp_probs_b.bias"), vec![n_expert as u64], &rbias32);

        let gu_raw = fill_valid_quant_bytes(&mut rng, GgmlType::Q2_0, n_expert * 2 * n_ff_exp, n_embd);
        let dn_raw = fill_valid_quant_bytes(&mut rng, GgmlType::Q2_0, n_expert * n_embd, n_ff_exp);
        let mut experts = Vec::with_capacity(n_expert);
        for e in 0..n_expert {
            let gu_base = e * 2 * n_ff_exp * gu_rb;
            let mut w_gate = Vec::with_capacity(n_ff_exp * n_embd);
            let mut w_up = Vec::with_capacity(n_ff_exp * n_embd);
            for j in 0..n_ff_exp {
                let g_off = gu_base + j * gu_rb;
                let u_off = gu_base + (n_ff_exp + j) * gu_rb;
                w_gate.extend_from_slice(&oracle_dequant_q2_0_f64(&gu_raw[g_off..g_off + gu_rb], n_embd));
                w_up.extend_from_slice(&oracle_dequant_q2_0_f64(&gu_raw[u_off..u_off + gu_rb], n_embd));
            }
            let dn_base = e * n_embd * dn_rb;
            let mut w_down = Vec::with_capacity(n_embd * n_ff_exp);
            for r in 0..n_embd {
                let r_off = dn_base + r * dn_rb;
                w_down.extend_from_slice(&oracle_dequant_q2_0_f64(&dn_raw[r_off..r_off + dn_rb], n_ff_exp));
            }
            experts.push(OracleExpertF64 {
                w_gate,
                w_up,
                w_down,
            });
        }
        b.add_raw_tensor(
            format!("blk.{il}.ffn_gate_up_exps.weight"),
            vec![n_embd as u64, (2 * n_ff_exp) as u64, n_expert as u64],
            GgmlType::Q2_0,
            gu_raw,
        );
        b.add_raw_tensor(
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
            GgmlType::Q2_0,
            dn_raw,
        );

        let loop_ctrl = if il >= core_start && il < core_end {
            let (mq32, mq64) = rand_f32_vec(&mut rng, 4 * n_embd, 0.25);
            b.add_f32_tensor(
                format!("blk.{il}.loop_msg_query.weight"),
                vec![n_embd as u64, 4],
                &mq32,
            );
            let names = ["q", "k", "v", "ffn"];
            let mut down64: Vec<Vec<f64>> = Vec::with_capacity(4);
            let mut gain64: Vec<Vec<f64>> = Vec::with_capacity(4);
            let mut forget64: Vec<Vec<f64>> = Vec::with_capacity(4);
            for cname in names {
                let (d32, d64) = rand_f32_vec(&mut rng, gate_rank * 2 * n_embd, 0.18);
                let (g32, g64) = rand_f32_vec(&mut rng, n_embd * gate_rank, 0.18);
                let (f32v, f64v) = rand_f32_vec(&mut rng, n_embd * gate_rank, 0.18);
                b.add_f32_tensor(
                    format!("blk.{il}.loop_{cname}_ctrl_down.weight"),
                    vec![(2 * n_embd) as u64, gate_rank as u64],
                    &d32,
                );
                b.add_f32_tensor(
                    format!("blk.{il}.loop_{cname}_ctrl_gain.weight"),
                    vec![gate_rank as u64, n_embd as u64],
                    &g32,
                );
                b.add_f32_tensor(
                    format!("blk.{il}.loop_{cname}_ctrl_forget.weight"),
                    vec![gate_rank as u64, n_embd as u64],
                    &f32v,
                );
                down64.push(d64);
                gain64.push(g64);
                forget64.push(f64v);
            }
            Some(OracleLoopCtrlF64 {
                msg_query: mq64,
                ctrl_down: down64.try_into().unwrap(),
                ctrl_gain: gain64.try_into().unwrap(),
                ctrl_forget: forget64.try_into().unwrap(),
            })
        } else {
            None
        };

        layers.push(OracleInkling2LayerF64 {
            is_swa: swa,
            attn_norm,
            attn_q_inp_norm,
            attn_k_inp_norm,
            attn_v_inp_norm,
            attn_res_query,
            attn_q: wq64,
            attn_k: wk64,
            attn_v: wv64,
            attn_output: wo64,
            attn_gate: wg64,
            attn_q_clip: qc64,
            attn_sink_proj: sp64,
            attn_rel: wr64,
            attn_rel_bias: rb64,
            attn_rel_clip: rc64,
            attn_k_conv: kc64,
            attn_v_conv: vc64,
            attn_k_conv_proj: kcp,
            attn_v_conv_proj: vcp,
            attn_post_conv: apc64,
            ffn_res_query: frq64,
            ffn_norm: fn64,
            ffn_gate_inp: rw64,
            exp_probs_b: rbias64,
            experts,
            ffn_post_conv: fpc64,
            loop_ctrl,
        });
    }

    let oracle = OracleInkling2Model {
        n_phys,
        core_start,
        core_end,
        num_passes,
        gate_rank,
        attn_res_block_size,
        n_embd,
        vocab_padded,
        vocab_unpadded,
        n_head,
        n_head_kv,
        head_dim,
        d_rel,
        rel_extent,
        sliding_window,
        rms_eps: INKLING2_DEFAULT_RMS_EPS as f64,
        qk_clip: qk_clip as f64,
        rel_clip: rel_clip as f64,
        log_scale_floor,
        log_scale_alpha: log_scale_alpha as f64,
        sconv_k,
        n_expert_used,
        n_ff_exp,
        route_scale: INKLING2_DEFAULT_ROUTE_SCALE as f64,
        situ_beta: INKLING2_DEFAULT_SITU_BETA as f64,
        situ_linear_beta: INKLING2_DEFAULT_SITU_LINEAR_BETA as f64,
        final_softcap: INKLING2_DEFAULT_FINAL_SOFTCAP as f64,
        token_embd: emb64,
        token_embd_norm: en64,
        output_norm: on64,
        output_res_query: orq64,
        output: out64,
        layers,
    };

    (b.finish(), oracle)
}

pub fn run_synth_q2_0_gguf_e2e_diff(seed: u64, pool: &PinnedWorkerPool) -> Result<u64, SimFailure> {
    let scenario = "inkling2_synth_q2_0_gguf_e2e";
    let (gguf_bytes, oracle) = build_synth_inkling2_q2_0_loop_8l(seed);
    let tmp = TempFileGuard::new("inkling2_q2_0_8l", seed, "gguf");
    std::fs::write(tmp.path(), &gguf_bytes).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write synth Q2_0 GGUF", e.to_string())
    })?;

    let gguf = GgufModel::open(tmp.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "GgufModel::open", e.to_string()))?;
    let cfg = Inkling2Config::from_gguf(&gguf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "Inkling2Config::from_gguf", e.to_string()))?;
    let tmap = Inkling2TensorMap::from_gguf(&gguf, &cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "Inkling2TensorMap::from_gguf", e.to_string()))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        tmap.layers.iter().all(|l| {
            l.ffn_gate_up_exps.ggml_type == GgmlType::Q2_0
                && l.ffn_down_exps.ggml_type == GgmlType::Q2_0
        }),
        "synthetic Q2_0 Inkling2 GGUF maps all expert tensors to GgmlType::Q2_0",
        || "unexpected expert quant type".to_string(),
    )?;

    let model = Inkling2CpuModel::from_gguf(&gguf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "Inkling2CpuModel::from_gguf", e))?;
    let mut st_ser = Inkling2LoopState::new(&cfg, 24)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "Inkling2LoopState::new", e))?;
    let mut st_par = Inkling2LoopState::new(&cfg, 24)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "Inkling2LoopState::new par", e))?;
    let mut st_ref = OracleInkling2StateF64::new(oracle.n_logical(), oracle.sconv_k, cfg.sconv_channels());

    let mut cur_tok = (seed as usize) % oracle.vocab_unpadded;
    let mut checks = 1u64;
    for pos in 0..5usize {
        let (l_ser, _, _) = model
            .forward_token(cur_tok, pos, &mut st_ser, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + pos as u64, "forward ser", e))?;
        let (l_par, _, _) = model
            .forward_token(cur_tok, pos, &mut st_par, Some(pool))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + pos as u64, "forward par", e))?;
        let (l_ref, _) = oracle.forward_token(cur_tok, pos, &mut st_ref);
        let ser64: Vec<f64> = l_ser.iter().map(|&v| v as f64).collect();
        let par64: Vec<f64> = l_par.iter().map(|&v| v as f64).collect();
        let rel = rel_l2_f64(&ser64, &l_ref);
        let par_rel = rel_l2_f64(&par64, &ser64);
        let top1_ser = argmax_f32(&l_ser);
        let top1_ref = argmax_f64(&l_ref);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + pos as u64,
            rel <= 1e-4 && par_rel <= 1e-6 && top1_ser == top1_ref,
            "Q2_0 synthetic 8L looped Inkling-2-Mini matches pure-f64 oracle (rel_l2 <= 1e-4, exact top-1)",
            || format!("pos={pos} rel={rel:.3e} par_rel={par_rel:.3e} top1={top1_ser}/{top1_ref}"),
        )?;
        cur_tok = top1_ref;
        checks += 1;
    }

    let rt_cfg = Inkling2RuntimeConfig {
        device_id: 0,
        n_threads: 1,
        max_context: 64,
        max_slots: 2,
        kv_quant: Inkling2KvQuant::Fp16,
        vram_cap_mib: 1024,
        dspark_enabled: false,
        dspark_path: None,
    };
    let mut rt = Inkling2Runtime::from_models(model, None, rt_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40, "Inkling2Runtime::from_models", e))?;

    let prefix_toks: Vec<i32> = (0..17usize)
        .map(|i| ((seed as usize + i * 3 + 1) % oracle.vocab_unpadded) as i32)
        .collect();
    let tail_tok = ((seed as usize + 7) % oracle.vocab_unpadded) as i32;
    let mut full_toks = prefix_toks.clone();
    full_toks.push(tail_tok);
    let prefix_pos: Vec<i32> = (0..prefix_toks.len() as i32).collect();
    let full_pos: Vec<i32> = (0..full_toks.len() as i32).collect();

    let mut seq_a = rt
        .allocate_seq_with_adapter(&prefix_toks, 0x1111)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 41, "alloc_a", e))?;
    let _ = rt
        .reserve_positions(&mut seq_a, prefix_toks.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 42, "res_a", e))?;
    let seq_a_refs = vec![&seq_a; prefix_toks.len()];
    let _ = rt
        .step_batch(&prefix_toks, &prefix_pos, &seq_a_refs, &[], &[prefix_toks.len() - 1])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 43, "step_a", e))?;
    rt.commit_prefix(&seq_a, &prefix_toks);
    rt.free_seq(seq_a);

    let seq_other = rt
        .allocate_seq_with_adapter(&full_toks, 0x2222)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 44, "alloc_other", e))?;
    let other_cached = seq_other.cached_tokens;
    rt.free_seq(seq_other);

    let mut seq_warm = rt
        .allocate_seq_with_adapter(&full_toks, 0x1111)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 45, "alloc_warm", e))?;
    let warm_cached = seq_warm.cached_tokens;
    let _ = rt
        .reserve_positions(&mut seq_warm, 1)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 46, "res_warm", e))?;
    let warm_logits = rt
        .step_batch(&[tail_tok], &[17], &[&seq_warm], &[], &[0])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 47, "step_warm", e))?;
    rt.free_seq(seq_warm);

    let mut seq_cold = rt
        .allocate_seq_with_adapter(&full_toks, 0x3333)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 48, "alloc_cold", e))?;
    let cold_cached = seq_cold.cached_tokens;
    let _ = rt
        .reserve_positions(&mut seq_cold, full_toks.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 49, "res_cold", e))?;
    let seq_cold_refs = vec![&seq_cold; full_toks.len()];
    let cold_logits = rt
        .step_batch(&full_toks, &full_pos, &seq_cold_refs, &[], &[full_toks.len() - 1])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "step_cold", e))?;
    rt.free_seq(seq_cold);

    let mut st_ref2 = OracleInkling2StateF64::new(oracle.n_logical(), oracle.sconv_k, cfg.sconv_channels());
    let mut ref_last = Vec::new();
    for (p, &t) in full_toks.iter().enumerate() {
        let (lr, _) = oracle.forward_token(t as usize, p, &mut st_ref2);
        ref_last = lr;
    }
    let warm64: Vec<f64> = warm_logits.iter().map(|&v| v as f64).collect();
    let warm_rel = rel_l2_f64(&warm64, &ref_last);
    check_invariant(
        SUITE,
        scenario,
        seed,
        51,
        other_cached == 0
            && cold_cached == 0
            && warm_cached == prefix_toks.len()
            && warm_logits == cold_logits
            && warm_rel <= 1e-4
            && argmax_f32(&warm_logits) == argmax_f64(&ref_last),
        "Inkling2Runtime Q2_0 prefix cache enforces adapter_key isolation and matches cold decode bit-exact and pure-f64 <= 1e-4",
        || {
            format!(
                "other={other_cached} cold={cold_cached} warm={warm_cached} eq={} rel={warm_rel:.3e}",
                warm_logits == cold_logits
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}
