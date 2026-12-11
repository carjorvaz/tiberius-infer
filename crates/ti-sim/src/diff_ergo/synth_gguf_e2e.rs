use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_ergo::config::{
    ErgoConfig, ErgoTensorMap, ERGO_DEFAULT_RMS_EPS, ERGO_DEFAULT_ROPE_THETA,
    ERGO_DEFAULT_ROUTED_SCALE,
};
use ti_ergo::repack_col_wdown::ColMajorStorage;
use ti_ergo::runtime::{ErgoCpuKvCache, ErgoCpuModel};
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};

use crate::harness::{check_invariant, SimFailure, SimRng, TempFileGuard};

use super::oracle::{
    OracleErgoKvCache, OracleErgoModel, OracleExpertF64, OracleLayerF64, OracleMlpF64,
};
use super::{rel_l2_f64, SUITE};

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

    fn add_f32_tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.into(), dims, GgmlType::F32, bytes));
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

fn build_synth_ergo_4l(seed: u64) -> (Vec<u8>, OracleErgoModel) {
    let mut rng = SimRng::new(seed ^ 0xE260_5127_4444);
    let n_layer = 4usize;
    let n_embd = 32usize;
    let vocab_size = 32usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 8usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let sliding_window = 4usize;
    let num_dense_blocks = 1usize;
    let dense_inter = 64usize;
    let n_expert = 8usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 32usize;
    let n_ff_shexp = 32usize;
    let is_swa = [true, true, true, false];

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "ergo");
    b.kv_u32("ergo.block_count", n_layer as u32);
    b.kv_u32("ergo.embedding_length", n_embd as u32);
    b.kv_u32("ergo.context_length", 64);
    b.kv_u32("ergo.attention.head_count", n_head as u32);
    b.kv_u32("ergo.attention.head_count_kv", n_head_kv as u32);
    b.kv_u32("ergo.attention.key_length", head_dim as u32);
    b.kv_f32("ergo.attention.layer_norm_rms_epsilon", ERGO_DEFAULT_RMS_EPS);
    b.kv_f32("ergo.rope.freq_base", ERGO_DEFAULT_ROPE_THETA);
    b.kv_u32("ergo.attention.sliding_window", sliding_window as u32);
    b.kv_u32("ergo.attention.global_interval", 4);
    b.kv_bool_arr("ergo.attention.is_swa", &is_swa);
    b.kv_u32("ergo.leading_dense_block_count", num_dense_blocks as u32);
    b.kv_u32("ergo.feed_forward_length", dense_inter as u32);
    b.kv_u32("ergo.expert_count", n_expert as u32);
    b.kv_u32("ergo.expert_used_count", n_expert_used as u32);
    b.kv_u32("ergo.expert_feed_forward_length", n_ff_exp as u32);
    b.kv_u32("ergo.expert_shared_feed_forward_length", n_ff_shexp as u32);
    b.kv_f32("ergo.expert_weights_scale", ERGO_DEFAULT_ROUTED_SCALE);
    b.kv_bool("ergo.expert_weights_norm", true);
    b.kv_str("tokenizer.ggml.pre", "ergo");

    let (emb32, emb64) = rand_f32_vec(&mut rng, vocab_size * n_embd, 0.35);
    b.add_f32_tensor("token_embd.weight", vec![n_embd as u64, vocab_size as u64], &emb32);
    let (on32, on64) = rand_pos_norm(&mut rng, n_embd);
    b.add_f32_tensor("output_norm.weight", vec![n_embd as u64], &on32);
    let (out32, out64) = rand_f32_vec(&mut rng, vocab_size * n_embd, 0.25);
    b.add_f32_tensor("output.weight", vec![n_embd as u64, vocab_size as u64], &out32);

    let mut oracle_layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let (an32, an64) = rand_pos_norm(&mut rng, n_embd);
        let (apn32, apn64) = rand_pos_norm(&mut rng, n_embd);
        let (arg32, arg64) = rand_f32_vec(&mut rng, n_embd, 0.8);
        let (wq32, wq64) = rand_f32_vec(&mut rng, q_dim * n_embd, 0.22);
        let (wk32, wk64) = rand_f32_vec(&mut rng, kv_dim * n_embd, 0.22);
        let (wv32, wv64) = rand_f32_vec(&mut rng, kv_dim * n_embd, 0.22);
        let (wo32, wo64) = rand_f32_vec(&mut rng, n_embd * q_dim, 0.22);
        let (qn32, qn64) = rand_pos_norm(&mut rng, head_dim);
        let (kn32, kn64) = rand_pos_norm(&mut rng, head_dim);
        let (fn32, fn64) = rand_pos_norm(&mut rng, n_embd);
        let (fpn32, fpn64) = rand_pos_norm(&mut rng, n_embd);
        let (frg32, frg64) = rand_f32_vec(&mut rng, n_embd, 0.8);

        b.add_f32_tensor(format!("blk.{il}.attn_norm.weight"), vec![n_embd as u64], &an32);
        b.add_f32_tensor(
            format!("blk.{il}.post_attention_norm.weight"),
            vec![n_embd as u64],
            &apn32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.attn_res_gate.weight"),
            vec![n_embd as u64],
            &arg32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.attn_q.weight"),
            vec![n_embd as u64, q_dim as u64],
            &wq32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.attn_k.weight"),
            vec![n_embd as u64, kv_dim as u64],
            &wk32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.attn_v.weight"),
            vec![n_embd as u64, kv_dim as u64],
            &wv32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.attn_output.weight"),
            vec![q_dim as u64, n_embd as u64],
            &wo32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.attn_q_norm.weight"),
            vec![head_dim as u64],
            &qn32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.attn_k_norm.weight"),
            vec![head_dim as u64],
            &kn32,
        );
        b.add_f32_tensor(format!("blk.{il}.ffn_norm.weight"), vec![n_embd as u64], &fn32);
        b.add_f32_tensor(
            format!("blk.{il}.post_ffw_norm.weight"),
            vec![n_embd as u64],
            &fpn32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.ffn_res_gate.weight"),
            vec![n_embd as u64],
            &frg32,
        );

        let mlp = if il < num_dense_blocks {
            let (wu32, wu64) = rand_f32_vec(&mut rng, dense_inter * n_embd, 0.25);
            let (wd32, wd64) = rand_f32_vec(&mut rng, n_embd * dense_inter, 0.25);
            b.add_f32_tensor(
                format!("blk.{il}.ffn_up.weight"),
                vec![n_embd as u64, dense_inter as u64],
                &wu32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_down.weight"),
                vec![dense_inter as u64, n_embd as u64],
                &wd32,
            );
            OracleMlpF64::Dense {
                w_up: wu64,
                w_down: wd64,
                inter_dim: dense_inter,
            }
        } else {
            let (rw32, rw64) = rand_f32_vec(&mut rng, n_expert * n_embd, 0.30);
            let (rb32, rb64) = rand_f32_vec(&mut rng, n_expert, 0.15);
            b.add_f32_tensor(
                format!("blk.{il}.ffn_gate_inp.weight"),
                vec![n_embd as u64, n_expert as u64],
                &rw32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_exp_probs_b.bias"),
                vec![n_expert as u64],
                &rb32,
            );

            let mut up_all = Vec::with_capacity(n_expert * n_ff_exp * n_embd);
            let mut down_all = Vec::with_capacity(n_expert * n_embd * n_ff_exp);
            let mut en_all = Vec::with_capacity(n_expert * n_embd);
            let mut experts = Vec::with_capacity(n_expert);
            for _ in 0..n_expert {
                let (eu32, eu64) = rand_f32_vec(&mut rng, n_ff_exp * n_embd, 0.25);
                let (ed32, ed64) = rand_f32_vec(&mut rng, n_embd * n_ff_exp, 0.25);
                let (epn32, epn64) = rand_pos_norm(&mut rng, n_embd);
                up_all.extend_from_slice(&eu32);
                down_all.extend_from_slice(&ed32);
                en_all.extend_from_slice(&epn32);
                experts.push(OracleExpertF64 {
                    w_up: eu64,
                    w_down: ed64,
                    post_norm: Some(epn64),
                });
            }
            b.add_f32_tensor(
                format!("blk.{il}.ffn_up_exps.weight"),
                vec![n_embd as u64, n_ff_exp as u64, n_expert as u64],
                &up_all,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_down_exps.weight"),
                vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
                &down_all,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_post_exps_norm.weight"),
                vec![n_embd as u64, n_expert as u64],
                &en_all,
            );

            let (su32, su64) = rand_f32_vec(&mut rng, n_ff_shexp * n_embd, 0.25);
            let (sd32, sd64) = rand_f32_vec(&mut rng, n_embd * n_ff_shexp, 0.25);
            let (spn32, spn64) = rand_pos_norm(&mut rng, n_embd);
            b.add_f32_tensor(
                format!("blk.{il}.ffn_up_shexp.weight"),
                vec![n_embd as u64, n_ff_shexp as u64],
                &su32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_down_shexp.weight"),
                vec![n_ff_shexp as u64, n_embd as u64],
                &sd32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_post_shexp_norm.weight"),
                vec![n_embd as u64],
                &spn32,
            );

            OracleMlpF64::SparseMoE {
                router_w: rw64,
                router_b: Some(rb64),
                experts,
                shared: OracleExpertF64 {
                    w_up: su64,
                    w_down: sd64,
                    post_norm: Some(spn64),
                },
                n_ff_exp,
                n_ff_shexp,
                top_k: n_expert_used,
                norm_topk_prob: true,
                routed_scaling_factor: ERGO_DEFAULT_ROUTED_SCALE as f64,
            }
        };

        oracle_layers.push(OracleLayerF64 {
            is_swa: is_swa[il],
            attn_norm: an64,
            attn_post_norm: apn64,
            attn_res_gate: arg64,
            attn_q: wq64,
            attn_k: wk64,
            attn_v: wv64,
            attn_output: wo64,
            attn_q_norm: qn64,
            attn_k_norm: kn64,
            ffn_norm: fn64,
            ffn_post_norm: fpn64,
            ffn_res_gate: frg64,
            mlp,
        });
    }

    let oracle = OracleErgoModel {
        n_embd,
        vocab_size,
        n_head,
        n_head_kv,
        head_dim,
        sliding_window,
        rms_eps: ERGO_DEFAULT_RMS_EPS as f64,
        rope_theta: ERGO_DEFAULT_ROPE_THETA as f64,
        token_embd: emb64,
        output_norm: on64,
        output: out64,
        layers: oracle_layers,
    };

    (b.finish(), oracle)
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

fn independent_f32_to_f16_q8(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        return sign | ((m + half) >> shift) as u16;
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

fn independent_f16_to_f32_q8(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn independent_col_q8_0_roundtrip_f64(w_row_major: &[f64], out_dim: usize, inter_dim: usize) -> Vec<f64> {
    assert_eq!(out_dim % 32, 0);
    assert_eq!(w_row_major.len(), out_dim * inter_dim);
    let mut out = vec![0.0f64; out_dim * inter_dim];
    let nb = out_dim / 32;
    for c in 0..inter_dim {
        for b in 0..nb {
            let r0 = b * 32;
            let mut amax = 0.0f32;
            for j in 0..32 {
                let av = (w_row_major[(r0 + j) * inter_dim + c] as f32).abs();
                if av > amax {
                    amax = av;
                }
            }
            if amax == 0.0 {
                continue;
            }
            let d_f16 = independent_f32_to_f16_q8(amax / 127.0f32);
            let d_actual = independent_f16_to_f32_q8(d_f16);
            let inv = if d_actual != 0.0 { 1.0f32 / d_actual } else { 0.0f32 };
            for j in 0..32 {
                let v = w_row_major[(r0 + j) * inter_dim + c] as f32;
                let q = ((v * inv).round_ties_even() as i32).clamp(-127, 127);
                out[(r0 + j) * inter_dim + c] = (d_actual as f64) * (q as f64);
            }
        }
    }
    out
}

fn apply_col_q8_0_wdown_to_oracle(oracle: &mut OracleErgoModel) {
    let d = oracle.n_embd;
    for layer in &mut oracle.layers {
        match &mut layer.mlp {
            OracleMlpF64::Dense {
                w_down,
                inter_dim,
                ..
            } => {
                *w_down = independent_col_q8_0_roundtrip_f64(w_down, d, *inter_dim);
            }
            OracleMlpF64::SparseMoE {
                experts,
                shared,
                n_ff_exp,
                n_ff_shexp,
                ..
            } => {
                for exp in experts.iter_mut() {
                    exp.w_down = independent_col_q8_0_roundtrip_f64(&exp.w_down, d, *n_ff_exp);
                }
                shared.w_down = independent_col_q8_0_roundtrip_f64(&shared.w_down, d, *n_ff_shexp);
            }
        }
    }
}

pub fn run_synth_gguf_e2e_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "ergo_synth_gguf_4l_e2e";
    let (gguf_bytes, mut oracle) = build_synth_ergo_4l(seed);
    let tmp = TempFileGuard::new("ergo_4l", seed, "gguf");
    std::fs::write(tmp.path(), &gguf_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write synth GGUF", e.to_string()))?;

    let gguf = GgufModel::open(tmp.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "GgufModel::open", e.to_string()))?;
    let cfg = ErgoConfig::from_gguf(&gguf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "ErgoConfig::from_gguf", e.to_string()))?;
    let tmap = ErgoTensorMap::from_gguf(&gguf, &cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "ErgoTensorMap::from_gguf", e.to_string()))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        cfg.n_layer == 4
            && cfg.n_swa_layers() == 3
            && cfg.n_global_layers() == 1
            && cfg.num_dense_blocks == 1
            && cfg.n_moe_layers() == 3
            && tmap.total_dense_bytes > 0
            && tmap.total_routed_bytes > 0,
        "synthetic 4L Ergo GGUF parses exact 3:1 SWA/NoPE + 1 dense + 3 MoE layout",
        || format!("cfg={cfg:?}"),
    )?;

    let model = ErgoCpuModel::from_gguf(&gguf, ColMajorStorage::F32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "ErgoCpuModel::from_gguf", e))?;
    let mut kv_prod = ErgoCpuKvCache::new(&model.cfg, 16);
    let mut kv_ref = OracleErgoKvCache::new(oracle.layers.len());

    let pool = PinnedWorkerPool::new(2);
    let mut kv_par = ErgoCpuKvCache::new(&model.cfg, 16);

    let mut cur_tok = (seed as usize) % oracle.vocab_size;
    let tok0_orig = cur_tok;
    let mut logits_pos0_orig = Vec::new();
    let mut checks = 1u64;

    for pos in 0..6usize {
        let (logits_prod, tel) = model
            .forward_token(cur_tok, pos, &mut kv_prod, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, pos as u64, "forward_token", e))?;
        let (logits_par, _) = model
            .forward_token(cur_tok, pos, &mut kv_par, Some(&pool))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, pos as u64, "forward_token_par", e))?;
        let logits_ref = oracle.forward_token(cur_tok, pos, &mut kv_ref);

        if pos == 0 {
            logits_pos0_orig = logits_prod.clone();
        }
        if pos == 2 {
            kv_prod.rollback(2);
            let (logits_replay, _) = model
                .forward_token(cur_tok, 2, &mut kv_prod, None)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "rollback_replay", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                20,
                logits_replay == logits_prod,
                "ErgoCpuKvCache::rollback + replay produces bit-exact logits",
                || "rollback replay diverged from original step-2 logits".to_string(),
            )?;
            checks += 1;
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
            rel <= 1e-4 && par_rel <= 1e-6 && top1_prod == top1_ref && tel.moe.routed_evals == 6,
            "synthetic 4L Ergo E2E matches pure-f64 oracle (rel_l2 <= 1e-4, exact greedy top-1, parallel identical)",
            || {
                format!(
                    "pos={pos} rel={rel:.3e} par_rel={par_rel:.3e} top1={top1_prod}/{top1_ref} evals={}",
                    tel.moe.routed_evals
                )
            },
        )?;
        cur_tok = top1_ref;
        checks += 1;
    }

    kv_prod.reset();
    let (logits_reset0, _) = model
        .forward_token(tok0_orig, 0, &mut kv_prod, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 21, "reset_replay", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        21,
        logits_reset0 == logits_pos0_orig,
        "ErgoCpuKvCache::reset + replay produces bit-exact step-0 logits",
        || "reset replay diverged from original step-0 logits".to_string(),
    )?;
    checks += 1;

    let model_q8 = ErgoCpuModel::from_gguf(&gguf, ColMajorStorage::Q8_0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "ErgoCpuModel Q8_0 col W_down", e))?;
    apply_col_q8_0_wdown_to_oracle(&mut oracle);
    let mut kv_q8 = ErgoCpuKvCache::new(&model_q8.cfg, 16);
    let mut kv_q8_par = ErgoCpuKvCache::new(&model_q8.cfg, 16);
    let mut kv_ref0 = OracleErgoKvCache::new(oracle.layers.len());
    let tok0 = (seed as usize) % oracle.vocab_size;
    let (logits_q8, _) = model_q8
        .forward_token(tok0, 0, &mut kv_q8, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "forward_token Q8_0", e))?;
    let (logits_q8_par, _) = model_q8
        .forward_token(tok0, 0, &mut kv_q8_par, Some(&pool))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "forward_token Q8_0 par", e))?;
    let ref0 = oracle.forward_token(tok0, 0, &mut kv_ref0);
    let q8_f64: Vec<f64> = logits_q8.iter().map(|&v| v as f64).collect();
    let q8_par_f64: Vec<f64> = logits_q8_par.iter().map(|&v| v as f64).collect();
    let rel_q8 = rel_l2_f64(&q8_f64, &ref0);
    let par_q8_rel = rel_l2_f64(&q8_par_f64, &q8_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        rel_q8 <= 1e-4 && par_q8_rel <= 1e-6,
        "Q8_0 col-major W_down 4L Ergo matches independent Q8_0 pure-f64 oracle (rel_l2 <= 1e-4, parallel identical)",
        || format!("rel_q8={rel_q8:.3e} par_q8_rel={par_q8_rel:.3e}"),
    )?;
    checks += 1;

    Ok(checks)
}
