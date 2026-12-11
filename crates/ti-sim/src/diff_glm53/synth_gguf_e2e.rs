use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_glm53::config::{
    Glm53Arch, Glm53Config, Glm53TensorMap, GLM53_744B_ROPE_THETA, GLM53_DEFAULT_LN_EPS,
    GLM53_DEFAULT_RMS_EPS, GLM53_DEFAULT_ROUTED_SCALE, GLM53_FLASH_HC_EPS,
    GLM53_FLASH_HC_SINKHORN_ITERS, GLM53_FLASH_KDA_GATE_LOWER_BOUND, GLM53_FLASH_SWIGLU_LIMIT,
};
use ti_glm53::runtime::{Glm53CpuModel, Glm53CpuState};

use crate::harness::{check_invariant, SimFailure, SimRng, TempFileGuard};
use crate::oracle_quants::independent_dequant_f64;

use super::oracle::{
    OracleDsaMlaWeightsF64, OracleExpertF64, OracleGlm53Model, OracleGlm53State,
    OracleIndexerWeightsF64, OracleKdaWeightsF64, OracleLayerAttnF64, OracleLayerF64,
    OracleMhcLayerF64, OracleMhcSublayerF64, OracleMlpF64, OracleMoeLayerF64, OracleMtpF64,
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

    fn kv_f32_arr(&mut self, k: &str, vals: &[f32]) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&9u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&6u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.kv_buf.extend_from_slice(&v.to_le_bytes());
        }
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

    fn add_raw_tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, ty: GgmlType, raw: Vec<u8>) {
        self.tensors.push((name.into(), dims, ty, raw));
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

fn argmax_f32(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn argmax_f64(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn add_dsa_mla_tensors(
    b: &mut SynthGgufBuilder,
    rng: &mut SimRng,
    il: usize,
    n_embd: usize,
    n_head: usize,
    q_lora: usize,
    kv_lora: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_hd: usize,
    idx_heads: usize,
    idx_hd: usize,
    kpool: usize,
    has_indexer: bool,
    is_glm5_next: bool,
) -> OracleDsaMlaWeightsF64 {
    let qk_hd = qk_nope + qk_rope;
    let (wqa32, wqa64) = rand_f32_vec(rng, q_lora * n_embd, 0.22);
    let (qan32, qan64) = rand_pos_norm(rng, q_lora);
    let (wqb32, wqb64) = rand_f32_vec(rng, (n_head * qk_hd) * q_lora, 0.22);
    let (wkva32, wkva64) = rand_f32_vec(rng, (kv_lora + qk_rope) * n_embd, 0.22);
    let (kvan32, kvan64) = rand_pos_norm(rng, kv_lora);
    let (wo32, wo64) = rand_f32_vec(rng, n_embd * (n_head * v_hd), 0.22);

    b.add_f32_tensor(format!("blk.{il}.attn_q_a.weight"), vec![n_embd as u64, q_lora as u64], &wqa32);
    b.add_f32_tensor(format!("blk.{il}.attn_q_a_norm.weight"), vec![q_lora as u64], &qan32);
    b.add_f32_tensor(
        format!("blk.{il}.attn_q_b.weight"),
        vec![q_lora as u64, (n_head * qk_hd) as u64],
        &wqb32,
    );
    b.add_f32_tensor(
        format!("blk.{il}.attn_kv_a_mqa.weight"),
        vec![n_embd as u64, (kv_lora + qk_rope) as u64],
        &wkva32,
    );
    b.add_f32_tensor(format!("blk.{il}.attn_kv_a_norm.weight"), vec![kv_lora as u64], &kvan32);

    let mut kb_all = Vec::with_capacity(n_head * kv_lora * qk_nope);
    let mut kb_ora = Vec::with_capacity(n_head);
    let mut vb_all = Vec::with_capacity(n_head * v_hd * kv_lora);
    let mut vb_ora = Vec::with_capacity(n_head);
    for _ in 0..n_head {
        let (k32, k64) = rand_f32_vec(rng, kv_lora * qk_nope, 0.22);
        let (v32, v64) = rand_f32_vec(rng, v_hd * kv_lora, 0.22);
        kb_all.extend_from_slice(&k32);
        kb_ora.push(k64);
        vb_all.extend_from_slice(&v32);
        vb_ora.push(v64);
    }
    b.add_f32_tensor(
        format!("blk.{il}.attn_k_b.weight"),
        vec![qk_nope as u64, kv_lora as u64, n_head as u64],
        &kb_all,
    );
    b.add_f32_tensor(
        format!("blk.{il}.attn_v_b.weight"),
        vec![kv_lora as u64, v_hd as u64, n_head as u64],
        &vb_all,
    );
    b.add_f32_tensor(
        format!("blk.{il}.attn_output.weight"),
        vec![(n_head * v_hd) as u64, n_embd as u64],
        &wo32,
    );

    let indexer = if has_indexer {
        let (knw32, knw64) = rand_pos_norm(rng, idx_hd);
        let (knb32, knb64) = rand_f32_vec(rng, idx_hd, 0.2);
        let (pr32, pr64) = rand_f32_vec(rng, idx_heads * n_embd, 0.25);
        let (ak32, ak64) = rand_f32_vec(rng, idx_hd * n_embd, 0.25);
        let (aqb32, aqb64) = rand_f32_vec(rng, (idx_heads * idx_hd) * q_lora, 0.25);
        b.add_f32_tensor(format!("blk.{il}.indexer.k_norm.weight"), vec![idx_hd as u64], &knw32);
        b.add_f32_tensor(format!("blk.{il}.indexer.k_norm.bias"), vec![idx_hd as u64], &knb32);
        b.add_f32_tensor(
            format!("blk.{il}.indexer.proj.weight"),
            vec![n_embd as u64, idx_heads as u64],
            &pr32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.indexer.attn_k.weight"),
            vec![n_embd as u64, idx_hd as u64],
            &ak32,
        );
        b.add_f32_tensor(
            format!("blk.{il}.indexer.attn_q_b.weight"),
            vec![q_lora as u64, (idx_heads * idx_hd) as u64],
            &aqb32,
        );
        let (kpool_gate, kpool_ape) = if is_glm5_next {
            let (kg32, kg64) = rand_f32_vec(rng, idx_hd * n_embd, 0.25);
            let (ka32, ka64) = rand_f32_vec(rng, kpool * idx_hd, 0.25);
            b.add_f32_tensor(
                format!("blk.{il}.indexer_compressor_gate.weight"),
                vec![n_embd as u64, idx_hd as u64],
                &kg32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.indexer_compressor_ape.weight"),
                vec![idx_hd as u64, kpool as u64],
                &ka32,
            );
            (Some(kg64), Some(ka64))
        } else {
            (None, None)
        };
        Some(OracleIndexerWeightsF64 {
            k_norm_w: knw64,
            k_norm_b: knb64,
            proj: pr64,
            attn_k: ak64,
            attn_q_b: aqb64,
            kpool_gate,
            kpool_ape,
        })
    } else {
        None
    };

    OracleDsaMlaWeightsF64 {
        wq_a: wqa64,
        q_a_norm: qan64,
        wq_b: wqb64,
        wkv_a_mqa: wkva64,
        kv_a_norm: kvan64,
        wk_b: kb_ora,
        wv_b: vb_ora,
        wo: wo64,
        indexer,
    }
}

fn add_moe_tensors_f32(
    b: &mut SynthGgufBuilder,
    rng: &mut SimRng,
    il: usize,
    n_embd: usize,
    n_expert: usize,
    n_ff_exp: usize,
    clamp: f64,
) -> OracleMoeLayerF64 {
    let (rt32, rt64) = rand_f32_vec(rng, n_expert * n_embd, 0.35);
    let (rb32, rb64) = rand_f32_vec(rng, n_expert, 0.2);
    b.add_f32_tensor(
        format!("blk.{il}.ffn_gate_inp.weight"),
        vec![n_embd as u64, n_expert as u64],
        &rt32,
    );
    b.add_f32_tensor(format!("blk.{il}.exp_probs_b.bias"), vec![n_expert as u64], &rb32);

    let mut gate_all = Vec::with_capacity(n_expert * n_ff_exp * n_embd);
    let mut up_all = Vec::with_capacity(n_expert * n_ff_exp * n_embd);
    let mut down_all = Vec::with_capacity(n_expert * n_embd * n_ff_exp);
    let mut experts = Vec::with_capacity(n_expert);
    for _ in 0..n_expert {
        let (g32, g64) = rand_f32_vec(rng, n_ff_exp * n_embd, 0.25);
        let (u32, u64) = rand_f32_vec(rng, n_ff_exp * n_embd, 0.25);
        let (d32, d64) = rand_f32_vec(rng, n_embd * n_ff_exp, 0.25);
        gate_all.extend_from_slice(&g32);
        up_all.extend_from_slice(&u32);
        down_all.extend_from_slice(&d32);
        experts.push(OracleExpertF64 {
            w_gate: g64,
            w_up: u64,
            w_down: d64,
        });
    }
    b.add_f32_tensor(
        format!("blk.{il}.ffn_gate_exps.weight"),
        vec![n_embd as u64, n_ff_exp as u64, n_expert as u64],
        &gate_all,
    );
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

    let (sg32, sg64) = rand_f32_vec(rng, n_ff_exp * n_embd, 0.25);
    let (su32, su64) = rand_f32_vec(rng, n_ff_exp * n_embd, 0.25);
    let (sd32, sd64) = rand_f32_vec(rng, n_embd * n_ff_exp, 0.25);
    b.add_f32_tensor(
        format!("blk.{il}.ffn_gate_shexp.weight"),
        vec![n_embd as u64, n_ff_exp as u64],
        &sg32,
    );
    b.add_f32_tensor(
        format!("blk.{il}.ffn_up_shexp.weight"),
        vec![n_embd as u64, n_ff_exp as u64],
        &su32,
    );
    b.add_f32_tensor(
        format!("blk.{il}.ffn_down_shexp.weight"),
        vec![n_ff_exp as u64, n_embd as u64],
        &sd32,
    );

    OracleMoeLayerF64 {
        router: rt64,
        bias: Some(rb64),
        experts,
        shared: OracleExpertF64 {
            w_gate: sg64,
            w_up: su64,
            w_down: sd64,
        },
        swiglu_limit_exp: clamp,
        swiglu_limit_shexp: clamp,
    }
}

fn build_synth_glm5_next_4l_mtp(seed: u64) -> (Vec<u8>, OracleGlm53Model) {
    let mut rng = SimRng::new(seed ^ 0x6153_5E01_4444);
    let n_layer = 4usize;
    let n_embd = 16usize;
    let vocab_size = 24usize;
    let n_head = 4usize;
    let kda_hd = 4usize;
    let d_inner = n_head * kda_hd;
    let q_lora = 8usize;
    let kv_lora = 8usize;
    let qk_nope = 8usize;
    let v_hd = 8usize;
    let idx_heads = 4usize;
    let idx_hd = 8usize;
    let idx_topk = 4usize;
    let kpool = 4usize;
    let dense_inter = 24usize;
    let n_expert = 6usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 16usize;
    let hc_dim = 4 * n_embd;

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "glm5-next");
    b.kv_u32("glm5-next.block_count", 5);
    b.kv_u32("glm5-next.nextn_predict_layers", 1);
    b.kv_u32("glm5-next.embedding_length", n_embd as u32);
    b.kv_u32("glm5-next.vocab_size", vocab_size as u32);
    b.kv_u32("glm5-next.context_length", 64);
    b.kv_u32("glm5-next.attention.head_count", n_head as u32);
    b.kv_u32_arr("glm5-next.attention.head_count_kv", &[0, 0, 0, 1, 1]);
    b.kv_u32("glm5-next.attention.q_lora_rank", q_lora as u32);
    b.kv_u32("glm5-next.attention.kv_lora_rank", kv_lora as u32);
    b.kv_u32("glm5-next.attention.key_length_mla", qk_nope as u32);
    b.kv_u32("glm5-next.attention.value_length_mla", v_hd as u32);
    b.kv_u32("glm5-next.rope.dimension_count", 0);
    b.kv_f32("glm5-next.attention.layer_norm_rms_epsilon", GLM53_DEFAULT_RMS_EPS);
    b.kv_f32("glm5-next.attention.layer_norm_epsilon", GLM53_DEFAULT_LN_EPS);
    b.kv_u32("glm5-next.kda.head_dim", kda_hd as u32);
    b.kv_u32("glm5-next.ssm.conv_kernel", 4);
    b.kv_f32("glm5-next.kda.gate_lower_bound", GLM53_FLASH_KDA_GATE_LOWER_BOUND);
    b.kv_u32("glm5-next.attention.indexer.head_count", idx_heads as u32);
    b.kv_u32("glm5-next.attention.indexer.key_length", idx_hd as u32);
    b.kv_u32("glm5-next.attention.indexer.top_k", idx_topk as u32);
    b.kv_u32("glm5-next.attention.indexer.kpool", kpool as u32);
    b.kv_bool("glm5-next.attention.indexer.kpool_select_tail", true);
    b.kv_u32("glm5-next.hyper_connection.count", 4);
    b.kv_u32("glm5-next.hyper_connection.sinkhorn_iterations", GLM53_FLASH_HC_SINKHORN_ITERS as u32);
    b.kv_f32("glm5-next.hyper_connection.epsilon", GLM53_FLASH_HC_EPS);
    b.kv_u32("glm5-next.leading_dense_block_count", 1);
    b.kv_u32("glm5-next.feed_forward_length", dense_inter as u32);
    b.kv_u32("glm5-next.expert_count", n_expert as u32);
    b.kv_u32("glm5-next.expert_used_count", n_expert_used as u32);
    b.kv_u32("glm5-next.expert_shared_count", 1);
    b.kv_u32("glm5-next.expert_feed_forward_length", n_ff_exp as u32);
    b.kv_f32("glm5-next.expert_weights_scale", GLM53_DEFAULT_ROUTED_SCALE);
    b.kv_bool("glm5-next.expert_weights_norm", true);
    b.kv_f32_arr("glm5-next.swiglu_clamp_exp", &[GLM53_FLASH_SWIGLU_LIMIT; 5]);
    b.kv_f32_arr("glm5-next.swiglu_clamp_shexp", &[GLM53_FLASH_SWIGLU_LIMIT; 5]);
    b.kv_str("tokenizer.ggml.pre", "glm4");

    let (emb32, emb64) = rand_f32_vec(&mut rng, vocab_size * n_embd, 0.35);
    b.add_f32_tensor("token_embd.weight", vec![n_embd as u64, vocab_size as u64], &emb32);
    let (on32, on64) = rand_pos_norm(&mut rng, n_embd);
    b.add_f32_tensor("output_norm.weight", vec![n_embd as u64], &on32);
    let (out32, out64) = rand_f32_vec(&mut rng, vocab_size * n_embd, 0.25);
    b.add_f32_tensor("output.weight", vec![n_embd as u64, vocab_size as u64], &out32);

    let mut layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let (an32, an64) = rand_pos_norm(&mut rng, n_embd);
        let (fn32, fn64) = rand_pos_norm(&mut rng, n_embd);
        b.add_f32_tensor(format!("blk.{il}.attn_norm.weight"), vec![n_embd as u64], &an32);
        b.add_f32_tensor(format!("blk.{il}.ffn_norm.weight"), vec![n_embd as u64], &fn32);

        let mut make_mhc = |tag: &str| -> OracleMhcSublayerF64 {
            let (f32v, f64v) = rand_f32_vec(&mut rng, 24 * hc_dim, 0.15);
            let (b32, b64) = rand_f32_vec(&mut rng, 24, 0.2);
            let s32 = [0.2f32, 0.25f32, 0.3f32];
            b.add_f32_tensor(format!("blk.{il}.hc_{tag}_fn.weight"), vec![hc_dim as u64, 24], &f32v);
            b.add_f32_tensor(format!("blk.{il}.hc_{tag}_base.weight"), vec![24], &b32);
            b.add_f32_tensor(format!("blk.{il}.hc_{tag}_scale.weight"), vec![3], &s32);
            let mut hb = [0.0f64; 24];
            hb.copy_from_slice(&b64);
            OracleMhcSublayerF64 {
                hc_fn: f64v,
                hc_base: hb,
                hc_scale: [0.2, 0.25, 0.3],
            }
        };
        let mhc = Some(OracleMhcLayerF64 {
            attn: make_mhc("attn"),
            ffn: make_mhc("ffn"),
        });

        let attn = if il < 3 {
            let (wq32, wq64) = rand_f32_vec(&mut rng, d_inner * n_embd, 0.22);
            let (wk32, wk64) = rand_f32_vec(&mut rng, d_inner * n_embd, 0.22);
            let (wv32, wv64) = rand_f32_vec(&mut rng, d_inner * n_embd, 0.22);
            let (wo32, wo64) = rand_f32_vec(&mut rng, n_embd * d_inner, 0.22);
            let (cq32, cq64) = rand_f32_vec(&mut rng, d_inner * 4, 0.25);
            let (ck32, ck64) = rand_f32_vec(&mut rng, d_inner * 4, 0.25);
            let (cv32, cv64) = rand_f32_vec(&mut rng, d_inner * 4, 0.25);
            let (fa32, fa64) = rand_f32_vec(&mut rng, kda_hd * n_embd, 0.22);
            let (fb32, fb64) = rand_f32_vec(&mut rng, d_inner * kda_hd, 0.22);
            let (bt32, bt64) = rand_f32_vec(&mut rng, n_head * n_embd, 0.22);
            let (dt32, dt64) = rand_f32_vec(&mut rng, d_inner, 0.3);
            let sa32: Vec<f32> = (0..n_head).map(|_| -0.4 - rng.next_f32()).collect();
            let sa64: Vec<f64> = sa32.iter().map(|&v| v as f64).collect();
            let (ga32, ga64) = rand_f32_vec(&mut rng, kda_hd * n_embd, 0.22);
            let (gb32, gb64) = rand_f32_vec(&mut rng, d_inner * kda_hd, 0.22);
            let (sn32, sn64) = rand_pos_norm(&mut rng, kda_hd);

            b.add_f32_tensor(format!("blk.{il}.attn_q.weight"), vec![n_embd as u64, d_inner as u64], &wq32);
            b.add_f32_tensor(format!("blk.{il}.attn_k.weight"), vec![n_embd as u64, d_inner as u64], &wk32);
            b.add_f32_tensor(format!("blk.{il}.attn_v.weight"), vec![n_embd as u64, d_inner as u64], &wv32);
            b.add_f32_tensor(format!("blk.{il}.attn_output.weight"), vec![d_inner as u64, n_embd as u64], &wo32);
            b.add_f32_tensor(format!("blk.{il}.ssm_conv1d_q.weight"), vec![4, d_inner as u64], &cq32);
            b.add_f32_tensor(format!("blk.{il}.ssm_conv1d_k.weight"), vec![4, d_inner as u64], &ck32);
            b.add_f32_tensor(format!("blk.{il}.ssm_conv1d_v.weight"), vec![4, d_inner as u64], &cv32);
            b.add_f32_tensor(format!("blk.{il}.ssm_f_a.weight"), vec![n_embd as u64, kda_hd as u64], &fa32);
            b.add_f32_tensor(format!("blk.{il}.ssm_f_b.weight"), vec![kda_hd as u64, d_inner as u64], &fb32);
            b.add_f32_tensor(format!("blk.{il}.ssm_beta.weight"), vec![n_embd as u64, n_head as u64], &bt32);
            b.add_f32_tensor(format!("blk.{il}.ssm_a"), vec![n_head as u64], &sa32);
            b.add_f32_tensor(format!("blk.{il}.ssm_dt.bias"), vec![d_inner as u64], &dt32);
            b.add_f32_tensor(format!("blk.{il}.ssm_g_a.weight"), vec![n_embd as u64, kda_hd as u64], &ga32);
            b.add_f32_tensor(format!("blk.{il}.ssm_g_b.weight"), vec![kda_hd as u64, d_inner as u64], &gb32);
            b.add_f32_tensor(format!("blk.{il}.ssm_norm.weight"), vec![kda_hd as u64], &sn32);

            OracleLayerAttnF64::Kda(OracleKdaWeightsF64 {
                n_embd,
                n_heads: n_head,
                head_dim: kda_hd,
                d_conv: 4,
                w_q: wq64,
                w_k: wk64,
                w_v: wv64,
                w_o: wo64,
                conv_q: cq64,
                conv_k: ck64,
                conv_v: cv64,
                w_f_a: fa64,
                w_f_b: fb64,
                dt_bias: dt64,
                ssm_a: sa64,
                w_beta: bt64,
                w_g_a: ga64,
                w_g_b: gb64,
                o_norm: sn64,
            })
        } else {
            OracleLayerAttnF64::DsaMla(add_dsa_mla_tensors(
                &mut b, &mut rng, il, n_embd, n_head, q_lora, kv_lora, qk_nope, 0, v_hd,
                idx_heads, idx_hd, kpool, true, true,
            ))
        };

        let mlp = if il == 0 {
            let (dg32, dg64) = rand_f32_vec(&mut rng, dense_inter * n_embd, 0.25);
            let (du32, du64) = rand_f32_vec(&mut rng, dense_inter * n_embd, 0.25);
            let (dd32, dd64) = rand_f32_vec(&mut rng, n_embd * dense_inter, 0.25);
            b.add_f32_tensor(
                format!("blk.{il}.ffn_gate.weight"),
                vec![n_embd as u64, dense_inter as u64],
                &dg32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_up.weight"),
                vec![n_embd as u64, dense_inter as u64],
                &du32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_down.weight"),
                vec![dense_inter as u64, n_embd as u64],
                &dd32,
            );
            OracleMlpF64::Dense {
                w_gate: dg64,
                w_up: du64,
                w_down: dd64,
                inter_dim: dense_inter,
                swiglu_limit: GLM53_FLASH_SWIGLU_LIMIT as f64,
            }
        } else {
            OracleMlpF64::SparseMoE(add_moe_tensors_f32(
                &mut b,
                &mut rng,
                il,
                n_embd,
                n_expert,
                n_ff_exp,
                GLM53_FLASH_SWIGLU_LIMIT as f64,
            ))
        };

        layers.push(OracleLayerF64 {
            attn_norm: an64,
            ffn_norm: fn64,
            mhc,
            attn,
            mlp,
        });
    }

    let bid = n_layer;
    let (eh32, eh64) = rand_f32_vec(&mut rng, n_embd * (2 * n_embd), 0.22);
    let (en32, en64) = rand_pos_norm(&mut rng, n_embd);
    let (hn32, hn64) = rand_pos_norm(&mut rng, n_embd);
    let (shn32, shn64) = rand_pos_norm(&mut rng, n_embd);
    let (man32, man64) = rand_pos_norm(&mut rng, n_embd);
    let (mfn32, mfn64) = rand_pos_norm(&mut rng, n_embd);
    b.add_f32_tensor(
        format!("blk.{bid}.nextn.eh_proj.weight"),
        vec![(2 * n_embd) as u64, n_embd as u64],
        &eh32,
    );
    b.add_f32_tensor(format!("blk.{bid}.nextn.enorm.weight"), vec![n_embd as u64], &en32);
    b.add_f32_tensor(format!("blk.{bid}.nextn.hnorm.weight"), vec![n_embd as u64], &hn32);
    b.add_f32_tensor(format!("blk.{bid}.nextn.shared_head_norm.weight"), vec![n_embd as u64], &shn32);
    b.add_f32_tensor(format!("blk.{bid}.attn_norm.weight"), vec![n_embd as u64], &man32);
    b.add_f32_tensor(format!("blk.{bid}.ffn_norm.weight"), vec![n_embd as u64], &mfn32);
    let mtp_attn = add_dsa_mla_tensors(
        &mut b, &mut rng, bid, n_embd, n_head, q_lora, kv_lora, qk_nope, 0, v_hd, idx_heads,
        idx_hd, kpool, true, true,
    );
    let mtp_moe = add_moe_tensors_f32(
        &mut b,
        &mut rng,
        bid,
        n_embd,
        n_expert,
        n_ff_exp,
        GLM53_FLASH_SWIGLU_LIMIT as f64,
    );

    let model = OracleGlm53Model {
        is_glm5_next: true,
        n_embd,
        vocab_size,
        n_head,
        q_lora_rank: q_lora,
        kv_lora_rank: kv_lora,
        qk_nope_head_dim: qk_nope,
        qk_rope_head_dim: 0,
        v_head_dim: v_hd,
        rms_eps: GLM53_DEFAULT_RMS_EPS as f64,
        ln_eps: GLM53_DEFAULT_LN_EPS as f64,
        rope_theta: 0.0,
        kda_gate_lower_bound: GLM53_FLASH_KDA_GATE_LOWER_BOUND as f64,
        indexer_n_head: idx_heads,
        indexer_head_dim: idx_hd,
        indexer_top_k: idx_topk,
        indexer_kpool: kpool,
        indexer_kpool_select_tail: true,
        hc_sinkhorn_iters: GLM53_FLASH_HC_SINKHORN_ITERS,
        hc_eps: GLM53_FLASH_HC_EPS as f64,
        n_expert_used,
        n_ff_exp,
        routed_scaling_factor: GLM53_DEFAULT_ROUTED_SCALE as f64,
        norm_topk_prob: true,
        token_embd: emb64,
        output_norm: on64,
        output: out64,
        layers,
        mtp: Some(OracleMtpF64 {
            eh_proj: eh64,
            enorm: en64,
            hnorm: hn64,
            shared_head_norm: Some(shn64),
            attn_norm: man64,
            ffn_norm: mfn64,
            attn: mtp_attn,
            moe: mtp_moe,
        }),
    };

    (b.finish(), model)
}

fn build_synth_glm_dsa_4l_mtp(seed: u64) -> (Vec<u8>, OracleGlm53Model) {
    let mut rng = SimRng::new(seed ^ 0x6153_5E02_7777);
    let n_layer = 4usize;
    let n_embd = 16usize;
    let vocab_size = 24usize;
    let n_head = 4usize;
    let q_lora = 8usize;
    let kv_lora = 8usize;
    let qk_nope = 8usize;
    let qk_rope = 4usize;
    let v_hd = 8usize;
    let idx_heads = 4usize;
    let idx_hd = 8usize;
    let idx_topk = 4usize;
    let dense_inter = 24usize;
    let n_expert = 6usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 16usize;
    let idx_types = [true, true, false, false];

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "glm-dsa");
    b.kv_u32("glm-dsa.block_count", 5);
    b.kv_u32("glm-dsa.nextn_predict_layers", 1);
    b.kv_u32("glm-dsa.embedding_length", n_embd as u32);
    b.kv_u32("glm-dsa.vocab_size", vocab_size as u32);
    b.kv_u32("glm-dsa.context_length", 64);
    b.kv_u32("glm-dsa.attention.head_count", n_head as u32);
    b.kv_u32("glm-dsa.attention.head_count_kv", 1);
    b.kv_u32("glm-dsa.attention.q_lora_rank", q_lora as u32);
    b.kv_u32("glm-dsa.attention.kv_lora_rank", kv_lora as u32);
    b.kv_u32("glm-dsa.attention.key_length_mla", (qk_nope + qk_rope) as u32);
    b.kv_u32("glm-dsa.attention.value_length_mla", v_hd as u32);
    b.kv_u32("glm-dsa.rope.dimension_count", qk_rope as u32);
    b.kv_f32("glm-dsa.rope.freq_base", GLM53_744B_ROPE_THETA);
    b.kv_f32("glm-dsa.attention.layer_norm_rms_epsilon", GLM53_DEFAULT_RMS_EPS);
    b.kv_f32("glm-dsa.attention.layer_norm_epsilon", GLM53_DEFAULT_LN_EPS);
    b.kv_u32("glm-dsa.attention.indexer.head_count", idx_heads as u32);
    b.kv_u32("glm-dsa.attention.indexer.key_length", idx_hd as u32);
    b.kv_u32("glm-dsa.attention.indexer.top_k", idx_topk as u32);
    b.kv_bool_arr("glm-dsa.attention.indexer.types", &idx_types);
    b.kv_u32("glm-dsa.leading_dense_block_count", 1);
    b.kv_u32("glm-dsa.feed_forward_length", dense_inter as u32);
    b.kv_u32("glm-dsa.expert_count", n_expert as u32);
    b.kv_u32("glm-dsa.expert_used_count", n_expert_used as u32);
    b.kv_u32("glm-dsa.expert_shared_count", 1);
    b.kv_u32("glm-dsa.expert_feed_forward_length", n_ff_exp as u32);
    b.kv_f32("glm-dsa.expert_weights_scale", GLM53_DEFAULT_ROUTED_SCALE);
    b.kv_bool("glm-dsa.expert_weights_norm", true);
    b.kv_str("tokenizer.ggml.pre", "glm4");

    let (emb32, emb64) = rand_f32_vec(&mut rng, vocab_size * n_embd, 0.35);
    b.add_f32_tensor("token_embd.weight", vec![n_embd as u64, vocab_size as u64], &emb32);
    let (on32, on64) = rand_pos_norm(&mut rng, n_embd);
    b.add_f32_tensor("output_norm.weight", vec![n_embd as u64], &on32);
    let (out32, out64) = rand_f32_vec(&mut rng, vocab_size * n_embd, 0.25);
    b.add_f32_tensor("output.weight", vec![n_embd as u64, vocab_size as u64], &out32);

    let mut layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let (an32, an64) = rand_pos_norm(&mut rng, n_embd);
        let (fn32, fn64) = rand_pos_norm(&mut rng, n_embd);
        b.add_f32_tensor(format!("blk.{il}.attn_norm.weight"), vec![n_embd as u64], &an32);
        b.add_f32_tensor(format!("blk.{il}.ffn_norm.weight"), vec![n_embd as u64], &fn32);

        let attn = OracleLayerAttnF64::DsaMla(add_dsa_mla_tensors(
            &mut b,
            &mut rng,
            il,
            n_embd,
            n_head,
            q_lora,
            kv_lora,
            qk_nope,
            qk_rope,
            v_hd,
            idx_heads,
            idx_hd,
            1,
            idx_types[il],
            false,
        ));
        let mlp = if il == 0 {
            let (dg32, dg64) = rand_f32_vec(&mut rng, dense_inter * n_embd, 0.25);
            let (du32, du64) = rand_f32_vec(&mut rng, dense_inter * n_embd, 0.25);
            let (dd32, dd64) = rand_f32_vec(&mut rng, n_embd * dense_inter, 0.25);
            b.add_f32_tensor(
                format!("blk.{il}.ffn_gate.weight"),
                vec![n_embd as u64, dense_inter as u64],
                &dg32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_up.weight"),
                vec![n_embd as u64, dense_inter as u64],
                &du32,
            );
            b.add_f32_tensor(
                format!("blk.{il}.ffn_down.weight"),
                vec![dense_inter as u64, n_embd as u64],
                &dd32,
            );
            OracleMlpF64::Dense {
                w_gate: dg64,
                w_up: du64,
                w_down: dd64,
                inter_dim: dense_inter,
                swiglu_limit: 0.0,
            }
        } else {
            OracleMlpF64::SparseMoE(add_moe_tensors_f32(&mut b, &mut rng, il, n_embd, n_expert, n_ff_exp, 0.0))
        };
        layers.push(OracleLayerF64 {
            attn_norm: an64,
            ffn_norm: fn64,
            mhc: None,
            attn,
            mlp,
        });
    }

    let bid = n_layer;
    let (eh32, eh64) = rand_f32_vec(&mut rng, n_embd * (2 * n_embd), 0.22);
    let (en32, en64) = rand_pos_norm(&mut rng, n_embd);
    let (hn32, hn64) = rand_pos_norm(&mut rng, n_embd);
    let (shn32, shn64) = rand_pos_norm(&mut rng, n_embd);
    let (man32, man64) = rand_pos_norm(&mut rng, n_embd);
    let (mfn32, mfn64) = rand_pos_norm(&mut rng, n_embd);
    b.add_f32_tensor(
        format!("blk.{bid}.nextn.eh_proj.weight"),
        vec![(2 * n_embd) as u64, n_embd as u64],
        &eh32,
    );
    b.add_f32_tensor(format!("blk.{bid}.nextn.enorm.weight"), vec![n_embd as u64], &en32);
    b.add_f32_tensor(format!("blk.{bid}.nextn.hnorm.weight"), vec![n_embd as u64], &hn32);
    b.add_f32_tensor(format!("blk.{bid}.nextn.shared_head_norm.weight"), vec![n_embd as u64], &shn32);
    b.add_f32_tensor(format!("blk.{bid}.attn_norm.weight"), vec![n_embd as u64], &man32);
    b.add_f32_tensor(format!("blk.{bid}.ffn_norm.weight"), vec![n_embd as u64], &mfn32);
    let mtp_attn = add_dsa_mla_tensors(
        &mut b, &mut rng, bid, n_embd, n_head, q_lora, kv_lora, qk_nope, qk_rope, v_hd, idx_heads,
        idx_hd, 1, false, false,
    );
    let mtp_moe = add_moe_tensors_f32(&mut b, &mut rng, bid, n_embd, n_expert, n_ff_exp, 0.0);

    let model = OracleGlm53Model {
        is_glm5_next: false,
        n_embd,
        vocab_size,
        n_head,
        q_lora_rank: q_lora,
        kv_lora_rank: kv_lora,
        qk_nope_head_dim: qk_nope,
        qk_rope_head_dim: qk_rope,
        v_head_dim: v_hd,
        rms_eps: GLM53_DEFAULT_RMS_EPS as f64,
        ln_eps: GLM53_DEFAULT_LN_EPS as f64,
        rope_theta: GLM53_744B_ROPE_THETA as f64,
        kda_gate_lower_bound: f64::NEG_INFINITY,
        indexer_n_head: idx_heads,
        indexer_head_dim: idx_hd,
        indexer_top_k: idx_topk,
        indexer_kpool: 1,
        indexer_kpool_select_tail: false,
        hc_sinkhorn_iters: 0,
        hc_eps: 0.0,
        n_expert_used,
        n_ff_exp,
        routed_scaling_factor: GLM53_DEFAULT_ROUTED_SCALE as f64,
        norm_topk_prob: true,
        token_embd: emb64,
        output_norm: on64,
        output: out64,
        layers,
        mtp: Some(OracleMtpF64 {
            eh_proj: eh64,
            enorm: en64,
            hnorm: hn64,
            shared_head_norm: Some(shn64),
            attn_norm: man64,
            ffn_norm: mfn64,
            attn: mtp_attn,
            moe: mtp_moe,
        }),
    };

    (b.finish(), model)
}

fn verify_fixture_e2e(
    seed: u64,
    tag: &str,
    expected_arch: Glm53Arch,
    bytes: Vec<u8>,
    oracle: OracleGlm53Model,
    decode_steps: usize,
    pool: &PinnedWorkerPool,
) -> Result<u64, SimFailure> {
    let scenario = "glm53_synth_gguf_e2e";
    let guard = TempFileGuard::new(tag, seed, "gguf");
    std::fs::write(guard.path(), &bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write synth GGUF", e.to_string()))?;

    let gguf = GgufModel::open(guard.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "GgufModel::open", e.to_string()))?;
    let cfg = Glm53Config::from_gguf(&gguf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "Glm53Config::from_gguf", e.to_string()))?;
    let _tmap = Glm53TensorMap::from_gguf(&gguf, &cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "Glm53TensorMap::from_gguf", e.to_string()))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        cfg.arch == expected_arch && cfg.has_mtp(),
        "parsed synthetic GGUF arch and MTP match fixture",
        || format!("tag={tag} arch={:?} mtp={}", cfg.arch, cfg.has_mtp()),
    )?;

    let model = Glm53CpuModel::from_gguf(&gguf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "Glm53CpuModel::from_gguf", e))?;
    let mut st_prod = Glm53CpuState::new(&model.cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "Glm53CpuState::new", e))?;
    let mut st_par = Glm53CpuState::new(&model.cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "Glm53CpuState::new par", e))?;
    let mut st_ref = OracleGlm53State::new(&oracle);

    let tok0_orig = (seed as usize) % oracle.vocab_size;
    let mut cur_tok = tok0_orig;
    let mut logits_pos0_orig = Vec::new();
    let mut checks = 1u64;

    for pos in 0..decode_steps {
        let snap_pre = st_prod.snapshot();
        let (logits_prod, h_prod, tel) = model
            .forward_token(cur_tok, pos, &mut st_prod, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, pos as u64, "forward_token", e))?;
        let (logits_par, _, _) = model
            .forward_token(cur_tok, pos, &mut st_par, Some(pool))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, pos as u64, "forward_token par", e))?;
        let (logits_ref, h_ref) = oracle.forward_token(cur_tok, pos, &mut st_ref);

        if pos == 0 {
            logits_pos0_orig = logits_prod.clone();
        }
        if pos == 4 {
            st_prod
                .rollback(&snap_pre)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40, "rollback", e))?;
            let (logits_replay, _, _) = model
                .forward_token(cur_tok, pos, &mut st_prod, None)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 41, "rollback replay", e))?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                42,
                logits_replay == logits_prod,
                "Glm53CpuState::rollback + replay produces bit-exact logits across KDA/kpool/MLA",
                || format!("tag={tag} pos={pos} rollback replay mismatch"),
            )?;
            checks += 1;
        }

        let prod64: Vec<f64> = logits_prod.iter().map(|&v| v as f64).collect();
        let par64: Vec<f64> = logits_par.iter().map(|&v| v as f64).collect();
        let rel = rel_l2_f64(&prod64, &logits_ref);
        let par_rel = rel_l2_f64(&par64, &prod64);
        let top1_prod = argmax_f32(&logits_prod);
        let top1_ref = argmax_f64(&logits_ref);

        check_invariant(
            SUITE,
            scenario,
            seed,
            pos as u64,
            rel <= 1e-4 && par_rel <= 1e-6 && top1_prod == top1_ref && tel.moe.routed_evals == 6,
            "synthetic 4L GLM-5.3 trunk E2E matches pure-f64 oracle (rel_l2 <= 1e-4, exact greedy top-1)",
            || {
                format!(
                    "tag={tag} pos={pos} rel={rel:.3e} par_rel={par_rel:.3e} top1={top1_prod}/{top1_ref} evals={}",
                    tel.moe.routed_evals
                )
            },
        )?;

        let (mtp_prod, _) = model
            .forward_mtp_token(top1_ref, &h_prod, pos, &mut st_prod, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (60 + pos) as u64, "forward_mtp_token", e))?;
        let (mtp_ref, _) = oracle.forward_mtp_token(top1_ref, &h_ref, pos, &mut st_ref);
        let mtp64: Vec<f64> = mtp_prod.iter().map(|&v| v as f64).collect();
        let mtp_rel = rel_l2_f64(&mtp64, &mtp_ref);
        let mtp_top1_prod = argmax_f32(&mtp_prod);
        let mtp_top1_ref = argmax_f64(&mtp_ref);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (80 + pos) as u64,
            mtp_rel <= 1e-4 && mtp_top1_prod == mtp_top1_ref,
            "synthetic GLM-5.3 MTP block matches pure-f64 oracle (rel_l2 <= 1e-4, exact greedy top-1)",
            || {
                format!(
                    "tag={tag} pos={pos} mtp_rel={mtp_rel:.3e} top1={mtp_top1_prod}/{mtp_top1_ref}"
                )
            },
        )?;

        cur_tok = top1_ref;
        checks += 2;
    }

    st_prod.reset();
    let (logits_reset0, _, _) = model
        .forward_token(tok0_orig, 0, &mut st_prod, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 99, "reset replay", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        99,
        logits_reset0 == logits_pos0_orig,
        "Glm53CpuState::reset + replay produces bit-exact step-0 logits",
        || format!("tag={tag} reset replay diverged"),
    )?;
    checks += 1;

    Ok(checks)
}

fn verify_quant_r4_moe_gguf(seed: u64, pool: &PinnedWorkerPool) -> Result<u64, SimFailure> {
    let scenario = "glm53_quant_r4_gguf_e2e";
    let mut rng = SimRng::new(seed ^ 0x6153_0A07_9999);
    let n_embd = 256usize;
    let vocab_size = 8usize;
    let n_head = 4usize;
    let q_lora = 16usize;
    let kv_lora = 16usize;
    let qk_nope = 8usize;
    let qk_rope = 4usize;
    let v_hd = 8usize;
    let idx_heads = 4usize;
    let idx_hd = 8usize;
    let n_expert = 4usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 256usize;

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "glm-dsa");
    b.kv_u32("glm-dsa.block_count", 1);
    b.kv_u32("glm-dsa.nextn_predict_layers", 0);
    b.kv_u32("glm-dsa.embedding_length", n_embd as u32);
    b.kv_u32("glm-dsa.vocab_size", vocab_size as u32);
    b.kv_u32("glm-dsa.context_length", 32);
    b.kv_u32("glm-dsa.attention.head_count", n_head as u32);
    b.kv_u32("glm-dsa.attention.head_count_kv", 1);
    b.kv_u32("glm-dsa.attention.q_lora_rank", q_lora as u32);
    b.kv_u32("glm-dsa.attention.kv_lora_rank", kv_lora as u32);
    b.kv_u32("glm-dsa.attention.key_length_mla", (qk_nope + qk_rope) as u32);
    b.kv_u32("glm-dsa.attention.value_length_mla", v_hd as u32);
    b.kv_u32("glm-dsa.rope.dimension_count", qk_rope as u32);
    b.kv_f32("glm-dsa.rope.freq_base", GLM53_744B_ROPE_THETA);
    b.kv_f32("glm-dsa.attention.layer_norm_rms_epsilon", GLM53_DEFAULT_RMS_EPS);
    b.kv_f32("glm-dsa.attention.layer_norm_epsilon", GLM53_DEFAULT_LN_EPS);
    b.kv_u32("glm-dsa.attention.indexer.head_count", idx_heads as u32);
    b.kv_u32("glm-dsa.attention.indexer.key_length", idx_hd as u32);
    b.kv_u32("glm-dsa.attention.indexer.top_k", 4);
    b.kv_bool_arr("glm-dsa.attention.indexer.types", &[true]);
    b.kv_u32("glm-dsa.leading_dense_block_count", 0);
    b.kv_u32("glm-dsa.feed_forward_length", 256);
    b.kv_u32("glm-dsa.expert_count", n_expert as u32);
    b.kv_u32("glm-dsa.expert_used_count", n_expert_used as u32);
    b.kv_u32("glm-dsa.expert_shared_count", 1);
    b.kv_u32("glm-dsa.expert_feed_forward_length", n_ff_exp as u32);
    b.kv_f32("glm-dsa.expert_weights_scale", GLM53_DEFAULT_ROUTED_SCALE);
    b.kv_bool("glm-dsa.expert_weights_norm", true);

    let (emb32, emb64) = rand_f32_vec(&mut rng, vocab_size * n_embd, 0.2);
    b.add_f32_tensor("token_embd.weight", vec![n_embd as u64, vocab_size as u64], &emb32);
    let (on32, on64) = rand_pos_norm(&mut rng, n_embd);
    b.add_f32_tensor("output_norm.weight", vec![n_embd as u64], &on32);
    let (out32, out64) = rand_f32_vec(&mut rng, vocab_size * n_embd, 0.15);
    b.add_f32_tensor("output.weight", vec![n_embd as u64, vocab_size as u64], &out32);

    let (an32, an64) = rand_pos_norm(&mut rng, n_embd);
    let (fn32, fn64) = rand_pos_norm(&mut rng, n_embd);
    b.add_f32_tensor("blk.0.attn_norm.weight", vec![n_embd as u64], &an32);
    b.add_f32_tensor("blk.0.ffn_norm.weight", vec![n_embd as u64], &fn32);
    let attn = OracleLayerAttnF64::DsaMla(add_dsa_mla_tensors(
        &mut b, &mut rng, 0, n_embd, n_head, q_lora, kv_lora, qk_nope, qk_rope, v_hd, idx_heads,
        idx_hd, 1, true, false,
    ));

    let (rt32, rt64) = rand_f32_vec(&mut rng, n_expert * n_embd, 0.25);
    let (rb32, rb64) = rand_f32_vec(&mut rng, n_expert, 0.15);
    b.add_f32_tensor("blk.0.ffn_gate_inp.weight", vec![n_embd as u64, n_expert as u64], &rt32);
    b.add_f32_tensor("blk.0.exp_probs_b.bias", vec![n_expert as u64], &rb32);

    let gate_raw = fill_valid_quant_bytes(&mut rng, GgmlType::IQ2_XXS, n_expert * n_ff_exp, n_embd);
    let up_raw = fill_valid_quant_bytes(&mut rng, GgmlType::IQ3_S, n_expert * n_ff_exp, n_embd);
    let down_raw = fill_valid_quant_bytes(&mut rng, GgmlType::IQ4_XS, n_expert * n_embd, n_ff_exp);

    let deq_stack = |raw: &[u8], ty: GgmlType, rows: usize, cols: usize| -> Vec<Vec<f64>> {
        let rb = ty.nbytes(cols).unwrap();
        let slice_b = rows * rb;
        (0..n_expert)
            .map(|e| {
                let mut m = Vec::with_capacity(rows * cols);
                for r in 0..rows {
                    let off = e * slice_b + r * rb;
                    m.extend_from_slice(&independent_dequant_f64(ty, &raw[off..off + rb], cols));
                }
                m
            })
            .collect()
    };
    let g_ora = deq_stack(&gate_raw, GgmlType::IQ2_XXS, n_ff_exp, n_embd);
    let u_ora = deq_stack(&up_raw, GgmlType::IQ3_S, n_ff_exp, n_embd);
    let d_ora = deq_stack(&down_raw, GgmlType::IQ4_XS, n_embd, n_ff_exp);
    let experts: Vec<OracleExpertF64> = (0..n_expert)
        .map(|e| OracleExpertF64 {
            w_gate: g_ora[e].clone(),
            w_up: u_ora[e].clone(),
            w_down: d_ora[e].clone(),
        })
        .collect();

    b.add_raw_tensor(
        "blk.0.ffn_gate_exps.weight",
        vec![n_embd as u64, n_ff_exp as u64, n_expert as u64],
        GgmlType::IQ2_XXS,
        gate_raw,
    );
    b.add_raw_tensor(
        "blk.0.ffn_up_exps.weight",
        vec![n_embd as u64, n_ff_exp as u64, n_expert as u64],
        GgmlType::IQ3_S,
        up_raw,
    );
    b.add_raw_tensor(
        "blk.0.ffn_down_exps.weight",
        vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
        GgmlType::IQ4_XS,
        down_raw,
    );

    let (sg32, sg64) = rand_f32_vec(&mut rng, n_ff_exp * n_embd, 0.1);
    let (su32, su64) = rand_f32_vec(&mut rng, n_ff_exp * n_embd, 0.1);
    let (sd32, sd64) = rand_f32_vec(&mut rng, n_embd * n_ff_exp, 0.1);
    b.add_f32_tensor("blk.0.ffn_gate_shexp.weight", vec![n_embd as u64, n_ff_exp as u64], &sg32);
    b.add_f32_tensor("blk.0.ffn_up_shexp.weight", vec![n_embd as u64, n_ff_exp as u64], &su32);
    b.add_f32_tensor("blk.0.ffn_down_shexp.weight", vec![n_ff_exp as u64, n_embd as u64], &sd32);

    let oracle = OracleGlm53Model {
        is_glm5_next: false,
        n_embd,
        vocab_size,
        n_head,
        q_lora_rank: q_lora,
        kv_lora_rank: kv_lora,
        qk_nope_head_dim: qk_nope,
        qk_rope_head_dim: qk_rope,
        v_head_dim: v_hd,
        rms_eps: GLM53_DEFAULT_RMS_EPS as f64,
        ln_eps: GLM53_DEFAULT_LN_EPS as f64,
        rope_theta: GLM53_744B_ROPE_THETA as f64,
        kda_gate_lower_bound: f64::NEG_INFINITY,
        indexer_n_head: idx_heads,
        indexer_head_dim: idx_hd,
        indexer_top_k: 4,
        indexer_kpool: 1,
        indexer_kpool_select_tail: false,
        hc_sinkhorn_iters: 0,
        hc_eps: 0.0,
        n_expert_used,
        n_ff_exp,
        routed_scaling_factor: GLM53_DEFAULT_ROUTED_SCALE as f64,
        norm_topk_prob: true,
        token_embd: emb64,
        output_norm: on64,
        output: out64,
        layers: vec![OracleLayerF64 {
            attn_norm: an64,
            ffn_norm: fn64,
            mhc: None,
            attn,
            mlp: OracleMlpF64::SparseMoE(OracleMoeLayerF64 {
                router: rt64,
                bias: Some(rb64),
                experts,
                shared: OracleExpertF64 {
                    w_gate: sg64,
                    w_up: su64,
                    w_down: sd64,
                },
                swiglu_limit_exp: 0.0,
                swiglu_limit_shexp: 0.0,
            }),
        }],
        mtp: None,
    };

    let guard = TempFileGuard::new("glm53_quant_r4", seed, "gguf");
    std::fs::write(guard.path(), &b.finish())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write quant GGUF", e.to_string()))?;
    let gguf = GgufModel::open(guard.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "open quant GGUF", e.to_string()))?;
    let model = Glm53CpuModel::from_gguf(&gguf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "from_gguf quant", e))?;
    let mut st_seq = Glm53CpuState::new(&model.cfg).unwrap();
    let mut st_par = Glm53CpuState::new(&model.cfg).unwrap();
    let mut st_ref = OracleGlm53State::new(&oracle);

    let tok = (seed as usize) % vocab_size;
    let (l_seq, _, _) = model
        .forward_token(tok, 0, &mut st_seq, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "forward_token seq", e))?;
    let (l_par, _, _) = model
        .forward_token(tok, 0, &mut st_par, Some(pool))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "forward_token par", e))?;
    let seq64: Vec<f64> = l_seq.iter().map(|&v| v as f64).collect();
    let (l_ref, _) = oracle.forward_token_q8k_routed_f64(tok, 0, &mut st_ref, &seq64);
    let rel = rel_l2_f64(&seq64, &l_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        l_seq.iter().all(|v| v.is_finite()) && l_seq == l_par && rel <= 1e-4,
        "IQ2_XXS/IQ3_S/IQ4_XS _R4 GGUF E2E is bit-exact parallel vs seq and matches independent Q8_K pure-f64 oracle within 1e-4",
        || format!("rel={rel:.3e}"),
    )?;

    Ok(1)
}

pub(super) fn run_synth_gguf_e2e_diff(
    seed: u64,
    pool: &PinnedWorkerPool,
) -> Result<u64, SimFailure> {
    let mut checks = 0u64;
    let (flash_bytes, flash_oracle) = build_synth_glm5_next_4l_mtp(seed);
    checks += verify_fixture_e2e(
        seed,
        "glm53_flash_4l",
        Glm53Arch::Glm5Next,
        flash_bytes,
        flash_oracle,
        9,
        pool,
    )?;

    let (full_bytes, full_oracle) = build_synth_glm_dsa_4l_mtp(seed);
    checks += verify_fixture_e2e(
        seed,
        "glm53_744b_4l",
        Glm53Arch::GlmDsa,
        full_bytes,
        full_oracle,
        7,
        pool,
    )?;

    checks += verify_quant_r4_moe_gguf(seed, pool)?;
    Ok(checks)
}
