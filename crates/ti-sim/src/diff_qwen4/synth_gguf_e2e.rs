use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_qwen4::config::{
    plan_qwen4_vram_budget, Qwen4BudgetInput, Qwen4Config, Qwen4KvQuant, Qwen4RuntimeConfig,
    Qwen4TensorMap, Qwen4Variant, DEFAULT_PLE_MULTIPLIERS, VRAM_HARD_CAP_MIB, ZONE_A_HARD_CAP_MIB,
};
use ti_qwen4::cpu_iq::Qwen4CpuPool;
use ti_qwen4::moe::{uses_q8_1_activation, CpuMoeDispatch};
use ti_qwen4::ple::{ple_hash_sequence, PleConvState, PleHashConfig, PleTable};
use ti_qwen4::quants::{quantize_row_q8_1, quantize_row_q8_k, BlockQ8K, BlockQ8_1, QK8_1, QK_K};

use crate::harness::{
    check_invariant, par_join, phys_cores, sim_threads, try_par_map_indexed, with_pinned_pool,
    SimFailure, SimRng, TempFileGuard,
};
use crate::oracle_quants::independent_dequant_f64;

use super::oracle::{
    hc_mix_split_f64, matvec_f64, moe_step_f64, silu_f64, MiniQwen4Model, MiniQwen4State,
    OracleGdnWeights, OracleLayerWeights, OracleMixerWeights, OracleMoeWeights, OracleMtpWeights,
    OraclePleHashConfig, OraclePleWeights, OracleQsaWeights,
};
use super::quants_r4::{dot_f64_q8_1, dot_f64_q8k, make_quant_matrix};
use super::SUITE;

fn rel_l2_f64(got: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let d = g - e;
        diff_sq += d * d;
        ref_sq += e * e;
    }
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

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

    fn kv_u64_arr(&mut self, k: &str, vals: &[u64]) {
        Self::write_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&9u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&10u32.to_le_bytes());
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

    fn add_tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, ty: GgmlType, data: Vec<u8>) {
        self.tensors.push((name.into(), dims, ty, data));
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.kv_count.to_le_bytes());
        out.extend_from_slice(&self.kv_buf);

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cur_off = 0usize;
        for (name, dims, ty, data) in &self.tensors {
            offsets.push(cur_off);
            Self::write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&(cur_off as u64).to_le_bytes());
            cur_off = (cur_off + data.len() + 31) & !31;
        }

        let hdr_pad = (32 - (out.len() % 32)) % 32;
        out.resize(out.len() + hdr_pad, 0u8);
        let data_start = out.len();
        out.resize(data_start + cur_off, 0u8);
        for (idx, (_, _, _, data)) in self.tensors.iter().enumerate() {
            let s = data_start + offsets[idx];
            out[s..s + data.len()].copy_from_slice(data);
        }
        out
    }
}

fn make_f32_vec_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_norm_f32(rng: &mut SimRng, n: usize) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| 0.85 + rng.next_f32() * 0.3).collect();
    make_f32_vec_bytes(&vals)
}

fn make_small_f32(rng: &mut SimRng, n: usize, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| rng.signed_f32(scale)).collect();
    make_f32_vec_bytes(&vals)
}

fn make_small_quant(rng: &mut SimRng, ty: GgmlType, n_rows: usize, k_cols: usize, scale: f32) -> Vec<u8> {
    match ty {
        GgmlType::F32 => make_small_f32(rng, n_rows * k_cols, scale),
        GgmlType::BF16 => {
            let mut out = Vec::with_capacity(n_rows * k_cols * 2);
            for _ in 0..(n_rows * k_cols) {
                let b = ti_qwen4::quants::f32_to_bf16(rng.signed_f32(scale));
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        }
        _ => make_quant_matrix(rng, ty, n_rows, k_cols),
    }
}

fn dequant_gguf_2d_f64(gm: &GgufModel, name: &str, n_rows: usize, k_cols: usize) -> Result<Vec<f64>, String> {
    let info = gm
        .tensor_info(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let raw = gm
        .tensor_bytes(name)
        .ok_or_else(|| format!("missing bytes {name}"))?;
    let rb = info.ggml_type.nbytes(k_cols).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(n_rows * k_cols);
    for r in 0..n_rows {
        let row = &raw[r * rb..(r + 1) * rb];
        out.extend_from_slice(&independent_dequant_f64(info.ggml_type, row, k_cols));
    }
    Ok(out)
}

fn dequant_gguf_1d_f64(gm: &GgufModel, name: &str, len: usize) -> Result<Vec<f64>, String> {
    dequant_gguf_2d_f64(gm, name, 1, len)
}

fn dequant_gguf_3d_exps_f64(
    gm: &GgufModel,
    name: &str,
    n_expert: usize,
    n_rows: usize,
    k_cols: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let info = gm
        .tensor_info(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let raw = gm
        .tensor_bytes(name)
        .ok_or_else(|| format!("missing bytes {name}"))?;
    let rb = info.ggml_type.nbytes(k_cols).map_err(|e| e.to_string())?;
    let exp_bytes = n_rows * rb;
    let mut exps = Vec::with_capacity(n_expert);
    for e in 0..n_expert {
        let eb = &raw[e * exp_bytes..(e + 1) * exp_bytes];
        let mut mat = Vec::with_capacity(n_rows * k_cols);
        for r in 0..n_rows {
            mat.extend_from_slice(&independent_dequant_f64(
                info.ggml_type,
                &eb[r * rb..(r + 1) * rb],
                k_cols,
            ));
        }
        exps.push(mat);
    }
    Ok(exps)
}

#[allow(clippy::too_many_arguments)]
fn add_synth_layer(
    b: &mut SynthGgufBuilder,
    rng: &mut SimRng,
    il: usize,
    is_gdn: bool,
    with_ple: bool,
    fused: bool,
    d: usize,
    hc: usize,
    hc_lr: usize,
    ff: usize,
    ff_shexp: usize,
    n_exp: usize,
) {
    let hc_dim = d * hc;
    let s_dim = 4usize;
    let h_k = 2usize;
    let h_v = 4usize;
    let conv_k = 4usize;
    let conv_ch = (2 * h_k + h_v) * s_dim;
    let val_dim = h_v * s_dim;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let hd = 32usize;
    let idx_h = 2usize;
    let idx_dim = 16usize;

    for kind in ["attn", "ffn"] {
        b.add_tensor(
            format!("blk.{il}.hc_{kind}_norm.weight"),
            vec![hc_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, hc_dim),
        );
        if fused {
            b.add_tensor(
                format!("blk.{il}.hc_{kind}_down_inject.weight"),
                vec![hc_dim as u64, (hc_lr + hc) as u64],
                GgmlType::BF16,
                make_small_quant(rng, GgmlType::BF16, hc_lr + hc, hc_dim, 0.12),
            );
        } else {
            b.add_tensor(
                format!("blk.{il}.hc_{kind}_down.weight"),
                vec![hc_dim as u64, hc_lr as u64],
                GgmlType::BF16,
                make_small_quant(rng, GgmlType::BF16, hc_lr, hc_dim, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.hc_{kind}_inject.weight"),
                vec![hc_dim as u64, hc as u64],
                GgmlType::BF16,
                make_small_quant(rng, GgmlType::BF16, hc, hc_dim, 0.12),
            );
        }
        b.add_tensor(
            format!("blk.{il}.hc_{kind}_up.weight"),
            vec![hc_lr as u64, hc_dim as u64],
            GgmlType::BF16,
            make_small_quant(rng, GgmlType::BF16, hc_dim, hc_lr, 0.12),
        );
    }

    if is_gdn {
        if fused {
            b.add_tensor(
                format!("blk.{il}.attn_qkv_gate.weight"),
                vec![d as u64, (conv_ch + val_dim) as u64],
                GgmlType::Q8_0,
                make_small_quant(rng, GgmlType::Q8_0, conv_ch + val_dim, d, 0.1),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_beta_alpha.weight"),
                vec![d as u64, (2 * h_v) as u64],
                GgmlType::BF16,
                make_small_quant(rng, GgmlType::BF16, 2 * h_v, d, 0.1),
            );
        } else {
            b.add_tensor(
                format!("blk.{il}.attn_qkv.weight"),
                vec![d as u64, conv_ch as u64],
                GgmlType::Q8_0,
                make_small_quant(rng, GgmlType::Q8_0, conv_ch, d, 0.1),
            );
            b.add_tensor(
                format!("blk.{il}.attn_gate.weight"),
                vec![d as u64, val_dim as u64],
                GgmlType::Q8_0,
                make_small_quant(rng, GgmlType::Q8_0, val_dim, d, 0.1),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_beta.weight"),
                vec![d as u64, h_v as u64],
                GgmlType::BF16,
                make_small_quant(rng, GgmlType::BF16, h_v, d, 0.1),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_alpha.weight"),
                vec![d as u64, h_v as u64],
                GgmlType::BF16,
                make_small_quant(rng, GgmlType::BF16, h_v, d, 0.1),
            );
        }
        b.add_tensor(
            format!("blk.{il}.ssm_conv1d.weight"),
            vec![conv_k as u64, conv_ch as u64],
            GgmlType::F32,
            make_small_f32(rng, conv_ch * conv_k, 0.15),
        );
        b.add_tensor(
            format!("blk.{il}.ssm_dt.bias"),
            vec![h_v as u64],
            GgmlType::F32,
            make_small_f32(rng, h_v, 0.15),
        );
        let neg_a: Vec<f32> = (0..h_v).map(|_| -(0.2 + rng.next_f32() * 0.25)).collect();
        b.add_tensor(
            format!("blk.{il}.ssm_a"),
            vec![h_v as u64],
            GgmlType::F32,
            make_f32_vec_bytes(&neg_a),
        );
        b.add_tensor(
            format!("blk.{il}.ssm_norm.weight"),
            vec![s_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, s_dim),
        );
        b.add_tensor(
            format!("blk.{il}.ssm_out.weight"),
            vec![val_dim as u64, d as u64],
            GgmlType::BF16,
            make_small_quant(rng, GgmlType::BF16, d, val_dim, 0.12),
        );
    } else {
        b.add_tensor(
            format!("blk.{il}.attn_q.weight"),
            vec![d as u64, (n_head * hd * 2) as u64],
            GgmlType::Q8_0,
            make_small_quant(rng, GgmlType::Q8_0, n_head * hd * 2, d, 0.1),
        );
        b.add_tensor(
            format!("blk.{il}.attn_k.weight"),
            vec![d as u64, (n_head_kv * hd) as u64],
            GgmlType::Q8_0,
            make_small_quant(rng, GgmlType::Q8_0, n_head_kv * hd, d, 0.1),
        );
        b.add_tensor(
            format!("blk.{il}.attn_v.weight"),
            vec![d as u64, (n_head_kv * hd) as u64],
            GgmlType::Q8_0,
            make_small_quant(rng, GgmlType::Q8_0, n_head_kv * hd, d, 0.1),
        );
        b.add_tensor(
            format!("blk.{il}.attn_output.weight"),
            vec![(n_head * hd) as u64, d as u64],
            GgmlType::BF16,
            make_small_quant(rng, GgmlType::BF16, d, n_head * hd, 0.12),
        );
        b.add_tensor(
            format!("blk.{il}.attn_q_norm.weight"),
            vec![hd as u64],
            GgmlType::F32,
            make_norm_f32(rng, hd),
        );
        b.add_tensor(
            format!("blk.{il}.attn_k_norm.weight"),
            vec![hd as u64],
            GgmlType::F32,
            make_norm_f32(rng, hd),
        );
        b.add_tensor(
            format!("blk.{il}.indexer.q_proj.weight"),
            vec![d as u64, (idx_h * idx_dim) as u64],
            GgmlType::BF16,
            make_small_quant(rng, GgmlType::BF16, idx_h * idx_dim, d, 0.12),
        );
        b.add_tensor(
            format!("blk.{il}.indexer.k_proj.weight"),
            vec![d as u64, idx_dim as u64],
            GgmlType::BF16,
            make_small_quant(rng, GgmlType::BF16, idx_dim, d, 0.12),
        );
        b.add_tensor(
            format!("blk.{il}.indexer.q_norm.weight"),
            vec![idx_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, idx_dim),
        );
        b.add_tensor(
            format!("blk.{il}.indexer.k_norm.weight"),
            vec![idx_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, idx_dim),
        );
    }

    if with_ple {
        b.add_tensor(
            format!("blk.{il}.ple_key.weight"),
            vec![d as u64, hc_dim as u64],
            GgmlType::Q8_0,
            make_small_quant(rng, GgmlType::Q8_0, hc_dim, d, 0.1),
        );
        b.add_tensor(
            format!("blk.{il}.ple_value.weight"),
            vec![d as u64, d as u64],
            GgmlType::Q8_0,
            make_small_quant(rng, GgmlType::Q8_0, d, d, 0.1),
        );
        b.add_tensor(
            format!("blk.{il}.ple_norm_key.weight"),
            vec![hc_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, hc_dim),
        );
        b.add_tensor(
            format!("blk.{il}.ple_norm_query.weight"),
            vec![hc_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, hc_dim),
        );
        b.add_tensor(
            format!("blk.{il}.ple_norm_conv.weight"),
            vec![hc_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, hc_dim),
        );
        b.add_tensor(
            format!("blk.{il}.ple_conv1d.weight"),
            vec![4u64, hc_dim as u64],
            GgmlType::F32,
            make_small_f32(rng, hc_dim * 4, 0.15),
        );
    }

    let (g_ty, u_ty, d_ty) = if il == 0 {
        (GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::IQ3_S)
    } else if il == 1 {
        (GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ4_XS)
    } else {
        (GgmlType::IQ4_XS, GgmlType::IQ4_XS, GgmlType::IQ4_NL)
    };
    b.add_tensor(
        format!("blk.{il}.ffn_gate_inp.weight"),
        vec![d as u64, n_exp as u64],
        GgmlType::F32,
        make_small_f32(rng, n_exp * d, 0.15),
    );
    b.add_tensor(
        format!("blk.{il}.ffn_gate_exps.weight"),
        vec![d as u64, ff as u64, n_exp as u64],
        g_ty,
        make_quant_matrix(rng, g_ty, n_exp * ff, d),
    );
    b.add_tensor(
        format!("blk.{il}.ffn_up_exps.weight"),
        vec![d as u64, ff as u64, n_exp as u64],
        u_ty,
        make_quant_matrix(rng, u_ty, n_exp * ff, d),
    );
    b.add_tensor(
        format!("blk.{il}.ffn_down_exps.weight"),
        vec![ff as u64, d as u64, n_exp as u64],
        d_ty,
        make_quant_matrix(rng, d_ty, n_exp * d, ff),
    );
    b.add_tensor(
        format!("blk.{il}.ffn_gate_inp_shexp.weight"),
        vec![d as u64],
        GgmlType::F32,
        make_small_f32(rng, d, 0.15),
    );
    b.add_tensor(
        format!("blk.{il}.ffn_gate_shexp.weight"),
        vec![d as u64, ff_shexp as u64],
        GgmlType::BF16,
        make_small_quant(rng, GgmlType::BF16, ff_shexp, d, 0.12),
    );
    b.add_tensor(
        format!("blk.{il}.ffn_up_shexp.weight"),
        vec![d as u64, ff_shexp as u64],
        GgmlType::BF16,
        make_small_quant(rng, GgmlType::BF16, ff_shexp, d, 0.12),
    );
    b.add_tensor(
        format!("blk.{il}.ffn_down_shexp.weight"),
        vec![ff_shexp as u64, d as u64],
        GgmlType::BF16,
        make_small_quant(rng, GgmlType::BF16, d, ff_shexp, 0.12),
    );
}

fn build_synth_qwen4_gguf(rng: &mut SimRng, fused: bool) -> Vec<u8> {
    let d = 256usize;
    let vocab = 64usize;
    let hc = 2usize;
    let hc_lr = 16usize;
    let hc_dim = d * hc;
    let ff = 256usize;
    let ff_shexp = 64usize;
    let n_exp = 4usize;
    let n_layer_all = if fused { 3usize } else { 2usize };
    let nextn = if fused { 1u32 } else { 0u32 };

    let mut b = SynthGgufBuilder::new();
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_u32("qwen4exp.block_count", n_layer_all as u32);
    b.kv_u32("qwen4exp.nextn_predict_layers", nextn);
    b.kv_u32("qwen4exp.embedding_length", d as u32);
    b.kv_u32("qwen4exp.context_length", 512);
    b.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    b.kv_u32("qwen4exp.full_attention_interval", 2);
    if fused {
        b.kv_bool_arr("qwen4exp.attention.recurrent_layers", &[true, false, false]);
        b.kv_u32_arr("qwen4exp.attention.compress_ratios", &[0, 4, 4]);
    } else {
        b.kv_bool_arr("qwen4exp.attention.recurrent_layers", &[true, false]);
        b.kv_u32_arr("qwen4exp.attention.compress_ratios", &[0, 4]);
    }
    b.kv_u32("qwen4exp.hyper_connection.count", hc as u32);
    b.kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32);
    b.kv_u32("qwen4exp.ssm.state_size", 4);
    b.kv_u32("qwen4exp.ssm.group_count", 2);
    b.kv_u32("qwen4exp.ssm.time_step_rank", 4);
    b.kv_u32("qwen4exp.ssm.inner_size", 16);
    b.kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.kv_u32("qwen4exp.attention.head_count", 4);
    b.kv_u32("qwen4exp.attention.head_count_kv", 2);
    b.kv_u32("qwen4exp.attention.key_length", 32);
    b.kv_u32("qwen4exp.attention.value_length", 32);
    b.kv_u32("qwen4exp.attention.indexer.head_count", 2);
    b.kv_u32("qwen4exp.attention.indexer.key_length", 16);
    b.kv_u32("qwen4exp.attention.indexer.top_k", 8);
    b.kv_u32("qwen4exp.rope.dimension_count", 16);
    b.kv_f32("qwen4exp.rope.freq_base", 10_000_000.0);
    b.kv_u32_arr("qwen4exp.rope.dimension_sections", &[4, 4, 0, 0]);
    b.kv_u32("qwen4exp.expert_count", n_exp as u32);
    b.kv_u32("qwen4exp.expert_used_count", 2);
    b.kv_u32("qwen4exp.expert_feed_forward_length", ff as u32);
    b.kv_u32("qwen4exp.expert_shared_feed_forward_length", ff_shexp as u32);

    b.kv_u32_arr("qwen4exp.ple.layers", &[0]);
    b.kv_u32("qwen4exp.ple.ngram_size", 3);
    b.kv_u32("qwen4exp.ple.heads_per_ngram", 2);
    b.kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.kv_u32("qwen4exp.embedding_length_per_layer_input", 64);
    b.kv_u32("qwen4exp.ple.eos_token_id", 63);
    b.kv_u32("qwen4exp.ple.image_token_id", 62);
    b.kv_u64_arr("qwen4exp.ple.layer_multipliers", &DEFAULT_PLE_MULTIPLIERS);
    b.kv_u32_arr("qwen4exp.ple.head_offsets", &[0, 16, 32, 48]);
    b.kv_u32_arr("qwen4exp.ple.head_vocab_sizes", &[16, 16, 16, 16]);
    b.kv_str("tokenizer.ggml.pre", "qwen4");

    b.add_tensor(
        "token_embd.weight",
        vec![d as u64, vocab as u64],
        GgmlType::Q8_0,
        make_small_quant(rng, GgmlType::Q8_0, vocab, d, 0.25),
    );
    b.add_tensor(
        "output_hc_norm.weight",
        vec![hc_dim as u64],
        GgmlType::F32,
        make_norm_f32(rng, hc_dim),
    );
    b.add_tensor(
        "output_hc_down.weight",
        vec![hc_dim as u64, hc_lr as u64],
        GgmlType::BF16,
        make_small_quant(rng, GgmlType::BF16, hc_lr, hc_dim, 0.12),
    );
    b.add_tensor(
        "output_hc_up.weight",
        vec![hc_lr as u64, hc_dim as u64],
        GgmlType::BF16,
        make_small_quant(rng, GgmlType::BF16, hc_dim, hc_lr, 0.12),
    );
    b.add_tensor(
        "output.weight",
        vec![d as u64, vocab as u64],
        GgmlType::BF16,
        make_small_quant(rng, GgmlType::BF16, vocab, d, 0.2),
    );
    b.add_tensor(
        "per_layer_token_embd.weight",
        vec![64u64, 64u64],
        GgmlType::IQ4_NL,
        make_quant_matrix(rng, GgmlType::IQ4_NL, 64, 64),
    );

    add_synth_layer(&mut b, rng, 0, true, true, fused, d, hc, hc_lr, ff, ff_shexp, n_exp);
    add_synth_layer(&mut b, rng, 1, false, false, fused, d, hc, hc_lr, ff, ff_shexp, n_exp);

    if fused {
        b.add_tensor(
            "blk.2.nextn.enorm.weight",
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32(rng, d),
        );
        b.add_tensor(
            "blk.2.nextn.hnorm.weight",
            vec![hc_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, hc_dim),
        );
        b.add_tensor(
            "blk.2.nextn.eh_proj.weight",
            vec![(2 * d) as u64, d as u64],
            GgmlType::BF16,
            make_small_quant(rng, GgmlType::BF16, d, 2 * d, 0.12),
        );
        b.add_tensor(
            "blk.2.nextn.hc_head_norm.weight",
            vec![hc_dim as u64],
            GgmlType::F32,
            make_norm_f32(rng, hc_dim),
        );
        b.add_tensor(
            "blk.2.nextn.hc_head_down.weight",
            vec![hc_dim as u64, hc_lr as u64],
            GgmlType::BF16,
            make_small_quant(rng, GgmlType::BF16, hc_lr, hc_dim, 0.12),
        );
        b.add_tensor(
            "blk.2.nextn.hc_head_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            GgmlType::BF16,
            make_small_quant(rng, GgmlType::BF16, hc_dim, hc_lr, 0.12),
        );
        add_synth_layer(&mut b, rng, 2, false, false, fused, d, hc, hc_lr, ff, ff_shexp, n_exp);
    }

    b.finish()
}

fn load_layer_oracle_from_gguf(
    gm: &GgufModel,
    cfg: &Qwen4Config,
    il: usize,
    fused: bool,
    ple_table_f64: Option<&[f64]>,
    ple_hash: Option<&OraclePleHashConfig>,
) -> Result<OracleLayerWeights, String> {
    let d = cfg.n_embd;
    let hc = cfg.hc_mult;
    let hc_lr = cfg.hc_low_rank;
    let hc_dim = cfg.hc_dim();

    let load_hc = |kind: &str| -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
        let norm = dequant_gguf_1d_f64(gm, &format!("blk.{il}.hc_{kind}_norm.weight"), hc_dim)?;
        let (down, inject) = if fused {
            let both = dequant_gguf_2d_f64(
                gm,
                &format!("blk.{il}.hc_{kind}_down_inject.weight"),
                hc_lr + hc,
                hc_dim,
            )?;
            let split_at = hc_lr * hc_dim;
            (both[..split_at].to_vec(), both[split_at..].to_vec())
        } else {
            let dn = dequant_gguf_2d_f64(gm, &format!("blk.{il}.hc_{kind}_down.weight"), hc_lr, hc_dim)?;
            let inj = dequant_gguf_2d_f64(gm, &format!("blk.{il}.hc_{kind}_inject.weight"), hc, hc_dim)?;
            (dn, inj)
        };
        let up = dequant_gguf_2d_f64(gm, &format!("blk.{il}.hc_{kind}_up.weight"), hc_dim, hc_lr)?;
        Ok((norm, down, up, inject))
    };

    let (hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject) = load_hc("attn")?;
    let (hc_ffn_norm, hc_ffn_down, hc_ffn_up, hc_ffn_inject) = load_hc("ffn")?;

    let mixer = if cfg.is_gdn(il) {
        let conv_ch = cfg.gdn_conv_ch();
        let val_dim = cfg.gdn_val_dim();
        let h_v = cfg.ssm_time_step_rank;
        let (w_qkv, w_gate) = if fused {
            let both = dequant_gguf_2d_f64(gm, &format!("blk.{il}.attn_qkv_gate.weight"), conv_ch + val_dim, d)?;
            let split_at = conv_ch * d;
            (both[..split_at].to_vec(), both[split_at..].to_vec())
        } else {
            (
                dequant_gguf_2d_f64(gm, &format!("blk.{il}.attn_qkv.weight"), conv_ch, d)?,
                dequant_gguf_2d_f64(gm, &format!("blk.{il}.attn_gate.weight"), val_dim, d)?,
            )
        };
        let (w_beta, w_alpha) = if fused {
            let both = dequant_gguf_2d_f64(gm, &format!("blk.{il}.ssm_beta_alpha.weight"), 2 * h_v, d)?;
            let split_at = h_v * d;
            (both[..split_at].to_vec(), both[split_at..].to_vec())
        } else {
            (
                dequant_gguf_2d_f64(gm, &format!("blk.{il}.ssm_beta.weight"), h_v, d)?,
                dequant_gguf_2d_f64(gm, &format!("blk.{il}.ssm_alpha.weight"), h_v, d)?,
            )
        };
        OracleMixerWeights::Gdn(OracleGdnWeights {
            d,
            s_dim: cfg.ssm_state_size,
            h_k: cfg.ssm_group_count,
            h_v,
            conv_k: cfg.ssm_conv_kernel,
            w_qkv,
            w_gate,
            w_beta,
            w_alpha,
            ssm_conv1d: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ssm_conv1d.weight"), conv_ch, cfg.ssm_conv_kernel)?,
            ssm_dt_bias: dequant_gguf_1d_f64(gm, &format!("blk.{il}.ssm_dt.bias"), h_v)?,
            ssm_a: dequant_gguf_1d_f64(gm, &format!("blk.{il}.ssm_a"), h_v)?,
            ssm_norm: dequant_gguf_1d_f64(gm, &format!("blk.{il}.ssm_norm.weight"), cfg.ssm_state_size)?,
            ssm_out: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ssm_out.weight"), d, val_dim)?,
            eps: cfg.rms_eps as f64,
        })
    } else {
        let hd = cfg.n_embd_head_k;
        OracleMixerWeights::Qsa(OracleQsaWeights {
            d,
            n_head: cfg.n_head,
            n_head_kv: cfg.n_head_kv,
            head_dim: hd,
            n_rot: cfg.n_rot,
            rope_freq_base: cfg.rope_freq_base as f64,
            idx_n_head: cfg.indexer_head_count,
            idx_dim: cfg.indexer_key_length,
            compress_ratio: cfg.compress_ratios[il].max(1) as usize,
            idx_top_k: cfg.indexer_top_k,
            eps: cfg.rms_eps as f64,
            w_q: dequant_gguf_2d_f64(gm, &format!("blk.{il}.attn_q.weight"), cfg.n_head * hd * 2, d)?,
            w_k: dequant_gguf_2d_f64(gm, &format!("blk.{il}.attn_k.weight"), cfg.n_head_kv * hd, d)?,
            w_v: dequant_gguf_2d_f64(gm, &format!("blk.{il}.attn_v.weight"), cfg.n_head_kv * hd, d)?,
            w_o: dequant_gguf_2d_f64(gm, &format!("blk.{il}.attn_output.weight"), d, cfg.n_head * hd)?,
            q_norm: dequant_gguf_1d_f64(gm, &format!("blk.{il}.attn_q_norm.weight"), hd)?,
            k_norm: dequant_gguf_1d_f64(gm, &format!("blk.{il}.attn_k_norm.weight"), hd)?,
            idx_q_proj: dequant_gguf_2d_f64(
                gm,
                &format!("blk.{il}.indexer.q_proj.weight"),
                cfg.indexer_head_count * cfg.indexer_key_length,
                d,
            )?,
            idx_k_proj: dequant_gguf_2d_f64(
                gm,
                &format!("blk.{il}.indexer.k_proj.weight"),
                cfg.indexer_key_length,
                d,
            )?,
            idx_q_norm: dequant_gguf_1d_f64(gm, &format!("blk.{il}.indexer.q_norm.weight"), cfg.indexer_key_length)?,
            idx_k_norm: dequant_gguf_1d_f64(gm, &format!("blk.{il}.indexer.k_norm.weight"), cfg.indexer_key_length)?,
        })
    };

    let ple = if cfg.is_ple(il) {
        let hash = ple_hash
            .cloned()
            .ok_or_else(|| "missing OraclePleHashConfig for PLE layer".to_string())?;
        let table = ple_table_f64
            .ok_or_else(|| "missing PLE table for PLE layer".to_string())?
            .to_vec();
        Some(OraclePleWeights {
            d,
            hc,
            conv_k: cfg.ple_conv_kernel,
            dilation: cfg.ple_ngram_size,
            eps: cfg.rms_eps as f64,
            hash,
            table,
            ple_key: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ple_key.weight"), hc_dim, d)?,
            ple_value: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ple_value.weight"), d, d)?,
            ple_norm_key: dequant_gguf_1d_f64(gm, &format!("blk.{il}.ple_norm_key.weight"), hc_dim)?,
            ple_norm_query: dequant_gguf_1d_f64(gm, &format!("blk.{il}.ple_norm_query.weight"), hc_dim)?,
            ple_norm_conv: dequant_gguf_1d_f64(gm, &format!("blk.{il}.ple_norm_conv.weight"), hc_dim)?,
            ple_conv1d: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ple_conv1d.weight"), hc_dim, cfg.ple_conv_kernel)?,
        })
    } else {
        None
    };

    let moe = OracleMoeWeights {
        d,
        ff: cfg.n_ff_exp,
        ff_shexp: cfg.n_ff_shexp,
        n_expert: cfg.n_expert,
        top_k: cfg.n_expert_used,
        w_router: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ffn_gate_inp.weight"), cfg.n_expert, d)?,
        w_gate: dequant_gguf_3d_exps_f64(gm, &format!("blk.{il}.ffn_gate_exps.weight"), cfg.n_expert, cfg.n_ff_exp, d)?,
        w_up: dequant_gguf_3d_exps_f64(gm, &format!("blk.{il}.ffn_up_exps.weight"), cfg.n_expert, cfg.n_ff_exp, d)?,
        w_down: dequant_gguf_3d_exps_f64(gm, &format!("blk.{il}.ffn_down_exps.weight"), cfg.n_expert, d, cfg.n_ff_exp)?,
        w_shexp_gate_inp: dequant_gguf_1d_f64(gm, &format!("blk.{il}.ffn_gate_inp_shexp.weight"), d)?,
        w_shexp_gate: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ffn_gate_shexp.weight"), cfg.n_ff_shexp, d)?,
        w_shexp_up: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ffn_up_shexp.weight"), cfg.n_ff_shexp, d)?,
        w_shexp_down: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ffn_down_shexp.weight"), d, cfg.n_ff_shexp)?,
    };

    Ok(OracleLayerWeights {
        hc_attn_norm,
        hc_attn_down,
        hc_attn_up,
        hc_attn_inject,
        hc_ffn_norm,
        hc_ffn_down,
        hc_ffn_up,
        hc_ffn_inject,
        ple,
        mixer,
        moe,
    })
}

fn load_mini_model_from_gguf(
    gm: &GgufModel,
    cfg: &Qwen4Config,
    fused: bool,
) -> Result<(MiniQwen4Model, Vec<f64>), String> {
    let d = cfg.n_embd;
    let hc_dim = cfg.hc_dim();
    let hc_lr = cfg.hc_low_rank;
    let ple_hash = if cfg.ple_layers.is_empty() || cfg.ple_n_heads == 0 {
        None
    } else {
        Some(OraclePleHashConfig {
            ngram_size: cfg.ple_ngram_size,
            heads_per_ngram: cfg.ple_heads_per_ngram,
            n_heads: cfg.ple_n_heads,
            head_dim: cfg.ple_head_dim,
            eos_token_id: cfg.ple_eos_token_id,
            image_token_id: cfg.ple_image_token_id,
            multipliers: cfg.ple_layer_multipliers.clone(),
            head_offsets: cfg.ple_head_offsets.clone(),
            head_vocab_sizes: cfg.ple_head_vocab_sizes.clone(),
        })
    };
    let ple_table_f64 = if ple_hash.is_some() {
        dequant_gguf_2d_f64(gm, "per_layer_token_embd.weight", 64, cfg.ple_head_dim)?
    } else {
        Vec::new()
    };

    let mut layers = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
        layers.push(load_layer_oracle_from_gguf(
            gm,
            cfg,
            il,
            fused,
            if ple_hash.is_some() { Some(&ple_table_f64) } else { None },
            ple_hash.as_ref(),
        )?);
    }

    let mtp = if let Some(mtp_il) = cfg.mtp_layer() {
        let block = load_layer_oracle_from_gguf(gm, cfg, mtp_il, fused, None, None)?;
        Some(OracleMtpWeights {
            enorm: dequant_gguf_1d_f64(gm, &format!("blk.{mtp_il}.nextn.enorm.weight"), d)?,
            hnorm: dequant_gguf_1d_f64(gm, &format!("blk.{mtp_il}.nextn.hnorm.weight"), hc_dim)?,
            eh_proj: dequant_gguf_2d_f64(gm, &format!("blk.{mtp_il}.nextn.eh_proj.weight"), d, 2 * d)?,
            hc_head_norm: dequant_gguf_1d_f64(gm, &format!("blk.{mtp_il}.nextn.hc_head_norm.weight"), hc_dim)?,
            hc_head_down: dequant_gguf_2d_f64(gm, &format!("blk.{mtp_il}.nextn.hc_head_down.weight"), hc_lr, hc_dim)?,
            hc_head_up: dequant_gguf_2d_f64(gm, &format!("blk.{mtp_il}.nextn.hc_head_up.weight"), hc_dim, hc_lr)?,
            block,
        })
    } else {
        None
    };

    let model = MiniQwen4Model {
        d,
        vocab: cfg.vocab_size,
        hc: cfg.hc_mult,
        hc_lr,
        eps: cfg.rms_eps as f64,
        tok_embd: dequant_gguf_2d_f64(gm, "token_embd.weight", cfg.vocab_size, d)?,
        layers,
        output_hc_norm: dequant_gguf_1d_f64(gm, "output_hc_norm.weight", hc_dim)?,
        output_hc_down: dequant_gguf_2d_f64(gm, "output_hc_down.weight", hc_lr, hc_dim)?,
        output_hc_up: dequant_gguf_2d_f64(gm, "output_hc_up.weight", hc_dim, hc_lr)?,
        output: dequant_gguf_2d_f64(gm, "output.weight", cfg.vocab_size, d)?,
        mtp,
    };
    Ok((model, ple_table_f64))
}

fn collect_q8_tie_basis_vectors(
    mid_f32: &[f32],
    wd: &[f64],
    d: usize,
    ff: usize,
    wt: f64,
    down_q8_1: bool,
    mid_q8_1: &[BlockQ8_1],
    mid_q8_k: &[BlockQ8K],
    out_ties: &mut Vec<(f64, Vec<f64>)>,
) {
    const TIE_HALF_EPS: f64 = 3e-3;
    if down_q8_1 {
        for (bi, blk) in mid_q8_1.iter().enumerate() {
            if blk.d == 0.0 {
                continue;
            }
            let r0 = bi * QK8_1;
            let mut amax = 0.0f32;
            for j in 0..QK8_1 {
                let av = mid_f32[r0 + j].abs();
                if av > amax {
                    amax = av;
                }
            }
            if amax == 0.0 {
                continue;
            }
            let id = 127.0f64 / (amax as f64);
            let d_blk = blk.d as f64;
            for j in 0..QK8_1 {
                let r = r0 + j;
                let scaled = (mid_f32[r] as f64) * id;
                let lo_f = scaled.floor();
                let dist_half = ((scaled - lo_f) - 0.5).abs();
                if dist_half <= TIE_HALF_EPS {
                    let lo = (lo_f as i32).clamp(-127, 127);
                    let hi = (lo + 1).clamp(-127, 127);
                    let q_cur = blk.qs[j] as i32;
                    let q_alt = if q_cur == lo {
                        hi
                    } else if q_cur == hi {
                        lo
                    } else {
                        q_cur
                    };
                    let dq = q_alt - q_cur;
                    if dq != 0 {
                        let scale = wt * (dq as f64) * d_blk;
                        let mut delta = Vec::with_capacity(d);
                        for row in 0..d {
                            delta.push(scale * wd[row * ff + r]);
                        }
                        out_ties.push((dist_half, delta));
                    }
                }
            }
        }
    } else {
        for (bi, blk) in mid_q8_k.iter().enumerate() {
            if blk.d == 0.0 {
                continue;
            }
            let r0 = bi * QK_K;
            let d_blk = blk.d as f64;
            let iscale = 1.0f64 / d_blk;
            for j in 0..QK_K {
                let r = r0 + j;
                let scaled = (mid_f32[r] as f64) * iscale;
                let lo_f = scaled.floor();
                let dist_half = ((scaled - lo_f) - 0.5).abs();
                if dist_half <= TIE_HALF_EPS {
                    let lo = (lo_f as i32).clamp(-127, 127);
                    let hi = (lo + 1).clamp(-127, 127);
                    let q_cur = blk.qs[j] as i32;
                    let q_alt = if q_cur == lo {
                        hi
                    } else if q_cur == hi {
                        lo
                    } else {
                        q_cur
                    };
                    let dq = q_alt - q_cur;
                    if dq != 0 {
                        let scale = wt * (dq as f64) * d_blk;
                        let mut delta = Vec::with_capacity(d);
                        for row in 0..d {
                            delta.push(scale * wd[row * ff + r]);
                        }
                        out_ties.push((dist_half, delta));
                    }
                }
            }
        }
    }
}

fn resolve_q8_tie_flips_for_token(
    got: &[f64],
    base: &mut [f64],
    ties: &mut [(f64, Vec<f64>)],
) {
    const MAX_TIE_BASIS: usize = 8;
    if ties.is_empty() {
        return;
    }
    ties.sort_by(|a, b| a.0.total_cmp(&b.0));
    let k = ties.len().min(MAX_TIE_BASIS);
    let d = got.len();
    let mut best_mask = 0usize;
    let mut best_sq = f64::INFINITY;
    let mut trial = vec![0.0f64; d];
    for mask in 0..(1usize << k) {
        trial.copy_from_slice(base);
        for (bit, (_, delta)) in ties.iter().take(k).enumerate() {
            if ((mask >> bit) & 1) != 0 {
                for r in 0..d {
                    trial[r] += delta[r];
                }
            }
        }
        let mut sq = 0.0f64;
        for r in 0..d {
            let diff = got[r] - trial[r];
            sq += diff * diff;
        }
        if sq < best_sq {
            best_sq = sq;
            best_mask = mask;
        }
    }
    for (bit, (_, delta)) in ties.iter().take(k).enumerate() {
        if ((best_mask >> bit) & 1) != 0 {
            for r in 0..d {
                base[r] += delta[r];
            }
        }
    }
}

fn oracle_routed_moe_q8_f64(
    moe_w: &OracleMoeWeights,
    down_ty: GgmlType,
    x_f32: &[f32],
    jobs: &[(usize, usize, f32)],
    nt: usize,
    got_f64: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let d = moe_w.d;
    let ff = moe_w.ff;
    let down_q8_1 = uses_q8_1_activation(down_ty);
    let mut out_q8 = vec![0.0f64; nt * d];
    let mut out_unquant = vec![0.0f64; nt * d];
    let mut per_tok_ties: Vec<Vec<(f64, Vec<f64>)>> = (0..nt).map(|_| Vec::new()).collect();

    for t in 0..nt {
        let xt_f32 = &x_f32[t * d..(t + 1) * d];
        let xt_f64: Vec<f64> = xt_f32.iter().map(|&v| v as f64).collect();
        let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
        quantize_row_q8_k(xt_f32, &mut x_q8);

        for &(jt, eid, wt) in jobs {
            if jt != t {
                continue;
            }
            let wg = &moe_w.w_gate[eid];
            let wu = &moe_w.w_up[eid];
            let wd = &moe_w.w_down[eid];
            let mut mid_f32 = vec![0.0f32; ff];
            let mut mid_f64 = vec![0.0f64; ff];
            for r in 0..ff {
                let (gv, _) = dot_f64_q8k(&wg[r * d..(r + 1) * d], &x_q8);
                let (uv, _) = dot_f64_q8k(&wu[r * d..(r + 1) * d], &x_q8);
                mid_f32[r] = (silu_f64(gv) * uv) as f32;
            }
            let g_exact = matvec_f64(wg, &xt_f64, ff, d);
            let u_exact = matvec_f64(wu, &xt_f64, ff, d);
            for r in 0..ff {
                mid_f64[r] = silu_f64(g_exact[r]) * u_exact[r];
            }
            let dn_exact = matvec_f64(wd, &mid_f64, d, ff);
            for r in 0..d {
                out_unquant[t * d + r] += (wt as f64) * dn_exact[r];
            }

            if down_q8_1 {
                let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                quantize_row_q8_1(&mid_f32, &mut mid_q8);
                for r in 0..d {
                    let (dv, _) = dot_f64_q8_1(&wd[r * ff..(r + 1) * ff], &mid_q8);
                    out_q8[t * d + r] += (wt as f64) * dv;
                }
                collect_q8_tie_basis_vectors(
                    &mid_f32,
                    wd,
                    d,
                    ff,
                    wt as f64,
                    true,
                    &mid_q8,
                    &[],
                    &mut per_tok_ties[t],
                );
            } else {
                let mut mid_q8 = vec![BlockQ8K::default(); ff / QK_K];
                quantize_row_q8_k(&mid_f32, &mut mid_q8);
                for r in 0..d {
                    let (dv, _) = dot_f64_q8k(&wd[r * ff..(r + 1) * ff], &mid_q8);
                    out_q8[t * d + r] += (wt as f64) * dv;
                }
                collect_q8_tie_basis_vectors(
                    &mid_f32,
                    wd,
                    d,
                    ff,
                    wt as f64,
                    false,
                    &[],
                    &mid_q8,
                    &mut per_tok_ties[t],
                );
            }
        }
    }
    if rel_l2_f64(got_f64, &out_q8) > 1e-4 {
        for t in 0..nt {
            resolve_q8_tie_flips_for_token(
                &got_f64[t * d..(t + 1) * d],
                &mut out_q8[t * d..(t + 1) * d],
                &mut per_tok_ties[t],
            );
        }
    }
    (out_q8, out_unquant)
}

struct SynthVariantPrep {
    seed: u64,
    scenario: &'static str,
    checks: u64,
    guard: TempFileGuard,
    cfg: Qwen4Config,
    oracle_model: MiniQwen4Model,
    nt: usize,
    layer_inputs: Vec<(Vec<f32>, Vec<(usize, usize, f32)>)>,
}

struct SynthVariantPoolOut {
    repacked_experts: usize,
    arena_bytes: usize,
    layer_outs: Vec<(GgmlType, Vec<f32>, Vec<f32>, bool, Vec<u8>, Vec<u8>, Vec<u8>, usize, usize, usize)>,
}

fn prepare_synth_variant(seed: u64, fused: bool) -> Result<SynthVariantPrep, SimFailure> {
    let scenario = if fused {
        "synth_gguf_e2e_fused_mtp"
    } else {
        "synth_gguf_e2e_split_qfn"
    };
    let mut rng = SimRng::new(seed ^ if fused { 0xE2E0_F05E } else { 0xE2E0_5917 });
    let mut checks = 0u64;

    let guard = TempFileGuard::new(if fused { "qwen4_e2e_fused" } else { "qwen4_e2e_split" }, seed, "gguf");
    let gguf_bytes = build_synth_qwen4_gguf(&mut rng, fused);
    std::fs::write(guard.path(), &gguf_bytes).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write synthetic qwen4 GGUF", e.to_string())
    })?;

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "GgufModel::open", e.to_string())
    })?;
    let cfg = Qwen4Config::from_gguf(&gm).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "Qwen4Config::from_gguf", e.to_string())
    })?;
    let tmap = Qwen4TensorMap::from_gguf(&gm, &cfg).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 3, "Qwen4TensorMap::from_gguf", e.to_string())
    })?;

    let expected_variant = if fused {
        Qwen4Variant::Qwen4Fused
    } else {
        Qwen4Variant::QfnSplit
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        tmap.variant == expected_variant
            && tmap.hc_fused == fused
            && tmap.gdn_qkv_gate_fused == fused
            && tmap.gdn_beta_alpha_fused == fused
            && tmap.layers.len() == 2
            && tmap.mtp.is_some() == fused
            && tmap.ple_table.is_some()
            && tmap.total_dense_bytes > 0
            && tmap.total_routed_bytes > 0
            && tmap.ple_table_bytes > 0,
        "Qwen4TensorMap::from_gguf classifies split/fused variant and all tensor groups",
        || format!("variant={:?} fused={fused} dense={} routed={}", tmap.variant, tmap.total_dense_bytes, tmap.total_routed_bytes),
    )?;
    checks += 1;

    let mean_exp = tmap.total_routed_bytes / (cfg.n_layer_all * cfg.n_expert).max(1);
    let plan = plan_qwen4_vram_budget(
        &cfg,
        &Qwen4BudgetInput {
            dense_vram_bytes: tmap.total_dense_bytes,
            total_routed_bytes: tmap.total_routed_bytes,
            mean_expert_bytes: mean_exp,
            total_r4_bytes: tmap.total_routed_bytes,
            ple_table_bytes: tmap.ple_table_bytes,
            max_context: 512,
            max_slots: 2,
            kv_quant: Qwen4KvQuant::Q8_0,
            qsa_kv_host: false,
            ple_pin_zone_a: true,
            vram_cap_bytes: VRAM_HARD_CAP_MIB * 1024 * 1024,
            zone_a_cap_bytes: ZONE_A_HARD_CAP_MIB * 1024 * 1024,
            vcache_override_bytes: None,
            scratch_vram_bytes: 16 * 1024 * 1024,
            cuda_context_overhead_bytes: 64 * 1024 * 1024,
        },
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "plan_qwen4_vram_budget", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        plan.total_vram_bytes <= plan.vram_cap_bytes
            && plan.total_zone_a_bytes <= plan.zone_a_cap_bytes
            && plan.dense_vram_bytes >= tmap.total_dense_bytes
            && plan.full_resident_moe,
        "plan_qwen4_vram_budget succeeds within hard VRAM and Zone-A caps",
        || format!("vram={} cap={} zone_a={}", plan.total_vram_bytes, plan.vram_cap_bytes, plan.total_zone_a_bytes),
    )?;
    checks += 1;

    let (oracle_model, ple_table_f64) = load_mini_model_from_gguf(&gm, &cfg, fused).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 6, "load_mini_model_from_gguf", e)
    })?;

    let ple_table = PleTable::from_gguf(&gm, &cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "PleTable::from_gguf", e.to_string()))?
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 7, "PleTable::from_gguf present", "returned None"))?;
    let ple_hash = PleHashConfig::from_config(&cfg)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 8, "PleHashConfig::from_config", "returned None"))?;

    let prompt_tokens: Vec<i32> = (0..4).map(|_| rng.next_usize(60) as i32).collect();
    let decode_tokens: Vec<i32> = (0..2).map(|_| rng.next_usize(60) as i32).collect();
    let mut all_tokens = prompt_tokens.clone();
    all_tokens.extend_from_slice(&decode_tokens);

    let mut row_ids = vec![0u32; all_tokens.len() * ple_hash.n_heads];
    ple_hash_sequence(&ple_hash, &all_tokens, 0, &mut row_ids);
    let mut ple_got_f32 = vec![0.0f32; row_ids.len() * ple_hash.head_dim];
    ple_table
        .gather_f32(&row_ids, &mut ple_got_f32, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "PleTable::gather_f32", e.to_string()))?;
    let ple_got_f64: Vec<f64> = ple_got_f32.iter().map(|&v| v as f64).collect();
    let mut ple_exp_f64 = Vec::with_capacity(ple_got_f64.len());
    for &rid in &row_ids {
        let r0 = (rid as usize) * ple_hash.head_dim;
        ple_exp_f64.extend_from_slice(&ple_table_f64[r0..r0 + ple_hash.head_dim]);
    }
    let ple_rel = rel_l2_f64(&ple_got_f64, &ple_exp_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        ple_rel <= 1e-4,
        "PleTable::from_gguf gather_f32 matches pure-f64 independent_dequant_f64 within rel_l2 <= 1e-4",
        || format!("ple_rel_l2={ple_rel:.3e}"),
    )?;
    checks += 1;

    let hc_dim = cfg.hc_dim();
    let mut ple_conv = PleConvState::new(hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size);
    let conv_in_f32: Vec<f32> = (0..all_tokens.len() * hc_dim)
        .map(|_| rng.signed_f32(0.8))
        .collect();
    let conv_w_f32: Vec<f32> = oracle_model.layers[0]
        .ple
        .as_ref()
        .unwrap()
        .ple_conv1d
        .iter()
        .map(|&v| v as f32)
        .collect();
    let mut conv_out_f32 = vec![0.0f32; all_tokens.len() * hc_dim];
    ple_conv.forward_sequence(&conv_in_f32, all_tokens.len(), &conv_w_f32, &mut conv_out_f32);
    let mut conv_ring = vec![0.0f64; ple_conv.history_len * hc_dim];
    let mut conv_exp_f64 = vec![0.0f64; all_tokens.len() * hc_dim];
    let conv_w_f64 = &oracle_model.layers[0].ple.as_ref().unwrap().ple_conv1d;
    for t in 0..all_tokens.len() {
        for ch in 0..hc_dim {
            let mut acc = 0.0f64;
            for k in 0..cfg.ple_conv_kernel {
                let w = conv_w_f64[ch * cfg.ple_conv_kernel + k];
                let x = if k + 1 == cfg.ple_conv_kernel {
                    conv_in_f32[t * hc_dim + ch] as f64
                } else {
                    let lag = (cfg.ple_conv_kernel - 1 - k) * cfg.ple_ngram_size;
                    let slot = ple_conv.history_len - lag;
                    conv_ring[slot * hc_dim + ch]
                };
                acc += w * x;
            }
            conv_exp_f64[t * hc_dim + ch] = silu_f64(acc);
        }
        if ple_conv.history_len > 1 {
            conv_ring.copy_within(hc_dim..ple_conv.history_len * hc_dim, 0);
        }
        for ch in 0..hc_dim {
            conv_ring[(ple_conv.history_len - 1) * hc_dim + ch] = conv_in_f32[t * hc_dim + ch] as f64;
        }
    }
    let conv_got_f64: Vec<f64> = conv_out_f32.iter().map(|&v| v as f64).collect();
    let conv_rel = rel_l2_f64(&conv_got_f64, &conv_exp_f64);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        conv_rel <= 1e-4,
        "PleConvState dilated conv matches pure-f64 oracle within rel_l2 <= 1e-4",
        || format!("conv_rel_l2={conv_rel:.3e}"),
    )?;
    checks += 1;

    let mut st1 = MiniQwen4State::new(&oracle_model, false);
    let mut st2 = MiniQwen4State::new(&oracle_model, false);
    let mut last_out = None;
    for &tok in &all_tokens {
        let out1 = oracle_model.forward_token(&mut st1, tok);
        let out2 = oracle_model.forward_token(&mut st2, tok);
        check_invariant(
            SUITE,
            scenario,
            seed,
            11,
            out1.logits.iter().all(|v| v.is_finite())
                && out1
                    .logits
                    .iter()
                    .zip(out2.logits.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "MiniQwen4Model dequantized from GGUF produces finite bit-exact multi-token logits",
            || "non-finite or non-deterministic oracle logits".to_string(),
        )?;
        last_out = Some(out1);
    }
    if fused {
        let step_out = last_out.as_ref().unwrap();
        let mtp_out = oracle_model.forward_mtp_step(&mut st1, &step_out.pre_output_hc, decode_tokens[0], all_tokens.len());
        check_invariant(
            SUITE,
            scenario,
            seed,
            12,
            mtp_out.logits.len() == cfg.vocab_size && mtp_out.logits.iter().all(|v| v.is_finite()),
            "MiniQwen4Model MTP layer dequantized from GGUF produces finite logits",
            || "non-finite MTP logits".to_string(),
        )?;
    }
    checks += 1;
    drop(ple_table);
    drop(gm);

    let d = cfg.n_embd;
    let nt = prompt_tokens.len();
    let mut layer_inputs = Vec::with_capacity(cfg.n_layer_all);
    for il in 0..cfg.n_layer_all {
        let layer_oracle = if il < oracle_model.layers.len() {
            &oracle_model.layers[il]
        } else {
            &oracle_model.mtp.as_ref().unwrap().block
        };
        let mut x_batch_f32 = Vec::with_capacity(nt * d);
        let mut jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(nt * cfg.n_expert_used);
        for (t, &tok) in prompt_tokens.iter().enumerate() {
            let emb = &oracle_model.tok_embd[(tok as usize) * d..(tok as usize + 1) * d];
            let mut res_hc = vec![0.0f64; hc_dim];
            for c in 0..cfg.hc_mult {
                res_hc[c * d..(c + 1) * d].copy_from_slice(emb);
            }
            let (ffn_in, _) = hc_mix_split_f64(
                &res_hc,
                &layer_oracle.hc_ffn_norm,
                &layer_oracle.hc_ffn_down,
                &layer_oracle.hc_ffn_up,
                None,
                d,
                cfg.hc_mult,
                cfg.hc_low_rank,
                cfg.rms_eps as f64,
            );
            let (_, routed) = moe_step_f64(&layer_oracle.moe, &ffn_in);
            for (eid, wt) in routed {
                jobs.push((t, eid, wt as f32));
            }
            for &v in &ffn_in {
                x_batch_f32.push(v as f32);
            }
        }
        layer_inputs.push((x_batch_f32, jobs));
    }

    Ok(SynthVariantPrep {
        seed,
        scenario,
        checks,
        guard,
        cfg,
        oracle_model,
        nt,
        layer_inputs,
    })
}

fn eval_synth_variant_pool(
    preps: &[SynthVariantPrep],
    pool: &Qwen4CpuPool,
) -> Result<Vec<SynthVariantPoolOut>, SimFailure> {
    let mut res = Vec::with_capacity(preps.len());
    for p in preps {
        let gm = GgufModel::open(p.guard.path()).map_err(|e| {
            SimFailure::new(SUITE, p.scenario, p.seed, 1, "GgufModel::open", e.to_string())
        })?;
        let mut rt_r4 = Qwen4RuntimeConfig::default();
        rt_r4.cpu_r4 = true;
        rt_r4.r4_max_mib = 64;
        let mut rt_raw = Qwen4RuntimeConfig::default();
        rt_raw.cpu_r4 = false;

        let mut moe_r4 = CpuMoeDispatch::from_gguf(&gm, &p.cfg, &rt_r4, 4).map_err(|e| {
            SimFailure::new(SUITE, p.scenario, p.seed, 13, "CpuMoeDispatch::from_gguf(r4=true)", e.to_string())
        })?;
        let mut moe_raw = CpuMoeDispatch::from_gguf(&gm, &p.cfg, &rt_raw, 4).map_err(|e| {
            SimFailure::new(SUITE, p.scenario, p.seed, 14, "CpuMoeDispatch::from_gguf(r4=false)", e.to_string())
        })?;
        let r4_stats = moe_r4.prewarm_r4_zone_a(pool);
        let d = p.cfg.n_embd;
        let mut layer_outs = Vec::with_capacity(p.cfg.n_layer_all);
        for il in 0..p.cfg.n_layer_all {
            let (ref x_batch_f32, ref jobs) = p.layer_inputs[il];
            let mut out_r4 = vec![0.0f32; p.nt * d];
            let mut out_raw = vec![0.0f32; p.nt * d];
            moe_r4.eval_layer_batch(pool, il, x_batch_f32, p.nt, jobs, &mut out_r4);
            moe_raw.eval_layer_batch(pool, il, x_batch_f32, p.nt, jobs, &mut out_raw);
            let lyr = moe_r4.layers[il];
            let mut u_g = vec![0u8; lyr.gate_mat_bytes];
            let mut u_u = vec![0u8; lyr.up_mat_bytes];
            let mut u_d = vec![0u8; lyr.down_mat_bytes];
            let ok_unrepack =
                moe_r4.unrepack_expert_to_raw(il, 0, &mut u_g, &mut u_u, &mut u_d);
            layer_outs.push((
                lyr.down_ty,
                out_r4,
                out_raw,
                ok_unrepack,
                u_g,
                u_u,
                u_d,
                lyr.gate_mat_bytes,
                lyr.up_mat_bytes,
                lyr.down_mat_bytes,
            ));
        }
        drop(moe_r4);
        drop(moe_raw);
        drop(gm);
        res.push(SynthVariantPoolOut {
            repacked_experts: r4_stats.repacked_experts,
            arena_bytes: r4_stats.arena_bytes,
            layer_outs,
        });
    }
    Ok(res)
}

fn verify_synth_variant(
    p: &SynthVariantPrep,
    po: &SynthVariantPoolOut,
) -> Result<u64, SimFailure> {
    let mut c = p.checks;
    check_invariant(
        SUITE,
        p.scenario,
        p.seed,
        15,
        po.repacked_experts == p.cfg.n_layer_all * p.cfg.n_expert && po.arena_bytes > 0,
        "CpuMoeDispatch::prewarm_r4_zone_a repacks all synthetic GGUF experts",
        || {
            format!(
                "repacked={} expected={} arena={}",
                po.repacked_experts,
                p.cfg.n_layer_all * p.cfg.n_expert,
                po.arena_bytes
            )
        },
    )?;
    c += 1;

    let gm = GgufModel::open(p.guard.path()).map_err(|e| {
        SimFailure::new(SUITE, p.scenario, p.seed, 1, "GgufModel::open verify", e.to_string())
    })?;
    for il in 0..p.cfg.n_layer_all {
        let layer_oracle = if il < p.oracle_model.layers.len() {
            &p.oracle_model.layers[il]
        } else {
            &p.oracle_model.mtp.as_ref().unwrap().block
        };
        let (ref x_batch_f32, ref jobs) = p.layer_inputs[il];
        let (
            down_ty,
            ref out_r4,
            ref out_raw,
            ok_unrepack,
            ref u_g,
            ref u_u,
            ref u_d,
            gate_mat_bytes,
            up_mat_bytes,
            down_mat_bytes,
        ) = po.layer_outs[il];
        let out_r4_f64: Vec<f64> = out_r4.iter().map(|&v| v as f64).collect();
        let out_raw_f64: Vec<f64> = out_raw.iter().map(|&v| v as f64).collect();
        let (oracle_q8_f64, oracle_unq_f64) = oracle_routed_moe_q8_f64(
            &layer_oracle.moe,
            down_ty,
            x_batch_f32,
            jobs,
            p.nt,
            &out_r4_f64,
        );
        let rel_r4_vs_raw = rel_l2_f64(&out_r4_f64, &out_raw_f64);
        let rel_r4_vs_q8 = rel_l2_f64(&out_r4_f64, &oracle_q8_f64);
        let rel_r4_vs_unq = rel_l2_f64(&out_r4_f64, &oracle_unq_f64);

        check_invariant(
            SUITE,
            p.scenario,
            p.seed,
            (20 + il) as u64,
            out_r4.iter().all(|v| v.is_finite())
                && rel_r4_vs_raw <= 1e-4
                && rel_r4_vs_q8 <= 1e-4
                && rel_r4_vs_unq <= 5e-2,
            "CpuMoeDispatch::from_gguf(r4=true) matches raw and pure-f64 GGUF oracle within rel_l2 <= 1e-4",
            || {
                format!(
                    "il={il} rel_r4_vs_raw={rel_r4_vs_raw:.3e} rel_r4_vs_q8={rel_r4_vs_q8:.3e} rel_r4_vs_unq={rel_r4_vs_unq:.3e}"
                )
            },
        )?;

        let raw_g = gm.tensor_bytes(&format!("blk.{il}.ffn_gate_exps.weight")).unwrap();
        let raw_u = gm.tensor_bytes(&format!("blk.{il}.ffn_up_exps.weight")).unwrap();
        let raw_d = gm.tensor_bytes(&format!("blk.{il}.ffn_down_exps.weight")).unwrap();
        check_invariant(
            SUITE,
            p.scenario,
            p.seed,
            (30 + il) as u64,
            ok_unrepack
                && u_g.as_slice() == &raw_g[..gate_mat_bytes]
                && u_u.as_slice() == &raw_u[..up_mat_bytes]
                && u_d.as_slice() == &raw_d[..down_mat_bytes],
            "CpuMoeDispatch unrepack_expert_to_raw roundtrips GGUF bytes bit-exact",
            || format!("il={il} ok={ok_unrepack}"),
        )?;
        c += 2;
    }
    drop(gm);
    Ok(c)
}

pub(super) fn run_synth_gguf_e2e_diff_batch(seeds: &[u64]) -> Result<u64, SimFailure> {
    if seeds.is_empty() {
        return Ok(0);
    }
    let mut pairs: Vec<(u64, bool)> = Vec::with_capacity(seeds.len() * 2);
    for &seed in seeds {
        pairs.push((seed, false));
        pairs.push((seed, true));
    }
    let chunks: Vec<&[(u64, bool)]> = pairs.chunks(16).collect();
    let pool_nt = phys_cores().min(8).max(1);
    let mut cur_preps: Vec<SynthVariantPrep> =
        try_par_map_indexed(chunks[0].len(), sim_threads(), |ci| {
            let (seed, fused) = chunks[0][ci];
            prepare_synth_variant(seed, fused)
        })?;
    let mut prev_done: Option<(Vec<SynthVariantPrep>, Vec<SynthVariantPoolOut>)> = None;
    let mut total_checks = 0u64;

    for ci in 0..chunks.len() {
        let next_chunk = chunks.get(ci + 1).copied();
        let prev_to_verify = prev_done.take();
        let (pool_res, (prev_checks, next_preps_res)) = par_join(
            || {
                with_pinned_pool(pool_nt, || {
                    let pool = Qwen4CpuPool::new(pool_nt);
                    eval_synth_variant_pool(&cur_preps, &pool)
                })
            },
            || {
                let prev_res = if let Some((p_preps, p_outs)) = prev_to_verify {
                    try_par_map_indexed(p_preps.len(), sim_threads(), |i| {
                        verify_synth_variant(&p_preps[i], &p_outs[i])
                    })
                    .map(|v| v.into_iter().sum::<u64>())
                } else {
                    Ok(0u64)
                };
                let next_res = if let Some(nc) = next_chunk {
                    try_par_map_indexed(nc.len(), sim_threads(), |i| {
                        let (seed, fused) = nc[i];
                        prepare_synth_variant(seed, fused)
                    })
                    .map(Some)
                } else {
                    Ok(None)
                };
                (prev_res, next_res)
            },
        );
        let cur_outs = pool_res?;
        total_checks += prev_checks?;
        let next_preps = next_preps_res?;
        prev_done = Some((cur_preps, cur_outs));
        if let Some(np) = next_preps {
            cur_preps = np;
        } else {
            cur_preps = Vec::new();
        }
    }

    if let Some((p_preps, p_outs)) = prev_done {
        let verified = try_par_map_indexed(p_preps.len(), sim_threads(), |i| {
            verify_synth_variant(&p_preps[i], &p_outs[i])
        })?;
        total_checks += verified.into_iter().sum::<u64>();
    }

    Ok(total_checks)
}
