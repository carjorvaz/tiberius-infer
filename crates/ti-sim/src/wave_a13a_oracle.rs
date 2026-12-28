use core::f64::consts::TAU;

use ti_cpu::gguf_kquant::{
    dequantize_row_mxfp4, e8m0_to_fp32_half, matmul_kquant_r4_q8_k, matmul_kquant_r4_q8_k_m4,
    matmul_mxfp4_r4_act, matmul_mxfp4_r4_act_scalar, parse_cpu_prefetch_mode,
    quantize_row_q8_0_act, quantize_row_q8_k, repack_kquant_to_r4_vec, BlockQ8K, BlockQ8_0Act,
    CpuPrefetchMode, KQuantR4Type, CPU_PREFETCH_AUTO_T0_MIN_M, QK_K, QK_MXFP4, R4_REGISTER_M_TILE,
};
use ti_cuda::{
    cuda_ctx_flags_from_env_with, parse_cuda_sched_spin_env_with, CU_CTX_SCHED_AUTO,
    CU_CTX_SCHED_SPIN,
};
use ti_dsv41::config::{
    ced_layer_live_in, ced_layer_live_out, clamp_raw_valid_start, plan_dsv41_yoco_prefill,
    plan_short_followup_chunks, Dsv41RuntimeConfig, Dsv41ShortFollowupPolicy, Dsv41YocoMode,
    DSV41_SHORT_FOLLOWUP_MAX_M, DSV41_SHORT_FOLLOWUP_MAX_TOKENS, DSV41_YOCO_DEFAULT_KEEP,
    DSV41_YOCO_MIN_KEEP, DSV41_YOCO_SPLIT_LAYER,
};
use ti_dsv41::kv::{
    compute_dsv41_safe_prefix_reuse_with_valid_start, estimate_dsv41_kv_snapshot_bytes,
    estimate_dsv41_kv_snapshot_bytes_ex,
};
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_format::json;
use ti_hy4::gguf::engram_cache::EngramNode1Cache;
use ti_hy4::gguf::{
    hy4g_decode_graph_eligible, hy4g_decode_graph_key, hy4g_greedy_argmax_batch_eligible,
    hy4g_greedy_argmax_row_eligible, hy4g_group_cpu_moe_pairs, Hy4GgufRuntimeConfig,
    HY4G_DECODE_GRAPH_CACHE_CAP, HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB,
};
use ti_moe::cassette::{
    mix_cassette_cache_key, validate_cassette_beta, validate_cassette_name, CassetteBiasTable,
    CassetteEdit, CassetteError, CassetteFile, CassetteFormat, CASSETTE_BETA_MAX,
    CASSETTE_BETA_MIN, CASSETTE_DEFAULT_BETA, CASSETTE_HEADER_BYTES, CASSETTE_LEGACY_HEADER_BYTES,
    CASSETTE_LEGACY_MAGIC, CASSETTE_LEGACY_RECORD_BYTES, CASSETTE_MAGIC, CASSETTE_RECORD_BYTES,
    CASSETTE_VERSION, MAX_CASSETTE_EDITS, MAX_CASSETTE_EXPERTS, MAX_CASSETTE_LAYERS,
    MAX_CASSETTE_NAME_LEN, MAX_LOADED_CASSETTES,
};
use ti_muse::config::MuseRuntimeConfig;
use ti_muse::forward_cpu::MuseCpuLoraPair;
use ti_muse::ptx::{
    MUSE_K_LORA_A_PROJ_F16_R32, MUSE_K_LORA_B_ADD_F16_R32, PTXGEN_K_LORA_A_PROJ_F16_R32,
    PTXGEN_K_LORA_B_ADD_F16_R32,
};
use ti_muse::runtime::{
    compute_upload_chunks, elapsed_ms_to_us, parse_profile_events_env_with,
    MUSE_UPLOAD_STAGE_BYTES, MUSE_UPLOAD_STAGE_CHUNK_BYTES, MUSE_UPLOAD_STAGE_SLOTS,
};
use ti_nemochonk::config::{
    greedy_argmax_readout_eligible, sparse_wdown_enabled_for_matrix, NemoChonkRuntimeConfig,
    WDownMatrixKind,
};
use ti_nemochonk::quants::{
    mxfp4_packed4_to_i8x4_byte_perm, mxfp4_word_dp4a_paired_ref,
    mxfp4_word_to_i8x2_interleaved_byte_perm, mxfp4_word_to_i8x2_split_byte_perm,
    ptx_byte_perm_u32,
};
use ti_ptxgen::{
    default_recipe_for, emit_lora_a_proj_f16_kernel, emit_lora_b_add_f16_kernel, emit_module_ptx,
    emit_muse_builtin_module, validate_kernel, KernelOpKind, QuantFormat, ShapeBucket,
    LORA_2STAGE_M_TILE, SM75_SMEM_CAP_BYTES,
};
use ti_qwen4::config::{Qwen4Config, Qwen4RuntimeConfig, Qwen4TensorMap, Qwen4Variant};
use ti_qwen4::cpu_ref::{apply_imrope_1d_neox, gdn_gated_rmsnorm_step, Qwen35MoeCpuModel};
use ti_qwen4::draft_head_1bit::{DraftHead1BitMeta, DRAFT_HEAD_1BIT_BLOCK_ROWS};
use ti_sched::{RequestAdapter, SamplingParams};
use ti_server::http::{
    parse_cassette_request, resolve_cassette_request, CassetteRequestSpec, ServerCassetteConfig,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
    TempFileGuard,
};
use crate::nemochonk_oracle::{
    oracle_e8m0_scale_f64, oracle_f32_to_bf16_bits, oracle_f32_to_f16_bits, oracle_make_mxfp4_raw,
    oracle_make_q4_k_raw, oracle_make_q8_0_raw, ORACLE_MXFP4_E2M1,
};
use crate::oracle_quants::independent_dequant_f64;
use crate::ptxgen_oracle::check_ptx_sm75_clean;

pub const SUITE: &str = "wave_a13a_oracle";

pub const ORACLE_MXFP4_I8_X2_TABLE: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

#[inline]
fn fold_digest(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

#[inline]
pub fn oracle_sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn oracle_silu_f64(x: f64) -> f64 {
    x * oracle_sigmoid_f64(x)
}

#[inline]
pub fn oracle_softplus_f64(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub fn rel_l2_f64(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = g - w;
        diff_sq += d * d;
        ref_sq += w * w;
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

pub fn rel_l2_f32_vs_f64(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = (g as f64) - w;
        diff_sq += d * d;
        ref_sq += w * w;
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

pub fn oracle_matvec_f64(w: &[f64], x: &[f64], n_out: usize, n_in: usize) -> Vec<f64> {
    assert_eq!(w.len(), n_out * n_in);
    assert_eq!(x.len(), n_in);
    let mut out = vec![0.0f64; n_out];
    for r in 0..n_out {
        let row = &w[r * n_in..(r + 1) * n_in];
        let mut acc = 0.0f64;
        for c in 0..n_in {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

pub fn oracle_rms_norm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), w.len());
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (n as f64) + eps).sqrt();
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
    out
}

pub fn oracle_l2_norm_f64(x: &[f64], eps: f64) -> Vec<f64> {
    let mut ss = 0.0f64;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub fn oracle_imrope_1d_neox_f64_inplace(
    vec: &mut [f64],
    n_rot: usize,
    pos: usize,
    freq_base: f64,
) {
    assert!(n_rot % 2 == 0 && n_rot <= vec.len());
    let half = n_rot / 2;
    let pos_f = pos as f64;
    for i in 0..half {
        let inv_freq = freq_base.powf(-(2.0 * (i as f64)) / (n_rot as f64));
        let angle = (pos_f * inv_freq).rem_euclid(TAU);
        let (s, c) = angle.sin_cos();
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

pub fn oracle_argmax_f64(xs: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if i == 0 || v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

pub fn oracle_topk_indices_f64(xs: &[f64], k: usize) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..xs.len()).collect();
    idxs.sort_by(|&a, &b| {
        xs[b]
            .total_cmp(&xs[a])
            .then_with(|| a.cmp(&b))
    });
    idxs.truncate(k.min(xs.len()));
    idxs
}

struct SynthGgufV3 {
    kv_buf: Vec<u8>,
    kv_count: u64,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl SynthGgufV3 {
    fn new() -> Self {
        Self {
            kv_buf: Vec::new(),
            kv_count: 0,
            tensors: Vec::new(),
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(&mut self, k: &str, v: &str) {
        Self::push_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&8u32.to_le_bytes());
        Self::push_str(&mut self.kv_buf, v);
        self.kv_count += 1;
    }

    fn kv_u32(&mut self, k: &str, v: u32) {
        Self::push_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&4u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&v.to_le_bytes());
        self.kv_count += 1;
    }

    fn kv_f32(&mut self, k: &str, v: f32) {
        Self::push_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&6u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&v.to_le_bytes());
        self.kv_count += 1;
    }

    fn kv_u32_arr(&mut self, k: &str, vals: &[u32]) {
        Self::push_str(&mut self.kv_buf, k);
        self.kv_buf.extend_from_slice(&9u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&4u32.to_le_bytes());
        self.kv_buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.kv_buf.extend_from_slice(&v.to_le_bytes());
        }
        self.kv_count += 1;
    }

    fn kv_bool_arr(&mut self, k: &str, vals: &[bool]) {
        Self::push_str(&mut self.kv_buf, k);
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
            Self::push_str(&mut out, name);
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

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_norm_f32_bytes(rng: &mut SimRng, n: usize) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| 0.85 + rng.next_f32() * 0.30).collect();
    f32_slice_to_le_bytes(&vals)
}

fn make_small_f32_bytes(rng: &mut SimRng, n: usize, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| rng.signed_f32(scale)).collect();
    f32_slice_to_le_bytes(&vals)
}

fn make_bf16_matrix_bytes(rng: &mut SimRng, n_rows: usize, k_cols: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n_rows * k_cols * 2);
    for _ in 0..(n_rows * k_cols) {
        let bits = oracle_f32_to_bf16_bits(rng.signed_f32(scale));
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn make_f16_matrix_bytes(rng: &mut SimRng, n_rows: usize, k_cols: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n_rows * k_cols * 2);
    for _ in 0..(n_rows * k_cols) {
        let bits = oracle_f32_to_f16_bits(rng.signed_f32(scale));
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn make_q8_0_scaled_bytes(rng: &mut SimRng, n_rows: usize, k_cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(k_cols % 32, 0);
    let nb = k_cols / 32;
    let mut raw = vec![0u8; n_rows * nb * 34];
    for r in 0..n_rows {
        for b in 0..nb {
            let off = (r * nb + b) * 34;
            let mag = (0.3f32 + 0.7f32 * rng.next_f32()) * (scale / 127.0f32).max(1e-5);
            let d = if rng.chance(1, 2) { mag } else { -mag };
            raw[off..off + 2].copy_from_slice(&oracle_f32_to_f16_bits(d).to_le_bytes());
            rng.fill_bytes(&mut raw[off + 2..off + 34]);
        }
    }
    raw
}

fn make_q4_k_scaled_bytes(rng: &mut SimRng, n_rows: usize, k_cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let mut raw = vec![0u8; n_rows * nb * 144];
    for r in 0..n_rows {
        for b in 0..nb {
            let off = (r * nb + b) * 144;
            let d_val = (0.4f32 + 0.6f32 * rng.next_f32()) * (scale / 256.0f32).max(1e-5);
            let dm_val = d_val * (6.5f32 + 2.0f32 * rng.next_f32());
            raw[off..off + 2].copy_from_slice(&oracle_f32_to_f16_bits(d_val).to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&oracle_f32_to_f16_bits(dm_val).to_le_bytes());
            rng.fill_bytes(&mut raw[off + 4..off + 144]);
        }
    }
    raw
}

fn make_mxfp4_scaled_bytes(rng: &mut SimRng, n_rows: usize, k_cols: usize, scale: f32) -> Vec<u8> {
    assert_eq!(k_cols % QK_MXFP4, 0);
    let nb = k_cols / QK_MXFP4;
    let mut raw = vec![0u8; n_rows * nb * 17];
    let base_exp: i32 = ((scale.max(1e-4) / 12.0f32).log2().floor() as i32 + 128).clamp(112, 125);
    for r in 0..n_rows {
        for b in 0..nb {
            let off = (r * nb + b) * 17;
            raw[off] = (base_exp as u8).wrapping_add((rng.next_u32() % 3) as u8);
            rng.fill_bytes(&mut raw[off + 1..off + 17]);
        }
    }
    raw
}

fn make_matrix_bytes(
    rng: &mut SimRng,
    ty: GgmlType,
    n_rows: usize,
    k_cols: usize,
    scale: f32,
) -> Vec<u8> {
    match ty {
        GgmlType::F32 => make_small_f32_bytes(rng, n_rows * k_cols, scale),
        GgmlType::F16 => make_f16_matrix_bytes(rng, n_rows, k_cols, scale),
        GgmlType::BF16 => make_bf16_matrix_bytes(rng, n_rows, k_cols, scale),
        GgmlType::Q8_0 => make_q8_0_scaled_bytes(rng, n_rows, k_cols, scale),
        GgmlType::Q4_K => make_q4_k_scaled_bytes(rng, n_rows, k_cols, scale),
        GgmlType::MXFP4 => make_mxfp4_scaled_bytes(rng, n_rows, k_cols, scale),
        other => panic!("unexpected synth quant {other:?}"),
    }
}

fn dequant_gguf_2d_f64(
    gm: &GgufModel,
    name: &str,
    n_rows: usize,
    k_cols: usize,
) -> Result<Vec<f64>, String> {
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

#[derive(Clone, Debug)]
pub struct SynthQwen35MoeCfg {
    pub n_layer: usize,
    pub nextn_predict_layers: usize,
    pub full_attention_interval: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_sections: [u32; 4],
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_conv_kernel: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub shexp_gate_2d: bool,
    pub ssm_ab_ty: GgmlType,
    pub exp_ty: GgmlType,
    pub down_exp_ty: GgmlType,
    pub dense_ty: GgmlType,
    pub emit_recurrent_layers_kv: bool,
}

impl SynthQwen35MoeCfg {
    pub fn mini_mxfp4_bf16_1d() -> Self {
        Self {
            n_layer: 4,
            nextn_predict_layers: 1,
            full_attention_interval: 4,
            n_embd: 256,
            vocab_size: 32,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 128,
            n_rot: 64,
            rope_sections: [11, 11, 10, 0],
            rope_freq_base: 10_000_000.0,
            rms_eps: 1e-6,
            ssm_state_size: 16,
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            ssm_conv_kernel: 4,
            n_expert: 6,
            n_expert_used: 2,
            n_ff_exp: 256,
            n_ff_shexp: 256,
            shexp_gate_2d: false,
            ssm_ab_ty: GgmlType::BF16,
            exp_ty: GgmlType::MXFP4,
            down_exp_ty: GgmlType::MXFP4,
            dense_ty: GgmlType::Q8_0,
            emit_recurrent_layers_kv: true,
        }
    }

    pub fn mini_q4k_2d_shexp() -> Self {
        Self {
            n_layer: 4,
            nextn_predict_layers: 1,
            full_attention_interval: 4,
            n_embd: 256,
            vocab_size: 32,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 128,
            n_rot: 64,
            rope_sections: [11, 11, 10, 0],
            rope_freq_base: 10_000_000.0,
            rms_eps: 1e-6,
            ssm_state_size: 16,
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            ssm_conv_kernel: 4,
            n_expert: 6,
            n_expert_used: 2,
            n_ff_exp: 256,
            n_ff_shexp: 256,
            shexp_gate_2d: true,
            ssm_ab_ty: GgmlType::Q8_0,
            exp_ty: GgmlType::Q4_K,
            down_exp_ty: GgmlType::Q8_0,
            dense_ty: GgmlType::Q4_K,
            emit_recurrent_layers_kv: false,
        }
    }

    pub fn is_gdn(&self, il: usize) -> bool {
        il < self.n_layer && (il + 1) % self.full_attention_interval != 0
    }

    pub fn ssm_inner_size(&self) -> usize {
        self.ssm_time_step_rank * self.ssm_state_size
    }

    pub fn conv_ch(&self) -> usize {
        (2 * self.ssm_group_count + self.ssm_time_step_rank) * self.ssm_state_size
    }
}

pub fn build_synth_qwen35moe_gguf(rng: &mut SimRng, cfg: &SynthQwen35MoeCfg) -> Vec<u8> {
    let mut b = SynthGgufV3::new();
    let total_blocks = cfg.n_layer + cfg.nextn_predict_layers;
    let d = cfg.n_embd;
    let s = cfg.ssm_state_size;
    let hk = cfg.ssm_group_count;
    let hv = cfg.ssm_time_step_rank;
    let conv_k = cfg.ssm_conv_kernel;
    let conv_ch = cfg.conv_ch();
    let val_dim = cfg.ssm_inner_size();
    let hd = cfg.head_dim;

    b.kv_str("general.architecture", "qwen35moe");
    b.kv_str("general.name", "Ornith-1.5-Synth-A13A");
    b.kv_u32("qwen35moe.block_count", total_blocks as u32);
    if cfg.nextn_predict_layers > 0 {
        b.kv_u32("qwen35moe.nextn_predict_layers", cfg.nextn_predict_layers as u32);
    }
    b.kv_u32("qwen35moe.context_length", 1024);
    b.kv_u32("qwen35moe.embedding_length", d as u32);
    b.kv_u32("qwen35moe.attention.head_count", cfg.n_head as u32);
    b.kv_u32("qwen35moe.attention.head_count_kv", cfg.n_head_kv as u32);
    b.kv_u32("qwen35moe.attention.key_length", hd as u32);
    b.kv_u32("qwen35moe.attention.value_length", hd as u32);
    b.kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    b.kv_u32("qwen35moe.full_attention_interval", cfg.full_attention_interval as u32);
    if cfg.emit_recurrent_layers_kv {
        let recr: Vec<bool> = (0..total_blocks).map(|il| cfg.is_gdn(il)).collect();
        b.kv_bool_arr("qwen35moe.attention.recurrent_layers", &recr);
    }
    b.kv_u32("qwen35moe.rope.dimension_count", cfg.n_rot as u32);
    b.kv_u32_arr("qwen35moe.rope.dimension_sections", &cfg.rope_sections);
    b.kv_f32("qwen35moe.rope.freq_base", cfg.rope_freq_base);
    b.kv_u32("qwen35moe.ssm.conv_kernel", conv_k as u32);
    b.kv_u32("qwen35moe.ssm.state_size", s as u32);
    b.kv_u32("qwen35moe.ssm.group_count", hk as u32);
    b.kv_u32("qwen35moe.ssm.time_step_rank", hv as u32);
    b.kv_u32("qwen35moe.ssm.inner_size", val_dim as u32);
    b.kv_u32("qwen35moe.expert_count", cfg.n_expert as u32);
    b.kv_u32("qwen35moe.expert_used_count", cfg.n_expert_used as u32);
    b.kv_u32("qwen35moe.expert_feed_forward_length", cfg.n_ff_exp as u32);
    b.kv_u32(
        "qwen35moe.expert_shared_feed_forward_length",
        cfg.n_ff_shexp as u32,
    );
    b.kv_str("tokenizer.ggml.model", "gpt2");
    b.kv_str("tokenizer.ggml.pre", "qwen35");
    b.kv_u32("tokenizer.ggml.eos_token_id", 31);
    b.kv_u32("tokenizer.ggml.padding_token_id", 30);

    b.add_tensor(
        "token_embd.weight",
        vec![d as u64, cfg.vocab_size as u64],
        cfg.dense_ty,
        make_matrix_bytes(rng, cfg.dense_ty, cfg.vocab_size, d, 0.15),
    );
    b.add_tensor(
        "output_norm.weight",
        vec![d as u64],
        GgmlType::F32,
        make_norm_f32_bytes(rng, d),
    );
    b.add_tensor(
        "output.weight",
        vec![d as u64, cfg.vocab_size as u64],
        cfg.dense_ty,
        make_matrix_bytes(rng, cfg.dense_ty, cfg.vocab_size, d, 0.15),
    );

    for il in 0..total_blocks {
        let is_gdn = cfg.is_gdn(il);
        let is_mtp = il >= cfg.n_layer;
        if is_mtp {
            b.add_tensor(
                format!("blk.{il}.nextn.enorm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32_bytes(rng, d),
            );
            b.add_tensor(
                format!("blk.{il}.nextn.hnorm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32_bytes(rng, d),
            );
            b.add_tensor(
                format!("blk.{il}.nextn.eh_proj.weight"),
                vec![(2 * d) as u64, d as u64],
                cfg.dense_ty,
                make_matrix_bytes(rng, cfg.dense_ty, d, 2 * d, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.nextn.shared_head_norm.weight"),
                vec![d as u64],
                GgmlType::F32,
                make_norm_f32_bytes(rng, d),
            );
        }

        b.add_tensor(
            format!("blk.{il}.attn_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32_bytes(rng, d),
        );
        b.add_tensor(
            format!("blk.{il}.post_attention_norm.weight"),
            vec![d as u64],
            GgmlType::F32,
            make_norm_f32_bytes(rng, d),
        );

        if is_gdn {
            b.add_tensor(
                format!("blk.{il}.attn_qkv.weight"),
                vec![d as u64, conv_ch as u64],
                cfg.dense_ty,
                make_matrix_bytes(rng, cfg.dense_ty, conv_ch, d, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.attn_gate.weight"),
                vec![d as u64, val_dim as u64],
                cfg.dense_ty,
                make_matrix_bytes(rng, cfg.dense_ty, val_dim, d, 0.15),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_alpha.weight"),
                vec![d as u64, hv as u64],
                cfg.ssm_ab_ty,
                make_matrix_bytes(rng, cfg.ssm_ab_ty, hv, d, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_beta.weight"),
                vec![d as u64, hv as u64],
                cfg.ssm_ab_ty,
                make_matrix_bytes(rng, cfg.ssm_ab_ty, hv, d, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_conv1d.weight"),
                vec![conv_k as u64, conv_ch as u64],
                GgmlType::F32,
                make_small_f32_bytes(rng, conv_ch * conv_k, 0.15),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_dt.bias"),
                vec![hv as u64],
                GgmlType::F32,
                make_small_f32_bytes(rng, hv, 0.15),
            );
            let neg_a: Vec<f32> = (0..hv).map(|_| -(0.15 + rng.next_f32() * 0.25)).collect();
            b.add_tensor(
                format!("blk.{il}.ssm_a"),
                vec![hv as u64],
                GgmlType::F32,
                f32_slice_to_le_bytes(&neg_a),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_norm.weight"),
                vec![s as u64],
                GgmlType::F32,
                make_norm_f32_bytes(rng, s),
            );
            b.add_tensor(
                format!("blk.{il}.ssm_out.weight"),
                vec![val_dim as u64, d as u64],
                GgmlType::Q8_0,
                make_matrix_bytes(rng, GgmlType::Q8_0, d, val_dim, 0.12),
            );
        } else {
            b.add_tensor(
                format!("blk.{il}.attn_q.weight"),
                vec![d as u64, (cfg.n_head * hd * 2) as u64],
                cfg.dense_ty,
                make_matrix_bytes(rng, cfg.dense_ty, cfg.n_head * hd * 2, d, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.attn_k.weight"),
                vec![d as u64, (cfg.n_head_kv * hd) as u64],
                cfg.dense_ty,
                make_matrix_bytes(rng, cfg.dense_ty, cfg.n_head_kv * hd, d, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.attn_v.weight"),
                vec![d as u64, (cfg.n_head_kv * hd) as u64],
                cfg.dense_ty,
                make_matrix_bytes(rng, cfg.dense_ty, cfg.n_head_kv * hd, d, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.attn_output.weight"),
                vec![(cfg.n_head * hd) as u64, d as u64],
                cfg.dense_ty,
                make_matrix_bytes(rng, cfg.dense_ty, d, cfg.n_head * hd, 0.12),
            );
            b.add_tensor(
                format!("blk.{il}.attn_q_norm.weight"),
                vec![hd as u64],
                GgmlType::F32,
                make_norm_f32_bytes(rng, hd),
            );
            b.add_tensor(
                format!("blk.{il}.attn_k_norm.weight"),
                vec![hd as u64],
                GgmlType::F32,
                make_norm_f32_bytes(rng, hd),
            );
        }

        b.add_tensor(
            format!("blk.{il}.ffn_gate_inp.weight"),
            vec![d as u64, cfg.n_expert as u64],
            GgmlType::F32,
            make_small_f32_bytes(rng, cfg.n_expert * d, 0.18),
        );
        let mut gate_exps = Vec::new();
        let mut up_exps = Vec::new();
        let mut down_exps = Vec::new();
        for _ in 0..cfg.n_expert {
            gate_exps.extend_from_slice(&make_matrix_bytes(rng, cfg.exp_ty, cfg.n_ff_exp, d, 0.10));
            up_exps.extend_from_slice(&make_matrix_bytes(rng, cfg.exp_ty, cfg.n_ff_exp, d, 0.10));
            down_exps.extend_from_slice(&make_matrix_bytes(
                rng,
                cfg.down_exp_ty,
                d,
                cfg.n_ff_exp,
                0.10,
            ));
        }
        b.add_tensor(
            format!("blk.{il}.ffn_gate_exps.weight"),
            vec![d as u64, cfg.n_ff_exp as u64, cfg.n_expert as u64],
            cfg.exp_ty,
            gate_exps,
        );
        b.add_tensor(
            format!("blk.{il}.ffn_up_exps.weight"),
            vec![d as u64, cfg.n_ff_exp as u64, cfg.n_expert as u64],
            cfg.exp_ty,
            up_exps,
        );
        b.add_tensor(
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![cfg.n_ff_exp as u64, d as u64, cfg.n_expert as u64],
            cfg.down_exp_ty,
            down_exps,
        );
        let shexp_dims = if cfg.shexp_gate_2d {
            vec![d as u64, 1u64]
        } else {
            vec![d as u64]
        };
        b.add_tensor(
            format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            shexp_dims,
            GgmlType::F32,
            make_small_f32_bytes(rng, d, 0.15),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_gate_shexp.weight"),
            vec![d as u64, cfg.n_ff_shexp as u64],
            cfg.dense_ty,
            make_matrix_bytes(rng, cfg.dense_ty, cfg.n_ff_shexp, d, 0.10),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_up_shexp.weight"),
            vec![d as u64, cfg.n_ff_shexp as u64],
            cfg.dense_ty,
            make_matrix_bytes(rng, cfg.dense_ty, cfg.n_ff_shexp, d, 0.10),
        );
        b.add_tensor(
            format!("blk.{il}.ffn_down_shexp.weight"),
            vec![cfg.n_ff_shexp as u64, d as u64],
            cfg.dense_ty,
            make_matrix_bytes(rng, cfg.dense_ty, d, cfg.n_ff_shexp, 0.10),
        );
    }

    b.finish()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleGdnGateAct {
    Silu,
    Sigmoid,
}

#[derive(Clone, Debug)]
pub struct OracleQwen35GdnWeights {
    pub w_qkv: Vec<f64>,
    pub w_gate: Vec<f64>,
    pub w_alpha: Vec<f64>,
    pub w_beta: Vec<f64>,
    pub ssm_conv1d: Vec<f64>,
    pub ssm_dt_bias: Vec<f64>,
    pub ssm_a: Vec<f64>,
    pub ssm_norm: Vec<f64>,
    pub ssm_out: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleQwen35FullAttnWeights {
    pub w_q: Vec<f64>,
    pub w_k: Vec<f64>,
    pub w_v: Vec<f64>,
    pub w_o: Vec<f64>,
    pub q_norm: Vec<f64>,
    pub k_norm: Vec<f64>,
}

#[derive(Clone, Debug)]
pub enum OracleQwen35Mixer {
    Gdn(OracleQwen35GdnWeights),
    FullAttn(OracleQwen35FullAttnWeights),
}

#[derive(Clone, Debug)]
pub struct OracleQwen35MoeBlock {
    pub attn_norm: Vec<f64>,
    pub post_attn_norm: Vec<f64>,
    pub mixer: OracleQwen35Mixer,
    pub ffn_gate_inp: Vec<f64>,
    pub gate_exps: Vec<Vec<f64>>,
    pub up_exps: Vec<Vec<f64>>,
    pub down_exps: Vec<Vec<f64>>,
    pub ffn_gate_inp_shexp: Vec<f64>,
    pub gate_shexp: Vec<f64>,
    pub up_shexp: Vec<f64>,
    pub down_shexp: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleQwen35MtpBlock {
    pub enorm: Vec<f64>,
    pub hnorm: Vec<f64>,
    pub eh_proj: Vec<f64>,
    pub shared_head_norm: Vec<f64>,
    pub block: OracleQwen35MoeBlock,
}

#[derive(Clone, Debug)]
pub struct OracleQwen35MoeModel {
    pub cfg: SynthQwen35MoeCfg,
    pub token_embd: Vec<f64>,
    pub output_norm: Vec<f64>,
    pub output_w: Vec<f64>,
    pub layers: Vec<OracleQwen35MoeBlock>,
    pub mtp: Option<OracleQwen35MtpBlock>,
}

impl OracleQwen35MoeModel {
    pub fn from_gguf(gm: &GgufModel, cfg: &SynthQwen35MoeCfg) -> Result<Self, String> {
        let d = cfg.n_embd;
        let s = cfg.ssm_state_size;
        let hv = cfg.ssm_time_step_rank;
        let conv_k = cfg.ssm_conv_kernel;
        let conv_ch = cfg.conv_ch();
        let val_dim = cfg.ssm_inner_size();
        let hd = cfg.head_dim;

        let token_embd = dequant_gguf_2d_f64(gm, "token_embd.weight", cfg.vocab_size, d)?;
        let output_norm = dequant_gguf_2d_f64(gm, "output_norm.weight", 1, d)?;
        let output_w = dequant_gguf_2d_f64(gm, "output.weight", cfg.vocab_size, d)?;

        let load_block = |il: usize, is_gdn: bool| -> Result<OracleQwen35MoeBlock, String> {
            let attn_norm = dequant_gguf_2d_f64(gm, &format!("blk.{il}.attn_norm.weight"), 1, d)?;
            let post_attn_norm =
                dequant_gguf_2d_f64(gm, &format!("blk.{il}.post_attention_norm.weight"), 1, d)?;
            let mixer = if is_gdn {
                OracleQwen35Mixer::Gdn(OracleQwen35GdnWeights {
                    w_qkv: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.attn_qkv.weight"),
                        conv_ch,
                        d,
                    )?,
                    w_gate: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.attn_gate.weight"),
                        val_dim,
                        d,
                    )?,
                    w_alpha: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.ssm_alpha.weight"),
                        hv,
                        d,
                    )?,
                    w_beta: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.ssm_beta.weight"),
                        hv,
                        d,
                    )?,
                    ssm_conv1d: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.ssm_conv1d.weight"),
                        conv_ch,
                        conv_k,
                    )?,
                    ssm_dt_bias: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.ssm_dt.bias"),
                        1,
                        hv,
                    )?,
                    ssm_a: dequant_gguf_2d_f64(gm, &format!("blk.{il}.ssm_a"), 1, hv)?,
                    ssm_norm: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.ssm_norm.weight"),
                        1,
                        s,
                    )?,
                    ssm_out: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.ssm_out.weight"),
                        d,
                        val_dim,
                    )?,
                })
            } else {
                OracleQwen35Mixer::FullAttn(OracleQwen35FullAttnWeights {
                    w_q: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.attn_q.weight"),
                        cfg.n_head * hd * 2,
                        d,
                    )?,
                    w_k: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.attn_k.weight"),
                        cfg.n_head_kv * hd,
                        d,
                    )?,
                    w_v: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.attn_v.weight"),
                        cfg.n_head_kv * hd,
                        d,
                    )?,
                    w_o: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.attn_output.weight"),
                        d,
                        cfg.n_head * hd,
                    )?,
                    q_norm: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.attn_q_norm.weight"),
                        1,
                        hd,
                    )?,
                    k_norm: dequant_gguf_2d_f64(
                        gm,
                        &format!("blk.{il}.attn_k_norm.weight"),
                        1,
                        hd,
                    )?,
                })
            };
            Ok(OracleQwen35MoeBlock {
                attn_norm,
                post_attn_norm,
                mixer,
                ffn_gate_inp: dequant_gguf_2d_f64(
                    gm,
                    &format!("blk.{il}.ffn_gate_inp.weight"),
                    cfg.n_expert,
                    d,
                )?,
                gate_exps: dequant_gguf_3d_exps_f64(
                    gm,
                    &format!("blk.{il}.ffn_gate_exps.weight"),
                    cfg.n_expert,
                    cfg.n_ff_exp,
                    d,
                )?,
                up_exps: dequant_gguf_3d_exps_f64(
                    gm,
                    &format!("blk.{il}.ffn_up_exps.weight"),
                    cfg.n_expert,
                    cfg.n_ff_exp,
                    d,
                )?,
                down_exps: dequant_gguf_3d_exps_f64(
                    gm,
                    &format!("blk.{il}.ffn_down_exps.weight"),
                    cfg.n_expert,
                    d,
                    cfg.n_ff_exp,
                )?,
                ffn_gate_inp_shexp: dequant_gguf_2d_f64(
                    gm,
                    &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                    1,
                    d,
                )?,
                gate_shexp: dequant_gguf_2d_f64(
                    gm,
                    &format!("blk.{il}.ffn_gate_shexp.weight"),
                    cfg.n_ff_shexp,
                    d,
                )?,
                up_shexp: dequant_gguf_2d_f64(
                    gm,
                    &format!("blk.{il}.ffn_up_shexp.weight"),
                    cfg.n_ff_shexp,
                    d,
                )?,
                down_shexp: dequant_gguf_2d_f64(
                    gm,
                    &format!("blk.{il}.ffn_down_shexp.weight"),
                    d,
                    cfg.n_ff_shexp,
                )?,
            })
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(load_block(il, cfg.is_gdn(il))?);
        }
        let mtp = if cfg.nextn_predict_layers > 0 {
            let il = cfg.n_layer;
            Some(OracleQwen35MtpBlock {
                enorm: dequant_gguf_2d_f64(gm, &format!("blk.{il}.nextn.enorm.weight"), 1, d)?,
                hnorm: dequant_gguf_2d_f64(gm, &format!("blk.{il}.nextn.hnorm.weight"), 1, d)?,
                eh_proj: dequant_gguf_2d_f64(
                    gm,
                    &format!("blk.{il}.nextn.eh_proj.weight"),
                    d,
                    2 * d,
                )?,
                shared_head_norm: dequant_gguf_2d_f64(
                    gm,
                    &format!("blk.{il}.nextn.shared_head_norm.weight"),
                    1,
                    d,
                )?,
                block: load_block(il, false)?,
            })
        } else {
            None
        };

        Ok(Self {
            cfg: cfg.clone(),
            token_embd,
            output_norm,
            output_w,
            layers,
            mtp,
        })
    }
}

#[derive(Clone, Debug)]
pub struct OracleQwen35GdnState {
    pub conv_buf: Vec<f64>,
    pub s_mat: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleQwen35KvState {
    pub k_hist: Vec<Vec<f64>>,
    pub v_hist: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct OracleQwen35MoeState {
    pub gdn_states: Vec<Option<OracleQwen35GdnState>>,
    pub kv_states: Vec<Option<OracleQwen35KvState>>,
    pub mtp_kv: OracleQwen35KvState,
    pub pos: usize,
    pub mtp_pos: usize,
}

impl OracleQwen35MoeState {
    pub fn new(cfg: &SynthQwen35MoeCfg) -> Self {
        let conv_ch = cfg.conv_ch();
        let hist = cfg.ssm_conv_kernel.saturating_sub(1);
        let s_len = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        let mut gdn_states = Vec::with_capacity(cfg.n_layer);
        let mut kv_states = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.is_gdn(il) {
                gdn_states.push(Some(OracleQwen35GdnState {
                    conv_buf: vec![0.0f64; hist * conv_ch],
                    s_mat: vec![0.0f64; s_len],
                }));
                kv_states.push(None);
            } else {
                gdn_states.push(None);
                kv_states.push(Some(OracleQwen35KvState {
                    k_hist: Vec::new(),
                    v_hist: Vec::new(),
                }));
            }
        }
        Self {
            gdn_states,
            kv_states,
            mtp_kv: OracleQwen35KvState {
                k_hist: Vec::new(),
                v_hist: Vec::new(),
            },
            pos: 0,
            mtp_pos: 0,
        }
    }
}

fn oracle_qwen35_gdn_step_f64(
    cfg: &SynthQwen35MoeCfg,
    w: &OracleQwen35GdnWeights,
    st: &mut OracleQwen35GdnState,
    x: &[f64],
    gate_act: OracleGdnGateAct,
    repeat_interleave: bool,
) -> Vec<f64> {
    let d = cfg.n_embd;
    let s = cfg.ssm_state_size;
    let hk = cfg.ssm_group_count;
    let hv = cfg.ssm_time_step_rank;
    let conv_k = cfg.ssm_conv_kernel;
    let key_dim = hk * s;
    let val_dim = hv * s;
    let conv_ch = 2 * key_dim + val_dim;
    let eps = cfg.rms_eps as f64;

    let qkv_raw = oracle_matvec_f64(&w.w_qkv, x, conv_ch, d);
    let z = oracle_matvec_f64(&w.w_gate, x, val_dim, d);
    let alpha = oracle_matvec_f64(&w.w_alpha, x, hv, d);
    let beta: Vec<f64> = oracle_matvec_f64(&w.w_beta, x, hv, d)
        .into_iter()
        .map(oracle_sigmoid_f64)
        .collect();
    let g: Vec<f64> = (0..hv)
        .map(|h| oracle_softplus_f64(alpha[h] + w.ssm_dt_bias[h]) * w.ssm_a[h])
        .collect();

    let hist = conv_k - 1;
    let mut conv_out = vec![0.0f64; conv_ch];
    for ch in 0..conv_ch {
        let mut acc = 0.0f64;
        for k in 0..hist {
            acc += w.ssm_conv1d[ch * conv_k + k] * st.conv_buf[k * conv_ch + ch];
        }
        acc += w.ssm_conv1d[ch * conv_k + hist] * qkv_raw[ch];
        conv_out[ch] = oracle_silu_f64(acc);
    }
    if hist > 1 {
        st.conv_buf.copy_within(conv_ch..hist * conv_ch, 0);
    }
    if hist > 0 {
        st.conv_buf[(hist - 1) * conv_ch..hist * conv_ch].copy_from_slice(&qkv_raw);
    }

    let mut q_heads = Vec::with_capacity(hk);
    let mut k_heads = Vec::with_capacity(hk);
    for h in 0..hk {
        q_heads.push(oracle_l2_norm_f64(&conv_out[h * s..(h + 1) * s], eps));
        k_heads.push(oracle_l2_norm_f64(
            &conv_out[key_dim + h * s..key_dim + (h + 1) * s],
            eps,
        ));
    }

    let q_scale = 1.0 / (s as f64).sqrt();
    let grp = hv / hk;
    let mut o_gated = vec![0.0f64; val_dim];
    for h in 0..hv {
        let hk_idx = if repeat_interleave { h / grp } else { h % hk };
        let q = &q_heads[hk_idx];
        let k = &k_heads[hk_idx];
        let v = &conv_out[2 * key_dim + h * s..2 * key_dim + (h + 1) * s];
        let decay = g[h].exp();
        let b = beta[h];
        let sm = &mut st.s_mat[h * s * s..(h + 1) * s * s];
        for elem in sm.iter_mut() {
            *elem *= decay;
        }
        let mut delta = vec![0.0f64; s];
        for j in 0..s {
            let mut sk = 0.0f64;
            for i in 0..s {
                sk += sm[i * s + j] * k[i];
            }
            delta[j] = (v[j] - sk) * b;
        }
        for i in 0..s {
            let ki = k[i];
            for j in 0..s {
                sm[i * s + j] += ki * delta[j];
            }
        }
        let mut o_h = vec![0.0f64; s];
        for j in 0..s {
            let mut acc = 0.0f64;
            for i in 0..s {
                acc += sm[i * s + j] * (q[i] * q_scale);
            }
            o_h[j] = acc;
        }
        let o_norm = oracle_rms_norm_f64(&o_h, &w.ssm_norm, eps);
        for j in 0..s {
            let zv = z[h * s + j];
            let gval = match gate_act {
                OracleGdnGateAct::Silu => oracle_silu_f64(zv),
                OracleGdnGateAct::Sigmoid => oracle_sigmoid_f64(zv),
            };
            o_gated[h * s + j] = o_norm[j] * gval;
        }
    }

    oracle_matvec_f64(&w.ssm_out, &o_gated, d, val_dim)
}

fn oracle_qwen35_full_attn_step_f64(
    cfg: &SynthQwen35MoeCfg,
    w: &OracleQwen35FullAttnWeights,
    kv: &mut OracleQwen35KvState,
    x: &[f64],
    pos: usize,
) -> Vec<f64> {
    let d = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let eps = cfg.rms_eps as f64;
    let rbase = cfg.rope_freq_base as f64;
    let qg_all = oracle_matvec_f64(&w.w_q, x, nh * hd * 2, d);
    let k_raw = oracle_matvec_f64(&w.w_k, x, nkv * hd, d);
    let v_raw = oracle_matvec_f64(&w.w_v, x, nkv * hd, d);

    let mut q_heads = Vec::with_capacity(nh);
    let mut gate_heads = Vec::with_capacity(nh);
    for h in 0..nh {
        let base = h * 2 * hd;
        let mut qh = oracle_rms_norm_f64(&qg_all[base..base + hd], &w.q_norm, eps);
        oracle_imrope_1d_neox_f64_inplace(&mut qh, cfg.n_rot, pos, rbase);
        q_heads.push(qh);
        gate_heads.push(qg_all[base + hd..base + 2 * hd].to_vec());
    }

    let mut k_cur = vec![0.0f64; nkv * hd];
    for h in 0..nkv {
        let base = h * hd;
        let mut kh = oracle_rms_norm_f64(&k_raw[base..base + hd], &w.k_norm, eps);
        oracle_imrope_1d_neox_f64_inplace(&mut kh, cfg.n_rot, pos, rbase);
        k_cur[base..base + hd].copy_from_slice(&kh);
    }
    kv.k_hist.push(k_cur);
    kv.v_hist.push(v_raw);

    let seq_len = kv.k_hist.len();
    let gqa = nh / nkv;
    let scale = 1.0 / (hd as f64).sqrt();
    let mut ctx = vec![0.0f64; nh * hd];

    for h in 0..nh {
        let kvh = h / gqa;
        let qh = &q_heads[h];
        let mut scores = vec![0.0f64; seq_len];
        let mut max_s = f64::NEG_INFINITY;
        for t in 0..seq_len {
            let kt = &kv.k_hist[t][kvh * hd..(kvh + 1) * hd];
            let mut dot = 0.0f64;
            for j in 0..hd {
                dot += qh[j] * kt[j];
            }
            let sc = dot * scale;
            scores[t] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut denom = 0.0f64;
        for sc in &mut scores {
            *sc = (*sc - max_s).exp();
            denom += *sc;
        }
        for sc in &mut scores {
            *sc /= denom;
        }
        let dst = &mut ctx[h * hd..(h + 1) * hd];
        for t in 0..seq_len {
            let vt = &kv.v_hist[t][kvh * hd..(kvh + 1) * hd];
            let w_t = scores[t];
            for j in 0..hd {
                dst[j] += w_t * vt[j];
            }
        }
        let gh = &gate_heads[h];
        for j in 0..hd {
            dst[j] *= oracle_sigmoid_f64(gh[j]);
        }
    }

    oracle_matvec_f64(&w.w_o, &ctx, d, nh * hd)
}

fn oracle_qwen35_moe_step_f64(
    cfg: &SynthQwen35MoeCfg,
    blk: &OracleQwen35MoeBlock,
    x: &[f64],
) -> Vec<f64> {
    let d = cfg.n_embd;
    let router_logits = oracle_matvec_f64(&blk.ffn_gate_inp, x, cfg.n_expert, d);
    let mut max_l = f64::NEG_INFINITY;
    for &v in &router_logits {
        if v > max_l {
            max_l = v;
        }
    }
    let mut probs: Vec<f64> = router_logits.iter().map(|&v| (v - max_l).exp()).collect();
    let p_sum: f64 = probs.iter().sum();
    for p in &mut probs {
        *p /= p_sum;
    }
    let top_ids = oracle_topk_indices_f64(&probs, cfg.n_expert_used);
    let mut top_sum = 0.0f64;
    for &eid in &top_ids {
        top_sum += probs[eid];
    }
    let inv_top = if top_sum > 0.0 { 1.0 / top_sum } else { 0.0 };

    let mut out = vec![0.0f64; d];
    for &eid in &top_ids {
        let w = probs[eid] * inv_top;
        let g = oracle_matvec_f64(&blk.gate_exps[eid], x, cfg.n_ff_exp, d);
        let u = oracle_matvec_f64(&blk.up_exps[eid], x, cfg.n_ff_exp, d);
        let act: Vec<f64> = g
            .iter()
            .zip(u.iter())
            .map(|(&gv, &uv)| oracle_silu_f64(gv) * uv)
            .collect();
        let dn = oracle_matvec_f64(&blk.down_exps[eid], &act, d, cfg.n_ff_exp);
        for i in 0..d {
            out[i] += w * dn[i];
        }
    }

    let mut sh_dot = 0.0f64;
    for i in 0..d {
        sh_dot += blk.ffn_gate_inp_shexp[i] * x[i];
    }
    let sh_gate = oracle_sigmoid_f64(sh_dot);
    let sg = oracle_matvec_f64(&blk.gate_shexp, x, cfg.n_ff_shexp, d);
    let su = oracle_matvec_f64(&blk.up_shexp, x, cfg.n_ff_shexp, d);
    let sact: Vec<f64> = sg
        .iter()
        .zip(su.iter())
        .map(|(&gv, &uv)| oracle_silu_f64(gv) * uv)
        .collect();
    let sdn = oracle_matvec_f64(&blk.down_shexp, &sact, d, cfg.n_ff_shexp);
    for i in 0..d {
        out[i] += sh_gate * sdn[i];
    }

    out
}

pub fn oracle_qwen35moe_forward_token_f64(
    model: &OracleQwen35MoeModel,
    state: &mut OracleQwen35MoeState,
    token_id: usize,
    gate_act: OracleGdnGateAct,
    repeat_interleave: bool,
) -> (Vec<f64>, Vec<f64>) {
    let cfg = &model.cfg;
    let d = cfg.n_embd;
    let eps = cfg.rms_eps as f64;
    let pos = state.pos;
    let mut x = model.token_embd[token_id * d..(token_id + 1) * d].to_vec();

    for (il, blk) in model.layers.iter().enumerate() {
        let xn = oracle_rms_norm_f64(&x, &blk.attn_norm, eps);
        let mixer_out = match &blk.mixer {
            OracleQwen35Mixer::Gdn(gw) => {
                let gst = state.gdn_states[il]
                    .as_mut()
                    .expect("gdn state present for GDN layer");
                oracle_qwen35_gdn_step_f64(cfg, gw, gst, &xn, gate_act, repeat_interleave)
            }
            OracleQwen35Mixer::FullAttn(aw) => {
                let kv = state.kv_states[il]
                    .as_mut()
                    .expect("kv state present for full attn layer");
                oracle_qwen35_full_attn_step_f64(cfg, aw, kv, &xn, pos)
            }
        };
        for i in 0..d {
            x[i] += mixer_out[i];
        }
        let fn_in = oracle_rms_norm_f64(&x, &blk.post_attn_norm, eps);
        let ffn_out = oracle_qwen35_moe_step_f64(cfg, blk, &fn_in);
        for i in 0..d {
            x[i] += ffn_out[i];
        }
    }

    state.pos += 1;
    let post_norm_h = oracle_rms_norm_f64(&x, &model.output_norm, eps);
    let logits = oracle_matvec_f64(&model.output_w, &post_norm_h, cfg.vocab_size, d);
    (post_norm_h, logits)
}

pub fn oracle_qwen35moe_mtp1_step_f64(
    model: &OracleQwen35MoeModel,
    state: &mut OracleQwen35MoeState,
    next_token_id: usize,
    post_output_norm_h: &[f64],
) -> Vec<f64> {
    let cfg = &model.cfg;
    let d = cfg.n_embd;
    let eps = cfg.rms_eps as f64;
    let mtp = model.mtp.as_ref().expect("MTP block present");
    let emb = &model.token_embd[next_token_id * d..(next_token_id + 1) * d];
    let e_norm = oracle_rms_norm_f64(emb, &mtp.enorm, eps);
    let h_norm = oracle_rms_norm_f64(post_output_norm_h, &mtp.hnorm, eps);
    let mut eh = Vec::with_capacity(2 * d);
    eh.extend_from_slice(&e_norm);
    eh.extend_from_slice(&h_norm);
    let mut x = oracle_matvec_f64(&mtp.eh_proj, &eh, d, 2 * d);

    let xn = oracle_rms_norm_f64(&x, &mtp.block.attn_norm, eps);
    let attn_out = match &mtp.block.mixer {
        OracleQwen35Mixer::FullAttn(aw) => {
            oracle_qwen35_full_attn_step_f64(cfg, aw, &mut state.mtp_kv, &xn, state.mtp_pos)
        }
        OracleQwen35Mixer::Gdn(_) => panic!("MTP block must be full attention"),
    };
    state.mtp_pos += 1;
    for i in 0..d {
        x[i] += attn_out[i];
    }
    let fn_in = oracle_rms_norm_f64(&x, &mtp.block.post_attn_norm, eps);
    let ffn_out = oracle_qwen35_moe_step_f64(cfg, &mtp.block, &fn_in);
    for i in 0..d {
        x[i] += ffn_out[i];
    }
    let h_mtp = oracle_rms_norm_f64(&x, &mtp.shared_head_norm, eps);
    oracle_matvec_f64(&model.output_w, &h_mtp, cfg.vocab_size, d)
}

#[derive(Clone, Debug)]
pub struct OracleOneBitDraftHead {
    pub vocab: usize,
    pub dim: usize,
    pub block_size: usize,
    pub weights_f64: Vec<f64>,
    pub row_sign_bits: Vec<Vec<u64>>,
    pub row_block_abs_mean: Vec<f64>,
    pub row_block_resid_l2: Vec<f64>,
}

impl OracleOneBitDraftHead {
    pub fn build(weights_f64: Vec<f64>, vocab: usize, dim: usize, block_size: usize) -> Self {
        assert_eq!(weights_f64.len(), vocab * dim);
        assert!(block_size > 0 && dim % block_size == 0);
        let n_blocks = dim / block_size;
        let words_per_row = (dim + 63) / 64;
        let mut row_sign_bits = vec![vec![0u64; words_per_row]; vocab];
        let mut row_block_abs_mean = vec![0.0f64; vocab * n_blocks];
        let mut row_block_resid_l2 = vec![0.0f64; vocab * n_blocks];

        for v in 0..vocab {
            let row = &weights_f64[v * dim..(v + 1) * dim];
            for b in 0..n_blocks {
                let s0 = b * block_size;
                let mut sum_abs = 0.0f64;
                for j in 0..block_size {
                    let c = s0 + j;
                    if row[c] >= 0.0 {
                        row_sign_bits[v][c / 64] |= 1u64 << (c % 64);
                    }
                    sum_abs += row[c].abs();
                }
                let alpha = sum_abs / (block_size as f64);
                row_block_abs_mean[v * n_blocks + b] = alpha;
                let mut err_sq = 0.0f64;
                for j in 0..block_size {
                    let c = s0 + j;
                    let sgn = if ((row_sign_bits[v][c / 64] >> (c % 64)) & 1) != 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let resid = row[c] - alpha * sgn;
                    err_sq += resid * resid;
                }
                row_block_resid_l2[v * n_blocks + b] = err_sq.sqrt();
            }
        }

        Self {
            vocab,
            dim,
            block_size,
            weights_f64,
            row_sign_bits,
            row_block_abs_mean,
            row_block_resid_l2,
        }
    }

    pub fn upper_bound_row(&self, v: usize, x: &[f64], x_block_l2: &[f64]) -> f64 {
        let n_blocks = self.dim / self.block_size;
        let mut ub = 0.0f64;
        for b in 0..n_blocks {
            let s0 = b * self.block_size;
            let mut sdot = 0.0f64;
            for j in 0..self.block_size {
                let c = s0 + j;
                let sgn = if ((self.row_sign_bits[v][c / 64] >> (c % 64)) & 1) != 0 {
                    1.0
                } else {
                    -1.0
                };
                sdot += sgn * x[c];
            }
            let alpha = self.row_block_abs_mean[v * n_blocks + b];
            let r_l2 = self.row_block_resid_l2[v * n_blocks + b];
            ub += alpha * sdot + r_l2 * x_block_l2[b];
        }
        ub
    }

    pub fn exact_screen_topk(&self, x: &[f64], k: usize) -> (Vec<(usize, f64)>, usize) {
        assert_eq!(x.len(), self.dim);
        let n_blocks = self.dim / self.block_size;
        let mut x_block_l2 = vec![0.0f64; n_blocks];
        for b in 0..n_blocks {
            let s0 = b * self.block_size;
            let mut ss = 0.0f64;
            for j in 0..self.block_size {
                let xv = x[s0 + j];
                ss += xv * xv;
            }
            x_block_l2[b] = ss.sqrt();
        }

        let mut ubs: Vec<(usize, f64)> = (0..self.vocab)
            .map(|v| (v, self.upper_bound_row(v, x, &x_block_l2)))
            .collect();
        ubs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut exact_heap: Vec<(usize, f64)> = Vec::new();
        let mut evals = 0usize;
        for (v, ub) in ubs {
            if exact_heap.len() >= k {
                let kth = exact_heap[k - 1].1;
                if ub + 1e-12 < kth {
                    break;
                }
            }
            let row = &self.weights_f64[v * self.dim..(v + 1) * self.dim];
            let mut acc = 0.0f64;
            for c in 0..self.dim {
                acc += row[c] * x[c];
            }
            evals += 1;
            exact_heap.push((v, acc));
            exact_heap.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if exact_heap.len() > k {
                exact_heap.truncate(k);
            }
        }
        (exact_heap, evals)
    }
}

#[inline]
pub fn oracle_byte_perm(a: u32, b: u32, sel: u32) -> u32 {
    let ab = a.to_le_bytes();
    let bb = b.to_le_bytes();
    let tbl = [ab[0], ab[1], ab[2], ab[3], bb[0], bb[1], bb[2], bb[3]];
    let mut out = [0u8; 4];
    for i in 0..4usize {
        let nib = ((sel >> (i * 4)) & 0x0f) as usize;
        let raw = tbl[nib & 0x07];
        out[i] = if (nib & 0x08) != 0 {
            if (raw & 0x80) != 0 { 0xff } else { 0x00 }
        } else {
            raw
        };
    }
    u32::from_le_bytes(out)
}

#[inline]
pub fn oracle_extensa_7alu_mxfp4_nibbles4_to_i8x4(u4: u32) -> i32 {
    let m = u4 & 0x0707_0707u32;
    let t = m | (m >> 4);
    let sel = oracle_byte_perm(t, 0u32, 0x0020u32);
    let pos = oracle_byte_perm(0x0302_0100u32, 0x0c08_0604u32, sel);
    let neg = oracle_byte_perm(0xfdfe_ff00u32, 0xf4f8_fafcu32, sel);
    let sign_mask = ((u4 & 0x0808_0808u32) >> 3).wrapping_mul(0xffu32);
    ((pos & !sign_mask) | (neg & sign_mask)) as i32
}

#[inline]
pub fn oracle_dp4a(a: i32, b: i32, acc: i32) -> i32 {
    let ab = (a as u32).to_le_bytes();
    let bb = (b as u32).to_le_bytes();
    let mut sum = acc;
    for i in 0..4usize {
        sum = sum.wrapping_add((ab[i] as i8 as i32) * (bb[i] as i8 as i32));
    }
    sum
}

pub fn build_ticasst1_raw_bytes(
    magic: [u8; 8],
    version: u32,
    n_edits_hdr: u32,
    layout_digest: [u8; 16],
    flags: u32,
    edits: &[(u16, u16, u32, u32)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(CASSETTE_HEADER_BYTES + edits.len() * CASSETTE_RECORD_BYTES);
    out.extend_from_slice(&magic);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&n_edits_hdr.to_le_bytes());
    out.extend_from_slice(&layout_digest);
    out.extend_from_slice(&flags.to_le_bytes());
    for &(layer, slot, quant_tag, bias_bits) in edits {
        out.extend_from_slice(&layer.to_le_bytes());
        out.extend_from_slice(&slot.to_le_bytes());
        out.extend_from_slice(&quant_tag.to_le_bytes());
        out.extend_from_slice(&bias_bits.to_le_bytes());
    }
    out
}

pub fn build_qwen4pt1_legacy_bytes(
    version: u32,
    layout_digest: [u8; 16],
    edits: &[(u16, u16)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        CASSETTE_LEGACY_HEADER_BYTES + edits.len() * CASSETTE_LEGACY_RECORD_BYTES,
    );
    out.extend_from_slice(&CASSETTE_LEGACY_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(edits.len() as u32).to_le_bytes());
    out.extend_from_slice(&layout_digest);
    for &(layer, slot) in edits {
        out.extend_from_slice(&layer.to_le_bytes());
        out.extend_from_slice(&slot.to_le_bytes());
    }
    out
}

pub fn oracle_apply_cassette_bias_f64(
    logits: &[f64],
    layer: usize,
    beta: f64,
    entries: &[(usize, usize, f64)],
) -> Vec<f64> {
    let mut out = logits.to_vec();
    if beta == 0.0 || !beta.is_finite() {
        return out;
    }
    for &(l, e, b) in entries {
        if l == layer && e < out.len() {
            let delta = (beta * b).clamp(CASSETTE_BETA_MIN as f64, CASSETTE_BETA_MAX as f64);
            out[e] += delta;
        }
    }
    out
}

pub fn oracle_two_stage_lora_f64(
    base_y: &[f64],
    x: &[f64],
    a: &[f64],
    b: &[f64],
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    scale: f64,
) -> Vec<f64> {
    assert_eq!(base_y.len(), out_dim);
    assert_eq!(x.len(), in_dim);
    assert_eq!(a.len(), rank * in_dim);
    assert_eq!(b.len(), out_dim * rank);
    if scale == 0.0 {
        return base_y.to_vec();
    }
    let h_mid = oracle_matvec_f64(a, x, rank, in_dim);
    let delta = oracle_matvec_f64(b, &h_mid, out_dim, rank);
    let mut out = base_y.to_vec();
    for i in 0..out_dim {
        out[i] += scale * delta[i];
    }
    out
}

fn run_bmc_cassette_exhaustive() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_ticasst1_cassette";
    let mut stats = BmcStats::default();
    let digest_a = [0xA5u8; 16];
    let digest_b = [0x5Au8; 16];

    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        matches!(CassetteFile::parse(&[]), Err(CassetteError::TruncatedHeader { .. }))
            && matches!(
                CassetteFile::parse(&CASSETTE_MAGIC),
                Err(CassetteError::TruncatedHeader { .. })
            )
            && matches!(
                CassetteFile::parse(&[0u8; 40]),
                Err(CassetteError::BadMagic(_))
            ),
        "TruncatedHeader and BadMagic rejected deterministically",
        || "header rejection failed".to_string(),
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 3;

    let bad_ver = build_ticasst1_raw_bytes(
        CASSETTE_MAGIC,
        CASSETTE_VERSION + 1,
        1,
        digest_a,
        0,
        &[(0, 1, 0, 1.0f32.to_bits())],
    );
    let empty_tbl = build_ticasst1_raw_bytes(CASSETTE_MAGIC, CASSETTE_VERSION, 0, digest_a, 0, &[]);
    let too_many = build_ticasst1_raw_bytes(
        CASSETTE_MAGIC,
        CASSETTE_VERSION,
        (MAX_CASSETTE_EDITS + 1) as u32,
        digest_a,
        0,
        &[],
    );
    let trunc_tbl = build_ticasst1_raw_bytes(CASSETTE_MAGIC, CASSETTE_VERSION, 2, digest_a, 0, &[(0, 1, 0, 1.0f32.to_bits())]);
    let nan_bias = build_ticasst1_raw_bytes(
        CASSETTE_MAGIC,
        CASSETTE_VERSION,
        1,
        digest_a,
        0,
        &[(0, 1, 0, f32::NAN.to_bits())],
    );
    let inf_bias = build_ticasst1_raw_bytes(
        CASSETTE_MAGIC,
        CASSETTE_VERSION,
        1,
        digest_a,
        0,
        &[(0, 1, 0, f32::INFINITY.to_bits())],
    );
    let dup_slot = build_ticasst1_raw_bytes(
        CASSETTE_MAGIC,
        CASSETTE_VERSION,
        2,
        digest_a,
        0,
        &[(1, 3, 0, 1.0f32.to_bits()), (1, 3, 0, 2.0f32.to_bits())],
    );
    let oob_layer = build_ticasst1_raw_bytes(
        CASSETTE_MAGIC,
        CASSETTE_VERSION,
        1,
        digest_a,
        0,
        &[(8, 1, 0, 1.0f32.to_bits())],
    );
    let oob_exp = build_ticasst1_raw_bytes(
        CASSETTE_MAGIC,
        CASSETTE_VERSION,
        1,
        digest_a,
        0,
        &[(1, 32, 0, 1.0f32.to_bits())],
    );
    let valid_a = CassetteFile::encode_ticasst1(
        digest_a,
        7,
        &[
            CassetteEdit {
                layer: 2,
                slot: 5,
                quant_tag: 1,
                bias_scale: 1.5,
            },
            CassetteEdit {
                layer: 0,
                slot: 3,
                quant_tag: 2,
                bias_scale: -0.5,
            },
        ],
        &[0x11, 0x22],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 1, "encode_ticasst1", format!("{e}")))?;

    let err_ok = matches!(CassetteFile::parse(&bad_ver), Err(CassetteError::UnsupportedVersion(_)))
        && matches!(CassetteFile::parse(&empty_tbl), Err(CassetteError::EmptyEditTable))
        && matches!(CassetteFile::parse(&too_many), Err(CassetteError::TooManyEdits { .. }))
        && matches!(CassetteFile::parse(&trunc_tbl), Err(CassetteError::TruncatedTable { .. }))
        && matches!(CassetteFile::parse(&nan_bias), Err(CassetteError::NonFiniteBiasScale { .. }))
        && matches!(CassetteFile::parse(&inf_bias), Err(CassetteError::NonFiniteBiasScale { .. }))
        && matches!(CassetteFile::parse(&dup_slot), Err(CassetteError::DuplicateSlot { .. }))
        && matches!(
            CassetteFile::parse_and_validate(&oob_layer, None, 8, 32),
            Err(CassetteError::LayerOutOfBounds { .. })
        )
        && matches!(
            CassetteFile::parse_and_validate(&oob_exp, None, 8, 32),
            Err(CassetteError::ExpertOutOfBounds { .. })
        )
        && matches!(
            CassetteFile::parse_and_validate(&valid_a, Some(digest_b), 8, 32),
            Err(CassetteError::LayoutDigestMismatch { .. })
        )
        && matches!(
            CassetteFile::parse_and_validate(&valid_a, None, 0, 32),
            Err(CassetteError::InvalidDimensions { .. })
        )
        && matches!(
            CassetteFile::parse_and_validate(&valid_a, None, MAX_CASSETTE_LAYERS + 1, 32),
            Err(CassetteError::InvalidDimensions { .. })
        )
        && matches!(
            CassetteFile::parse_and_validate(&valid_a, None, 8, MAX_CASSETTE_EXPERTS + 1),
            Err(CassetteError::InvalidDimensions { .. })
        );
    check_invariant(
        SUITE,
        scenario,
        0,
        2,
        err_ok,
        "all malformed TICASST1 header/table/bounds/digest/dimension variants fail explicitly",
        || "one or more malformed cassette cases not rejected".to_string(),
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 13;

    let parsed_a = CassetteFile::parse_and_validate(&valid_a, Some(digest_a), 8, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 3, "parse_and_validate", format!("{e}")))?;
    let legacy_raw = build_qwen4pt1_legacy_bytes(CASSETTE_VERSION, digest_b, &[(1, 4), (0, 2)]);
    let parsed_legacy = CassetteFile::parse_and_validate(&legacy_raw, Some(digest_b), 8, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 4, "parse legacy qwen4pt1", format!("{e}")))?;
    let collide_raw = CassetteFile::encode_ticasst1(
        digest_b,
        0,
        &[CassetteEdit {
            layer: 0,
            slot: 3,
            quant_tag: 0,
            bias_scale: 1.0,
        }],
        &[],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "encode collider", format!("{e}")))?;
    let parsed_collide = CassetteFile::parse_and_validate(&collide_raw, None, 8, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "parse collider", format!("{e}")))?;

    let mut too_many_cas = Vec::with_capacity(MAX_LOADED_CASSETTES + 1);
    for _ in 0..=MAX_LOADED_CASSETTES {
        too_many_cas.push(parsed_a.clone());
    }
    let stack_ok = parsed_a.header.format == CassetteFormat::Ticasst1
        && parsed_legacy.header.format == CassetteFormat::Qwen4pt1
        && parsed_legacy.edits.iter().all(|e| e.bias_scale == 1.0)
        && matches!(
            CassetteBiasTable::from_cassettes(&[parsed_a.clone(), parsed_collide], 8, 32),
            Err(CassetteError::StackCollision { layer: 0, slot: 3 })
        )
        && matches!(
            CassetteBiasTable::from_cassettes(&too_many_cas, 8, 32),
            Err(CassetteError::TooManyCassettes { max }) if max == MAX_LOADED_CASSETTES
        );
    check_invariant(
        SUITE,
        scenario,
        0,
        7,
        stack_ok,
        "CassetteFormat TICASST1/QWEN4PT1, StackCollision, and TooManyCassettes bounds hold",
        || "stack/legacy check failed".to_string(),
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 4;

    let tbl = CassetteBiasTable::from_cassettes(&[parsed_a.clone(), parsed_legacy], 8, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "from_cassettes", format!("{e}")))?;
    let beta_ok = validate_cassette_beta(CASSETTE_DEFAULT_BETA).is_ok()
        && validate_cassette_beta(0.0).is_ok()
        && validate_cassette_beta(CASSETTE_BETA_MIN).is_ok()
        && validate_cassette_beta(CASSETTE_BETA_MAX).is_ok()
        && matches!(validate_cassette_beta(f32::NAN), Err(CassetteError::InvalidBeta(_)))
        && matches!(validate_cassette_beta(f32::INFINITY), Err(CassetteError::InvalidBeta(_)))
        && matches!(
            validate_cassette_beta(CASSETTE_BETA_MAX + 1.0),
            Err(CassetteError::InvalidBeta(_))
        )
        && matches!(
            validate_cassette_beta(CASSETTE_BETA_MIN - 1.0),
            Err(CassetteError::InvalidBeta(_))
        );
    let long_name = "a".repeat(MAX_CASSETTE_NAME_LEN + 1);
    let name_ok = validate_cassette_name("math_v1.0-prod").is_ok()
        && matches!(validate_cassette_name(""), Err(CassetteError::InvalidName))
        && matches!(validate_cassette_name("../etc/passwd"), Err(CassetteError::InvalidName))
        && matches!(validate_cassette_name("bad name"), Err(CassetteError::InvalidName))
        && matches!(validate_cassette_name(&long_name), Err(CassetteError::InvalidName));
    let key_base = 0x1234_5678u64;
    let key_zero = mix_cassette_cache_key(key_base, tbl.hash64(), 0.0);
    let key_pos = mix_cassette_cache_key(key_base, tbl.hash64(), 1.0);
    let key_neg = mix_cassette_cache_key(key_base, tbl.hash64(), -1.0);
    let adapt_none = RequestAdapter::default();
    let adapt_on = RequestAdapter::default().with_cassette_beta(-1.5, key_neg);
    let adapt_zero = RequestAdapter::default().with_cassette_beta(0.0, key_zero);

    let j_none = json::parse_json(br#"{"model":"dsv41"}"#, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "json parse none", e))?;
    let j_str = json::parse_json(br#"{"cassette":"math_v1","cassette_beta":-1.25}"#, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "json parse str", e))?;
    let j_obj = json::parse_json(br#"{"cassette":{"name":"math_v1","beta":0.75}}"#, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "json parse obj", e))?;
    let j_bad_name = json::parse_json(br#"{"cassette":"../bad"}"#, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "json parse bad", e))?;
    let p_none = parse_cassette_request(&j_none)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "parse_cassette_request none", e))?;
    let p_str = parse_cassette_request(&j_str)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "parse_cassette_request str", e))?;
    let p_obj = parse_cassette_request(&j_obj)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "parse_cassette_request obj", e))?;
    let p_bad_err = parse_cassette_request(&j_bad_name).is_err();

    let srv_cfg = ServerCassetteConfig {
        names: vec!["math_v1".to_string()],
        cassette_hash: tbl.hash64(),
        default_beta: -1.0,
        default_on: false,
    };
    let res_omitted = resolve_cassette_request(Some(&srv_cfg), None, adapt_none)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "resolve omitted", e))?;
    let res_req = resolve_cassette_request(Some(&srv_cfg), p_str.as_ref(), adapt_none)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "resolve str", e))?;
    let res_no_server_err = resolve_cassette_request(None, p_str.as_ref(), adapt_none).is_err();
    let res_unknown_err = resolve_cassette_request(
        Some(&srv_cfg),
        Some(&CassetteRequestSpec {
            name: Some("unknown".to_string()),
            beta: Some(-1.0),
        }),
        adapt_none,
    )
    .is_err();

    let key_ok = key_zero == key_base
        && key_pos != key_base
        && key_neg != key_base
        && key_pos != key_neg
        && !adapt_none.is_cassette_active()
        && adapt_on.is_cassette_active()
        && !adapt_zero.is_cassette_active()
        && p_none.is_none()
        && p_str.as_ref().and_then(|s| s.beta) == Some(-1.25)
        && p_obj.as_ref().and_then(|s| s.beta) == Some(0.75)
        && p_bad_err
        && !res_omitted.is_cassette_active()
        && res_req.is_cassette_active()
        && res_req.adapter_key != adapt_none.adapter_key
        && res_no_server_err
        && res_unknown_err;
    check_invariant(
        SUITE,
        scenario,
        0,
        9,
        beta_ok && name_ok && key_ok && tbl.len() == 4 && !tbl.is_empty(),
        "cassette beta/name validation, cache-key isolation, and RequestAdapter activation hold",
        || format!("beta_ok={beta_ok} name_ok={name_ok} key_ok={key_ok}"),
    )?;
    stats.checks_passed += 1;
    stats.transitions_checked += 25;

    Ok(stats)
}

fn run_bmc_dsv41_yoco_and_short_followup() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_dsv41_yoco_short_followup";
    let mut stats = BmcStats::default();

    let def = Dsv41RuntimeConfig::default();
    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        def.yoco_prefill_keep == 0
            && def.ced_exact_tail_shed
            && !def.yoco_snapshot_split
            && def.short_followup_graph
            && def.greedy_argmax_4b
            && DSV41_YOCO_SPLIT_LAYER == 20
            && DSV41_YOCO_MIN_KEEP == 128
            && DSV41_YOCO_DEFAULT_KEEP == 140
            && DSV41_SHORT_FOLLOWUP_MAX_M == 8
            && DSV41_SHORT_FOLLOWUP_MAX_TOKENS == 64,
        "Dsv41RuntimeConfig Wave A13A defaults and constants match contract",
        || format!("def.yoco_prefill_keep={} ced={}", def.yoco_prefill_keep, def.ced_exact_tail_shed),
    )?;
    stats.checks_passed += 1;

    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        plan_dsv41_yoco_prefill(0, 512, 61, 0, true, 0, false, false, 1).is_err()
            && plan_dsv41_yoco_prefill(0, 512, 61, 128, true, 64, false, false, 1).is_err()
            && plan_dsv41_yoco_prefill(0, 512, 61, 128, true, 127, false, false, 1).is_err(),
        "plan_dsv41_yoco_prefill rejects swa_window == 0 or 0 < keep < swa_window",
        || "invalid yoco config accepted".to_string(),
    )?;
    stats.checks_passed += 1;

    let n_layers = 61usize;
    let swa = 128usize;
    for &call_start in &[0usize, 16usize, 256usize] {
        for &n_tok in &[0usize, 32usize, 128usize, 256usize, 2048usize, 8192usize] {
            for &ced in &[false, true] {
                for &keep in &[0usize, 128usize, 140usize, 512usize] {
                    for &(all_logits, spec_mode) in &[(false, false), (true, false), (false, true)] {
                        let plan = plan_dsv41_yoco_prefill(
                            call_start, n_tok, n_layers, swa, ced, keep, all_logits, spec_mode, 1,
                        )
                        .map_err(|e| SimFailure::new(SUITE, scenario, 0, stats.transitions_checked, "plan_dsv41_yoco_prefill", e))?;
                        stats.transitions_checked += 1;
                        stats.states_explored += 1;

                        if all_logits || spec_mode || n_tok == 0 {
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                stats.transitions_checked,
                                !plan.is_active() && plan.mode == Dsv41YocoMode::Disabled,
                                "all_logits / spec_mode / empty prompt disables YOCO & CED",
                                || format!("plan={plan:?}"),
                            )?;
                            stats.checks_passed += 1;
                            continue;
                        }

                        if keep >= swa && n_tok > keep {
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                stats.transitions_checked,
                                plan.is_yoco_compact()
                                    && plan.consumer_valid_start == call_start + n_tok - keep,
                                "YocoCompactKeep sets exact consumer_valid_start = end - keep",
                                || format!("plan={plan:?}"),
                            )?;
                            stats.checks_passed += 1;
                        }

                        let mut prev_req = call_start;
                        for l in 0..n_layers {
                            let req = plan.layer_required_start(l, n_layers);
                            let in_l = ced_layer_live_in(l, n_layers, n_tok, swa, 1);
                            let out_l = ced_layer_live_out(l, n_layers, n_tok, swa, 1);
                            let cone_ok = in_l >= out_l
                                && (l + 1 >= n_layers
                                    || l < DSV41_YOCO_SPLIT_LAYER
                                    || out_l == ced_layer_live_in(l + 1, n_layers, n_tok, swa, 1));
                            let mono_ok = req >= prev_req && req <= call_start + n_tok;
                            if !cone_ok || !mono_ok {
                                return Err(SimFailure::new(
                                    SUITE,
                                    scenario,
                                    0,
                                    stats.transitions_checked,
                                    "CED/YOCO causal cone monotonicity violated",
                                    format!("l={l} req={req} prev={prev_req} in={in_l} out={out_l}"),
                                ));
                            }
                            if let Some((off, len)) = plan.layer_active_slice(l, n_layers, call_start, n_tok) {
                                if off + len > n_tok || len == 0 {
                                    return Err(SimFailure::new(
                                        SUITE,
                                        scenario,
                                        0,
                                        stats.transitions_checked,
                                        "layer_active_slice out of bounds",
                                        format!("l={l} off={off} len={len} n_tok={n_tok}"),
                                    ));
                                }
                            }
                            prev_req = req;
                        }
                        if let Some((soff, slen)) = plan.span_consumer_slice(call_start, n_tok) {
                            check_invariant(
                                SUITE,
                                scenario,
                                0,
                                stats.transitions_checked,
                                soff + slen == n_tok && slen > 0,
                                "span_consumer_slice aligns to tail of span",
                                || format!("soff={soff} slen={slen} n_tok={n_tok}"),
                            )?;
                            stats.checks_passed += 1;
                        }
                    }
                }
            }
        }
    }

    for cur_pos in [0usize, 1, 64, 127, 128, 512] {
        for valid_start in [0usize, 32, 128, 400, 600] {
            let (raw_start, n_raw) = clamp_raw_valid_start(cur_pos, swa, valid_start);
            check_invariant(
                SUITE,
                scenario,
                0,
                stats.transitions_checked,
                raw_start <= cur_pos + 1 && raw_start + n_raw == cur_pos + 1 && n_raw <= swa,
                "clamp_raw_valid_start bounds SWA raw window cleanly",
                || format!("cur={cur_pos} vs={valid_start} rs={raw_start} nr={n_raw}"),
            )?;
            stats.checks_passed += 1;
            stats.transitions_checked += 1;
        }
    }

    let snap_full = estimate_dsv41_kv_snapshot_bytes(1024, 128);
    let snap_prod = estimate_dsv41_kv_snapshot_bytes_ex(1024, 128, true);
    let kv_toks: Vec<i32> = (0..256).collect();
    let prompt_toks: Vec<i32> = (0..256).map(|x| if x < 180 { x } else { x + 1000 }).collect();
    let reuse_ok = compute_dsv41_safe_prefix_reuse_with_valid_start(&kv_toks, &prompt_toks, 128, 512, 0) == 180
        && compute_dsv41_safe_prefix_reuse_with_valid_start(&kv_toks, &prompt_toks, 128, 512, 180) == 180
        && compute_dsv41_safe_prefix_reuse_with_valid_start(&kv_toks, &prompt_toks, 128, 512, 200) == 0;
    check_invariant(
        SUITE,
        scenario,
        0,
        stats.transitions_checked,
        snap_prod < snap_full && reuse_ok,
        "YOCO producer-only KV snapshot is smaller and blocks stale consumer prefix reuse",
        || format!("snap_prod={snap_prod} snap_full={snap_full} reuse_ok={reuse_ok}"),
    )?;
    stats.checks_passed += 1;

    let pol = def.short_followup_policy();
    for start_pos in [0usize, 1, 128] {
        for n_tok in [0usize, 1, 7, 8, 9, 16, 64, 65] {
            for &(enabled, graphs, opt_mt, all_l, spec_m, bos_g) in &[
                (true, true, true, false, false, false),
                (false, true, true, false, false, false),
                (true, false, true, false, false, false),
                (true, true, false, false, false, false),
                (true, true, true, true, false, false),
                (true, true, true, false, true, false),
                (true, true, true, false, false, true),
            ] {
                let mut p = pol;
                p.enabled = enabled;
                let got = plan_short_followup_chunks(p, start_pos, n_tok, graphs, opt_mt, all_l, spec_m, bos_g);
                stats.transitions_checked += 1;
                let should_some = enabled
                    && graphs
                    && opt_mt
                    && !all_l
                    && !spec_m
                    && !bos_g
                    && start_pos > 0
                    && n_tok > 0
                    && n_tok <= DSV41_SHORT_FOLLOWUP_MAX_TOKENS;
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    stats.transitions_checked,
                    got.is_some() == should_some,
                    "plan_short_followup_chunks guard conditions exact",
                    || format!("start={start_pos} n={n_tok} should={should_some} got={got:?}"),
                )?;
                if let Some(chunks) = got {
                    let mut cursor = 0usize;
                    for (off, take) in chunks {
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            stats.transitions_checked,
                            off == cursor && take >= 1 && take <= DSV41_SHORT_FOLLOWUP_MAX_M,
                            "short-followup chunks contiguously cover 0..n_tok with take <= 8",
                            || format!("off={off} cursor={cursor} take={take}"),
                        )?;
                        cursor += take;
                    }
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        stats.transitions_checked,
                        cursor == n_tok,
                        "short-followup chunks sum exactly to n_tok",
                        || format!("cursor={cursor} n_tok={n_tok}"),
                    )?;
                }
                stats.checks_passed += 1;
            }
        }
    }

    let _ = Dsv41ShortFollowupPolicy::default();
    Ok(stats)
}

fn run_bmc_extensa_mxfp4_exhaustive() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_extensa_mxfp4_7alu";
    let mut stats = BmcStats::default();

    for code in 0u8..16u8 {
        let got = mxfp4_packed4_to_i8x4_byte_perm(code as u16);
        let want_i8 = ORACLE_MXFP4_I8_X2_TABLE[code as usize];
        let want_f64 = ORACLE_MXFP4_E2M1[code as usize] * 2.0;
        let u4 = code as u32;
        let oracle_packed = oracle_extensa_7alu_mxfp4_nibbles4_to_i8x4(u4);
        let oracle_lane0 = (oracle_packed as u32 & 0xff) as u8 as i8;
        check_invariant(
            SUITE,
            scenario,
            0,
            code as u64,
            got[0] == want_i8 && got[0] == oracle_lane0 && (got[0] as f64) == want_f64,
            "all 16 MXFP4 FP4 codes match production 7-ALU dual-byte_perm and pure-f64 LUT bit-exact",
            || format!("code={code} got0={} want_i8={want_i8} want_f64={want_f64}", got[0]),
        )?;
        stats.checks_passed += 1;
        stats.states_explored += 1;
    }

    for word16 in 0u32..65_536u32 {
        let n0 = (word16 & 0x0f) as usize;
        let n1 = ((word16 >> 4) & 0x0f) as usize;
        let n2 = ((word16 >> 8) & 0x0f) as usize;
        let n3 = ((word16 >> 12) & 0x0f) as usize;
        let got = mxfp4_packed4_to_i8x4_byte_perm(word16 as u16);
        let ok = (got[0] as f64) == ORACLE_MXFP4_E2M1[n0] * 2.0
            && (got[1] as f64) == ORACLE_MXFP4_E2M1[n1] * 2.0
            && (got[2] as f64) == ORACLE_MXFP4_E2M1[n2] * 2.0
            && (got[3] as f64) == ORACLE_MXFP4_E2M1[n3] * 2.0;
        if !ok {
            return Err(SimFailure::new(
                SUITE,
                scenario,
                0,
                word16 as u64,
                "exhaustive 65,536-tuple production mxfp4_packed4_to_i8x4_byte_perm mismatch",
                format!("word16=0x{word16:04x} got={got:?}"),
            ));
        }
        stats.transitions_checked += 1;
    }
    stats.states_explored += 65_536;
    stats.checks_passed += 1;

    let mut prng = SimRng::new(0xE7E5_A001);
    for step in 0u64..1024u64 {
        let q4 = prng.next_u32();
        let a = prng.next_u32();
        let b = prng.next_u32();
        let sel = prng.next_u32();
        let perm_ok = ptx_byte_perm_u32(a, b, sel) == oracle_byte_perm(a, b, sel);
        let (ev0, ev1) = mxfp4_word_to_i8x2_interleaved_byte_perm(q4);
        let (w_lo, w_hi) = mxfp4_word_to_i8x2_split_byte_perm(q4);
        let q8_lo = [
            (prng.next_u32() & 0xff) as u8 as i8,
            (prng.next_u32() & 0xff) as u8 as i8,
            (prng.next_u32() & 0xff) as u8 as i8,
            (prng.next_u32() & 0xff) as u8 as i8,
        ];
        let q8_hi = [
            (prng.next_u32() & 0xff) as u8 as i8,
            (prng.next_u32() & 0xff) as u8 as i8,
            (prng.next_u32() & 0xff) as u8 as i8,
            (prng.next_u32() & 0xff) as u8 as i8,
        ];
        let prod_dp = mxfp4_word_dp4a_paired_ref(q4, q8_lo, q8_hi);
        let mut ref_dp = 0.0f64;
        let mut split_ok = true;
        let mut inter_ok = true;
        for byte_i in 0..4usize {
            let byte = ((q4 >> (byte_i * 8)) & 0xff) as usize;
            let lo_nib = byte & 0x0f;
            let hi_nib = (byte >> 4) & 0x0f;
            let wlo_f = ORACLE_MXFP4_E2M1[lo_nib] * 2.0;
            let whi_f = ORACLE_MXFP4_E2M1[hi_nib] * 2.0;
            if (w_lo[byte_i] as f64) != wlo_f || (w_hi[byte_i] as f64) != whi_f {
                split_ok = false;
            }
            let (ev_lo, ev_hi) = if byte_i < 2 {
                (ev0[byte_i * 2], ev0[byte_i * 2 + 1])
            } else {
                (ev1[(byte_i - 2) * 2], ev1[(byte_i - 2) * 2 + 1])
            };
            if (ev_lo as f64) != wlo_f || (ev_hi as f64) != whi_f {
                inter_ok = false;
            }
            ref_dp += wlo_f * (q8_lo[byte_i] as f64) + whi_f * (q8_hi[byte_i] as f64);
        }
        let dp_oracle = oracle_dp4a(
            i32::from_le_bytes([w_lo[0] as u8, w_lo[1] as u8, w_lo[2] as u8, w_lo[3] as u8]),
            i32::from_le_bytes([q8_lo[0] as u8, q8_lo[1] as u8, q8_lo[2] as u8, q8_lo[3] as u8]),
            oracle_dp4a(
                i32::from_le_bytes([w_hi[0] as u8, w_hi[1] as u8, w_hi[2] as u8, w_hi[3] as u8]),
                i32::from_le_bytes([q8_hi[0] as u8, q8_hi[1] as u8, q8_hi[2] as u8, q8_hi[3] as u8]),
                0,
            ),
        );
        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            perm_ok && split_ok && inter_ok && prod_dp == dp_oracle && (prod_dp as f64) == ref_dp,
            "mxfp4_word_{interleaved,split,dp4a_paired_ref} match independent pure-f64 MXFP4 LUT bit-exact",
            || format!("q4=0x{q4:08x} prod_dp={prod_dp} dp_oracle={dp_oracle} ref_dp={ref_dp}"),
        )?;
        stats.transitions_checked += 1;
    }
    stats.checks_passed += 1;

    let nc_def = NemoChonkRuntimeConfig::default();
    check_invariant(
        SUITE,
        scenario,
        0,
        2000,
        !nc_def.sparse_wdown && nc_def.gpu_greedy_argmax,
        "NemoChonkRuntimeConfig defaults: sparse_wdown=false (opt-in), gpu_greedy_argmax=true",
        || format!("sparse_wdown={} greedy={}", nc_def.sparse_wdown, nc_def.gpu_greedy_argmax),
    )?;
    stats.checks_passed += 1;

    for sparse_flag in [false, true] {
        for kind in [
            WDownMatrixKind::RoutedExpertMxfp4,
            WDownMatrixKind::SharedExpert,
            WDownMatrixKind::DenseFfn,
        ] {
            for ty in [GgmlType::MXFP4, GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::BF16] {
                for &(fe, dl) in &[(0usize, 256usize), (32, 0), (31, 256), (32, 255), (256, 256)] {
                    let got = sparse_wdown_enabled_for_matrix(sparse_flag, kind, ty, fe, dl);
                    let want = sparse_flag
                        && kind == WDownMatrixKind::RoutedExpertMxfp4
                        && ty == GgmlType::MXFP4
                        && fe > 0
                        && dl > 0
                        && fe % 32 == 0
                        && dl % 2 == 0;
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        stats.transitions_checked,
                        got == want,
                        "SPARSE_WDOWN applies strictly to routed MXFP4 experts and never dense/shared Q8_0 layers",
                        || format!("flag={sparse_flag} kind={kind:?} ty={ty:?} fe={fe} dl={dl} got={got} want={want}"),
                    )?;
                    stats.transitions_checked += 1;
                }
            }
        }
    }
    stats.checks_passed += 1;

    for flag in [false, true] {
        for temp in [0.0f32, -0.1f32, 0.7f32] {
            for top_k in [0usize, 1, 40] {
                for pen in [false, true] {
                    for cb in [false, true] {
                        let got = greedy_argmax_readout_eligible(flag, temp, top_k, pen, cb);
                        let want = flag && (temp <= 0.0 || top_k == 1) && !pen && !cb;
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            stats.transitions_checked,
                            got == want,
                            "greedy_argmax_readout_eligible disables 4B readout whenever sampling/penalties/contrastive active",
                            || format!("flag={flag} temp={temp} top_k={top_k} pen={pen} cb={cb} got={got} want={want}"),
                        )?;
                        stats.transitions_checked += 1;
                    }
                }
            }
        }
    }
    stats.checks_passed += 1;

    Ok(stats)
}

fn run_bmc_ptxgen_muse_and_cuda_a13a() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_ptxgen_muse_cuda_a13a";
    let mut stats = BmcStats::default();

    let spin_ok = CU_CTX_SCHED_AUTO == 0
        && CU_CTX_SCHED_SPIN == 1
        && !parse_cuda_sched_spin_env_with(|_| None)
        && cuda_ctx_flags_from_env_with(|_| None) == CU_CTX_SCHED_AUTO
        && !parse_cuda_sched_spin_env_with(|_| Some("0".to_string()))
        && !parse_cuda_sched_spin_env_with(|_| Some("false".to_string()))
        && parse_cuda_sched_spin_env_with(|_| Some("1".to_string()))
        && parse_cuda_sched_spin_env_with(|_| Some("TRUE".to_string()))
        && parse_cuda_sched_spin_env_with(|_| Some("yes".to_string()))
        && parse_cuda_sched_spin_env_with(|_| Some("spin".to_string()))
        && parse_cuda_sched_spin_env_with(|_| Some("ON".to_string()))
        && cuda_ctx_flags_from_env_with(|_| Some("1".to_string())) == CU_CTX_SCHED_SPIN;
    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        spin_ok,
        "TI_CUDA_SCHED_SPIN env parsing defaults to CU_CTX_SCHED_AUTO and toggles CU_CTX_SCHED_SPIN",
        || "spin flag check failed".to_string(),
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 8;

    let recipe = default_recipe_for(KernelOpKind::Gemv, QuantFormat::Q4K, ShapeBucket::MediumD);
    for r in [1u32, 8, 16, 32] {
        let ka = emit_lora_a_proj_f16_kernel(&format!("k_a_r{r}"), r, recipe)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, r as u64, "emit_lora_a_proj_f16", format!("{e}")))?;
        let kb = emit_lora_b_add_f16_kernel(&format!("k_b_r{r}"), r, recipe)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, r as u64, "emit_lora_b_add_f16", format!("{e}")))?;
        validate_kernel(&ka)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, r as u64, "validate lora_a", format!("{e}")))?;
        validate_kernel(&kb)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, r as u64, "validate lora_b", format!("{e}")))?;
        check_invariant(
            SUITE,
            scenario,
            0,
            r as u64,
            ka.smem_bytes <= SM75_SMEM_CAP_BYTES && kb.smem_bytes <= SM75_SMEM_CAP_BYTES,
            "2-stage LoRA kernels stay strictly within 17,920 B sm_75 SMEM cap",
            || format!("r={r} a_smem={} b_smem={}", ka.smem_bytes, kb.smem_bytes),
        )?;
        stats.checks_passed += 1;
        stats.transitions_checked += 2;
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        40,
        LORA_2STAGE_M_TILE == 8
            && emit_lora_a_proj_f16_kernel("k_bad0", 0, recipe).is_err()
            && emit_lora_a_proj_f16_kernel("k_bad33", 33, recipe).is_err()
            && emit_lora_b_add_f16_kernel("k_bad0", 0, recipe).is_err()
            && emit_lora_b_add_f16_kernel("k_bad33", 33, recipe).is_err(),
        "2-stage LoRA emitters enforce 1..=32 rank bounds and LORA_2STAGE_M_TILE == 8",
        || "invalid rank accepted".to_string(),
    )?;
    stats.checks_passed += 1;

    let muse_mod = emit_muse_builtin_module()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 50, "emit_muse_builtin_module", format!("{e}")))?;
    let muse_ptx = emit_module_ptx(&muse_mod)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 51, "emit_module_ptx(muse)", format!("{e}")))?;
    check_ptx_sm75_clean("ti_ptxgen_muse_a13a", &muse_ptx)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 52, "check_ptx_sm75_clean(muse)", e))?;
    let syms_ok = muse_ptx.contains(PTXGEN_K_LORA_A_PROJ_F16_R32)
        && muse_ptx.contains(PTXGEN_K_LORA_B_ADD_F16_R32)
        && muse_ptx.contains("k_ptxgen_muse_hfused_qkvg_q4_k")
        && muse_ptx.contains("k_ptxgen_muse_gate_up_swiglu_q8_q4_k")
        && muse_ptx.contains("k_ptxgen_gemv_q4_k_q8_1_mt")
        && !MUSE_K_LORA_A_PROJ_F16_R32.is_empty()
        && !MUSE_K_LORA_B_ADD_F16_R32.is_empty();
    check_invariant(
        SUITE,
        scenario,
        0,
        53,
        syms_ok && !MuseRuntimeConfig::default().enable_ptxgen,
        "ti_ptxgen_muse emits all fixed Wave A13A kernels cleanly and enable_ptxgen stays opt-in false",
        || format!("syms_ok={syms_ok} enable_ptxgen={}", MuseRuntimeConfig::default().enable_ptxgen),
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 5;

    let prof_ok = !parse_profile_events_env_with(|_| None)
        && !parse_profile_events_env_with(|_| Some("0".to_string()))
        && parse_profile_events_env_with(|_| Some("1".to_string()))
        && parse_profile_events_env_with(|_| Some("true".to_string()))
        && elapsed_ms_to_us(0.0) == 0
        && elapsed_ms_to_us(-5.0) == 0
        && elapsed_ms_to_us(f32::NAN) == 0
        && elapsed_ms_to_us(1.25) == 1250;
    let stage_ok = MUSE_UPLOAD_STAGE_BYTES == 64 * 1024 * 1024
        && MUSE_UPLOAD_STAGE_SLOTS == 2
        && MUSE_UPLOAD_STAGE_CHUNK_BYTES == 32 * 1024 * 1024;
    check_invariant(
        SUITE,
        scenario,
        0,
        60,
        prof_ok && stage_ok,
        "TI_PROFILE_EVENTS env parser, elapsed_ms_to_us, and 64 MiB pinned upload stage constants hold",
        || format!("prof_ok={prof_ok} stage_ok={stage_ok}"),
    )?;
    stats.checks_passed += 1;

    for total in [0usize, 1, 1024, MUSE_UPLOAD_STAGE_CHUNK_BYTES, MUSE_UPLOAD_STAGE_CHUNK_BYTES + 7, 100 * 1024 * 1024] {
        let chunks = compute_upload_chunks(total, MUSE_UPLOAD_STAGE_CHUNK_BYTES);
        let mut cursor = 0usize;
        for (off, len) in chunks {
            check_invariant(
                SUITE,
                scenario,
                0,
                61,
                off == cursor && len > 0 && len <= MUSE_UPLOAD_STAGE_CHUNK_BYTES,
                "compute_upload_chunks partitions bytes contiguously within chunk_bytes cap",
                || format!("total={total} off={off} cursor={cursor} len={len}"),
            )?;
            cursor += len;
        }
        check_invariant(
            SUITE,
            scenario,
            0,
            62,
            cursor == total,
            "compute_upload_chunks covers exact total_bytes",
            || format!("cursor={cursor} total={total}"),
        )?;
        stats.checks_passed += 1;
        stats.transitions_checked += 1;
    }

    Ok(stats)
}

fn run_bmc_ti_cpu_and_hy4_a13a() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_ti_cpu_and_hy4_a13a";
    let mut stats = BmcStats::default();

    let pf_ok = CpuPrefetchMode::default() == CpuPrefetchMode::Auto
        && CPU_PREFETCH_AUTO_T0_MIN_M == 4
        && R4_REGISTER_M_TILE == 4
        && KQuantR4Type::Mxfp4.uses_q8_0_act()
        && parse_cpu_prefetch_mode(|_| None) == Ok(CpuPrefetchMode::Auto)
        && parse_cpu_prefetch_mode(|_| Some("auto".to_string())) == Ok(CpuPrefetchMode::Auto)
        && parse_cpu_prefetch_mode(|_| Some("t0".to_string())) == Ok(CpuPrefetchMode::T0)
        && parse_cpu_prefetch_mode(|_| Some("nta".to_string())) == Ok(CpuPrefetchMode::Nta)
        && parse_cpu_prefetch_mode(|_| Some("none".to_string())) == Ok(CpuPrefetchMode::None)
        && parse_cpu_prefetch_mode(|_| Some("bogus".to_string())).is_err()
        && CpuPrefetchMode::Auto.resolve_for_m(1) == CpuPrefetchMode::None
        && CpuPrefetchMode::Auto.resolve_for_m(3) == CpuPrefetchMode::None
        && CpuPrefetchMode::Auto.resolve_for_m(4) == CpuPrefetchMode::T0
        && CpuPrefetchMode::Auto.resolve_for_m(8) == CpuPrefetchMode::T0
        && CpuPrefetchMode::T0.resolve_for_m(1) == CpuPrefetchMode::T0
        && CpuPrefetchMode::Nta.resolve_for_m(4) == CpuPrefetchMode::Nta
        && CpuPrefetchMode::None.resolve_for_m(8) == CpuPrefetchMode::None;
    check_invariant(
        SUITE,
        scenario,
        0,
        0,
        pf_ok,
        "CpuPrefetchMode::Auto resolves m<4 -> None and m>=4 -> T0 with clean explicit overrides",
        || "CpuPrefetchMode check failed".to_string(),
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 12;

    for e in 0u8..=254u8 {
        let got = e8m0_to_fp32_half(e) as f64;
        let want = oracle_e8m0_scale_f64(e) * 0.5;
        let ok = if e == 0 {
            got == 2.0f64.powi(-128) || got == want
        } else {
            (got - want).abs() <= want.abs() * 1e-6 + 1e-45
        };
        check_invariant(
            SUITE,
            scenario,
            0,
            e as u64,
            ok,
            "ti_cpu e8m0_to_fp32_half matches pure-f64 0.5 * 2^(e-127)",
            || format!("e={e} got={got:e} want={want:e}"),
        )?;
        stats.transitions_checked += 1;
    }
    stats.checks_passed += 1;

    let hy4_def = Hy4GgufRuntimeConfig::default();
    check_invariant(
        SUITE,
        scenario,
        0,
        300,
        hy4_def.engram_node1_cache_mb == 0
            && hy4_def.gpu_greedy_argmax
            && HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB == 28_672
            && HY4G_DECODE_GRAPH_CACHE_CAP == 16,
        "Hy4GgufRuntimeConfig defaults: engram_node1_cache_mb=0 (opt-in), gpu_greedy_argmax=true",
        || format!("cache_mb={} greedy={}", hy4_def.engram_node1_cache_mb, hy4_def.gpu_greedy_argmax),
    )?;
    stats.checks_passed += 1;

    let graph_ok = hy4g_decode_graph_eligible(true, 4, 4, 8, false, false, false)
        && !hy4g_decode_graph_eligible(false, 4, 4, 8, false, false, false)
        && !hy4g_decode_graph_eligible(true, 0, 0, 8, false, false, false)
        && !hy4g_decode_graph_eligible(true, 4, 5, 8, false, false, false)
        && !hy4g_decode_graph_eligible(true, 9, 9, 8, false, false, false)
        && !hy4g_decode_graph_eligible(true, 4, 4, 8, true, false, false)
        && !hy4g_decode_graph_eligible(true, 4, 4, 8, false, true, false)
        && !hy4g_decode_graph_eligible(true, 4, 4, 8, false, false, true);
    let k_dense = hy4g_decode_graph_key(1, 64, 4096, 768, true, 512, 16, 256, 8);
    let k_sparse = hy4g_decode_graph_key(1, 1024, 4096, 768, true, 512, 16, 256, 8);
    let k_ok = !k_dense.use_sparse
        && k_dense.idx_max_g_bucket == 0
        && k_sparse.use_sparse
        && k_sparse.idx_max_g_bucket.is_power_of_two()
        && k_sparse.idx_max_g_bucket <= 256;
    check_invariant(
        SUITE,
        scenario,
        0,
        301,
        graph_ok && k_ok,
        "hy4g_decode_graph_eligible guards and power-of-2 bucketed graph keys hold",
        || format!("graph_ok={graph_ok} k_dense={k_dense:?} k_sparse={k_sparse:?}"),
    )?;
    stats.checks_passed += 1;

    let mut sp_greedy = SamplingParams::default();
    sp_greedy.temperature = 0.0;
    let mut sp_sample = SamplingParams::default();
    sp_sample.temperature = 0.7;
    sp_sample.top_k = 40;
    let mut sp_pen = SamplingParams::default();
    sp_pen.temperature = 0.0;
    sp_pen.repetition_penalty = 1.1;
    let arg_ok = hy4g_greedy_argmax_row_eligible(true, &sp_greedy)
        && !hy4g_greedy_argmax_row_eligible(false, &sp_greedy)
        && !hy4g_greedy_argmax_row_eligible(true, &sp_sample)
        && !hy4g_greedy_argmax_row_eligible(true, &sp_pen)
        && hy4g_greedy_argmax_batch_eligible(true, 2, &[&sp_greedy, &sp_greedy], &[1, 1])
        && !hy4g_greedy_argmax_batch_eligible(true, 2, &[&sp_greedy, &sp_sample], &[1, 1])
        && !hy4g_greedy_argmax_batch_eligible(true, 2, &[&sp_greedy, &sp_greedy], &[1, 2]);
    let pairs = [(2usize, 5usize, 0.3f32), (0, 2, 0.7), (1, 5, 0.4), (3, 2, 0.6)];
    let grouped = hy4g_group_cpu_moe_pairs(&pairs);
    let grp_ok = grouped.len() == 4
        && grouped[0].1 == 2
        && grouped[0].0 == 0
        && grouped[1].1 == 2
        && grouped[1].0 == 3
        && grouped[2].1 == 5
        && grouped[2].0 == 1
        && grouped[3].1 == 5
        && grouped[3].0 == 2;
    check_invariant(
        SUITE,
        scenario,
        0,
        302,
        arg_ok && grp_ok,
        "hy4g_greedy_argmax eligibility and hy4g_group_cpu_moe_pairs sorting hold",
        || format!("arg_ok={arg_ok} grp_ok={grp_ok}"),
    )?;
    stats.checks_passed += 1;

    let none_cache = EngramNode1Cache::from_mb(0, 56)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 303, "from_mb(0)", e))?;
    let over_cap = EngramNode1Cache::from_mb(HY4_GGUF_MAX_ENGRAM_NODE1_CACHE_MB + 1, 56).is_err();
    let mut cache = EngramNode1Cache::new(4096, 56)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 304, "EngramNode1Cache::new", e))?;
    let row_a = [0xA5u8; 56];
    let row_b = [0x3Cu8; 56];
    let miss_before = cache.lookup_raw(42).is_none();
    cache
        .insert_raw(42, &row_a)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 305, "insert_raw 42", e))?;
    let hit_a = cache.lookup_raw(42) == Some(&row_a[..]);
    cache
        .insert_raw(99, &row_b)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 306, "insert_raw 99", e))?;
    let hit_b = cache.lookup_raw(99) == Some(&row_b[..]);
    let max_id_err = cache.insert_raw(u64::MAX, &row_a).is_err();
    let bad_len_err = cache.insert_raw(7, &[0u8; 16]).is_err();
    let st_before = cache.stats();
    cache.clear();
    let st_after = cache.stats();
    check_invariant(
        SUITE,
        scenario,
        0,
        307,
        none_cache.is_none()
            && over_cap
            && miss_before
            && hit_a
            && hit_b
            && max_id_err
            && bad_len_err
            && st_before.hits >= 2
            && st_before.misses >= 1
            && st_before.occupied_slots >= 1
            && st_after.occupied_slots == 0
            && st_after.hits == 0
            && st_after.misses == 0,
        "EngramNode1Cache bounds, insert/lookup bit-exactness, u64::MAX rejection, and clear hold",
        || format!("st_before={st_before:?} st_after={st_after:?}"),
    )?;
    stats.checks_passed += 1;
    stats.states_explored += 8;

    Ok(stats)
}

pub fn run_bmc_wave_a13a() -> Result<BmcStats, SimFailure> {
    let mxfp4 = run_bmc_extensa_mxfp4_exhaustive()?;
    let cas = run_bmc_cassette_exhaustive()?;
    let yoco = run_bmc_dsv41_yoco_and_short_followup()?;
    let ptx = run_bmc_ptxgen_muse_and_cuda_a13a()?;
    let cpu_hy4 = run_bmc_ti_cpu_and_hy4_a13a()?;
    Ok(BmcStats {
        states_explored: mxfp4.states_explored
            + cas.states_explored
            + yoco.states_explored
            + ptx.states_explored
            + cpu_hy4.states_explored,
        transitions_checked: mxfp4.transitions_checked
            + cas.transitions_checked
            + yoco.transitions_checked
            + ptx.transitions_checked
            + cpu_hy4.transitions_checked,
        checks_passed: mxfp4.checks_passed
            + cas.checks_passed
            + yoco.checks_passed
            + ptx.checks_passed
            + cpu_hy4.checks_passed,
    })
}

fn run_qwen35moe_oracle_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "qwen35moe_pure_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xA13A_0001);
    let mut checks = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        !Qwen4RuntimeConfig::default().draft_head_1bit && DRAFT_HEAD_1BIT_BLOCK_ROWS == 128,
        "Qwen4RuntimeConfig default draft_head_1bit=false and block_rows=128",
        || "default draft_head_1bit mismatch".to_string(),
    )?;
    checks += 1;

    let o_in: Vec<f32> = (0..16).map(|_| rng.signed_f32(1.0)).collect();
    let z_in: Vec<f32> = (0..16).map(|_| rng.signed_f32(2.0)).collect();
    let sn_in: Vec<f32> = (0..16).map(|_| 0.8 + rng.next_f32() * 0.4).collect();
    let mut out_silu = vec![0.0f32; 16];
    let mut out_sig = vec![0.0f32; 16];
    gdn_gated_rmsnorm_step(&o_in, &z_in, &sn_in, 1e-6, true, &mut out_silu);
    gdn_gated_rmsnorm_step(&o_in, &z_in, &sn_in, 1e-6, false, &mut out_sig);
    let o64: Vec<f64> = o_in.iter().map(|&v| v as f64).collect();
    let sn64: Vec<f64> = sn_in.iter().map(|&v| v as f64).collect();
    let on64 = oracle_rms_norm_f64(&o64, &sn64, 1e-6);
    let ref_silu: Vec<f64> = (0..16).map(|j| on64[j] * oracle_silu_f64(z_in[j] as f64)).collect();
    let ref_sig: Vec<f64> = (0..16).map(|j| on64[j] * oracle_sigmoid_f64(z_in[j] as f64)).collect();
    let rl2_silu = rel_l2_f32_vs_f64(&out_silu, &ref_silu);
    let rl2_sig = rel_l2_f32_vs_f64(&out_sig, &ref_sig);
    let rl2_cross = rel_l2_f32_vs_f64(&out_silu, &ref_sig);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        rl2_silu <= 1e-5 && rl2_sig <= 1e-5 && rl2_cross > 1e-2,
        "gdn_gated_rmsnorm_step matches pure-f64 silu/sigmoid and silu strictly differs from sigmoid",
        || format!("rl2_silu={rl2_silu} rl2_sig={rl2_sig} rl2_cross={rl2_cross}"),
    )?;
    checks += 1;

    let mut rope_prod: Vec<f32> = (0..256).map(|_| rng.signed_f32(1.0)).collect();
    let mut rope_ref: Vec<f64> = rope_prod.iter().map(|&v| v as f64).collect();
    apply_imrope_1d_neox(&mut rope_prod, 2, 128, 64, 17, 10_000_000.0);
    oracle_imrope_1d_neox_f64_inplace(&mut rope_ref[0..128], 64, 17, 10_000_000.0);
    oracle_imrope_1d_neox_f64_inplace(&mut rope_ref[128..256], 64, 17, 10_000_000.0);
    let rl2_rope = rel_l2_f32_vs_f64(&rope_prod, &rope_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        rl2_rope <= 1e-5,
        "apply_imrope_1d_neox matches independent pure-f64 NeoX half-split (i, i+32) on 64 dims",
        || format!("rl2_rope={rl2_rope}"),
    )?;
    checks += 1;

    let cfgs = [
        SynthQwen35MoeCfg::mini_mxfp4_bf16_1d(),
        SynthQwen35MoeCfg::mini_q4k_2d_shexp(),
    ];

    for (ci, cfg) in cfgs.iter().enumerate() {
        let gguf_bytes = build_synth_qwen35moe_gguf(&mut rng, cfg);
        let guard = TempFileGuard::new(
            if ci == 0 {
                "qwen35moe_a13a_1d"
            } else {
                "qwen35moe_a13a_2d"
            },
            seed,
            "gguf",
        );
        std::fs::write(guard.path(), &gguf_bytes).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                ci as u64,
                "write synth qwen35moe gguf",
                format!("{e}"),
            )
        })?;
        let gm = GgufModel::open(guard.path()).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                ci as u64,
                "parse synth qwen35moe gguf",
                format!("{e}"),
            )
        })?;
        let prod_cfg = Qwen4Config::from_gguf(&gm).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                ci as u64,
                "Qwen4Config::from_gguf(qwen35moe)",
                format!("{e}"),
            )
        })?;
        let prod_tmap = Qwen4TensorMap::from_gguf(&gm, &prod_cfg).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                ci as u64,
                "Qwen4TensorMap::from_gguf(qwen35moe)",
                format!("{e}"),
            )
        })?;
        let prod_model = Qwen35MoeCpuModel::from_gguf(&gm).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                ci as u64,
                "Qwen35MoeCpuModel::from_gguf",
                e,
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3 + ci as u64,
            prod_cfg.is_qwen35moe()
                && !prod_cfg.has_hc()
                && !prod_cfg.has_indexer()
                && prod_cfg.gdn_gate_silu()
                && prod_cfg.arch_name() == "qwen35moe"
                && prod_tmap.variant == Qwen4Variant::Qwen35Moe
                && prod_model.config().n_layer == cfg.n_layer
                && prod_model.tensor_map().variant == Qwen4Variant::Qwen35Moe,
            "Qwen4Config/Qwen4TensorMap/Qwen35MoeCpuModel auto-detect qwen35moe cleanly",
            || format!("ci={ci} variant={:?}", prod_tmap.variant),
        )?;
        checks += 1;

        let model = OracleQwen35MoeModel::from_gguf(&gm, cfg).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, ci as u64, "load oracle qwen35moe", e)
        })?;

        let mut st_silu = OracleQwen35MoeState::new(cfg);
        let mut st_sig = OracleQwen35MoeState::new(cfg);
        let mut prod_state = prod_model.new_state();
        let toks = [
            (seed as usize) % cfg.vocab_size,
            (seed as usize + 5) % cfg.vocab_size,
            (seed as usize + 11) % cfg.vocab_size,
        ];
        let mut last_h = Vec::new();
        let mut max_silu_vs_sig_diff = 0.0f64;

        for (step, &tok) in toks.iter().enumerate() {
            let prod_logits = prod_model
                .forward_token(&mut prod_state, tok as i32)
                .map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        step as u64,
                        "Qwen35MoeCpuModel::forward_token",
                        e,
                    )
                })?;
            let (h_silu, l_silu) = oracle_qwen35moe_forward_token_f64(
                &model,
                &mut st_silu,
                tok,
                OracleGdnGateAct::Silu,
                false,
            );
            let (_h_sig, l_sig) = oracle_qwen35moe_forward_token_f64(
                &model,
                &mut st_sig,
                tok,
                OracleGdnGateAct::Sigmoid,
                false,
            );
            let rl2_prod = rel_l2_f32_vs_f64(&prod_logits, &l_silu);
            let diff_sig = rel_l2_f32_vs_f64(&prod_logits, &l_sig);
            if diff_sig > max_silu_vs_sig_diff {
                max_silu_vs_sig_diff = diff_sig;
            }
            let prod_top1 = oracle_argmax_f64(
                &prod_logits.iter().map(|&v| v as f64).collect::<Vec<f64>>(),
            );
            let ref_top1 = oracle_argmax_f64(&l_silu);
            check_invariant(
                SUITE,
                scenario,
                seed,
                10 + step as u64,
                rl2_prod <= 1e-4 && prod_top1 == ref_top1 && prod_logits.iter().all(|v| v.is_finite()),
                "Qwen35MoeCpuModel::forward_token matches pure-f64 silu(z) oracle within rel_l2 <= 1e-4 and exact top-1",
                || format!("ci={ci} step={step} rl2={rl2_prod} prod_top1={prod_top1} ref_top1={ref_top1}"),
            )?;
            fold_digest(&mut digest, prod_top1 as u64);
            last_h = h_silu;
            checks += 1;
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + ci as u64,
            max_silu_vs_sig_diff > 1e-3,
            "Qwen35MoeCpuModel silu(z) GDN gate strictly differs from qwen4exp sigmoid(z) gate",
            || format!("ci={ci} max_diff={max_silu_vs_sig_diff}"),
        )?;
        checks += 1;

        let mtp_seed_tok = (seed as usize + 17) % cfg.vocab_size;
        let prod_mtp = prod_model
            .forward_mtp_step(&mut prod_state, mtp_seed_tok as i32)
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    30 + ci as u64,
                    "Qwen35MoeCpuModel::forward_mtp_step",
                    e,
                )
            })?;
        let ref_mtp =
            oracle_qwen35moe_mtp1_step_f64(&model, &mut st_silu, mtp_seed_tok, &last_h);
        let rl2_mtp = rel_l2_f32_vs_f64(&prod_mtp, &ref_mtp);
        let prod_mtp_top1 =
            oracle_argmax_f64(&prod_mtp.iter().map(|&v| v as f64).collect::<Vec<f64>>());
        let ref_mtp_top1 = oracle_argmax_f64(&ref_mtp);
        check_invariant(
            SUITE,
            scenario,
            seed,
            35 + ci as u64,
            rl2_mtp <= 1e-4 && prod_mtp_top1 == ref_mtp_top1,
            "Qwen35Moe built-in MTP-1 matches pure-f64 oracle (concat([e_norm, h_norm]) post-output_norm) within 1e-4",
            || format!("ci={ci} rl2_mtp={rl2_mtp} prod_top1={prod_mtp_top1} ref_top1={ref_mtp_top1}"),
        )?;
        fold_digest(&mut digest, prod_mtp_top1 as u64);
        checks += 1;
    }

    Ok((checks, digest))
}

fn run_onebit_draft_head_oracle_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "ember_1bit_draft_head_exactness";
    let mut rng = SimRng::new(seed ^ 0xE3B3_1B17);
    let mut checks = 0u64;
    let mut digest = 0u64;

    let shapes = [
        (64usize, 64usize, 16usize, 4usize),
        (256, 128, 32, 8),
        (512, 256, 32, 1),
        (300, 256, 32, 16),
    ];
    for (si, &(vocab, dim, bsz, k)) in shapes.iter().enumerate() {
        let mut w_f32 = Vec::with_capacity(vocab * dim);
        let mut w_f64 = Vec::with_capacity(vocab * dim);
        for v in 0..vocab {
            let scale = if v % 17 == 0 {
                2.5
            } else if v % 7 == 0 {
                0.8
            } else {
                0.2
            };
            for _ in 0..dim {
                let val = rng.signed_f32(scale);
                w_f32.push(val);
                w_f64.push(val as f64);
            }
        }
        let x_f32: Vec<f32> = (0..dim).map(|_| rng.signed_f32(1.0)).collect();
        let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
        let dense = oracle_matvec_f64(&w_f64, &x_f64, vocab, dim);
        let want_ids = oracle_topk_indices_f64(&dense, k);

        let oracle_head = OracleOneBitDraftHead::build(w_f64, vocab, dim, bsz);
        let (oracle_got, _) = oracle_head.exact_screen_topk(&x_f64, k);
        let oracle_ids: Vec<usize> = oracle_got.iter().map(|&(idx, _)| idx).collect();

        let prod_meta = DraftHead1BitMeta::from_f32_rows(&w_f32, vocab, dim).map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                si as u64,
                "DraftHead1BitMeta::from_f32_rows",
                e,
            )
        })?;
        let (prod_top, stats) = prod_meta
            .screen_exact_topk_f32(&x_f32, &w_f32, k)
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    si as u64,
                    "DraftHead1BitMeta::screen_exact_topk_f32",
                    e,
                )
            })?;
        let prod_ids: Vec<usize> = prod_top.iter().map(|&(idx, _)| idx).collect();
        let ((arg_idx, _arg_val), arg_stats) = prod_meta
            .screen_exact_argmax(&x_f32, |r| {
                let row = &w_f32[r * dim..(r + 1) * dim];
                let mut acc = 0.0f64;
                for j in 0..dim {
                    acc += (row[j] as f64) * (x_f32[j] as f64);
                }
                acc as f32
            })
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    si as u64,
                    "DraftHead1BitMeta::screen_exact_argmax",
                    e,
                )
            })?;

        let bpw_ok = dim < 256 || prod_meta.bits_per_weight() < 1.5;
        check_invariant(
            SUITE,
            scenario,
            seed,
            si as u64,
            oracle_ids == want_ids
                && prod_ids == want_ids
                && arg_idx == want_ids[0]
                && stats.rows_survived <= stats.total_rows
                && stats.blocks_survived <= stats.total_blocks
                && arg_stats.rows_survived <= arg_stats.total_rows
                && prod_meta.metadata_bytes() > 0
                && bpw_ok,
            "production DraftHead1BitMeta 1-bit block-screen matches exact dense pure-f64 top-k/argmax 100.0%",
            || format!("shape=({vocab},{dim},k={k}) prod={prod_ids:?} want={want_ids:?} arg={arg_idx} bpw={}", prod_meta.bits_per_weight()),
        )?;
        fold_digest(&mut digest, prod_ids[0] as u64);
        checks += 1;
    }

    let q_vocab = 160usize;
    let q_dim = 256usize;
    let q8_raw = oracle_make_q8_0_raw(&mut rng, q_vocab, q_dim);
    let q8_meta = DraftHead1BitMeta::from_gguf_weight(GgmlType::Q8_0, &q8_raw, q_vocab, q_dim)
        .map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                99,
                "DraftHead1BitMeta::from_gguf_weight(Q8_0)",
                e,
            )
        })?;
    let rb = GgmlType::Q8_0
        .nbytes(q_dim)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 99, "Q8_0 nbytes", format!("{e}")))?;
    let mut w_ref = Vec::with_capacity(q_vocab * q_dim);
    for r in 0..q_vocab {
        w_ref.extend_from_slice(&independent_dequant_f64(
            GgmlType::Q8_0,
            &q8_raw[r * rb..(r + 1) * rb],
            q_dim,
        ));
    }
    let x_q: Vec<f32> = (0..q_dim).map(|_| rng.signed_f32(1.0)).collect();
    let x_q64: Vec<f64> = x_q.iter().map(|&v| v as f64).collect();
    let dense_q = oracle_matvec_f64(&w_ref, &x_q64, q_vocab, q_dim);
    let want_q = oracle_topk_indices_f64(&dense_q, 8);
    let (got_q, _) = q8_meta
        .screen_exact_topk(&x_q, 8, |r| dense_q[r] as f32)
        .map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                100,
                "screen_exact_topk(Q8_0)",
                e,
            )
        })?;
    let got_q_ids: Vec<usize> = got_q.iter().map(|&(idx, _)| idx).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        101,
        got_q_ids == want_q,
        "DraftHead1BitMeta::from_gguf_weight(Q8_0) lossless exact top-8 parity",
        || format!("got={got_q_ids:?} want={want_q:?}"),
    )?;
    fold_digest(&mut digest, got_q_ids[0] as u64);
    checks += 1;

    Ok((checks, digest))
}

fn run_two_stage_lora_and_cassette_oracle_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "two_stage_lora_and_cassette_oracle";
    let mut rng = SimRng::new(seed ^ 0xCA55_E77E);
    let mut checks = 0u64;
    let mut digest = 0u64;

    let in_dim = 64usize;
    let out_dim = 48usize;
    let rank = 32usize;
    let base_y: Vec<f64> = (0..out_dim).map(|_| rng.signed_f32(1.0) as f64).collect();
    let x: Vec<f64> = (0..in_dim).map(|_| rng.signed_f32(1.0) as f64).collect();
    let a: Vec<f64> = (0..rank * in_dim).map(|_| rng.signed_f32(0.15) as f64).collect();
    let b: Vec<f64> = (0..out_dim * rank).map(|_| rng.signed_f32(0.15) as f64).collect();

    let y_zero = oracle_two_stage_lora_f64(&base_y, &x, &a, &b, in_dim, out_dim, rank, 0.0);
    let exact_zero = base_y
        .iter()
        .zip(y_zero.iter())
        .all(|(&l, &r)| l.to_bits() == r.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        exact_zero,
        "2-stage LoRA with scale == 0.0 is a bit-exact no-op",
        || "scale=0.0 differed".to_string(),
    )?;
    checks += 1;

    let y_scaled = oracle_two_stage_lora_f64(&base_y, &x, &a, &b, in_dim, out_dim, rank, 0.625);
    let mut direct_y = base_y.clone();
    for o in 0..out_dim {
        let mut acc = 0.0f64;
        for c in 0..in_dim {
            let mut ba = 0.0f64;
            for r in 0..rank {
                ba += b[o * rank + r] * a[r * in_dim + c];
            }
            acc += ba * x[c];
        }
        direct_y[o] += 0.625 * acc;
    }
    let rl2 = rel_l2_f64(&y_scaled, &direct_y);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        rl2 <= 1e-12,
        "2-stage LoRA B*(A*x) matches direct (B*A)*x to f64 precision",
        || format!("rl2={rl2}"),
    )?;

    let a_f32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
    let mut b_t_f32 = vec![0.0f32; rank * out_dim];
    for o in 0..out_dim {
        for r in 0..rank {
            b_t_f32[r * out_dim + o] = b[o * rank + r] as f32;
        }
    }
    let lora_pair = MuseCpuLoraPair {
        rank,
        in_dim,
        out_dim,
        a_row_major: a_f32,
        b_t_scaled: b_t_f32,
    };
    let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let mut y_prod_zero: Vec<f32> = base_y.iter().map(|&v| v as f32).collect();
    let y_base_bits: Vec<u32> = y_prod_zero.iter().map(|v| v.to_bits()).collect();
    lora_pair
        .apply_add(&x_f32, &mut y_prod_zero, 0.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "MuseCpuLoraPair zero", e))?;
    let mut y_prod_scaled: Vec<f32> = base_y.iter().map(|&v| v as f32).collect();
    lora_pair
        .apply_add(&x_f32, &mut y_prod_scaled, 0.625)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "MuseCpuLoraPair scaled", e))?;
    let prod_zero_exact = y_prod_zero
        .iter()
        .zip(y_base_bits.iter())
        .all(|(v, &b)| v.to_bits() == b);
    let prod_lora_rl2 = rel_l2_f32_vs_f64(&y_prod_scaled, &y_scaled);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        prod_zero_exact && prod_lora_rl2 <= 1e-5,
        "MuseCpuLoraPair matches pure-f64 2-stage LoRA oracle and scale=0.0 is bit-exact no-op",
        || format!("prod_zero_exact={prod_zero_exact} rl2={prod_lora_rl2}"),
    )?;
    fold_digest(&mut digest, y_prod_scaled[0].to_bits() as u64);
    checks += 2;

    let n_layers = 4usize;
    let n_experts = 16usize;
    let logits_f64: Vec<f64> = (0..n_experts).map(|_| rng.signed_f32(2.0) as f64).collect();
    let edits = [
        CassetteEdit {
            layer: 0,
            slot: 2,
            quant_tag: 1,
            bias_scale: 1.5,
        },
        CassetteEdit {
            layer: 0,
            slot: 5,
            quant_tag: 1,
            bias_scale: -0.75,
        },
        CassetteEdit {
            layer: 1,
            slot: 3,
            quant_tag: 2,
            bias_scale: 2.0,
        },
    ];
    let raw_cas = CassetteFile::encode_ticasst1([0x33u8; 16], 1, &edits, &[])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "encode_ticasst1", format!("{e}")))?;
    let parsed_cas = CassetteFile::parse_and_validate(&raw_cas, Some([0x33u8; 16]), n_layers, n_experts)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "parse_and_validate", format!("{e}")))?;
    let tbl = CassetteBiasTable::from_cassettes(&[parsed_cas], n_layers, n_experts)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "from_cassettes", format!("{e}")))?;

    let ref_entries: Vec<(usize, usize, f64)> = edits
        .iter()
        .map(|e| (e.layer as usize, e.slot as usize, e.bias_scale as f64))
        .collect();
    for &beta in &[0.0f32, -1.0f32, 0.625f32, 8000.0f32] {
        let mut prod_logits: Vec<f32> = logits_f64.iter().map(|&v| v as f32).collect();
        let before_bits: Vec<u32> = prod_logits.iter().map(|v| v.to_bits()).collect();
        let n_mod = tbl.apply_router_biases(0, &mut prod_logits, beta);
        let want = oracle_apply_cassette_bias_f64(
            &logits_f64.iter().map(|&v| (v as f32) as f64).collect::<Vec<f64>>(),
            0,
            beta as f64,
            &ref_entries,
        );
        if beta == 0.0 {
            let bit_exact = n_mod == 0
                && prod_logits
                    .iter()
                    .zip(before_bits.iter())
                    .all(|(v, &b)| v.to_bits() == b);
            check_invariant(
                SUITE,
                scenario,
                seed,
                5,
                bit_exact,
                "CassetteBiasTable with beta=0.0 is a bit-exact no-op",
                || format!("n_mod={n_mod}"),
            )?;
        } else {
            let rl2_cas = rel_l2_f32_vs_f64(&prod_logits, &want);
            let bvec = tbl.build_layer_bias_vec(0, beta);
            let bfor_ok = (0..n_experts).all(|e| tbl.bias_for(0, e, beta).to_bits() == bvec[e].to_bits());
            check_invariant(
                SUITE,
                scenario,
                seed,
                6,
                n_mod == 2 && rl2_cas <= 1e-6 && bfor_ok,
                "CassetteBiasTable::apply_router_biases matches pure-f64 oracle and bias_for",
                || format!("beta={beta} n_mod={n_mod} rl2={rl2_cas} bfor_ok={bfor_ok}"),
            )?;
        }
        fold_digest(&mut digest, prod_logits[2].to_bits() as u64);
        checks += 1;
    }

    Ok((checks, digest))
}

fn make_random_q2_k_or_q3_k_raw(
    rng: &mut SimRng,
    ty: GgmlType,
    rows: usize,
    cols: usize,
) -> Vec<u8> {
    let blk_bytes = match ty {
        GgmlType::Q2_K => 84usize,
        GgmlType::Q3_K => 110usize,
        _ => panic!("expected Q2_K or Q3_K"),
    };
    let nb = cols / QK_K;
    let mut raw = vec![0u8; rows * nb * blk_bytes];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * blk_bytes;
            rng.fill_bytes(&mut raw[off..off + blk_bytes]);
            let d = oracle_f32_to_f16_bits(0.002 + 0.004 * rng.next_f32());
            let dm = oracle_f32_to_f16_bits(0.002 + 0.004 * rng.next_f32());
            match ty {
                GgmlType::Q2_K => {
                    raw[off + 80..off + 82].copy_from_slice(&d.to_le_bytes());
                    raw[off + 82..off + 84].copy_from_slice(&dm.to_le_bytes());
                }
                GgmlType::Q3_K => {
                    raw[off + 108..off + 110].copy_from_slice(&d.to_le_bytes());
                }
                _ => {}
            }
        }
    }
    raw
}

fn run_ti_cpu_r4_m4_oracle_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "ti_cpu_r4_m4_bit_exact";
    let mut rng = SimRng::new(seed ^ 0xC901_4444);
    let mut checks = 0u64;
    let mut digest = 0u64;

    let rows = 12usize;
    let cols = 256usize;
    let m = 5usize;
    let mut x_f32 = vec![0.0f32; m * cols];
    for v in &mut x_f32 {
        *v = rng.signed_f32(1.0);
    }

    let nb_k = cols / QK_K;
    let mut x_q8k = vec![BlockQ8K::default(); m * nb_k];
    for mi in 0..m {
        quantize_row_q8_k(
            &x_f32[mi * cols..(mi + 1) * cols],
            &mut x_q8k[mi * nb_k..(mi + 1) * nb_k],
        );
    }

    for (ti, ty) in [GgmlType::Q4_K, GgmlType::Q2_K, GgmlType::Q3_K]
        .iter()
        .copied()
        .enumerate()
    {
        let raw = if ty == GgmlType::Q4_K {
            oracle_make_q4_k_raw(&mut rng, rows, cols)
        } else {
            make_random_q2_k_or_q3_k_raw(&mut rng, ty, rows, cols)
        };
        let r4 = repack_kquant_to_r4_vec(ty, &raw, rows, cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "repack_kquant_to_r4_vec", e))?;
        let mut out_m4 = vec![0.0f32; m * rows];
        matmul_kquant_r4_q8_k_m4(ty, &r4, rows, cols, &x_q8k, m, &mut out_m4)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "matmul_kquant_r4_q8_k_m4", e))?;
        let mut out_m1 = vec![0.0f32; m * rows];
        for mi in 0..m {
            matmul_kquant_r4_q8_k(
                ty,
                &r4,
                rows,
                cols,
                &x_q8k[mi * nb_k..(mi + 1) * nb_k],
                1,
                &mut out_m1[mi * rows..(mi + 1) * rows],
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "matmul_kquant_r4_q8_k(m=1)", e))?;
        }
        let bit_exact = out_m4
            .iter()
            .zip(out_m1.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let rb = ty
            .nbytes(cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "nbytes", format!("{e}")))?;
        let mut w_f64 = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            w_f64.extend_from_slice(&independent_dequant_f64(ty, &raw[r * rb..(r + 1) * rb], cols));
        }
        let x0_f64: Vec<f64> = x_f32[0..cols].iter().map(|&v| v as f64).collect();
        let ref_y0 = oracle_matvec_f64(&w_f64, &x0_f64, rows, cols);
        let rl2_oracle = rel_l2_f32_vs_f64(&out_m4[0..rows], &ref_y0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            bit_exact && rl2_oracle <= 5e-2 && out_m4.iter().all(|v| v.is_finite()),
            "M=4 tiled _R4 GEMM is 0-ULP bit-exact vs M=1 and matches independent pure-f64 oracle",
            || format!("ty={ty:?} bit_exact={bit_exact} rl2_oracle={rl2_oracle}"),
        )?;
        fold_digest(&mut digest, out_m4[0].to_bits() as u64);
        checks += 1;
    }

    let raw_mx = oracle_make_mxfp4_raw(&mut rng, rows, cols);
    let mut deq_row0 = vec![0.0f32; cols];
    let rb_mx = GgmlType::MXFP4
        .nbytes(cols)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "mxfp4 nbytes", format!("{e}")))?;
    dequantize_row_mxfp4(&raw_mx[0..rb_mx], &mut deq_row0);
    let ref_row0 = independent_dequant_f64(GgmlType::MXFP4, &raw_mx[0..rb_mx], cols);
    let rl2_deq = rel_l2_f32_vs_f64(&deq_row0, &ref_row0);

    let r4_mx = repack_kquant_to_r4_vec(GgmlType::MXFP4, &raw_mx, rows, cols)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "repack mxfp4 r4", e))?;
    let nb_mx = cols / QK_MXFP4;
    let mut x_q80 = vec![BlockQ8_0Act::default(); m * nb_mx];
    for mi in 0..m {
        quantize_row_q8_0_act(
            &x_f32[mi * cols..(mi + 1) * cols],
            &mut x_q80[mi * nb_mx..(mi + 1) * nb_mx],
        );
    }
    let mut out_mx = vec![0.0f32; m * rows];
    let mut out_mx_scalar = vec![0.0f32; m * rows];
    matmul_mxfp4_r4_act(&r4_mx, rows, cols, &x_q80, m, &mut out_mx)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "matmul_mxfp4_r4_act", e))?;
    matmul_mxfp4_r4_act_scalar(&r4_mx, rows, cols, &x_q80, m, &mut out_mx_scalar)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "matmul_mxfp4_r4_act_scalar", e))?;
    let rl2_mx_vs_scalar = rel_l2_f32_vs_f64(
        &out_mx,
        &out_mx_scalar.iter().map(|&v| v as f64).collect::<Vec<f64>>(),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        14,
        rl2_deq <= 1e-6 && rl2_mx_vs_scalar <= 1e-5 && out_mx.iter().all(|v| v.is_finite()),
        "ti_cpu MXFP4_R4 M=4 matmul and dequant match scalar and pure-f64 oracle",
        || format!("rl2_deq={rl2_deq} rl2_vs_scalar={rl2_mx_vs_scalar}"),
    )?;
    fold_digest(&mut digest, out_mx[0].to_bits() as u64);
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_wave_a13a(seed: u64) -> Result<(u64, u64), SimFailure> {
    let mut checks = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    let mut rng = SimRng::new(seed ^ 0xA13A_3181);
    let m_vocab = if cfg!(miri) { 40usize } else { 160usize };
    let m_dim = if cfg!(miri) { 64usize } else { 128usize };
    let w_f32: Vec<f32> = (0..m_vocab * m_dim).map(|_| rng.signed_f32(0.5)).collect();
    let x_f32: Vec<f32> = (0..m_dim).map(|_| rng.signed_f32(1.0)).collect();
    let meta = DraftHead1BitMeta::from_f32_rows(&w_f32, m_vocab, m_dim)
        .map_err(|e| SimFailure::new(SUITE, "miri_1bit_head", seed, 0, "from_f32_rows", e))?;
    let (top, stats) = meta
        .screen_exact_topk_f32(&x_f32, &w_f32, 4)
        .map_err(|e| SimFailure::new(SUITE, "miri_1bit_head", seed, 1, "screen_exact_topk_f32", e))?;
    let mut gdn_out = vec![0.0f32; 16];
    gdn_gated_rmsnorm_step(&x_f32[0..16], &x_f32[16..32], &[1.0f32; 16], 1e-6, true, &mut gdn_out);
    let mut rope_v = x_f32[0..64].to_vec();
    apply_imrope_1d_neox(&mut rope_v, 1, 64, 32, 5, 10_000_000.0);
    check_invariant(
        SUITE,
        "miri_1bit_and_qwen35_ops",
        seed,
        2,
        top.len() == 4
            && stats.rows_survived <= stats.total_rows
            && gdn_out.iter().all(|v| v.is_finite())
            && rope_v.iter().all(|v| v.is_finite()),
        "Miri 1-bit draft head, gdn_gated_rmsnorm_step, and apply_imrope_1d_neox are UB-free",
        || format!("top_len={} survived={}", top.len(), stats.rows_survived),
    )?;
    fold_digest(&mut digest, top[0].0 as u64);
    checks += 1;

    let (c2, d2) = run_two_stage_lora_and_cassette_oracle_seed(seed)?;
    let bmc_cas = run_bmc_cassette_exhaustive()?;
    let bmc_yoco = run_bmc_dsv41_yoco_and_short_followup()?;
    let bmc_ptx = run_bmc_ptxgen_muse_and_cuda_a13a()?;
    let bmc_cpu_hy4 = run_bmc_ti_cpu_and_hy4_a13a()?;
    checks += c2
        + bmc_cas.checks_passed
        + bmc_yoco.checks_passed
        + bmc_ptx.checks_passed
        + bmc_cpu_hy4.checks_passed;
    fold_digest(&mut digest, d2);
    fold_digest(&mut digest, bmc_cas.states_explored);
    fold_digest(&mut digest, bmc_yoco.states_explored);
    fold_digest(&mut digest, bmc_ptx.states_explored);
    fold_digest(&mut digest, bmc_cpu_hy4.states_explored);

    for code in 0u16..16u16 {
        let p4 = code | (code << 4) | (((code + 3) & 0x0f) << 8) | (((code + 7) & 0x0f) << 12);
        let got = mxfp4_packed4_to_i8x4_byte_perm(p4);
        let q4 = (p4 as u32) | ((p4 as u32) << 16);
        let dp = mxfp4_word_dp4a_paired_ref(q4, [1, -2, 3, -4], [5, -6, 7, -8]);
        let sw_dense = sparse_wdown_enabled_for_matrix(true, WDownMatrixKind::DenseFfn, GgmlType::Q8_0, 256, 256);
        let sw_routed = sparse_wdown_enabled_for_matrix(true, WDownMatrixKind::RoutedExpertMxfp4, GgmlType::MXFP4, 256, 256);
        check_invariant(
            SUITE,
            "miri_extensa_mxfp4_and_sparse_wdown",
            seed,
            code as u64,
            got[0] == ORACLE_MXFP4_I8_X2_TABLE[code as usize] && !sw_dense && sw_routed,
            "Miri-safe MXFP4 byte_perm and sparse_wdown routed-only invariants hold",
            || format!("code={code} got={got:?} dp={dp}"),
        )?;
        fold_digest(&mut digest, (dp as u32) as u64);
        checks += 1;
    }

    Ok((checks, digest))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let bmc = run_bmc_wave_a13a()?;
    report.checks_passed += bmc.checks_passed;
    report.ticks_total += bmc.transitions_checked;

    let heavy_len = cfg.heavy_seeds().len().max(1);
    let results = run_seeds_parallel(&cfg.seeds, sim_threads(), |idx, seed| {
        let mut c = 0u64;
        let mut d = 0u64;
        let (c1, d1) = run_onebit_draft_head_oracle_seed(seed)?;
        let (c2, d2) = run_two_stage_lora_and_cassette_oracle_seed(seed)?;
        let (c3, d3) = run_ti_cpu_r4_m4_oracle_seed(seed)?;
        c += c1 + c2 + c3;
        fold_digest(&mut d, d1);
        fold_digest(&mut d, d2);
        fold_digest(&mut d, d3);
        if idx < heavy_len {
            let (c4, d4) = run_qwen35moe_oracle_seed(seed)?;
            c += c4;
            fold_digest(&mut d, d4);
        }
        Ok((c, d))
    })?;

    for (c, _d) in results {
        report.seeds_run += 1;
        report.ticks_total += 32;
        report.checks_passed += c;
    }

    Ok(report)
}
