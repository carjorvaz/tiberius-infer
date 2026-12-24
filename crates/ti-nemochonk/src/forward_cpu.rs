use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_engram::graft::NemoSandAdapterWeights;
use ti_format::gguf::{GgmlType, GgufModel};
use ti_format::lora::LoraAdapter;
use ti_format::ortho_proj::{validate_engram_alpha, validate_engram_tau};
use ti_format::router_steer::{validate_steer_strength, RouterSteerBias, RouterSteerSpace};

use crate::config::{
    NemoChonkBlockControlTensors, NemoChonkConfig, NemoChonkFfnTensors, NemoChonkMixerTensors,
    NemoChonkTensorMap, NemoChonkTensorSpec, RouterBiasSpace, NEMOCHONK_DEFAULT_L2_EPS,
    NEMOCHONK_ROUTER_NORM_EPS,
};
use crate::cpu_moe::{
    route_nemochonk_topk, CpuMoePrecision, CpuMoeScratch, NemochonkCpuMoeDispatcher,
    NemochonkExpertProfiler,
};
use crate::ptx::NC_LORA_MAX_RANK;
use crate::quants::{
    axpy_f32, dequantize_row_any, dot_f32, l2_norm_inplace_f32, layernorm_f32,
    matvec_row_major_any, relu2_tanh_clamp_inplace, rmsnorm_f32, rmsnorm_no_weight_inplace_f32,
    sigmoid_f32, silu_f32, softplus_f32,
};
use crate::repack_r4::{
    col_major_mxfp4_bytes, r4_matrix_bytes, NemochonkCpuArena, SparseWDownStats,
};
use crate::state::{GdpLayerState, MqaDsaLayerCache, NemoChonkState};

#[derive(Clone, Debug)]
pub struct RawWeightMatrix {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub raw: Vec<u8>,
}

impl RawWeightMatrix {
    pub fn from_bytes(
        ty: GgmlType,
        rows: usize,
        cols: usize,
        raw: Vec<u8>,
    ) -> Result<Self, String> {
        let row_bytes = ty.nbytes(cols).map_err(|e| e.to_string())?;
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| "RawWeightMatrix byte size overflow".to_string())?;
        if raw.len() != expected {
            return Err(format!(
                "RawWeightMatrix {rows}x{cols} ({ty:?}) byte len {} != expected {expected}",
                raw.len()
            ));
        }
        Ok(Self {
            ty,
            rows,
            cols,
            row_bytes,
            raw,
        })
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        matvec_row_major_any(self.ty, &self.raw, self.rows, self.cols, x, out)
    }

    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> Result<(), String> {
        if row >= self.rows {
            return Err(format!(
                "RawWeightMatrix::dequant_row row {row} >= rows {}",
                self.rows
            ));
        }
        if out.len() != self.cols {
            return Err(format!(
                "RawWeightMatrix::dequant_row out len {} != cols {}",
                out.len(),
                self.cols
            ));
        }
        let off = row * self.row_bytes;
        dequantize_row_any(self.ty, &self.raw[off..off + self.row_bytes], out)
    }
}

#[derive(Clone, Debug)]
pub struct GdpCpuWeights {
    pub attn_q: RawWeightMatrix,
    pub attn_k: RawWeightMatrix,
    pub attn_v: RawWeightMatrix,
    pub attn_output: RawWeightMatrix,
    pub attn_gate: RawWeightMatrix,
    pub ssm_conv1d: Vec<f32>,
    pub ssm_alpha: RawWeightMatrix,
    pub ssm_beta: RawWeightMatrix,
    pub ssm_a: Vec<f32>,
    pub ssm_dt_bias: Vec<f32>,
    pub ssm_norm: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct MqaDsaCpuWeights {
    pub attn_q: RawWeightMatrix,
    pub attn_k: RawWeightMatrix,
    pub attn_v: RawWeightMatrix,
    pub attn_output: RawWeightMatrix,
    pub idx_q_norm_w: Vec<f32>,
    pub idx_q_norm_b: Vec<f32>,
    pub idx_k_norm_w: Vec<f32>,
    pub idx_k_norm_b: Vec<f32>,
    pub idx_attn_q_b: RawWeightMatrix,
    pub idx_attn_k: RawWeightMatrix,
    pub idx_proj: RawWeightMatrix,
}

#[derive(Clone, Debug)]
pub enum CpuMixerWeights {
    Gdp(GdpCpuWeights),
    MqaDsa(MqaDsaCpuWeights),
}

#[derive(Clone, Debug)]
pub enum RoutedExpertsStorage {
    ArenaMxfp4,
    RawFallback {
        ty_up: GgmlType,
        ty_down: GgmlType,
        up_expert_bytes: usize,
        down_expert_bytes: usize,
        up_raw: Vec<u8>,
        down_raw: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
pub struct LatentMoeCpuWeights {
    pub layer_idx: usize,
    pub expert_ff: usize,
    pub ffn_norm: Vec<f32>,
    pub ffn_pre_exp_norm: Option<Vec<f32>>,
    pub ffn_gate_inp: RawWeightMatrix,
    pub exp_probs_b: Vec<f32>,
    pub ffn_latent_down: RawWeightMatrix,
    pub ffn_latent_up: RawWeightMatrix,
    pub ffn_routed_norm: Vec<f32>,
    pub routed_storage: RoutedExpertsStorage,
    pub ffn_up_shexp: RawWeightMatrix,
    pub ffn_down_shexp: RawWeightMatrix,
}

#[derive(Clone, Debug)]
pub enum CpuFfnWeights {
    None,
    Dense {
        inter_dim: usize,
        ffn_norm: Vec<f32>,
        ffn_up: RawWeightMatrix,
        ffn_down: RawWeightMatrix,
    },
    LatentMoE(LatentMoeCpuWeights),
}

#[derive(Clone, Debug)]
pub struct WideResFfnWeights {
    pub hc_ffn_read: Vec<f32>,
    pub hc_ffn_write: Vec<f32>,
    pub hc_ffn_mix: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct TrunkCpuLayer {
    pub layer_idx: usize,
    pub attn_norm: Vec<f32>,
    pub hc_attn_read: Vec<f32>,
    pub hc_attn_write: Vec<f32>,
    pub hc_attn_mix: Vec<f32>,
    pub hc_ffn: Option<WideResFfnWeights>,
    pub hc_moe_read: Option<Vec<f32>>,
    pub mixer: CpuMixerWeights,
    pub ffn: CpuFfnWeights,
}

#[derive(Clone, Debug)]
pub struct MtpCpuWeights {
    pub layer_idx: usize,
    pub nextn_eh_proj: RawWeightMatrix,
    pub nextn_enorm: Vec<f32>,
    pub nextn_hnorm: Vec<f32>,
    pub nextn_shared_head_norm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub mixer: MqaDsaCpuWeights,
    pub moe: LatentMoeCpuWeights,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkLoraTarget {
    AttnOutput,
    FfnDownShexp,
    FfnLatentUp,
}

pub fn parse_nemochonk_lora_target(base_name: &str) -> Option<(usize, NemoChonkLoraTarget)> {
    let rest = base_name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer_idx = layer_str.parse::<usize>().ok()?;
    let target = match suffix {
        "attn_output.weight" | "attn_output" => NemoChonkLoraTarget::AttnOutput,
        "ffn_down_shexp.weight" | "ffn_down_shexp" => NemoChonkLoraTarget::FfnDownShexp,
        "ffn_latent_up.weight" | "ffn_latent_up" => NemoChonkLoraTarget::FfnLatentUp,
        _ => return None,
    };
    Some((layer_idx, target))
}

#[derive(Clone, Debug)]
pub struct CpuLoraPair {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub a: Vec<f32>,
    pub b_t: Vec<f32>,
}

impl CpuLoraPair {
    pub fn new(
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        a: Vec<f32>,
        b_t: Vec<f32>,
    ) -> Result<Self, String> {
        if rank == 0 || rank > NC_LORA_MAX_RANK {
            return Err(format!(
                "CpuLoraPair rank {rank} must be in 1..={NC_LORA_MAX_RANK}"
            ));
        }
        if a.len() != rank.saturating_mul(in_dim) {
            return Err(format!(
                "CpuLoraPair A len {} != rank*in_dim {}",
                a.len(),
                rank.saturating_mul(in_dim)
            ));
        }
        if b_t.len() != rank.saturating_mul(out_dim) {
            return Err(format!(
                "CpuLoraPair B_T len {} != rank*out_dim {}",
                b_t.len(),
                rank.saturating_mul(out_dim)
            ));
        }
        Ok(Self {
            rank,
            in_dim,
            out_dim,
            a,
            b_t,
        })
    }

    pub fn apply_add(&self, x: &[f32], y: &mut [f32], scale: f32) -> Result<(), String> {
        if scale == 0.0 {
            return Ok(());
        }
        if !scale.is_finite() {
            return Err(format!("CpuLoraPair non-finite scale {scale}"));
        }
        if x.len() != self.in_dim || y.len() != self.out_dim {
            return Err(format!(
                "CpuLoraPair dim mismatch: x={} (expected {}), y={} (expected {})",
                x.len(),
                self.in_dim,
                y.len(),
                self.out_dim
            ));
        }
        let mut h = [0.0f32; NC_LORA_MAX_RANK];
        for r in 0..self.rank {
            let row_a = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            h[r] = dot_f32(row_a, x) * scale;
        }
        for r in 0..self.rank {
            let row_bt = &self.b_t[r * self.out_dim..(r + 1) * self.out_dim];
            axpy_f32(y, row_bt, h[r]);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct LayerCpuLora {
    pub attn_output: Option<CpuLoraPair>,
    pub ffn_down_shexp: Option<CpuLoraPair>,
    pub ffn_latent_up: Option<CpuLoraPair>,
}

pub struct NemoChonkCpuModel {
    pub cfg: NemoChonkConfig,
    pub tensor_map: NemoChonkTensorMap,
    pub token_embd: RawWeightMatrix,
    pub output: RawWeightMatrix,
    pub output_norm: Vec<f32>,
    pub hc_head_read: Vec<f32>,
    pub layers: Vec<TrunkCpuLayer>,
    pub mtp: Option<MtpCpuWeights>,
    pub arena: Option<NemochonkCpuArena>,
    pub lora_layers: Vec<LayerCpuLora>,
    pub lora_hash: u64,
    pub lora_pair_count: usize,
}

#[derive(Clone, Debug)]
pub struct NemoChonkMoeLayerTrace {
    pub layer: usize,
    pub topk: Vec<(usize, f32)>,
    pub wdown_stats: SparseWDownStats,
}

#[derive(Clone, Debug)]
pub struct NemoChonkForwardOutput {
    pub h_final: Vec<f32>,
    pub logits: Vec<f32>,
    pub moe_traces: Vec<NemoChonkMoeLayerTrace>,
    pub total_wdown_stats: SparseWDownStats,
}

#[derive(Clone, Debug)]
pub struct NemoChonkMtpOutput {
    pub h_out: Vec<f32>,
    pub logits: Vec<f32>,
    pub moe_trace: NemoChonkMoeLayerTrace,
}

fn read_file_range(file: &File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    #[cfg(unix)]
    {
        let mut buf = vec![0u8; len];
        file.read_exact_at(&mut buf, offset)
            .map_err(|e| format!("read_exact_at(off={offset}, len={len}) failed: {e}"))?;
        Ok(buf)
    }
    #[cfg(not(unix))]
    {
        let _ = (file, offset, len);
        Err("non-mmap GGUF FileOnly reading requires unix FileExt::read_exact_at".to_string())
    }
}

fn read_tensor_owned(m: &GgufModel, spec: &NemoChonkTensorSpec) -> Result<Vec<u8>, String> {
    if let Some(bytes) = m.tensor_bytes(&spec.name) {
        if bytes.len() != spec.nbytes {
            return Err(format!(
                "tensor {} mmap len {} != spec.nbytes {}",
                spec.name,
                bytes.len(),
                spec.nbytes
            ));
        }
        return Ok(bytes.to_vec());
    }
    if let Some((file, off, len)) = m.tensor_file_loc(&spec.name) {
        if len != spec.nbytes {
            return Err(format!(
                "tensor {} file len {len} != spec.nbytes {}",
                spec.name, spec.nbytes
            ));
        }
        return read_file_range(file, off, len);
    }
    Err(format!("missing tensor data for {}", spec.name))
}

fn read_tensor_f32_vec(
    m: &GgufModel,
    spec: &NemoChonkTensorSpec,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; expected_len];
    if let Some(bytes) = m.tensor_bytes(&spec.name) {
        dequantize_row_any(spec.ty, bytes, &mut out)
            .map_err(|e| format!("dequant {}: {e}", spec.name))?;
        return Ok(out);
    }
    let raw = read_tensor_owned(m, spec)?;
    dequantize_row_any(spec.ty, &raw, &mut out)
        .map_err(|e| format!("dequant {}: {e}", spec.name))?;
    Ok(out)
}

fn read_raw_matrix(
    m: &GgufModel,
    spec: &NemoChonkTensorSpec,
    expected_cols: usize,
    expected_rows: usize,
) -> Result<RawWeightMatrix, String> {
    if spec.dims.len() != 2
        || spec.dims[0] as usize != expected_cols
        || spec.dims[1] as usize != expected_rows
    {
        return Err(format!(
            "tensor {} dims {:?} != expected [{expected_cols}, {expected_rows}]",
            spec.name, spec.dims
        ));
    }
    let raw = read_tensor_owned(m, spec)?;
    RawWeightMatrix::from_bytes(spec.ty, expected_rows, expected_cols, raw)
        .map_err(|e| format!("{}: {e}", spec.name))
}

#[inline]
fn align_up_64(n: usize) -> Result<usize, String> {
    n.checked_add(63)
        .map(|v| v & !63)
        .ok_or_else(|| "align_up_64 overflow".to_string())
}

#[allow(clippy::too_many_arguments)]
fn load_mqa_dsa_weights(
    m: &GgufModel,
    cfg: &NemoChonkConfig,
    il: usize,
    attn_q: &NemoChonkTensorSpec,
    attn_k: &NemoChonkTensorSpec,
    attn_v: &NemoChonkTensorSpec,
    attn_output: &NemoChonkTensorSpec,
    idx_q_norm_w: &NemoChonkTensorSpec,
    idx_q_norm_b: &NemoChonkTensorSpec,
    idx_k_norm_w: &NemoChonkTensorSpec,
    idx_k_norm_b: &NemoChonkTensorSpec,
    idx_attn_q_b: &NemoChonkTensorSpec,
    idx_attn_k: &NemoChonkTensorSpec,
    idx_proj: &NemoChonkTensorSpec,
) -> Result<MqaDsaCpuWeights, String> {
    let d = cfg.n_embd;
    let n_kv = cfg.n_head_kv_per_layer[il];
    let q_out = cfg.n_head * cfg.head_dim;
    let k_out = n_kv * cfg.head_dim;
    let v_out = n_kv * cfg.value_head_dim;
    let o_in = cfg.n_head * cfg.value_head_dim;
    let id = cfg.indexer_head_dim;
    let ih = cfg.indexer_n_head;
    Ok(MqaDsaCpuWeights {
        attn_q: read_raw_matrix(m, attn_q, d, q_out)?,
        attn_k: read_raw_matrix(m, attn_k, d, k_out)?,
        attn_v: read_raw_matrix(m, attn_v, d, v_out)?,
        attn_output: read_raw_matrix(m, attn_output, o_in, d)?,
        idx_q_norm_w: read_tensor_f32_vec(m, idx_q_norm_w, d)?,
        idx_q_norm_b: read_tensor_f32_vec(m, idx_q_norm_b, d)?,
        idx_k_norm_w: read_tensor_f32_vec(m, idx_k_norm_w, id)?,
        idx_k_norm_b: read_tensor_f32_vec(m, idx_k_norm_b, id)?,
        idx_attn_q_b: read_raw_matrix(m, idx_attn_q_b, d, id * ih)?,
        idx_attn_k: read_raw_matrix(m, idx_attn_k, d, id)?,
        idx_proj: read_raw_matrix(m, idx_proj, d, ih)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_latent_moe_weights(
    m: &GgufModel,
    cfg: &NemoChonkConfig,
    il: usize,
    expert_ff: usize,
    ffn_norm: &NemoChonkTensorSpec,
    ffn_pre_exp_norm: Option<&NemoChonkTensorSpec>,
    ffn_gate_inp: &NemoChonkTensorSpec,
    exp_probs_b: &NemoChonkTensorSpec,
    ffn_latent_down: &NemoChonkTensorSpec,
    ffn_latent_up: &NemoChonkTensorSpec,
    ffn_routed_norm: &NemoChonkTensorSpec,
    ffn_up_exps: &NemoChonkTensorSpec,
    ffn_down_exps: &NemoChonkTensorSpec,
    ffn_up_shexp: &NemoChonkTensorSpec,
    ffn_down_shexp: &NemoChonkTensorSpec,
    arena: Option<&mut NemochonkCpuArena>,
    pool: Option<&PinnedWorkerPool>,
) -> Result<LatentMoeCpuWeights, String> {
    let d = cfg.n_embd;
    let dl = cfg.moe_latent_size;
    let fe = expert_ff;
    let n_exp = cfg.n_expert;

    if ffn_up_exps.dims.len() != 3
        || ffn_up_exps.dims[0] as usize != dl
        || ffn_up_exps.dims[1] as usize != fe
        || ffn_up_exps.dims[2] as usize != n_exp
    {
        return Err(format!(
            "{} dims {:?} != expected [{dl}, {fe}, {n_exp}]",
            ffn_up_exps.name, ffn_up_exps.dims
        ));
    }
    if ffn_down_exps.dims.len() != 3
        || ffn_down_exps.dims[0] as usize != fe
        || ffn_down_exps.dims[1] as usize != dl
        || ffn_down_exps.dims[2] as usize != n_exp
    {
        return Err(format!(
            "{} dims {:?} != expected [{fe}, {dl}, {n_exp}]",
            ffn_down_exps.name, ffn_down_exps.dims
        ));
    }

    let up_row_bytes = ffn_up_exps.ty.nbytes(dl).map_err(|e| e.to_string())?;
    let up_expert_bytes = fe
        .checked_mul(up_row_bytes)
        .ok_or_else(|| "up_expert_bytes overflow".to_string())?;
    let down_row_bytes = ffn_down_exps.ty.nbytes(fe).map_err(|e| e.to_string())?;
    let down_expert_bytes = dl
        .checked_mul(down_row_bytes)
        .ok_or_else(|| "down_expert_bytes overflow".to_string())?;

    let routed_storage = if ffn_up_exps.ty == GgmlType::MXFP4 && ffn_down_exps.ty == GgmlType::MXFP4
    {
        let arena_ref = arena.ok_or_else(|| {
            format!("internal error: missing NemochonkCpuArena for MXFP4 layer {il}")
        })?;
        let all_eids: Vec<usize> = (0..n_exp).collect();
        arena_ref.insert_layer_mxfp4_from_gguf_parallel(
            m,
            il,
            ffn_up_exps,
            ffn_down_exps,
            dl,
            fe,
            &all_eids,
            pool,
        )?;
        RoutedExpertsStorage::ArenaMxfp4
    } else {
        RoutedExpertsStorage::RawFallback {
            ty_up: ffn_up_exps.ty,
            ty_down: ffn_down_exps.ty,
            up_expert_bytes,
            down_expert_bytes,
            up_raw: read_tensor_owned(m, ffn_up_exps)?,
            down_raw: read_tensor_owned(m, ffn_down_exps)?,
        }
    };

    let pre_norm = match ffn_pre_exp_norm {
        Some(spec) => Some(read_tensor_f32_vec(m, spec, d)?),
        None => None,
    };

    Ok(LatentMoeCpuWeights {
        layer_idx: il,
        expert_ff: fe,
        ffn_norm: read_tensor_f32_vec(m, ffn_norm, d)?,
        ffn_pre_exp_norm: pre_norm,
        ffn_gate_inp: read_raw_matrix(m, ffn_gate_inp, d, n_exp)?,
        exp_probs_b: read_tensor_f32_vec(m, exp_probs_b, n_exp)?,
        ffn_latent_down: read_raw_matrix(m, ffn_latent_down, d, dl)?,
        ffn_latent_up: read_raw_matrix(m, ffn_latent_up, dl, d)?,
        ffn_routed_norm: read_tensor_f32_vec(m, ffn_routed_norm, dl)?,
        routed_storage,
        ffn_up_shexp: read_raw_matrix(m, ffn_up_shexp, d, fe)?,
        ffn_down_shexp: read_raw_matrix(m, ffn_down_shexp, fe, d)?,
    })
}

impl NemoChonkCpuModel {
    pub fn load_from_gguf(m: &GgufModel) -> Result<Self, String> {
        Self::load_from_gguf_with_pool(m, None)
    }

    pub fn load_from_gguf_with_pool(
        m: &GgufModel,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<Self, String> {
        let cfg = NemoChonkConfig::from_gguf(m).map_err(|e| e.to_string())?;
        let tmap = NemoChonkTensorMap::from_gguf(m, &cfg).map_err(|e| e.to_string())?;
        Self::from_gguf_with_pool(m, &cfg, &tmap, false, pool)
    }

    pub fn from_gguf(
        m: &GgufModel,
        cfg: &NemoChonkConfig,
        tmap: &NemoChonkTensorMap,
    ) -> Result<Self, String> {
        Self::from_gguf_with_pool(m, cfg, tmap, false, None)
    }

    pub fn from_gguf_with_policy(
        m: &GgufModel,
        cfg: &NemoChonkConfig,
        tmap: &NemoChonkTensorMap,
        strict_node0: bool,
    ) -> Result<Self, String> {
        Self::from_gguf_with_pool(m, cfg, tmap, strict_node0, None)
    }

    pub fn from_gguf_with_pool(
        m: &GgufModel,
        cfg: &NemoChonkConfig,
        tmap: &NemoChonkTensorMap,
        strict_node0: bool,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        if tmap.layers.len() != cfg.block_count() {
            return Err(format!(
                "NemoChonkTensorMap layers {} != block_count {}",
                tmap.layers.len(),
                cfg.block_count()
            ));
        }

        let d = cfg.n_embd;
        let s_cnt = cfg.wide_stream_count;
        let dl = cfg.moe_latent_size;

        let mut arena_need_bytes = 0usize;
        for lt in &tmap.layers {
            if let NemoChonkFfnTensors::LatentMoE {
                ffn_up_exps,
                ffn_down_exps,
                ..
            } = &lt.ffn
            {
                if ffn_up_exps.ty == GgmlType::MXFP4 && ffn_down_exps.ty == GgmlType::MXFP4 {
                    let fe = cfg.expert_feed_forward_length[lt.layer];
                    let up_b = align_up_64(r4_matrix_bytes(fe, dl)?)?;
                    let dn_b = align_up_64(col_major_mxfp4_bytes(dl, fe)?)?;
                    let per_exp = up_b
                        .checked_add(dn_b)
                        .ok_or_else(|| "arena per-expert size overflow".to_string())?;
                    let layer_b = per_exp
                        .checked_mul(cfg.n_expert)
                        .ok_or_else(|| "arena layer size overflow".to_string())?;
                    arena_need_bytes = arena_need_bytes
                        .checked_add(layer_b)
                        .ok_or_else(|| "arena total size overflow".to_string())?;
                }
            }
        }

        let mut arena = if arena_need_bytes > 0 {
            let cap = arena_need_bytes
                .checked_add(4096)
                .ok_or_else(|| "arena cap overflow".to_string())?;
            Some(NemochonkCpuArena::new_indexed(
                cap,
                cfg.block_count(),
                cfg.n_expert,
                strict_node0,
            )?)
        } else {
            None
        };

        let token_embd = read_raw_matrix(m, &tmap.token_embd, d, cfg.vocab_size)?;
        let output = read_raw_matrix(m, &tmap.output, d, cfg.vocab_size)?;
        let output_norm = read_tensor_f32_vec(m, &tmap.output_norm, d)?;
        let hc_head_read = read_tensor_f32_vec(m, &tmap.hc_head_read, s_cnt)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut mtp: Option<MtpCpuWeights> = None;

        for lt in &tmap.layers {
            let il = lt.layer;
            let attn_norm = read_tensor_f32_vec(m, &lt.attn_norm, d)?;

            match &lt.control {
                NemoChonkBlockControlTensors::Trunk {
                    hc_attn_read,
                    hc_attn_write,
                    hc_attn_mix,
                    hc_ffn,
                    hc_moe_read,
                } => {
                    let hc_attn_read_v = read_tensor_f32_vec(m, hc_attn_read, s_cnt)?;
                    let hc_attn_write_v = read_tensor_f32_vec(m, hc_attn_write, s_cnt)?;
                    let hc_attn_mix_v = read_tensor_f32_vec(m, hc_attn_mix, s_cnt * s_cnt)?;
                    let hc_ffn_v = match hc_ffn {
                        Some(wf) => Some(WideResFfnWeights {
                            hc_ffn_read: read_tensor_f32_vec(m, &wf.hc_ffn_read, s_cnt)?,
                            hc_ffn_write: read_tensor_f32_vec(m, &wf.hc_ffn_write, s_cnt)?,
                            hc_ffn_mix: read_tensor_f32_vec(m, &wf.hc_ffn_mix, s_cnt * s_cnt)?,
                        }),
                        None => None,
                    };
                    let hc_moe_read_v = match hc_moe_read {
                        Some(spec) => Some(read_tensor_f32_vec(m, spec, s_cnt)?),
                        None => None,
                    };

                    let mixer = match &lt.mixer {
                        NemoChonkMixerTensors::Gdp {
                            attn_q,
                            attn_k,
                            attn_v,
                            attn_output,
                            attn_gate,
                            ssm_conv1d,
                            ssm_alpha,
                            ssm_beta,
                            ssm_a,
                            ssm_dt_bias,
                            ssm_norm,
                        } => {
                            let q_dim = cfg.gdp_q_dim();
                            let k_dim = cfg.gdp_k_dim();
                            let v_dim = cfg.gdp_v_dim();
                            let h_cnt = cfg.ssm_group_count;
                            let r_cnt = cfg.ssm_num_householder;
                            let inner = cfg.ssm_inner_size;
                            let ch = cfg.gdp_conv_channels();
                            CpuMixerWeights::Gdp(GdpCpuWeights {
                                attn_q: read_raw_matrix(m, attn_q, d, q_dim)?,
                                attn_k: read_raw_matrix(m, attn_k, d, k_dim)?,
                                attn_v: read_raw_matrix(m, attn_v, d, v_dim)?,
                                attn_output: read_raw_matrix(m, attn_output, inner, d)?,
                                attn_gate: read_raw_matrix(m, attn_gate, d, inner)?,
                                ssm_conv1d: read_tensor_f32_vec(
                                    m,
                                    ssm_conv1d,
                                    cfg.ssm_conv_kernel * ch,
                                )?,
                                ssm_alpha: read_raw_matrix(m, ssm_alpha, d, h_cnt)?,
                                ssm_beta: read_raw_matrix(m, ssm_beta, d, h_cnt * r_cnt)?,
                                ssm_a: read_tensor_f32_vec(m, ssm_a, h_cnt)?,
                                ssm_dt_bias: read_tensor_f32_vec(m, ssm_dt_bias, h_cnt)?,
                                ssm_norm: read_tensor_f32_vec(m, ssm_norm, inner)?,
                            })
                        }
                        NemoChonkMixerTensors::MqaDsa {
                            attn_q,
                            attn_k,
                            attn_v,
                            attn_output,
                            idx_q_norm_w,
                            idx_q_norm_b,
                            idx_k_norm_w,
                            idx_k_norm_b,
                            idx_attn_q_b,
                            idx_attn_k,
                            idx_proj,
                        } => CpuMixerWeights::MqaDsa(load_mqa_dsa_weights(
                            m,
                            cfg,
                            il,
                            attn_q,
                            attn_k,
                            attn_v,
                            attn_output,
                            idx_q_norm_w,
                            idx_q_norm_b,
                            idx_k_norm_w,
                            idx_k_norm_b,
                            idx_attn_q_b,
                            idx_attn_k,
                            idx_proj,
                        )?),
                    };

                    let ffn = match &lt.ffn {
                        NemoChonkFfnTensors::None => CpuFfnWeights::None,
                        NemoChonkFfnTensors::Dense {
                            ffn_norm,
                            ffn_up,
                            ffn_down,
                        } => {
                            let fd = cfg.feed_forward_length[il];
                            CpuFfnWeights::Dense {
                                inter_dim: fd,
                                ffn_norm: read_tensor_f32_vec(m, ffn_norm, d)?,
                                ffn_up: read_raw_matrix(m, ffn_up, d, fd)?,
                                ffn_down: read_raw_matrix(m, ffn_down, fd, d)?,
                            }
                        }
                        NemoChonkFfnTensors::LatentMoE {
                            ffn_norm,
                            ffn_pre_exp_norm,
                            ffn_gate_inp,
                            exp_probs_b,
                            ffn_latent_down,
                            ffn_latent_up,
                            ffn_routed_norm,
                            ffn_up_exps,
                            ffn_down_exps,
                            ffn_up_shexp,
                            ffn_down_shexp,
                        } => {
                            let fe = cfg.expert_feed_forward_length[il];
                            CpuFfnWeights::LatentMoE(load_latent_moe_weights(
                                m,
                                cfg,
                                il,
                                fe,
                                ffn_norm,
                                ffn_pre_exp_norm.as_ref(),
                                ffn_gate_inp,
                                exp_probs_b,
                                ffn_latent_down,
                                ffn_latent_up,
                                ffn_routed_norm,
                                ffn_up_exps,
                                ffn_down_exps,
                                ffn_up_shexp,
                                ffn_down_shexp,
                                arena.as_mut(),
                                pool,
                            )?)
                        }
                    };

                    layers.push(TrunkCpuLayer {
                        layer_idx: il,
                        attn_norm,
                        hc_attn_read: hc_attn_read_v,
                        hc_attn_write: hc_attn_write_v,
                        hc_attn_mix: hc_attn_mix_v,
                        hc_ffn: hc_ffn_v,
                        hc_moe_read: hc_moe_read_v,
                        mixer,
                        ffn,
                    });
                }
                NemoChonkBlockControlTensors::Mtp {
                    nextn_eh_proj,
                    nextn_enorm,
                    nextn_hnorm,
                    nextn_shared_head_norm,
                } => {
                    let mixer = match &lt.mixer {
                        NemoChonkMixerTensors::MqaDsa {
                            attn_q,
                            attn_k,
                            attn_v,
                            attn_output,
                            idx_q_norm_w,
                            idx_q_norm_b,
                            idx_k_norm_w,
                            idx_k_norm_b,
                            idx_attn_q_b,
                            idx_attn_k,
                            idx_proj,
                        } => load_mqa_dsa_weights(
                            m,
                            cfg,
                            il,
                            attn_q,
                            attn_k,
                            attn_v,
                            attn_output,
                            idx_q_norm_w,
                            idx_q_norm_b,
                            idx_k_norm_w,
                            idx_k_norm_b,
                            idx_attn_q_b,
                            idx_attn_k,
                            idx_proj,
                        )?,
                        NemoChonkMixerTensors::Gdp { .. } => {
                            return Err(format!("MTP block {il} must use MQA+DSA mixer"));
                        }
                    };
                    let moe = match &lt.ffn {
                        NemoChonkFfnTensors::LatentMoE {
                            ffn_norm,
                            ffn_pre_exp_norm,
                            ffn_gate_inp,
                            exp_probs_b,
                            ffn_latent_down,
                            ffn_latent_up,
                            ffn_routed_norm,
                            ffn_up_exps,
                            ffn_down_exps,
                            ffn_up_shexp,
                            ffn_down_shexp,
                        } => {
                            let fe = cfg.expert_feed_forward_length[il];
                            load_latent_moe_weights(
                                m,
                                cfg,
                                il,
                                fe,
                                ffn_norm,
                                ffn_pre_exp_norm.as_ref(),
                                ffn_gate_inp,
                                exp_probs_b,
                                ffn_latent_down,
                                ffn_latent_up,
                                ffn_routed_norm,
                                ffn_up_exps,
                                ffn_down_exps,
                                ffn_up_shexp,
                                ffn_down_shexp,
                                arena.as_mut(),
                                pool,
                            )?
                        }
                        _ => {
                            return Err(format!("MTP block {il} must use LatentMoE FFN"));
                        }
                    };
                    mtp = Some(MtpCpuWeights {
                        layer_idx: il,
                        nextn_eh_proj: read_raw_matrix(m, nextn_eh_proj, 2 * d, d)?,
                        nextn_enorm: read_tensor_f32_vec(m, nextn_enorm, d)?,
                        nextn_hnorm: read_tensor_f32_vec(m, nextn_hnorm, d)?,
                        nextn_shared_head_norm: read_tensor_f32_vec(
                            m,
                            nextn_shared_head_norm,
                            d,
                        )?,
                        attn_norm,
                        mixer,
                        moe,
                    });
                }
            }
        }

        let n_layers = layers.len();
        Ok(Self {
            cfg: cfg.clone(),
            tensor_map: tmap.clone(),
            token_embd,
            output,
            output_norm,
            hc_head_read,
            layers,
            mtp,
            arena,
            lora_layers: vec![LayerCpuLora::default(); n_layers],
            lora_hash: 0,
            lora_pair_count: 0,
        })
    }

    pub fn attach_lora(&mut self, adapter: &LoraAdapter) -> Result<usize, String> {
        if let Some(arch) = adapter.architecture() {
            if !arch.eq_ignore_ascii_case("nemochonk") {
                return Err(format!(
                    "NemoChonkCpuModel::attach_lora architecture mismatch: expected 'nemochonk', got '{arch}'"
                ));
            }
        }
        let mut next_layers = vec![LayerCpuLora::default(); self.layers.len()];
        let mut attached = 0usize;
        for (base_name, spec) in adapter.pairs() {
            if spec.is_3d_experts {
                return Err(format!(
                    "NemoChonkCpuModel::attach_lora unsupported 3D expert LoRA tensor '{base_name}'"
                ));
            }
            if spec.rank == 0 || spec.rank > NC_LORA_MAX_RANK {
                return Err(format!(
                    "NemoChonkCpuModel::attach_lora '{base_name}' rank {} exceeds max {NC_LORA_MAX_RANK}",
                    spec.rank
                ));
            }
            let Some((il, target)) = parse_nemochonk_lora_target(base_name) else {
                return Err(format!(
                    "NemoChonkCpuModel::attach_lora unsupported tensor target '{base_name}'"
                ));
            };
            let Some(layer) = self.layers.get(il) else {
                return Err(format!(
                    "NemoChonkCpuModel::attach_lora layer {il} out of range 0..{}",
                    self.layers.len()
                ));
            };
            let (exp_in, exp_out) = match target {
                NemoChonkLoraTarget::AttnOutput => match &layer.mixer {
                    CpuMixerWeights::Gdp(w) => (w.attn_output.cols, w.attn_output.rows),
                    CpuMixerWeights::MqaDsa(w) => (w.attn_output.cols, w.attn_output.rows),
                },
                NemoChonkLoraTarget::FfnDownShexp => match &layer.ffn {
                    CpuFfnWeights::LatentMoE(m) => (m.ffn_down_shexp.cols, m.ffn_down_shexp.rows),
                    _ => {
                        return Err(format!(
                            "NemoChonkCpuModel::attach_lora '{base_name}' targets non-MoE layer {il}"
                        ));
                    }
                },
                NemoChonkLoraTarget::FfnLatentUp => match &layer.ffn {
                    CpuFfnWeights::LatentMoE(m) => (m.ffn_latent_up.cols, m.ffn_latent_up.rows),
                    _ => {
                        return Err(format!(
                            "NemoChonkCpuModel::attach_lora '{base_name}' targets non-MoE layer {il}"
                        ));
                    }
                },
            };
            if spec.in_dim != exp_in || spec.out_dim != exp_out {
                return Err(format!(
                    "NemoChonkCpuModel::attach_lora '{base_name}' dim mismatch: got [{}, {}], expected [{exp_in}, {exp_out}]",
                    spec.in_dim, spec.out_dim
                ));
            }
            let (a, b_t) = adapter.load_pair_f32(base_name)?;
            let pair = CpuLoraPair::new(spec.rank, spec.in_dim, spec.out_dim, a, b_t)?;
            match target {
                NemoChonkLoraTarget::AttnOutput => next_layers[il].attn_output = Some(pair),
                NemoChonkLoraTarget::FfnDownShexp => next_layers[il].ffn_down_shexp = Some(pair),
                NemoChonkLoraTarget::FfnLatentUp => next_layers[il].ffn_latent_up = Some(pair),
            }
            attached = attached.saturating_add(1);
        }
        if attached == 0 {
            return Err("NemoChonkCpuModel::attach_lora matched 0 pairs".to_string());
        }
        self.lora_layers = next_layers;
        self.lora_hash = adapter.adapter_hash_u64();
        self.lora_pair_count = attached;
        Ok(attached)
    }

    pub fn clear_lora(&mut self) {
        self.lora_layers = vec![LayerCpuLora::default(); self.layers.len()];
        self.lora_hash = 0;
        self.lora_pair_count = 0;
    }
}

pub fn wide_residual_read(
    streams: &[f32],
    wide_streams: usize,
    n_embd: usize,
    read_w: &[f32],
    norm_w: &[f32],
    rms_eps: f32,
    tmp: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if streams.len() != wide_streams * n_embd
        || read_w.len() != wide_streams
        || norm_w.len() != n_embd
        || tmp.len() != n_embd
        || out.len() != n_embd
    {
        return Err("wide_residual_read dimension mismatch".to_string());
    }
    for d in 0..n_embd {
        let mut acc = 0.0f64;
        for s in 0..wide_streams {
            acc += (read_w[s] as f64) * (streams[s * n_embd + d] as f64);
        }
        tmp[d] = acc as f32;
    }
    rmsnorm_f32(tmp, norm_w, rms_eps, out)
}

pub fn wide_residual_write(
    streams: &mut [f32],
    scratch: &mut [f32],
    wide_streams: usize,
    n_embd: usize,
    mix: &[f32],
    write_w: &[f32],
    u: &[f32],
) -> Result<(), String> {
    if streams.len() != wide_streams * n_embd
        || scratch.len() != wide_streams * n_embd
        || mix.len() != wide_streams * wide_streams
        || write_w.len() != wide_streams
        || u.len() != n_embd
    {
        return Err("wide_residual_write dimension mismatch".to_string());
    }
    for s in 0..wide_streams {
        let ws = write_w[s] as f64;
        let dst = &mut scratch[s * n_embd..(s + 1) * n_embd];
        for d in 0..n_embd {
            let mut acc = ws * (u[d] as f64);
            for k in 0..wide_streams {
                acc += (mix[s * wide_streams + k] as f64) * (streams[k * n_embd + d] as f64);
            }
            dst[d] = acc as f32;
        }
    }
    streams.copy_from_slice(scratch);
    Ok(())
}

pub fn gdp_step_cpu(
    cfg: &NemoChonkConfig,
    w: &GdpCpuWeights,
    st: &mut GdpLayerState,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    gdp_step_cpu_with_lora(cfg, w, st, x, out, None, 0.0)
}

pub fn gdp_step_cpu_with_lora(
    cfg: &NemoChonkConfig,
    w: &GdpCpuWeights,
    st: &mut GdpLayerState,
    x: &[f32],
    out: &mut [f32],
    attn_output_lora: Option<&CpuLoraPair>,
    lora_scale: f32,
) -> Result<(), String> {
    let d = cfg.n_embd;
    if x.len() != d || out.len() != d {
        return Err(format!(
            "gdp_step_cpu dim mismatch: x={} out={} expected {d}",
            x.len(),
            out.len()
        ));
    }
    let h_cnt = cfg.ssm_group_count;
    let dk = cfg.ssm_state_size;
    let dv = cfg.gdp_v_head_dim();
    let r_cnt = cfg.ssm_num_householder;
    let d_conv = cfg.ssm_conv_kernel;
    let hist_len = d_conv - 1;
    let q_dim = cfg.gdp_q_dim();
    let k_dim = cfg.gdp_k_dim();
    let v_dim = cfg.gdp_v_dim();
    let ch = q_dim + k_dim + v_dim;
    let inner = h_cnt * dv;

    let mut qkv = vec![0.0f32; ch];
    w.attn_q.matvec(x, &mut qkv[0..q_dim])?;
    w.attn_k.matvec(x, &mut qkv[q_dim..q_dim + k_dim])?;
    w.attn_v.matvec(x, &mut qkv[q_dim + k_dim..ch])?;

    let mut mixed = vec![0.0f32; ch];
    for c in 0..ch {
        let mut acc = 0.0f64;
        for j in 0..hist_len {
            acc += (w.ssm_conv1d[c * d_conv + j] as f64) * (st.conv_state[j * ch + c] as f64);
        }
        acc += (w.ssm_conv1d[c * d_conv + hist_len] as f64) * (qkv[c] as f64);
        mixed[c] = silu_f32(acc as f32);
    }
    if hist_len > 1 {
        st.conv_state.copy_within(ch..hist_len * ch, 0);
    }
    st.conv_state[(hist_len - 1) * ch..hist_len * ch].copy_from_slice(&qkv);

    for h in 0..h_cnt {
        l2_norm_inplace_f32(&mut mixed[h * dk..(h + 1) * dk], NEMOCHONK_DEFAULT_L2_EPS);
    }
    for p in 0..r_cnt {
        for h in 0..h_cnt {
            let off = q_dim + (p * h_cnt + h) * dk;
            l2_norm_inplace_f32(&mut mixed[off..off + dk], NEMOCHONK_DEFAULT_L2_EPS);
        }
    }

    let mut beta_raw = vec![0.0f32; r_cnt * h_cnt];
    w.ssm_beta.matvec(x, &mut beta_raw)?;
    let mut beta = vec![0.0f32; r_cnt * h_cnt];
    for i in 0..beta_raw.len() {
        beta[i] = sigmoid_f32(beta_raw[i]);
    }

    let mut alpha_raw = vec![0.0f32; h_cnt];
    w.ssm_alpha.matvec(x, &mut alpha_raw)?;
    let mut decay = vec![0.0f32; h_cnt];
    for h in 0..h_cnt {
        let sp = softplus_f32(alpha_raw[h] + w.ssm_dt_bias[h]);
        let mut g = sp * w.ssm_a[h];
        if cfg.ssm_decay_min < 0.0 {
            g = g.clamp(cfg.ssm_decay_min, 0.0);
        }
        decay[h] = g.exp();
    }

    let q_scale = 1.0f32 / (dk as f32).sqrt();
    let mut o_flat = vec![0.0f32; inner];
    for h in 0..h_cnt {
        let s_h = st
            .head_state_mut(h)
            .ok_or_else(|| format!("GDP head {h} out of bounds"))?;
        let dec = decay[h];
        for v in s_h.iter_mut() {
            *v *= dec;
        }
        for p in 0..r_cnt {
            let k_off = q_dim + (p * h_cnt + h) * dk;
            let v_off = q_dim + k_dim + (p * h_cnt + h) * dv;
            let k_ph = &mixed[k_off..k_off + dk];
            let v_ph = &mixed[v_off..v_off + dv];
            let b_ph = beta[p * h_cnt + h];
            for j in 0..dv {
                let row = &mut s_h[j * dk..(j + 1) * dk];
                let v_hat = dot_f32(row, k_ph);
                let delta = (v_ph[j] - v_hat) * b_ph;
                axpy_f32(row, k_ph, delta);
            }
        }
        let q_h = &mixed[h * dk..(h + 1) * dk];
        for j in 0..dv {
            let row = &s_h[j * dk..(j + 1) * dk];
            o_flat[h * dv + j] = q_scale * dot_f32(row, q_h);
        }
    }

    let mut gate_raw = vec![0.0f32; inner];
    w.attn_gate.matvec(x, &mut gate_raw)?;
    for i in 0..inner {
        o_flat[i] *= silu_f32(gate_raw[i]);
    }
    for h in 0..h_cnt {
        rmsnorm_no_weight_inplace_f32(&mut o_flat[h * dv..(h + 1) * dv], cfg.rms_eps);
    }
    for i in 0..inner {
        o_flat[i] *= w.ssm_norm[i];
    }

    w.attn_output.matvec(&o_flat, out)?;
    if lora_scale != 0.0 {
        if let Some(lp) = attn_output_lora {
            lp.apply_add(&o_flat, out, lora_scale)?;
        }
    }
    Ok(())
}

pub fn mqa_dsa_step_cpu(
    cfg: &NemoChonkConfig,
    w: &MqaDsaCpuWeights,
    cache: &mut MqaDsaLayerCache,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    mqa_dsa_step_cpu_with_lora(cfg, w, cache, x, out, None, 0.0)
}

pub fn mqa_dsa_step_cpu_with_lora(
    cfg: &NemoChonkConfig,
    w: &MqaDsaCpuWeights,
    cache: &mut MqaDsaLayerCache,
    x: &[f32],
    out: &mut [f32],
    attn_output_lora: Option<&CpuLoraPair>,
    lora_scale: f32,
) -> Result<(), String> {
    let d = cfg.n_embd;
    if x.len() != d || out.len() != d {
        return Err(format!(
            "mqa_dsa_step_cpu dim mismatch: x={} out={} expected {d}",
            x.len(),
            out.len()
        ));
    }
    let nh = cfg.n_head;
    let n_kv_heads = cache.n_kv_heads;
    let hd = cfg.head_dim;
    let vhd = cfg.value_head_dim;
    let ih = cfg.indexer_n_head;
    let id = cfg.indexer_head_dim;
    let top_k = cfg.indexer_top_k;

    let mut q = vec![0.0f32; nh * hd];
    let mut k = vec![0.0f32; n_kv_heads * hd];
    let mut v = vec![0.0f32; n_kv_heads * vhd];
    w.attn_q.matvec(x, &mut q)?;
    w.attn_k.matvec(x, &mut k)?;
    w.attn_v.matvec(x, &mut v)?;

    let mut k_idx_raw = vec![0.0f32; id];
    let mut k_idx = vec![0.0f32; id];
    w.idx_attn_k.matvec(x, &mut k_idx_raw)?;
    layernorm_f32(
        &k_idx_raw,
        &w.idx_k_norm_w,
        &w.idx_k_norm_b,
        cfg.ln_eps,
        &mut k_idx,
    )?;

    let _pos = cache.append_token(&k, &v, &k_idx)?;
    let n_kv_toks = cache.seq_len;

    let selected: Vec<usize> = if n_kv_toks <= top_k {
        (0..n_kv_toks).collect()
    } else {
        let mut x_ln = vec![0.0f32; d];
        layernorm_f32(x, &w.idx_q_norm_w, &w.idx_q_norm_b, cfg.ln_eps, &mut x_ln)?;
        let mut q_idx = vec![0.0f32; ih * id];
        w.idx_attn_q_b.matvec(&x_ln, &mut q_idx)?;
        let mut w_idx = vec![0.0f32; ih];
        w.idx_proj.matvec(x, &mut w_idx)?;
        let w_scale = 1.0f64 / ((id * ih) as f64).sqrt();
        for v_w in &mut w_idx {
            *v_w = ((*v_w as f64) * w_scale) as f32;
        }
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(n_kv_toks);
        for ik in 0..n_kv_toks {
            let k_ik = &cache.idx_k_cache[ik * id..(ik + 1) * id];
            let mut sc = 0.0f64;
            for h in 0..ih {
                let q_h = &q_idx[h * id..(h + 1) * id];
                let d_val = dot_f32(q_h, k_ik) as f64;
                if d_val > 0.0 {
                    sc += d_val * (w_idx[h] as f64);
                }
            }
            scored.push((ik, sc));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        let mut sel: Vec<usize> = scored.into_iter().map(|(ik, _)| ik).collect();
        sel.sort_unstable();
        sel
    };

    let scale = 1.0f64 / (hd as f64).sqrt();
    let gqa_ratio = nh / n_kv_heads;
    let k_stride = cache.k_stride();
    let v_stride = cache.v_stride();
    let mut ctx = vec![0.0f32; nh * vhd];
    let mut logits = vec![0.0f64; selected.len()];

    for h in 0..nh {
        let q_h = &q[h * hd..(h + 1) * hd];
        let kvh = h / gqa_ratio;
        let mut max_l = f64::NEG_INFINITY;
        for (idx, &ik) in selected.iter().enumerate() {
            let k_off = ik * k_stride + kvh * hd;
            let k_vec = &cache.k_cache[k_off..k_off + hd];
            let l = (dot_f32(q_h, k_vec) as f64) * scale;
            logits[idx] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_e = 0.0f64;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_e += *l;
        }
        let inv = if sum_e > 0.0 { 1.0f64 / sum_e } else { 0.0 };
        let ctx_h = &mut ctx[h * vhd..(h + 1) * vhd];
        for (idx, &ik) in selected.iter().enumerate() {
            let p = (logits[idx] * inv) as f32;
            let v_off = ik * v_stride + kvh * vhd;
            let v_vec = &cache.v_cache[v_off..v_off + vhd];
            axpy_f32(ctx_h, v_vec, p);
        }
    }

    w.attn_output.matvec(&ctx, out)?;
    if lora_scale != 0.0 {
        if let Some(lp) = attn_output_lora {
            lp.apply_add(&ctx, out, lora_scale)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct CpuEngramStepInput<'a> {
    pub adapter: &'a NemoSandAdapterWeights,
    pub engram_row: &'a [f32],
    pub stream_mask: &'a [f32],
    pub keep: f32,
    pub alpha: f32,
    pub tau: f32,
    pub smooth_temp: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CpuForwardAdapters<'a> {
    pub lora_scale: f32,
    pub engram: Option<CpuEngramStepInput<'a>>,
    pub router_steer: Option<&'a RouterSteerBias>,
    pub router_steer_strength: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn route_nemochonk_topk_steered(
    logits: &[f32],
    bias: &[f32],
    bias_space: RouterBiasSpace,
    steer_bias: Option<&[f32]>,
    steer_strength: f32,
    steer_space: RouterSteerSpace,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    out: &mut [(usize, f32)],
) -> Result<(), String> {
    let ss = validate_steer_strength(steer_strength)?;
    let Some(srow) = steer_bias.filter(|_| ss != 0.0) else {
        return route_nemochonk_topk(
            logits,
            bias,
            bias_space,
            top_k,
            norm_topk_prob,
            routed_scaling_factor,
            out,
        );
    };
    let n = logits.len();
    if n == 0 || top_k == 0 || top_k > n {
        return Err(format!(
            "invalid NemoChonk router dims: n_expert={n} top_k={top_k}"
        ));
    }
    if bias.len() != n || srow.len() != n {
        return Err(format!(
            "NemoChonk steered router len mismatch: bias={} steer={} n_expert={n}",
            bias.len(),
            srow.len()
        ));
    }
    if out.len() != top_k {
        return Err(format!(
            "NemoChonk router out len {} != top_k {top_k}",
            out.len()
        ));
    }
    if !routed_scaling_factor.is_finite() {
        return Err(format!(
            "NemoChonk router non-finite routed_scaling_factor {routed_scaling_factor}"
        ));
    }
    let mut best: Vec<(usize, f64, f64)> = vec![(0usize, f64::NEG_INFINITY, 0.0f64); top_k];
    let mut filled = 0usize;
    for e in 0..n {
        let delta = ss * srow[e];
        let (prob, sel) = match steer_space {
            RouterSteerSpace::Selection => {
                let l = logits[e];
                let p = sigmoid_f32(l) as f64;
                let base_sel = match bias_space {
                    RouterBiasSpace::Score => p + (bias[e] as f64),
                    RouterBiasSpace::Logit => (l as f64) + (bias[e] as f64),
                };
                (p, base_sel + (delta as f64))
            }
            RouterSteerSpace::Logit => {
                let l = logits[e] + delta;
                let p = sigmoid_f32(l) as f64;
                let sel = match bias_space {
                    RouterBiasSpace::Score => p + (bias[e] as f64),
                    RouterBiasSpace::Logit => (l as f64) + (bias[e] as f64),
                };
                (p, sel)
            }
        };
        let is_better = |a_sel: f64, a_id: usize, b_sel: f64, b_id: usize| -> bool {
            match a_sel.total_cmp(&b_sel) {
                core::cmp::Ordering::Greater => true,
                core::cmp::Ordering::Less => false,
                core::cmp::Ordering::Equal => a_id < b_id,
            }
        };
        if filled < top_k {
            let mut pos = filled;
            while pos > 0 && is_better(sel, e, best[pos - 1].1, best[pos - 1].0) {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (e, sel, prob);
            filled += 1;
        } else if is_better(sel, e, best[top_k - 1].1, best[top_k - 1].0) {
            let mut pos = top_k - 1;
            while pos > 0 && is_better(sel, e, best[pos - 1].1, best[pos - 1].0) {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (e, sel, prob);
        }
    }
    let scale = if norm_topk_prob {
        let mut sum_w = 0.0f64;
        for item in best.iter() {
            sum_w += item.2;
        }
        let denom = sum_w.max(NEMOCHONK_ROUTER_NORM_EPS as f64);
        (routed_scaling_factor as f64) / denom
    } else {
        routed_scaling_factor as f64
    };
    for (i, item) in best.iter().enumerate() {
        out[i] = (item.0, (item.2 * scale) as f32);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_latent_moe_cpu(
    cfg: &NemoChonkConfig,
    moe: &LatentMoeCpuWeights,
    arena: Option<&NemochonkCpuArena>,
    x_post_mixer: &[f32],
    routed_input: &[f32],
    precision: CpuMoePrecision,
    pool: Option<&PinnedWorkerPool>,
    moe_scratch: &mut Option<CpuMoeScratch>,
    lora_latent_up: Option<&CpuLoraPair>,
    lora_down_shexp: Option<&CpuLoraPair>,
    lora_scale: f32,
    router_steer: Option<&RouterSteerBias>,
    router_steer_strength: f32,
    out: &mut [f32],
) -> Result<NemoChonkMoeLayerTrace, String> {
    let d = cfg.n_embd;
    let dl = cfg.moe_latent_size;
    let fe = moe.expert_ff;
    let top_k = cfg.n_expert_used;

    let mut router_logits = vec![0.0f32; cfg.n_expert];
    moe.ffn_gate_inp.matvec(routed_input, &mut router_logits)?;
    let mut topk = vec![(0usize, 0.0f32); top_k];
    let (steer_row, steer_space) = match router_steer {
        Some(rs) if router_steer_strength != 0.0 => (rs.layer_bias(moe.layer_idx), rs.space),
        _ => (None, RouterSteerSpace::Selection),
    };
    route_nemochonk_topk_steered(
        &router_logits,
        &moe.exp_probs_b,
        cfg.router_bias_space,
        steer_row,
        router_steer_strength,
        steer_space,
        top_k,
        cfg.norm_topk_prob,
        cfg.routed_scaling_factor,
        &mut topk,
    )?;

    let mut z = vec![0.0f32; dl];
    moe.ffn_latent_down.matvec(routed_input, &mut z)?;

    let mut y_lat = vec![0.0f32; dl];
    let wdown_stats = match &moe.routed_storage {
        RoutedExpertsStorage::ArenaMxfp4 => {
            let arena_ref = arena.ok_or_else(|| {
                format!(
                    "missing NemochonkCpuArena for MXFP4 layer {}",
                    moe.layer_idx
                )
            })?;
            let dispatcher = NemochonkCpuMoeDispatcher::new(precision, cfg.relu2_tanh_clamp);
            let scratch = match moe_scratch {
                Some(sc) if sc.latent_dim == dl && sc.inter_dim == fe => sc,
                slot => {
                    *slot = Some(CpuMoeScratch::new(dl, fe, top_k)?);
                    match slot.as_mut() {
                        Some(sc) => sc,
                        None => return Err("failed to initialize CpuMoeScratch".to_string()),
                    }
                }
            };
            let disp_stats = dispatcher.dispatch_m1(
                arena_ref,
                moe.layer_idx,
                &z,
                &topk,
                &mut y_lat,
                false,
                scratch,
                pool,
            )?;
            disp_stats.wdown_stats
        }
        RoutedExpertsStorage::RawFallback {
            ty_up,
            ty_down,
            up_expert_bytes,
            down_expert_bytes,
            up_raw,
            down_raw,
        } => {
            let mut inter = vec![0.0f32; fe];
            let mut exp_out = vec![0.0f32; dl];
            let mut stats = SparseWDownStats::default();
            for &(eid, weight) in &topk {
                let up_sl = &up_raw[eid * up_expert_bytes..(eid + 1) * up_expert_bytes];
                let dn_sl = &down_raw[eid * down_expert_bytes..(eid + 1) * down_expert_bytes];
                matvec_row_major_any(*ty_up, up_sl, fe, dl, &z, &mut inter)?;
                let active = relu2_tanh_clamp_inplace(&mut inter, cfg.relu2_tanh_clamp);
                matvec_row_major_any(*ty_down, dn_sl, dl, fe, &inter, &mut exp_out)?;
                axpy_f32(&mut y_lat, &exp_out, weight);
                stats.total_cols += fe;
                stats.active_cols += active;
                stats.skipped_cols += fe - active;
                stats.bytes_read += *down_expert_bytes;
                stats.dense_bytes += *down_expert_bytes;
            }
            stats
        }
    };

    let mut y_lat_norm = vec![0.0f32; dl];
    rmsnorm_f32(&y_lat, &moe.ffn_routed_norm, cfg.rms_eps, &mut y_lat_norm)?;
    let mut y_routed = vec![0.0f32; d];
    moe.ffn_latent_up.matvec(&y_lat_norm, &mut y_routed)?;
    if lora_scale != 0.0 {
        if let Some(lp) = lora_latent_up {
            lp.apply_add(&y_lat_norm, &mut y_routed, lora_scale)?;
        }
    }

    let mut sh_inter = vec![0.0f32; fe];
    moe.ffn_up_shexp.matvec(x_post_mixer, &mut sh_inter)?;
    let _sh_active = relu2_tanh_clamp_inplace(&mut sh_inter, cfg.relu2_tanh_clamp);
    let mut y_sh = vec![0.0f32; d];
    moe.ffn_down_shexp.matvec(&sh_inter, &mut y_sh)?;
    if lora_scale != 0.0 {
        if let Some(lp) = lora_down_shexp {
            lp.apply_add(&sh_inter, &mut y_sh, lora_scale)?;
        }
    }

    for i in 0..d {
        out[i] = y_sh[i] + y_routed[i];
    }

    Ok(NemoChonkMoeLayerTrace {
        layer: moe.layer_idx,
        topk,
        wdown_stats,
    })
}

pub fn forward_token_cpu(
    model: &NemoChonkCpuModel,
    state: &mut NemoChonkState,
    token_id: u32,
) -> Result<NemoChonkForwardOutput, String> {
    forward_token_cpu_with_opts(model, state, token_id, CpuMoePrecision::ExactF32, None)
}

pub fn forward_token_cpu_with_opts(
    model: &NemoChonkCpuModel,
    state: &mut NemoChonkState,
    token_id: u32,
    precision: CpuMoePrecision,
    pool: Option<&PinnedWorkerPool>,
) -> Result<NemoChonkForwardOutput, String> {
    forward_token_cpu_with_lora(model, state, token_id, precision, pool, 0.0)
}

pub fn forward_token_cpu_with_lora(
    model: &NemoChonkCpuModel,
    state: &mut NemoChonkState,
    token_id: u32,
    precision: CpuMoePrecision,
    pool: Option<&PinnedWorkerPool>,
    lora_scale: f32,
) -> Result<NemoChonkForwardOutput, String> {
    forward_token_cpu_with_adapters(
        model,
        state,
        token_id,
        precision,
        pool,
        CpuForwardAdapters {
            lora_scale,
            ..CpuForwardAdapters::default()
        },
    )
}

pub fn forward_token_cpu_with_adapters(
    model: &NemoChonkCpuModel,
    state: &mut NemoChonkState,
    token_id: u32,
    precision: CpuMoePrecision,
    pool: Option<&PinnedWorkerPool>,
    adapters: CpuForwardAdapters<'_>,
) -> Result<NemoChonkForwardOutput, String> {
    let lora_scale = adapters.lora_scale;
    if !lora_scale.is_finite() {
        return Err(format!("forward_token_cpu_with_lora non-finite scale {lora_scale}"));
    }
    let steer_strength = validate_steer_strength(adapters.router_steer_strength)?;
    let cfg = &model.cfg;
    if let Some(rs) = adapters.router_steer {
        if rs.n_experts != cfg.n_expert {
            return Err(format!(
                "forward_token_cpu_with_adapters router_steer n_experts {} != model n_expert {}",
                rs.n_experts, cfg.n_expert
            ));
        }
    }
    if let Some(eng) = adapters.engram {
        validate_engram_alpha(eng.alpha)?;
        validate_engram_tau(eng.tau)?;
        if !eng.smooth_temp.is_finite() || !(0.0..=1.0).contains(&eng.smooth_temp) {
            return Err(format!(
                "forward_token_cpu_with_adapters invalid engram smooth_temp {}",
                eng.smooth_temp
            ));
        }
        if !eng.keep.is_finite() {
            return Err(format!(
                "forward_token_cpu_with_adapters non-finite engram keep {}",
                eng.keep
            ));
        }
        if eng.adapter.hidden_dim != cfg.n_embd || eng.adapter.n_streams != cfg.wide_stream_count {
            return Err(format!(
                "forward_token_cpu_with_adapters engram adapter dims ({}, {}) != model ({}, {})",
                eng.adapter.hidden_dim, eng.adapter.n_streams, cfg.n_embd, cfg.wide_stream_count
            ));
        }
    }
    let tok = token_id as usize;
    if tok >= cfg.vocab_size {
        return Err(format!(
            "forward_token_cpu token_id {tok} >= vocab_size {}",
            cfg.vocab_size
        ));
    }
    if state.seq_len >= state.max_context {
        return Err(format!(
            "forward_token_cpu seq_len {} >= max_context {}",
            state.seq_len, state.max_context
        ));
    }
    if state.n_embd != cfg.n_embd || state.wide_stream_count != cfg.wide_stream_count {
        return Err("forward_token_cpu state config mismatch".to_string());
    }

    let d = cfg.n_embd;
    let s_cnt = cfg.wide_stream_count;
    let mut embed = vec![0.0f32; d];
    model.token_embd.dequant_row(tok, &mut embed)?;
    state.init_wide_streams_from_embed(&embed)?;

    let mut tmp = vec![0.0f32; d];
    let mut cur = vec![0.0f32; d];
    let mut shortcut = vec![0.0f32; d];
    let mut mixer_out = vec![0.0f32; d];
    let mut ffn_out = vec![0.0f32; d];
    let mut moe_traces = Vec::with_capacity(cfg.n_trunk_moe_layers());
    let mut total_wdown_stats = SparseWDownStats::default();
    let mut moe_scratch: Option<CpuMoeScratch> = None;

    for layer in &model.layers {
        let il = layer.layer_idx;
        if il == 1 {
            if let Some(eng) = adapters.engram {
                if eng.alpha != 0.0 && eng.keep != 0.0 {
                    eng.adapter.eval_layer1_cpu_f32(
                        &mut state.wide_streams,
                        eng.engram_row,
                        eng.stream_mask,
                        eng.keep,
                        eng.alpha,
                        cfg.rms_eps,
                        eng.tau,
                        eng.smooth_temp,
                    )?;
                }
            }
        }
        wide_residual_read(
            &state.wide_streams,
            s_cnt,
            d,
            &layer.hc_attn_read,
            &layer.attn_norm,
            cfg.rms_eps,
            &mut tmp,
            &mut cur,
        )?;

        let mut has_shortcut = false;
        if let (Some(hc_moe_r), CpuFfnWeights::LatentMoE(moe)) = (&layer.hc_moe_read, &layer.ffn) {
            if let Some(pre_norm) = &moe.ffn_pre_exp_norm {
                wide_residual_read(
                    &state.wide_streams,
                    s_cnt,
                    d,
                    hc_moe_r,
                    pre_norm,
                    cfg.rms_eps,
                    &mut tmp,
                    &mut shortcut,
                )?;
                has_shortcut = true;
            }
        }

        let layer_lora = model.lora_layers.get(il);
        let attn_lora = layer_lora.and_then(|l| l.attn_output.as_ref());
        match &layer.mixer {
            CpuMixerWeights::Gdp(gdp_w) => {
                let gdp_st = state
                    .gdp_state_for_layer_mut(il)
                    .ok_or_else(|| format!("missing GDP state slot for layer {il}"))?;
                gdp_step_cpu_with_lora(cfg, gdp_w, gdp_st, &cur, &mut mixer_out, attn_lora, lora_scale)?;
            }
            CpuMixerWeights::MqaDsa(mqa_w) => {
                let cache = state
                    .mqa_cache_for_layer_mut(il)
                    .ok_or_else(|| format!("missing MQA cache slot for layer {il}"))?;
                mqa_dsa_step_cpu_with_lora(cfg, mqa_w, cache, &cur, &mut mixer_out, attn_lora, lora_scale)?;
            }
        }

        wide_residual_write(
            &mut state.wide_streams,
            &mut state.wide_streams_scratch,
            s_cnt,
            d,
            &layer.hc_attn_mix,
            &layer.hc_attn_write,
            &mixer_out,
        )?;

        match &layer.ffn {
            CpuFfnWeights::None => {}
            CpuFfnWeights::Dense {
                inter_dim,
                ffn_norm,
                ffn_up,
                ffn_down,
            } => {
                let wf = layer
                    .hc_ffn
                    .as_ref()
                    .ok_or_else(|| format!("missing hc_ffn weights on dense layer {il}"))?;
                wide_residual_read(
                    &state.wide_streams,
                    s_cnt,
                    d,
                    &wf.hc_ffn_read,
                    ffn_norm,
                    cfg.rms_eps,
                    &mut tmp,
                    &mut cur,
                )?;
                let mut inter = vec![0.0f32; *inter_dim];
                ffn_up.matvec(&cur, &mut inter)?;
                let _active = relu2_tanh_clamp_inplace(&mut inter, cfg.relu2_tanh_clamp);
                ffn_down.matvec(&inter, &mut ffn_out)?;
                wide_residual_write(
                    &mut state.wide_streams,
                    &mut state.wide_streams_scratch,
                    s_cnt,
                    d,
                    &wf.hc_ffn_mix,
                    &wf.hc_ffn_write,
                    &ffn_out,
                )?;
            }
            CpuFfnWeights::LatentMoE(moe) => {
                let wf = layer
                    .hc_ffn
                    .as_ref()
                    .ok_or_else(|| format!("missing hc_ffn weights on MoE layer {il}"))?;
                wide_residual_read(
                    &state.wide_streams,
                    s_cnt,
                    d,
                    &wf.hc_ffn_read,
                    &moe.ffn_norm,
                    cfg.rms_eps,
                    &mut tmp,
                    &mut cur,
                )?;
                let routed_in = if has_shortcut { &shortcut } else { &cur };
                let trace = eval_latent_moe_cpu(
                    cfg,
                    moe,
                    model.arena.as_ref(),
                    &cur,
                    routed_in,
                    precision,
                    pool,
                    &mut moe_scratch,
                    layer_lora.and_then(|l| l.ffn_latent_up.as_ref()),
                    layer_lora.and_then(|l| l.ffn_down_shexp.as_ref()),
                    lora_scale,
                    adapters.router_steer,
                    steer_strength,
                    &mut ffn_out,
                )?;
                total_wdown_stats.total_cols += trace.wdown_stats.total_cols;
                total_wdown_stats.active_cols += trace.wdown_stats.active_cols;
                total_wdown_stats.skipped_cols += trace.wdown_stats.skipped_cols;
                total_wdown_stats.bytes_read += trace.wdown_stats.bytes_read;
                total_wdown_stats.dense_bytes += trace.wdown_stats.dense_bytes;
                moe_traces.push(trace);
                wide_residual_write(
                    &mut state.wide_streams,
                    &mut state.wide_streams_scratch,
                    s_cnt,
                    d,
                    &wf.hc_ffn_mix,
                    &wf.hc_ffn_write,
                    &ffn_out,
                )?;
            }
        }
    }

    let mut h_final = vec![0.0f32; d];
    wide_residual_read(
        &state.wide_streams,
        s_cnt,
        d,
        &model.hc_head_read,
        &model.output_norm,
        cfg.rms_eps,
        &mut tmp,
        &mut h_final,
    )?;

    let mut logits = vec![0.0f32; cfg.vocab_size];
    model.output.matvec(&h_final, &mut logits)?;
    state.seq_len += 1;

    Ok(NemoChonkForwardOutput {
        h_final,
        logits,
        moe_traces,
        total_wdown_stats,
    })
}

pub fn forward_mtp_step_cpu(
    model: &NemoChonkCpuModel,
    state: &mut NemoChonkState,
    token_id: u32,
    prev_h: &[f32],
) -> Result<NemoChonkMtpOutput, String> {
    forward_mtp_step_cpu_with_opts(
        model,
        state,
        token_id,
        prev_h,
        CpuMoePrecision::ExactF32,
        None,
    )
}

pub fn forward_mtp_step_cpu_with_opts(
    model: &NemoChonkCpuModel,
    state: &mut NemoChonkState,
    token_id: u32,
    prev_h: &[f32],
    precision: CpuMoePrecision,
    pool: Option<&PinnedWorkerPool>,
) -> Result<NemoChonkMtpOutput, String> {
    let cfg = &model.cfg;
    let d = cfg.n_embd;
    let tok = token_id as usize;
    if tok >= cfg.vocab_size {
        return Err(format!(
            "forward_mtp_step_cpu token_id {tok} >= vocab_size {}",
            cfg.vocab_size
        ));
    }
    if prev_h.len() != d {
        return Err(format!(
            "forward_mtp_step_cpu prev_h len {} != n_embd {d}",
            prev_h.len()
        ));
    }
    if state.mtp_seq_len >= state.max_context {
        return Err(format!(
            "forward_mtp_step_cpu mtp_seq_len {} >= max_context {}",
            state.mtp_seq_len, state.max_context
        ));
    }
    let mtp = model
        .mtp
        .as_ref()
        .ok_or_else(|| "model has no MTP blk.M weights".to_string())?;
    let mtp_cache = state
        .mtp_cache
        .as_mut()
        .ok_or_else(|| "state has no MTP MQA+DSA cache".to_string())?;

    let mut e_raw = vec![0.0f32; d];
    model.token_embd.dequant_row(tok, &mut e_raw)?;

    let mut eh = vec![0.0f32; 2 * d];
    rmsnorm_f32(&e_raw, &mtp.nextn_enorm, cfg.rms_eps, &mut eh[0..d])?;
    rmsnorm_f32(prev_h, &mtp.nextn_hnorm, cfg.rms_eps, &mut eh[d..2 * d])?;

    let mut x = vec![0.0f32; d];
    mtp.nextn_eh_proj.matvec(&eh, &mut x)?;

    let mut cur = vec![0.0f32; d];
    rmsnorm_f32(&x, &mtp.attn_norm, cfg.rms_eps, &mut cur)?;

    let mut attn_out = vec![0.0f32; d];
    mqa_dsa_step_cpu(cfg, &mtp.mixer, mtp_cache, &cur, &mut attn_out)?;
    state.mtp_seq_len = mtp_cache.seq_len;

    let mut res = vec![0.0f32; d];
    for i in 0..d {
        res[i] = x[i] + attn_out[i];
    }

    rmsnorm_f32(&res, &mtp.moe.ffn_norm, cfg.rms_eps, &mut cur)?;

    let mut routed_buf = vec![0.0f32; d];
    let routed_in: &[f32] = if let Some(pre_norm) = &mtp.moe.ffn_pre_exp_norm {
        rmsnorm_f32(&x, pre_norm, cfg.rms_eps, &mut routed_buf)?;
        &routed_buf
    } else {
        &cur
    };

    let mut moe_out = vec![0.0f32; d];
    let mut moe_scratch: Option<CpuMoeScratch> = None;
    let moe_trace = eval_latent_moe_cpu(
        cfg,
        &mtp.moe,
        model.arena.as_ref(),
        &cur,
        routed_in,
        precision,
        pool,
        &mut moe_scratch,
        None,
        None,
        0.0,
        None,
        0.0,
        &mut moe_out,
    )?;

    let mut cur2 = vec![0.0f32; d];
    for i in 0..d {
        cur2[i] = res[i] + moe_out[i];
    }

    let mut h_out = vec![0.0f32; d];
    rmsnorm_f32(&cur2, &mtp.nextn_shared_head_norm, cfg.rms_eps, &mut h_out)?;

    let mut logits = vec![0.0f32; cfg.vocab_size];
    model.output.matvec(&h_out, &mut logits)?;

    Ok(NemoChonkMtpOutput {
        h_out,
        logits,
        moe_trace,
    })
}

pub fn record_forward_output_into_profiler(
    out: &NemoChonkForwardOutput,
    profiler: &mut NemochonkExpertProfiler,
) -> Result<(), String> {
    for trace in &out.moe_traces {
        profiler.record_block_routing(trace.layer, &trace.topk)?;
    }
    Ok(())
}

pub fn record_mtp_output_into_profiler(
    out: &NemoChonkMtpOutput,
    profiler: &mut NemochonkExpertProfiler,
) -> Result<(), String> {
    profiler.record_block_routing(out.moe_trace.layer, &out.moe_trace.topk)
}
