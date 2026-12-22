mod draft;
mod ops;

use std::path::Path;
use std::time::Instant;
use ti_cuda::cublas::CublasHandle;
use ti_cuda::{CudaBuffer, CudaEvent, CudaFunction, CudaGraphExec, CudaModule, CudaPinnedBuffer, CudaStream, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};
use crate::cpu_iq::repack_r4::{madvise_willneed, R4IdlePauseGuard, DEFAULT_R4_MAX_MIB};
use crate::cpu_iq::Dsv41CpuPool;
use crate::kv::{DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};
use crate::ptx::{load_or_compile_dsv41_ptx, Dsv41CompactShortlistPtx};
use crate::quants::{bf16_to_f32, dequantize_row_q5_k, dequantize_row_q6_k, dequantize_row_q8_0};
use crate::runtime::Dsv41Runtime;
use super::config::{Dspark1017Config, DsparkRuntimeFlags, DSPARK_CAPTURE_MAX_M, DSPARK_HISTORY_RING_SLOTS, DSPARK_HYBRID_TARGET_R4_MAX_MIB, DSPARK_LOGIT_COMPACT_CAP, DSPARK_LOGIT_REDUCE_BLOCKS, DSPARK_MAIN_HIDDEN_DIM, DSPARK_NUM_LAYERS};
use super::weights::{f16_to_f32, prefault_slice_pages, repack_q8_0_to_soa_into_par, Dspark1017Model};
use super::scheduler::{argmax_f32_fast, select_top_k_logits, PrunedDraftVocab};
use super::q2k_kernels::BLOCK_Q8_1_BYTES;
use super::r4_cache::{DsparkPreloadAsyncR4, DsparkQ2KR4Cache};
use super::cpu_moe::DsparkCpuMoeScratch;

#[derive(Clone, Debug)]
pub struct DsparkDraftToken {
    pub token_id: i32,
    pub raw_conf: f32,
    pub q_dist: Vec<(i32, f32)>,
}

#[derive(Clone, Debug, Default)]
pub struct DsparkBlockOutput {
    pub tokens: Vec<DsparkDraftToken>,
    pub raw_confs: Vec<f32>,
    pub low_roi_step: bool,
    pub draft_elapsed_ms: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DsparkProfileAccum {
    pub emb_us: u64,
    pub pre_attn_us: u64,
    pub attn_us: u64,
    pub post_attn_router_us: u64,
    pub shexp_launch_us: u64,
    pub cpu_moe_us: u64,
    pub moe_h2d_post_us: u64,
    pub collapse_us: u64,
    pub head_markov0_us: u64,
    pub markov_rest_us: u64,
    pub k0_pmin: u64,
    pub k0_step0_roi: u64,
    pub k0_post_k: u64,
    pub k_hist: [u64; 6],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DsparkRunnerStats {
    pub inject_calls: u64,
    pub inject_tokens: u64,
    pub inject_us: u64,
    pub draft_calls: u64,
    pub draft_us: u64,
    pub draft_cpu_moe_us: u64,
    pub draft_unique_experts: u64,
    pub draft_markov_steps: u64,
    pub draft_early_stops: u64,
}

struct DsparkKernels {
    rms_norm_f32: CudaFunction,
    rope_dsv41: CudaFunction,
    hc_init: CudaFunction,
    hc_take0: CudaFunction,
    hc_pre: CudaFunction,
    hc_post_inplace: CudaFunction,
    hc_pre_rms_norm_q8_1: CudaFunction,
    rms_norm_q8_1: CudaFunction,
    rope_dsv41_to_q8_1: CudaFunction,
    hc_post_inplace_pre_rms_norm_q8_1: CudaFunction,
    gemv_f32_f32: CudaFunction,
    gemv_f32_f32_splitk_rmsnorm_mt: CudaFunction,
    reduce_splitk_rmsnorm_hc_mix_mt: CudaFunction,
    quantize_q8_1: CudaFunction,
    f32_to_f16: CudaFunction,
    gemv_q5_k_q8_1: CudaFunction,
    gemv_q5_k_q8_1_mt_2rows: CudaFunction,
    gemv_q5_k_q8_1_m1_2rows_sk4: CudaFunction,
    grouped_gemv_q5_k_q8_1: CudaFunction,
    grouped_gemv_q5_k_q8_1_mt_2rows: CudaFunction,
    gemv_q6_k_q8_1: CudaFunction,
    gemv_q6_k_q8_1_m1: CudaFunction,
    gemv_q6_k_q8_1_m1_splitk: CudaFunction,
    gemv_q6_k_q8_1_mt_2rows: CudaFunction,
    dequant_q6_k_f16: CudaFunction,
    grouped_gemv_q6_k_q8_1: CudaFunction,
    grouped_gemv_q6_k_q8_1_mt_2rows: CudaFunction,
    gemv_q8_0_q8_1: CudaFunction,
    gemv_q8_0_q8_1_splitk: CudaFunction,
    dequant_q8_0_soa_f16: CudaFunction,
    gemv_q8_0_soa_q8_1_mt: CudaFunction,
    gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,
    grouped_gemv_q8_0_soa_q8_1_mt: CudaFunction,
    grouped_gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,
    gemv_q8_0_soa_q8_1_m1_sk2: CudaFunction,
    gemv_q8_0_soa_q8_1_m1_2rows: CudaFunction,
    dequant_bf16_f16: CudaFunction,
    gemv_bf16_f32: CudaFunction,
    gemv_bf16_f32_vec: CudaFunction,
    gemv_bf16_f32_m1_add: CudaFunction,
    swiglu_clamp: CudaFunction,
    add_inplace: CudaFunction,
    moe_route_fast: CudaFunction,
    moe_route_warp: CudaFunction,
    kv_write_raw_f16: CudaFunction,
    dspark_attn_bidir_swa: CudaFunction,
    dspark_logits_max_f32: CudaFunction,
    dspark_logits_argmax_finalize: CudaFunction,
    dspark_logits_filter_cutoff: CudaFunction,
}

impl DsparkKernels {
    fn load(m: &CudaModule) -> Result<Self, String> {
        Ok(Self {
            rms_norm_f32: m.function("k_rms_norm_f32")?,
            rope_dsv41: m.function("k_rope_dsv41")?,
            hc_init: m.function("k_hc_init")?,
            hc_take0: m.function("k_hc_take0")?,
            hc_pre: m.function("k_hc_pre")?,
            hc_post_inplace: m.function("k_hc_post_inplace")?,
            hc_pre_rms_norm_q8_1: m.function("k_hc_pre_rms_norm_q8_1")?,
            rms_norm_q8_1: m.function("k_rms_norm_q8_1")?,
            rope_dsv41_to_q8_1: m.function("k_rope_dsv41_to_q8_1")?,
            hc_post_inplace_pre_rms_norm_q8_1: m.function("k_hc_post_inplace_pre_rms_norm_q8_1")?,
            gemv_f32_f32: m.function("k_gemv_f32_f32")?,
            gemv_f32_f32_splitk_rmsnorm_mt: m.function("k_gemv_f32_f32_splitk_rmsnorm_mt")?,
            reduce_splitk_rmsnorm_hc_mix_mt: m.function("k_reduce_splitk_rmsnorm_hc_mix_mt")?,
            quantize_q8_1: m.function("k_quantize_q8_1")?,
            f32_to_f16: m.function("k_f32_to_f16")?,
            gemv_q5_k_q8_1: m.function("k_gemv_q5_k_q8_1")?,
            gemv_q5_k_q8_1_mt_2rows: m.function("k_gemv_q5_k_q8_1_mt_2rows")?,
            gemv_q5_k_q8_1_m1_2rows_sk4: m.function("k_gemv_q5_k_q8_1_m1_2rows_sk4")?,
            grouped_gemv_q5_k_q8_1: m.function("k_grouped_gemv_q5_k_q8_1")?,
            grouped_gemv_q5_k_q8_1_mt_2rows: m.function("k_grouped_gemv_q5_k_q8_1_mt_2rows")?,
            gemv_q6_k_q8_1: m.function("k_gemv_q6_k_q8_1")?,
            gemv_q6_k_q8_1_m1: m.function("k_gemv_q6_k_q8_1_m1")?,
            gemv_q6_k_q8_1_m1_splitk: m.function("k_gemv_q6_k_q8_1_m1_splitk")?,
            gemv_q6_k_q8_1_mt_2rows: m.function("k_gemv_q6_k_q8_1_mt_2rows")?,
            dequant_q6_k_f16: m.function("k_dequant_q6_k_f16")?,
            grouped_gemv_q6_k_q8_1: m.function("k_grouped_gemv_q6_k_q8_1")?,
            grouped_gemv_q6_k_q8_1_mt_2rows: m.function("k_grouped_gemv_q6_k_q8_1_mt_2rows")?,
            gemv_q8_0_q8_1: m.function("k_gemv_q8_0_q8_1")?,
            gemv_q8_0_q8_1_splitk: m.function("k_gemv_q8_0_q8_1_splitk")?,
            dequant_q8_0_soa_f16: m.function("k_dequant_q8_0_soa_f16")?,
            gemv_q8_0_soa_q8_1_mt: m.function("k_gemv_q8_0_soa_q8_1_mt")?,
            gemv_q8_0_soa_q8_1_mt_2rows: m.function("k_gemv_q8_0_soa_q8_1_mt_2rows")?,
            grouped_gemv_q8_0_soa_q8_1_mt: m.function("k_grouped_gemv_q8_0_soa_q8_1_mt")?,
            grouped_gemv_q8_0_soa_q8_1_mt_2rows: m.function("k_grouped_gemv_q8_0_soa_q8_1_mt_2rows")?,
            gemv_q8_0_soa_q8_1_m1_sk2: m.function("k_gemv_q8_0_soa_q8_1_m1_sk2")?,
            gemv_q8_0_soa_q8_1_m1_2rows: m.function("k_gemv_q8_0_soa_q8_1_m1_2rows")?,
            dequant_bf16_f16: m.function("k_dequant_bf16_f16")?,
            gemv_bf16_f32: m.function("k_gemv_bf16_f32")?,
            gemv_bf16_f32_vec: m.function("k_gemv_bf16_f32_vec")?,
            gemv_bf16_f32_m1_add: m.function("k_gemv_bf16_f32_m1_add")?,
            swiglu_clamp: m.function("k_swiglu_clamp")?,
            add_inplace: m.function("k_add_inplace")?,
            moe_route_fast: m.function("k_moe_route_fast")?,
            moe_route_warp: m.function("k_moe_route_warp")?,
            kv_write_raw_f16: m.function("k_kv_write_raw_f16")?,
            dspark_attn_bidir_swa: m.function("k_dspark_attn_bidir_swa")?,
            dspark_logits_max_f32: m.function("k_dspark_logits_max_f32")?,
            dspark_logits_argmax_finalize: m.function("k_dspark_logits_argmax_finalize")?,
            dspark_logits_filter_cutoff: m.function("k_dspark_logits_filter_cutoff")?,
        })
    }
}

struct DsparkGraphs {
    pre_attn_l0: CudaGraphExec,
    post_attn_router: Vec<CudaGraphExec>,
    shexp_overlap: Vec<CudaGraphExec>,
    post_moe_to_next_attn: Vec<CudaGraphExec>,
    final_collapse: CudaGraphExec,
    head_q5k: CudaGraphExec,
    inject_main_hidden_ptr: u64,
    inject_kv: Vec<CudaGraphExec>,
}

#[inline]
// SAFETY: caller ensures buf is initialized for len aligned T elements and no concurrent mutable access exists.
unsafe fn pin_slice<T>(buf: &CudaPinnedBuffer, len: usize) -> &[T] {
    debug_assert!(len * core::mem::size_of::<T>() <= buf.bytes());
    // SAFETY: caller guarantees pinned buffer bounds, alignment, initialization, and aliasing invariants.
    unsafe { core::slice::from_raw_parts(buf.as_ptr() as *const T, len) }
}

#[inline]
// SAFETY: caller ensures buf has capacity for len aligned T elements and no concurrent GPU/CPU access overlaps.
unsafe fn pin_mut_slice<T>(buf: &mut CudaPinnedBuffer, len: usize) -> &mut [T] {
    debug_assert!(len * core::mem::size_of::<T>() <= buf.bytes());
    // SAFETY: caller guarantees pinned buffer bounds, alignment, and exclusive mutable access.
    unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut T, len) }
}

pub struct Dspark1017Runner {
    graphs: Option<DsparkGraphs>,

    pub model: Dspark1017Model,
    pub pruned_vocab: Option<PrunedDraftVocab>,
    pub eff_vocab_size: usize,
    pub total_vram_bytes: usize,
    pub stats: DsparkRunnerStats,
    profile: DsparkProfileAccum,

    _draft_output_weight_owned: Option<CudaBuffer>,
    d_shortlist_ids: Option<CudaBuffer>,
    draft_output_weight_ptr: u64,
    draft_output_weight_ty: GgmlType,
    draft_output_weight_is_soa: bool,

    cublas: CublasHandle,
    stream: CudaStream,
    stream_d2h: CudaStream,
    kernels: DsparkKernels,
    compact_shortlist_ptx: Dsv41CompactShortlistPtx,
    _module: CudaModule,
    pool: &'static Dsv41CpuPool,

    q2k_r4_cache: Option<DsparkQ2KR4Cache>,
    pending_r4_preload: Option<DsparkPreloadAsyncR4>,
    moe_scratch: DsparkCpuMoeScratch,

    cur_f32: CudaBuffer,
    dev_mask_emb_tail: CudaBuffer,
    h_collapsed: CudaBuffer,
    inp_buf: CudaBuffer,
    x_q8_1: CudaBuffer,
    grp_x_q8_1: CudaBuffer,
    grp_x_f16: CudaBuffer,
    grp_y: CudaBuffer,
    hc_partials: CudaBuffer,
    attn_pre: CudaBuffer,
    attn_post: CudaBuffer,
    attn_comb: CudaBuffer,
    pre_prev: CudaBuffer,
    ffn_post: CudaBuffer,
    ffn_comb: CudaBuffer,
    qr: CudaBuffer,
    q: CudaBuffer,
    kv_blk: CudaBuffer,
    attn_out: CudaBuffer,
    oa: CudaBuffer,
    shexp_gate: CudaBuffer,
    shexp_up: CudaBuffer,
    shexp_down: CudaBuffer,
    moe_logits: CudaBuffer,
    dev_topk_ids: CudaBuffer,
    dev_topk_weights: CudaBuffer,
    dev_cpu_moe_out: CudaBuffer,
    dev_pos: CudaBuffer,
    dev_markov_e: CudaBuffer,
    dev_markov_e_q8_1: CudaBuffer,
    dev_base_logits: CudaBuffer,
    dev_markov_delta: CudaBuffer,
    dev_logit_block_max: CudaBuffer,
    dev_logit_block_idx: CudaBuffer,
    dev_logit_compact: CudaBuffer,
    kv_history_rings: [CudaBuffer; DSPARK_NUM_LAYERS],
    kv_history_valid_from: usize,
    ev_router_ready: CudaEvent,
    ev_d2h_done: CudaEvent,
    ev_inject_done: CudaEvent,
    inject_pending: bool,

    pin_emb: CudaPinnedBuffer,
    pin_cur: CudaPinnedBuffer,
    pin_h_collapsed: CudaPinnedBuffer,
    pin_cpu_moe_out: CudaPinnedBuffer,
    pin_logits_row: CudaPinnedBuffer,
    pin_logit_compact: CudaPinnedBuffer,
    pin_topk_ids: CudaPinnedBuffer,
    pin_topk_wts: CudaPinnedBuffer,
    pin_pos: CudaPinnedBuffer,
    pin_inject_pos: CudaPinnedBuffer,
    pin_markov_e: CudaPinnedBuffer,
    markov_e_f32: Vec<f32>,
    flags: DsparkRuntimeFlags,
}

impl Drop for Dspark1017Runner {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.stream_d2h.synchronize();
        if self.flags.profile && self.stats.draft_calls > 0 {
            let n = self.stats.draft_calls as f64;
            let p = &self.profile;
            eprintln!(
                "[dspark-profile] calls={} avg_total={:.2}ms | emb={:.0}us pre_attn={:.0}us attn={:.0}us post_attn+router={:.0}us shexp_launch={:.0}us cpu_moe={:.0}us h2d+post={:.0}us collapse={:.0}us head+mk0={:.0}us mk_rest={:.0}us | q2k_r4={} q8_soa={} woa_f16={} lazy_th={:.2} graphs={} uniq_exp={:.1} mk_steps={:.2} early_stops={} | k0=pmin:{}/s0roi:{}/postk:{} k_hist={:?}",
                self.stats.draft_calls,
                (self.stats.draft_us as f64) / (1000.0 * n),
                (p.emb_us as f64) / n,
                (p.pre_attn_us as f64) / n,
                (p.attn_us as f64) / n,
                (p.post_attn_router_us as f64) / n,
                (p.shexp_launch_us as f64) / n,
                (p.cpu_moe_us as f64) / n,
                (p.moe_h2d_post_us as f64) / n,
                (p.collapse_us as f64) / n,
                (p.head_markov0_us as f64) / n,
                (p.markov_rest_us as f64) / n,
                self.q2k_r4_cache.is_some(),
                self.flags.use_q8_0_soa,
                self.model
                    .layers
                    .first()
                    .is_some_and(|l| l.wo_a.ty == GgmlType::F16),
                self.flags.lazy_head_thresh,
                self.graphs.is_some(),
                (self.stats.draft_unique_experts as f64) / n,
                (self.stats.draft_markov_steps as f64) / n,
                self.stats.draft_early_stops,
                p.k0_pmin,
                p.k0_step0_roi,
                p.k0_post_k,
                p.k_hist,
            );
        }
    }
}

fn dequant_token_row(
    model: &GgufModel,
    token_id: i32,
    dim: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let info = model
        .tensor_info("token_embd.weight")
        .ok_or("missing token_embd.weight info")?;
    let raw = model
        .tensor_bytes("token_embd.weight")
        .ok_or("missing token_embd.weight bytes")?;
    let rb = info.ggml_type.nbytes(dim).map_err(|e| e.to_string())?;
    let tid = token_id as usize;
    if token_id < 0 || (tid + 1) * rb > raw.len() {
        return Err(format!(
            "token_embd.weight row {token_id} out of range (bytes={}, rb={rb})",
            raw.len()
        ));
    }
    let row = &raw[tid * rb..(tid + 1) * rb];
    match info.ggml_type {
        GgmlType::Q5_K => dequantize_row_q5_k(row, out),
        GgmlType::Q6_K => dequantize_row_q6_k(row, out),
        GgmlType::Q8_0 => dequantize_row_q8_0(row, out),
        GgmlType::F16 => {
            for i in 0..dim {
                out[i] = f16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]]));
            }
        }
        GgmlType::BF16 => {
            for i in 0..dim {
                out[i] = bf16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]]));
            }
        }
        GgmlType::F32 => {
            for i in 0..dim {
                out[i] = f32::from_le_bytes([
                    row[4 * i],
                    row[4 * i + 1],
                    row[4 * i + 2],
                    row[4 * i + 3],
                ]);
            }
        }
        other => {
            return Err(format!(
                "unsupported token_embd.weight dtype for DSpark: {other:?}"
            ))
        }
    }
    Ok(())
}

fn collect_pinned_special_ids(target_model: &GgufModel) -> Vec<u32> {
    let mut pinned = vec![0u32, 1u32];
    for key in [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
    ] {
        if let Some(id) = target_model.meta(key).and_then(|v| v.as_i32()) {
            if id >= 0 {
                pinned.push(id as u32);
            }
        }
    }
    if let Some(GgufValue::Array(GgufArray::String(toks))) =
        target_model.meta("tokenizer.ggml.tokens")
    {
        for needle in [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "<|EOT|>",
        ] {
            if let Some(pos) = toks.iter().position(|s| s == needle) {
                pinned.push(pos as u32);
            }
        }
    }
    pinned
}

fn sample_draft_logits_slice(
    logits: &[f32],
    pruned: Option<&PrunedDraftVocab>,
    temperature: f32,
    top_k: usize,
    top_n_qdist: usize,
    rng_u01: f64,
) -> (i32, Vec<(i32, f32)>) {
    if let Some(pv) = pruned {
        return pv.sample_pruned_draft(logits, temperature, top_k, top_n_qdist, rng_u01);
    }
    let is_greedy = temperature <= 0.0 || top_k == 1;
    if is_greedy {
        return (argmax_f32_fast(logits) as i32, Vec::new());
    }
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let k_keep = if top_k > 0 {
        top_k.min(top_n_qdist.max(1)).min(logits.len())
    } else {
        top_n_qdist.max(1).min(logits.len())
    };
    let pairs = select_top_k_logits(logits, k_keep, inv_t, top_k > 0);

    let max_l = pairs[0].1;
    let mut probs = Vec::with_capacity(pairs.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &pairs {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id as i32, p));
        psum += p;
    }
    if psum <= 0.0 {
        let tid = probs[0].0;
        return (tid, vec![(tid, 1.0)]);
    }
    let mut q_dist = Vec::with_capacity(probs.len());
    let target_u = rng_u01.clamp(0.0, 1.0 - 1e-12) * psum;
    let mut acc = 0.0f64;
    let mut chosen = probs[probs.len() - 1].0;
    let mut picked = false;
    for &(fid, p) in &probs {
        acc += p;
        if !picked && acc >= target_u {
            chosen = fid;
            picked = true;
        }
        q_dist.push((fid, (p / psum) as f32));
    }
    (chosen, q_dist)
}

#[allow(clippy::too_many_arguments)]
pub fn sample_compact_draft_candidates(
    ids: &[u32],
    vals: &[f32],
    eff_vocab_size: usize,
    pruned: Option<&PrunedDraftVocab>,
    temperature: f32,
    top_k: usize,
    top_n_qdist: usize,
    rng_u01: f64,
) -> Option<(i32, Vec<(i32, f32)>)> {
    if eff_vocab_size == 0 || ids.is_empty() || ids.len() != vals.len() {
        return None;
    }
    let map_id = |aidx: usize| -> i32 {
        match pruned {
            Some(pv) => pv.to_full_id(aidx),
            None => aidx as i32,
        }
    };
    let is_greedy = temperature <= 0.0 || top_k == 1;
    if is_greedy {
        let mut best_id = usize::MAX;
        let mut best_v = f32::NEG_INFINITY;
        for (&id, &v) in ids.iter().zip(vals.iter()) {
            let iu = id as usize;
            if iu >= eff_vocab_size {
                return None;
            }
            if v > best_v || (v == best_v && iu < best_id) {
                best_v = v;
                best_id = iu;
            }
        }
        if best_id == usize::MAX {
            return None;
        }
        return Some((map_id(best_id), Vec::new()));
    }

    let inv_t = 1.0f32 / temperature.max(1e-5);
    let k_keep = if top_k > 0 {
        top_k.min(top_n_qdist.max(1)).min(eff_vocab_size)
    } else {
        top_n_qdist.max(1).min(eff_vocab_size)
    };
    if top_k > 0 && ids.len() < k_keep {
        return None;
    }
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(ids.len());
    for (&id, &v) in ids.iter().zip(vals.iter()) {
        let iu = id as usize;
        if iu >= eff_vocab_size {
            return None;
        }
        pairs.push((iu, v));
    }
    if k_keep < pairs.len() {
        pairs.select_nth_unstable_by(k_keep - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        pairs.truncate(k_keep);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_l = pairs[0].1;
    if !max_l.is_finite() {
        return None;
    }
    let mut probs = Vec::with_capacity(pairs.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &pairs {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((map_id(id), p));
        psum += p;
    }
    if psum <= 0.0 {
        let tid = probs[0].0;
        return Some((tid, vec![(tid, 1.0)]));
    }
    let mut q_dist = Vec::with_capacity(probs.len());
    let target_u = rng_u01.clamp(0.0, 1.0 - 1e-12) * psum;
    let mut acc = 0.0f64;
    let mut chosen = probs[probs.len() - 1].0;
    let mut picked = false;
    for &(fid, p) in &probs {
        acc += p;
        if !picked && acc >= target_u {
            chosen = fid;
            picked = true;
        }
        q_dist.push((fid, (p / psum) as f32));
    }
    Some((chosen, q_dist))
}

#[inline]
fn dspark_r4_labels(ty: GgmlType) -> (&'static str, &'static str) {
    match ty {
        GgmlType::MXFP4 => ("MXFP4", "BlockMxfp4R4"),
        GgmlType::IQ2_XXS => ("IQ2_XXS", "BlockIq2XxsDsparkR4"),
        _ => ("Q2_K", "BlockQ2KR4"),
    }
}

#[inline]
fn next_rng_u01(state: &mut u64) -> f64 {
    let mut x = if *state == 0 { 0x9E37_79B9_7F4A_7C15 } else { *state };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let y = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((y >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

impl Dspark1017Runner {
    pub fn load(
        rt: &mut Dsv41Runtime,
        gguf_path: &Path,
        prune_vocab: usize,
    ) -> Result<Self, String> {
        let shortlist_path = rt.runtime_cfg.dspark_shortlist_path.clone();
        Self::load_with_shortlist(rt, gguf_path, prune_vocab, shortlist_path.as_deref())
    }

    pub fn load_with_shortlist(
        rt: &mut Dsv41Runtime,
        gguf_path: &Path,
        prune_vocab: usize,
        shortlist_path: Option<&Path>,
    ) -> Result<Self, String> {
        let pause_r4 = R4IdlePauseGuard::new();
        let flags = DsparkRuntimeFlags::from_runtime_config(&rt.runtime_cfg);
        rt.ctx.set_current()?;
        rt.enable_dspark_main_hidden_capture(true)?;

        let ptx_bytes = load_or_compile_dsv41_ptx()?;
        let module = rt.ctx.load_ptx(&ptx_bytes)?;
        let kernels = DsparkKernels::load(&module)?;
        let compact_shortlist_ptx = Dsv41CompactShortlistPtx::from_module(&module)?;
        let stream = rt.ctx.new_stream()?;
        let stream_d2h = rt.ctx.new_stream()?;
        let cublas = CublasHandle::new()?;

        let pruned_vocab = if let Some(sp) = shortlist_path {
            let text = std::fs::read_to_string(sp).map_err(|e| {
                format!("read DSpark draft shortlist {}: {e}", sp.display())
            })?;
            Some(PrunedDraftVocab::parse_shortlist_text(&text, rt.vocab_size)?)
        } else if prune_vocab > 0 && prune_vocab < rt.vocab_size {
            let pinned = collect_pinned_special_ids(&rt.model);
            Some(PrunedDraftVocab::build_ranked_from_gguf(
                &rt.model,
                rt.vocab_size,
                prune_vocab,
                &pinned,
            )?)
        } else {
            None
        };
        let eff_vocab_size = pruned_vocab
            .as_ref()
            .map(|p| p.pruned_len())
            .unwrap_or(rt.vocab_size);

        let (
            _draft_output_weight_owned,
            d_shortlist_ids,
            draft_output_weight_ptr,
            draft_output_weight_ty,
            draft_output_weight_is_soa,
            draft_output_vram_bytes,
        ) = if let Some(ref pv) = pruned_vocab {
            let out_ty = rt.output_weight_ty();
            let supports_indexed = matches!(
                out_ty,
                GgmlType::Q5_K
                    | GgmlType::Q6_K
                    | GgmlType::Q8_0
                    | GgmlType::Q4_K
                    | GgmlType::Q4_0
                    | GgmlType::F16
                    | GgmlType::BF16
                    | GgmlType::F32
            );
            if supports_indexed {
                let ids_buf = rt.ctx.alloc_bytes(pv.pruned_len() * 4)?;
                ids_buf.upload_at_async(0, pv.shortlist_ids(), &stream)?;
                stream.synchronize()?;
                let nbytes = ids_buf.bytes();
                (
                    None,
                    Some(ids_buf),
                    rt.output_weight_device_ptr(),
                    out_ty,
                    rt.output_weight_is_q8_0_soa(),
                    nbytes,
                )
            } else {
                let out_info = rt
                    .model
                    .tensor_info("output.weight")
                    .ok_or("target GGUF missing output.weight")?;
                let out_raw = rt
                    .model
                    .tensor_bytes("output.weight")
                    .ok_or("target GGUF missing output.weight bytes")?;
                let out_ty = out_info.ggml_type;
                let out_row_bytes = out_ty.nbytes(rt.cfg.n_embd).map_err(|e| e.to_string())?;
                let use_q8_soa = flags.use_q8_0_soa;
                let sub = pv.extract_pruned_rows(out_raw, out_row_bytes)?;
                let can_soa = use_q8_soa && out_ty == GgmlType::Q8_0 && sub.len() % 34 == 0;
                let buf = rt.ctx.alloc_bytes(sub.len())?;
                if can_soa {
                    let mut soa = Vec::new();
                    let n_threads = flags.cpu_threads;
                    let repack_pool = Dsv41CpuPool::global(n_threads);
                    repack_q8_0_to_soa_into_par(&sub, &mut soa, repack_pool);
                    // SAFETY: soa remains live until stream.synchronize() completes on the next line.
                    unsafe {
                        buf.upload_at_async_raw(0, soa.as_ptr(), soa.len(), &stream)?;
                    }
                    stream.synchronize()?;
                } else {
                    // SAFETY: sub remains live until stream.synchronize() completes on the next line.
                    unsafe {
                        buf.upload_at_async_raw(0, sub.as_ptr(), sub.len(), &stream)?;
                    }
                    stream.synchronize()?;
                }
                let ptr = buf.as_device_ptr();
                let nbytes = buf.bytes();
                (Some(buf), None, ptr, out_ty, can_soa, nbytes)
            }
        } else {
            (
                None,
                None,
                rt.output_weight_device_ptr(),
                rt.output_weight_ty(),
                rt.output_weight_is_q8_0_soa(),
                0usize,
            )
        };

        let pre_cfg = {
            let g = GgufModel::open(gguf_path).map_err(|e| e.to_string())?;
            Dspark1017Config::from_gguf(&g).map_err(|e| e.to_string())?
        };
        if pre_cfg.n_embd != rt.cfg.n_embd || pre_cfg.vocab_size != rt.vocab_size {
            return Err(format!(
                "DSpark config mismatch vs target: embd {}/{}, vocab {}/{}",
                pre_cfg.n_embd, rt.cfg.n_embd, pre_cfg.vocab_size, rt.vocab_size
            ));
        }

        let mut mask_emb_row = vec![0.0f32; pre_cfg.n_embd];
        dequant_token_row(
            &rt.model,
            pre_cfg.mask_token_id,
            pre_cfg.n_embd,
            &mut mask_emb_row,
        )?;

        let b = pre_cfg.block_size;
        let d = pre_cfg.n_embd;
        let hc = pre_cfg.hc_mult;
        let n_head = pre_cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let ng = pre_cfg.o_group_count;
        let out_g = pre_cfg.o_lora_rank;
        let in_g = n_head * hd / ng;
        let ff = pre_cfg.n_ff;
        let max_q8_cols = (DSV41_MAX_SPEC_M * DSPARK_MAIN_HIDDEN_DIM).max(b * n_head * hd);

        let cur_f32 = rt.ctx.alloc_bytes(DSV41_MAX_SPEC_M * d * 4)?;
        let dev_mask_emb_tail = rt.ctx.alloc_bytes(b.saturating_sub(1).max(1) * d * 4)?;
        let h_collapsed = rt.ctx.alloc_bytes(b * d * 4)?;
        let inp_buf = rt.ctx.alloc_bytes(b * hc * d * 4)?;
        let x_q8_1 = rt.ctx.alloc_bytes((max_q8_cols / 32) * BLOCK_Q8_1_BYTES)?;
        let grp_x_q8_1 = rt.ctx.alloc_bytes(b * (in_g / 32) * BLOCK_Q8_1_BYTES)?;
        let grp_x_f16 = rt.ctx.alloc_bytes(b * ng * in_g * 2)?;
        let grp_y = rt.ctx.alloc_bytes(b * out_g * 4)?;
        let hc_partials = rt.ctx.alloc_bytes(b * 25 * 8 * 4)?;
        let attn_pre = rt.ctx.alloc_bytes(b * hc * 4)?;
        let attn_post = rt.ctx.alloc_bytes(b * hc * 4)?;
        let attn_comb = rt.ctx.alloc_bytes(b * hc * hc * 4)?;
        let pre_prev = rt.ctx.alloc_bytes(b * hc * 4)?;
        let ffn_post = rt.ctx.alloc_bytes(b * hc * 4)?;
        let ffn_comb = rt.ctx.alloc_bytes(b * hc * hc * 4)?;
        let qr = rt.ctx.alloc_bytes(b * pre_cfg.n_lora_q * 4)?;
        let q = rt.ctx.alloc_bytes(b * n_head * hd * 4)?;
        let kv_blk = rt.ctx.alloc_bytes(DSV41_MAX_SPEC_M * hd * 4)?;
        let attn_out = rt.ctx.alloc_bytes(b * n_head * hd * 4)?;
        let oa = rt.ctx.alloc_bytes(b * ng * out_g * 4)?;
        let shexp_gate = rt.ctx.alloc_bytes(b * ff * 4)?;
        let shexp_up = rt.ctx.alloc_bytes(b * ff * 4)?;
        let shexp_down = rt.ctx.alloc_bytes(b * d * 4)?;
        let moe_logits = rt.ctx.alloc_bytes(b * pre_cfg.n_expert * 4)?;
        let dev_topk_ids = rt.ctx.alloc_bytes(b * pre_cfg.n_expert_used * 4)?;
        let dev_topk_weights = rt.ctx.alloc_bytes(b * pre_cfg.n_expert_used * 4)?;
        let dev_cpu_moe_out = rt.ctx.alloc_bytes(b * d * 4)?;
        let dev_pos = rt.ctx.alloc_bytes(DSPARK_CAPTURE_MAX_M * 4)?;
        let dev_markov_e = rt.ctx.alloc_bytes(pre_cfg.markov_rank * 4)?;
        let dev_markov_e_q8_1 = rt
            .ctx
            .alloc_bytes((pre_cfg.markov_rank / 32).max(1) * BLOCK_Q8_1_BYTES)?;
        let dev_base_logits = rt.ctx.alloc_bytes(b * eff_vocab_size * 4)?;
        let dev_markov_delta = rt.ctx.alloc_bytes(eff_vocab_size * 4)?;
        let dev_logit_block_max = rt.ctx.alloc_bytes(DSPARK_LOGIT_REDUCE_BLOCKS * 4)?;
        let dev_logit_block_idx = rt.ctx.alloc_bytes(DSPARK_LOGIT_REDUCE_BLOCKS * 4)?;
        let logit_compact_bytes = 16 + DSPARK_LOGIT_COMPACT_CAP * 8;
        let dev_logit_compact = rt.ctx.alloc_bytes(logit_compact_bytes)?;
        let ev_router_ready = rt.ctx.new_event()?;
        let ev_d2h_done = rt.ctx.new_event()?;
        let ev_inject_done = rt.ctx.new_event()?;
        let hist_ring_bytes = DSPARK_HISTORY_RING_SLOTS * hd * 2;
        let kv_history_rings = [
            rt.ctx.alloc_bytes(hist_ring_bytes)?,
            rt.ctx.alloc_bytes(hist_ring_bytes)?,
            rt.ctx.alloc_bytes(hist_ring_bytes)?,
        ];
        for r in &kv_history_rings {
            r.memset_zero_async(0, r.bytes(), &stream)?;
        }

        let mut pin_emb = rt.ctx.alloc_pinned_bytes(b * d * 4)?;
        // SAFETY: pin_emb holds b * d f32s and dev_mask_emb_tail holds (b - 1).max(1) * d f32s.
        unsafe {
            let emb_sl = pin_mut_slice::<f32>(&mut pin_emb, b * d);
            for t in 1..b {
                emb_sl[t * d..(t + 1) * d].copy_from_slice(&mask_emb_row);
            }
            if b > 1 {
                dev_mask_emb_tail.upload_at_async(
                    0,
                    &pin_slice::<f32>(&pin_emb, b * d)[d..b * d],
                    &stream,
                )?;
            }
        }
        let pin_cur = rt.ctx.alloc_pinned_bytes(b * d * 4)?;
        let pin_h_collapsed = rt.ctx.alloc_pinned_bytes(b * d * 4)?;
        let pin_cpu_moe_out = rt.ctx.alloc_pinned_bytes(b * d * 4)?;
        let pin_logits_row = rt.ctx.alloc_pinned_bytes(eff_vocab_size * 4)?;
        let pin_logit_compact = rt.ctx.alloc_pinned_bytes(logit_compact_bytes)?;
        let pin_topk_ids = rt.ctx.alloc_pinned_bytes(b * pre_cfg.n_expert_used.max(4) * 4)?;
        let pin_topk_wts = rt.ctx.alloc_pinned_bytes(b * pre_cfg.n_expert_used.max(4) * 4)?;
        let pin_pos = rt.ctx.alloc_pinned_bytes(DSPARK_CAPTURE_MAX_M * 4)?;
        let pin_inject_pos = rt.ctx.alloc_pinned_bytes(DSPARK_CAPTURE_MAX_M * 4)?;
        let pin_markov_e = rt.ctx.alloc_pinned_bytes(pre_cfg.markov_rank * 4)?;

        if grp_x_f16.bytes() >= 512 && grp_y.bytes() >= 1024 {
            grp_x_f16.memset_zero_async(0, 512, &stream)?;
            let _ = cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                16,
                1,
                16,
                1.0,
                grp_x_f16.as_device_ptr(),
                16,
                0,
                grp_x_f16.as_device_ptr(),
                16,
                0,
                0.0,
                grp_y.as_device_ptr(),
                CUDA_R_32F,
                16,
                0,
                1,
                &stream,
            );
        }
        stream.synchronize()?;

        let n_threads = flags.cpu_threads;
        let pool = Dsv41CpuPool::global(n_threads);
        let moe_scratch = DsparkCpuMoeScratch::new(b, pre_cfg.n_expert_used, d, ff);
        let markov_e_f32 = vec![0.0f32; pre_cfg.markov_rank];

        let scratch_bytes = cur_f32.bytes()
            + dev_mask_emb_tail.bytes()
            + h_collapsed.bytes()
            + inp_buf.bytes()
            + x_q8_1.bytes()
            + grp_x_q8_1.bytes()
            + grp_x_f16.bytes()
            + grp_y.bytes()
            + hc_partials.bytes()
            + attn_pre.bytes()
            + attn_post.bytes()
            + attn_comb.bytes()
            + pre_prev.bytes()
            + ffn_post.bytes()
            + ffn_comb.bytes()
            + qr.bytes()
            + q.bytes()
            + kv_blk.bytes()
            + attn_out.bytes()
            + oa.bytes()
            + shexp_gate.bytes()
            + shexp_up.bytes()
            + shexp_down.bytes()
            + moe_logits.bytes()
            + dev_topk_ids.bytes()
            + dev_topk_weights.bytes()
            + dev_cpu_moe_out.bytes()
            + dev_pos.bytes()
            + dev_markov_e.bytes()
            + dev_markov_e_q8_1.bytes()
            + dev_base_logits.bytes()
            + dev_markov_delta.bytes()
            + dev_logit_block_max.bytes()
            + dev_logit_block_idx.bytes()
            + dev_logit_compact.bytes()
            + 3 * hist_ring_bytes;

        let preloaded = if flags.use_q2_k_r4 {
            rt.take_preloaded_dspark_r4(gguf_path)
        } else {
            None
        };
        let (mut preloaded_async_r4, preloaded_non_moe, markov_w1_warm) = match preloaded {
            Some(b) => (Some(b.async_r4), Some(b.non_moe), b.markov_w1_warm),
            None => (None, None, false),
        };

        let model = Dspark1017Model::load_with_pruned_vocab_preloaded(
            &rt.ctx,
            &stream,
            gguf_path,
            pruned_vocab.as_ref(),
            preloaded_non_moe,
            markov_w1_warm,
            flags,
        )?;
        let cfg = &model.cfg;
        if cfg.n_embd != rt.cfg.n_embd || cfg.vocab_size != rt.vocab_size {
            return Err(format!(
                "DSpark config mismatch vs target: embd {}/{}, vocab {}/{}",
                cfg.n_embd, rt.cfg.n_embd, cfg.vocab_size, rt.vocab_size
            ));
        }

        let total_vram_bytes = model.total_vram_bytes + draft_output_vram_bytes + scratch_bytes;

        let (q2k_r4_cache, pending_r4_preload) = if flags.use_q2_k_r4 {
            if let Some(mut async_r4) = preloaded_async_r4.take() {
                if rt.deterministic || async_r4.is_ready() {
                    if let Some((c, preload_ms)) = async_r4.join_cache() {
                        let (src_lbl, r4_lbl) = dspark_r4_labels(c.ggml_type());
                        eprintln!(
                            "[dspark] claimed preloaded {} {src_lbl} routed experts -> {r4_lbl} ({:.1} MiB Zone-A THP, overlapped build {} ms)",
                            model.layers.len() * cfg.n_expert,
                            (c.total_bytes as f64) / (1024.0 * 1024.0),
                            preload_ms
                        );
                        (Some(c), None)
                    } else {
                        let t_rp = Instant::now();
                        let cache = DsparkQ2KR4Cache::build_all(
                            &model.layers,
                            cfg.n_expert,
                            d,
                            ff,
                            pool,
                            true,
                            Some((&model.gguf, &model.manifest)),
                        );
                        if let Some(ref c) = cache {
                            let (src_lbl, r4_lbl) = dspark_r4_labels(c.ggml_type());
                            eprintln!(
                                "[dspark] repacked {} {src_lbl} routed experts -> {r4_lbl} ({:.1} MiB Zone-A THP) in {:.0} ms",
                                model.layers.len() * cfg.n_expert,
                                (c.total_bytes as f64) / (1024.0 * 1024.0),
                                t_rp.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                        (cache, None)
                    }
                } else {
                    let (src_lbl, r4_lbl) = dspark_r4_labels(model.manifest.routed_quant_type);
                    eprintln!(
                        "[dspark] non-MoE loaded; streaming {} {src_lbl} routed experts -> {r4_lbl} in background",
                        model.layers.len() * cfg.n_expert
                    );
                    (None, Some(async_r4))
                }
            } else {
                let t_rp = Instant::now();
                let cache = DsparkQ2KR4Cache::build_all(
                    &model.layers,
                    cfg.n_expert,
                    d,
                    ff,
                    pool,
                    true,
                    Some((&model.gguf, &model.manifest)),
                );
                if let Some(ref c) = cache {
                    let (src_lbl, r4_lbl) = dspark_r4_labels(c.ggml_type());
                    eprintln!(
                        "[dspark] repacked {} {src_lbl} routed experts -> {r4_lbl} ({:.1} MiB Zone-A THP) in {:.0} ms",
                        model.layers.len() * cfg.n_expert,
                        (c.total_bytes as f64) / (1024.0 * 1024.0),
                        t_rp.elapsed().as_secs_f64() * 1000.0
                    );
                }
                (cache, None)
            }
        } else {
            if flags.prefault_mmap {
                let t_pf = Instant::now();
                let ranges: Vec<(usize, usize)> = model
                    .layers
                    .iter()
                    .flat_map(|l| {
                        let r = &l.routed_cpu;
                        [
                            (r.gate_ptr as usize, r.gate_mat_bytes * cfg.n_expert),
                            (r.up_ptr as usize, r.up_mat_bytes * cfg.n_expert),
                            (r.down_ptr as usize, r.down_mat_bytes * cfg.n_expert),
                        ]
                    })
                    .collect();
                for &(p, len) in &ranges {
                    madvise_willneed(p as *const u8, len);
                }
                // SAFETY: each ranges[idx] points into a live immutable GGUF mmap span for the duration of parallel_for.
                pool.parallel_for(ranges.len(), &ranges, |rs, idx| unsafe {
                    let (p, len) = rs[idx];
                    let sl = core::slice::from_raw_parts(p as *const u8, len);
                    let _ = prefault_slice_pages(sl);
                });
                eprintln!(
                    "[dspark] pre-faulted raw routed mmap ({} tensors) in {:.0} ms",
                    ranges.len(),
                    t_pf.elapsed().as_secs_f64() * 1000.0
                );
            }
            (None, None)
        };

        if rt.runtime_cfg.cpu_r4
            && !rt.runtime_cfg.r4_eager
            && (!rt.runtime_cfg.r4_max_mib_explicit || rt.runtime_cfg.r4_evict_pagecache)
        {
            if rt.moe.backing_is_dax() || rt.runtime_cfg.r4_evict_pagecache {
                let non_vram_r4_bytes = if rt.moe.backing_is_dax() {
                    let per_layer_pinned = if rt.vcache.enabled {
                        rt.vcache.per_layer_pinned_counts()
                    } else {
                        Vec::new()
                    };
                    rt.moe.non_vram_r4_footprint_bytes(&per_layer_pinned)
                } else {
                    let per_layer_vram = if rt.vcache.enabled {
                        rt.vcache.per_layer_resident_counts()
                    } else {
                        Vec::new()
                    };
                    rt.moe.non_vram_r4_footprint_bytes(&per_layer_vram)
                };
                let model_non_vram_r4_mib = if non_vram_r4_bytes > 0 {
                    Some((non_vram_r4_bytes.saturating_add(1024 * 1024 - 1)) / (1024 * 1024))
                } else {
                    None
                };
                let zone_a_avail_mib =
                    crate::cpu_iq::repack_r4::linux_zone_a_mem_bytes()
                        .map(|(_, avail)| avail / (1024 * 1024));
                let current_r4_arena_mib = rt.moe.r4_arena_bytes() / (1024 * 1024);
                let plan = crate::cpu_iq::repack_r4::compute_post_dspark_r4_budget_plan_for_backing(
                    &rt.runtime_cfg,
                    rt.moe.backing_is_dax(),
                    current_r4_arena_mib,
                    q2k_r4_cache.is_some(),
                    zone_a_avail_mib,
                    model_non_vram_r4_mib,
                );
                let target_bytes = plan.budget_mib.saturating_mul(1024 * 1024);
                if rt.moe.r4_budget_bytes() > target_bytes {
                    rt.moe.shrink_r4_budget_bytes(target_bytes);
                    eprintln!(
                        "[dspark] clamped target CPU R4 arena in-place to {} MiB (dax={} evict_pc={} preserving {} repacked experts)",
                        plan.budget_mib,
                        rt.moe.backing_is_dax() as u8,
                        rt.runtime_cfg.r4_evict_pagecache as u8,
                        rt.moe.r4_repacked_experts(),
                    );
                }
            } else if rt.runtime_cfg.r4_max_mib == DEFAULT_R4_MAX_MIB
                && rt.moe.r4_budget_bytes() > DSPARK_HYBRID_TARGET_R4_MAX_MIB * 1024 * 1024
            {
                rt.moe.set_r4_limits_mode_ext(
                    DSPARK_HYBRID_TARGET_R4_MAX_MIB * 1024 * 1024,
                    rt.runtime_cfg.r4_min_hits.max(1),
                    rt.runtime_cfg.r4_max_repack_nt,
                    rt.runtime_cfg.r4_async,
                    rt.runtime_cfg.r4_iq1m_nolut,
                );
                rt.moe.set_r4_evict_policy(
                    rt.runtime_cfg.r4_evict_min_age_epochs,
                    rt.runtime_cfg.r4_evict_cooldown_epochs,
                );
                eprintln!(
                    "[dspark] capped target CPU R4 arena to {} MiB for hybrid host-RAM headroom",
                    DSPARK_HYBRID_TARGET_R4_MAX_MIB
                );
            }
        }

        let mut runner = Self {
            graphs: None,
            model,
            pruned_vocab,
            eff_vocab_size,
            total_vram_bytes,
            stats: DsparkRunnerStats::default(),
            profile: DsparkProfileAccum::default(),
            _draft_output_weight_owned,
            d_shortlist_ids,
            draft_output_weight_ptr,
            draft_output_weight_ty,
            draft_output_weight_is_soa,
            cublas,
            stream,
            stream_d2h,
            kernels,
            compact_shortlist_ptx,
            _module: module,
            pool,
            q2k_r4_cache,
            pending_r4_preload,
            moe_scratch,
            cur_f32,
            dev_mask_emb_tail,
            h_collapsed,
            inp_buf,
            x_q8_1,
            grp_x_q8_1,
            grp_x_f16,
            grp_y,
            hc_partials,
            attn_pre,
            attn_post,
            attn_comb,
            pre_prev,
            ffn_post,
            ffn_comb,
            qr,
            q,
            kv_blk,
            attn_out,
            oa,
            shexp_gate,
            shexp_up,
            shexp_down,
            moe_logits,
            dev_topk_ids,
            dev_topk_weights,
            dev_cpu_moe_out,
            dev_pos,
            dev_markov_e,
            dev_markov_e_q8_1,
            dev_base_logits,
            dev_markov_delta,
            dev_logit_block_max,
            dev_logit_block_idx,
            dev_logit_compact,
            kv_history_rings,
            kv_history_valid_from: 0,
            ev_router_ready,
            ev_d2h_done,
            ev_inject_done,
            inject_pending: false,
            pin_emb,
            pin_cur,
            pin_h_collapsed,
            pin_cpu_moe_out,
            pin_logits_row,
            pin_logit_compact,
            pin_topk_ids,
            pin_topk_wts,
            pin_pos,
            pin_inject_pos,
            pin_markov_e,
            markov_e_f32,
            flags,
        };

        if flags.use_graphs {
            match runner.capture_graphs(rt.dspark_main_hidden_device_ptr()) {
                Ok(g) => runner.graphs = Some(g),
                Err(e) => eprintln!("[dspark] CUDA Graph capture unavailable ({e}); using eager launches"),
            }
        }
        let ready_within_budget = runner.pending_r4_preload.as_ref().is_some_and(|pending| {
            const DSPARK_PRELOAD_SYNC_BUDGET_MS: u64 = 8_750;
            let deadline = pending.started_at
                + std::time::Duration::from_millis(DSPARK_PRELOAD_SYNC_BUDGET_MS);
            pending.wait_until(deadline)
        });
        if ready_within_budget {
            runner.wait_r4_ready();
        }
        drop(pause_r4);
        runner.pool.wake_idle_workers();
        Ok(runner)
    }

    #[inline]
    pub fn inject_done_event(&self) -> &CudaEvent {
        &self.ev_inject_done
    }

    pub fn poll_r4_ready(&mut self) -> bool {
        let Some(ref pending) = self.pending_r4_preload else {
            return true;
        };
        if !pending.is_ready() {
            return false;
        }
        self.wait_r4_ready();
        true
    }

    pub fn wait_r4_ready(&mut self) {
        if let Some(mut pending) = self.pending_r4_preload.take() {
            if let Some((c, preload_ms)) = pending.join_cache() {
                let (src_lbl, r4_lbl) = dspark_r4_labels(c.ggml_type());
                eprintln!(
                    "[dspark] claimed async preloaded {} {src_lbl} routed experts -> {r4_lbl} ({:.1} MiB Zone-A THP, overlapped build {} ms)",
                    self.model.layers.len() * self.model.cfg.n_expert,
                    (c.total_bytes as f64) / (1024.0 * 1024.0),
                    preload_ms
                );
                self.q2k_r4_cache = Some(c);
            }
            self.pool.wake_idle_workers();
        }
    }

    #[inline]
    pub fn take_inject_pending(&mut self) -> bool {
        let was = self.inject_pending;
        self.inject_pending = false;
        was
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.model.reset_kv(&self.stream)?;
        for r in &self.kv_history_rings {
            r.memset_zero_async(0, r.bytes(), &self.stream)?;
        }
        self.kv_history_valid_from = 0;
        Ok(())
    }

    pub fn invalidate_kv(&mut self) {
        self.model.committed_seq_len = 0;
        self.kv_history_valid_from = usize::MAX;
    }

    pub fn can_rewind_kv(&self, new_seq_len: usize, slot_seq_len: usize) -> bool {
        if self.kv_history_valid_from == usize::MAX {
            return false;
        }
        if self.model.committed_seq_len != slot_seq_len || new_seq_len > slot_seq_len {
            return false;
        }
        if new_seq_len == slot_seq_len {
            return true;
        }
        let need_start = new_seq_len.saturating_sub(self.model.cfg.sliding_window);
        need_start >= self.kv_history_valid_from
    }

    pub fn rewind_kv(&mut self, new_seq_len: usize) -> Result<(), String> {
        if new_seq_len == self.model.committed_seq_len {
            return Ok(());
        }
        let swa = self.model.cfg.sliding_window;
        let need_start = new_seq_len.saturating_sub(swa);
        if new_seq_len > self.model.committed_seq_len || need_start < self.kv_history_valid_from {
            return Err(format!(
                "DSpark rewind_kv({new_seq_len}) out of history range [{}..={}]",
                self.kv_history_valid_from, self.model.committed_seq_len
            ));
        }
        if new_seq_len == 0 {
            return self.reset();
        }
        let row_bytes = DSV41_HEAD_DIM * 2;
        let mut pos = need_start;
        while pos < new_seq_len {
            let dst_slot = pos % swa;
            let src_slot = pos % DSPARK_HISTORY_RING_SLOTS;
            let seg = (new_seq_len - pos)
                .min(swa - dst_slot)
                .min(DSPARK_HISTORY_RING_SLOTS - src_slot);
            let nbytes = seg * row_bytes;
            for il in 0..self.model.cfg.block_count {
                let src_ptr =
                    self.kv_history_rings[il].as_device_ptr() + (src_slot * row_bytes) as u64;
                self.model.mtp_kv_rings[il].copy_from_dev_async(
                    dst_slot * row_bytes,
                    src_ptr,
                    nbytes,
                    &self.stream,
                )?;
            }
            pos += seg;
        }
        self.model.committed_seq_len = new_seq_len;
        Ok(())
    }
}
