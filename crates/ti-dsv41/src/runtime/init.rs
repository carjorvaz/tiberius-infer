use std::ffi::c_void;
use std::path::Path;
use std::time::{Duration, Instant};

use ti_cuda::{CublasHandle, CudaBuffer, CudaContext, CudaModule, CudaStream};
use ti_format::gguf::{GgmlType, GgufModel};
use ti_format::lora::LoraAdapter;
use ti_format::ortho_proj::OrthoProjMode;
use ti_format::router_steer::{RouterSteerBias, RouterSteerSpace};
use ti_moe::dax_throttle::{DaxThermalThrottle, DaxThrottleConfig, DaxThrottleState};
use ti_moe::thermal::OptaneThermalPoller;

use crate::config::{BackingStoragePolicy, Dsv41Config, Dsv41RuntimeConfig};
use crate::cpu_iq::repack_r4::{
    build_r4_prewarm_vram_mask, compute_r4_budget_plan, effective_pre_dspark_zone_a_avail_mib,
    estimate_dspark_r4_reserve_mib_from_file_bytes, estimate_dspark_r4_reserve_mib_from_gguf_path,
    is_h1_full_r4_coverage, linux_zone_a_mem_bytes, r4_matrix_bytes,
    should_recycle_r4_on_vcache_promote, should_use_inclusive_r4_prewarm_with_excl, R4BudgetInput,
    R4IdlePauseGuard, DEFAULT_R4_DSPARK_RESERVE_MIB, DEFAULT_R4_MAX_MIB,
};
use crate::cpu_iq::Dsv41CpuPool;
use crate::engram::engram_row_bytes;
use crate::kv::{Dsv41KvCache, DSV41_HEAD_DIM, DSV41_IDX_DIM, DSV41_MAX_SPEC_M};
use crate::moe::CpuMoeExperts;
use crate::profile::load_expert_profile;
use crate::ptx::{
    load_or_compile_dsv41_ptx, Dsv41ArgmaxProbScratchLayout, Dsv41ArgmaxProbWire,
    Dsv41CompactLogitsScratchLayout, Dsv41CompactLogitsWire, Dsv41CompactShortlistPtx,
    Dsv41Hist1024ScratchLayout, Dsv41Hist1024Wire, Dsv41LoraPtx,
};
use crate::quants::{dequantize_row_bf16, dequantize_row_f16};
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
};
use crate::vcache::{madvise_dontneed, Dsv41Vcache, VcacheR4DmaHooks, VramExpertLoc};

use super::telemetry::{Dsv41PhaseTelemetry, GpuBreakdown, RuntimeStats};
use super::{
    align256, effective_dsv41_thermal_pace_us, pin_mut_slice, upload_lora_pairs_into_layers,
    DevWeight, Dsv41DecodeHostScratch, Dsv41DetGuard, Dsv41Runtime, Dsv41RuntimeOptions, Kernels,
    MappedHostMailbox, MoeGroupDesc, TrunkLayer, ATTN_SUBCHUNK, BLOCK_Q8_1_BYTES,
    DEFAULT_MAX_CHUNK, FP16_STAGE_BYTES, GPU_MOE_MAX_M, IDX_SUBCHUNK, MAX_GROUPED_MOE_DESCS,
    MAX_GROUPED_MOE_SLOTS,
};

fn decode_host_f32_tensor(
    model: &GgufModel,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let info = model
        .tensor_info(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let raw = model
        .tensor_bytes(name)
        .ok_or_else(|| format!("missing bytes for {name}"))?;
    let mut out = vec![0.0f32; expected_len];
    match info.ggml_type {
        GgmlType::F32 => {
            let need = expected_len
                .checked_mul(4)
                .ok_or_else(|| format!("{name} byte length overflow"))?;
            if raw.len() != need {
                return Err(format!(
                    "{name} F32 byte len {} != expected {need}",
                    raw.len()
                ));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let b = i * 4;
                *dst = f32::from_le_bytes([raw[b], raw[b + 1], raw[b + 2], raw[b + 3]]);
            }
        }
        GgmlType::F16 => {
            let need = expected_len
                .checked_mul(2)
                .ok_or_else(|| format!("{name} byte length overflow"))?;
            if raw.len() != need {
                return Err(format!(
                    "{name} F16 byte len {} != expected {need}",
                    raw.len()
                ));
            }
            dequantize_row_f16(raw, &mut out);
        }
        GgmlType::BF16 => {
            let need = expected_len
                .checked_mul(2)
                .ok_or_else(|| format!("{name} byte length overflow"))?;
            if raw.len() != need {
                return Err(format!(
                    "{name} BF16 byte len {} != expected {need}",
                    raw.len()
                ));
            }
            dequantize_row_bf16(raw, &mut out);
        }
        other => {
            return Err(format!("unsupported dtype {other:?} for host tensor {name}"));
        }
    }
    Ok(out)
}

fn repack_q8_0_to_soa_into(raw: &[u8], out: &mut Vec<u8>) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    out.resize(raw.len(), 0);
    let (qs_out, d_out) = out.split_at_mut(n_blks * 32);
    for b in 0..n_blks {
        let src = &raw[b * 34..(b + 1) * 34];
        d_out[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
        qs_out[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
    }
}

fn repack_q8_0_grouped_to_soa_into(raw: &[u8], n_groups: usize, out: &mut Vec<u8>) {
    debug_assert!(n_groups > 0 && raw.len() % n_groups == 0);
    let grp_bytes = raw.len() / n_groups;
    debug_assert_eq!(grp_bytes % 34, 0);
    let n_blks_g = grp_bytes / 34;
    out.resize(raw.len(), 0);
    for g in 0..n_groups {
        let src_g = &raw[g * grp_bytes..(g + 1) * grp_bytes];
        let dst_g = &mut out[g * grp_bytes..(g + 1) * grp_bytes];
        let (qs_out, d_out) = dst_g.split_at_mut(n_blks_g * 32);
        for b in 0..n_blks_g {
            let src = &src_g[b * 34..(b + 1) * 34];
            d_out[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
            qs_out[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
        }
    }
}

impl Kernels {
    pub fn load(m: &CudaModule) -> Result<Self, String> {
        Ok(Self {
            quantize_q8_1: m.function("k_quantize_q8_1")?,
            hc_pre_rms_norm_q8_1: m.function("k_hc_pre_rms_norm_q8_1")?,
            rms_norm_q8_1: m.function("k_rms_norm_q8_1")?,
            rope_dsv41_to_q8_1: m.function("k_rope_dsv41_to_q8_1")?,
            rope_q_kv_write_raw_f16: m.function("k_rope_q_kv_write_raw_f16")?,
            dsv41_attn_mqa_f16: m.function("k_dsv41_attn_mqa_f16")?,
            dsv41_attn_split_reduce: m.function("k_dsv41_attn_split_reduce")?,
            gemv_q5_k_q8_1: m.function("k_gemv_q5_k_q8_1")?,
            gemv_q5_k_q8_1_mt_2rows: m.function("k_gemv_q5_k_q8_1_mt_2rows")?,
            gemv_q5_k_q8_1_splitk: m.function("k_gemv_q5_k_q8_1_splitk")?,
            gemv_q5_k_q8_1_m1_2rows: m.function("k_gemv_q5_k_q8_1_m1_2rows")?,
            gemv_q5_k_q8_1_m1_2rows_halfk: m.function("k_gemv_q5_k_q8_1_m1_2rows_halfk")?,
            gemv_q5_k_q8_1_m1_splitk: m.function("k_gemv_q5_k_q8_1_m1_splitk")?,
            q5_k_gate_up_swiglu_m1: m.function("k_q5_k_gate_up_swiglu_m1")?,
            q5_k_gate_up_swiglu_q8_mt: m.function("k_q5_k_gate_up_swiglu_q8_mt")?,
            grouped_gemv_q5_k_q8_1: m.function("k_grouped_gemv_q5_k_q8_1")?,
            grouped_gemv_q5_k_q8_1_mt_2rows: m.function("k_grouped_gemv_q5_k_q8_1_mt_2rows")?,
            grouped_gemv_q5_k_q8_1_m1: m.function("k_grouped_gemv_q5_k_q8_1_m1")?,
            gemv_q6_k_q8_1: m.function("k_gemv_q6_k_q8_1")?,
            gemv_q6_k_q8_1_m1: m.function("k_gemv_q6_k_q8_1_m1")?,
            gemv_q6_k_q8_1_mt_2rows: m.function("k_gemv_q6_k_q8_1_mt_2rows")?,
            gemv_q6_k_q8_1_m1_splitk: m.function("k_gemv_q6_k_q8_1_m1_splitk")?,
            gemv_q6_k_f32: m.function("k_gemv_q6_k_f32")?,
            dequant_q6_k_f16: m.function("k_dequant_q6_k_f16")?,
            grouped_gemv_q6_k_q8_1: m.function("k_grouped_gemv_q6_k_q8_1")?,
            grouped_gemv_q6_k_q8_1_mt_2rows: m.function("k_grouped_gemv_q6_k_q8_1_mt_2rows")?,
            grouped_gemv_q6_k_f32: m.function("k_grouped_gemv_q6_k_f32")?,
            grouped_gemv_q8_0_q8_1: m.function("k_grouped_gemv_q8_0_q8_1")?,
            grouped_gemv_q8_0_f32: m.function("k_grouped_gemv_q8_0_f32")?,
            grouped_gemv_q8_0_soa_f32: m.function("k_grouped_gemv_q8_0_soa_f32")?,
            grouped_gemv_q8_0_soa_q8_1_mt: m.function("k_grouped_gemv_q8_0_soa_q8_1_mt")?,
            grouped_gemv_q8_0_soa_q8_1_mt_2rows: m.function("k_grouped_gemv_q8_0_soa_q8_1_mt_2rows")?,
            gemv_q8_0_q8_1: m.function("k_gemv_q8_0_q8_1")?,
            gemv_q8_0_q8_1_splitk: m.function("k_gemv_q8_0_q8_1_splitk")?,
            gemv_q8_0_q8_1_m1: m.function("k_gemv_q8_0_q8_1_m1")?,
            gemv_q8_0_q8_1_m1_2rows: m.function("k_gemv_q8_0_q8_1_m1_2rows")?,
            gemv_q8_0_q8_1_m1_splitk: m.function("k_gemv_q8_0_q8_1_m1_splitk")?,
            gemv_iq2_xxs_q8_1: m.function("k_gemv_iq2_xxs_q8_1")?,
            gemv_iq2_xs_q8_1: m.function("k_gemv_iq2_xs_q8_1")?,
            gemv_iq2_s_q8_1: m.function("k_gemv_iq2_s_q8_1")?,
            gemv_iq3_xxs_q8_1: m.function("k_gemv_iq3_xxs_q8_1")?,
            gemv_iq3_s_q8_1: m.function("k_gemv_iq3_s_q8_1")?,
            gemv_q3_k_q8_1: m.function("k_gemv_q3_k_q8_1")?,
            gemv_mxfp4_q8_1: m.function("k_gemv_mxfp4_q8_1")?,
            gemv_iq1_m_q8_1: m.function("k_gemv_iq1_m_q8_1")?,
            moe6_iq2_xxs_gate_up_swiglu: m.function("k_moe6_iq2_xxs_gate_up_swiglu")?,
            moe6_iq2_xxs_down_add: m.function("k_moe6_iq2_xxs_down_add")?,
            moe6_iq2_xs_gate_up_swiglu: m.function("k_moe6_iq2_xs_gate_up_swiglu")?,
            moe6_iq2_xs_down_add: m.function("k_moe6_iq2_xs_down_add")?,
            moe6_iq2_s_gate_up_swiglu: m.function("k_moe6_iq2_s_gate_up_swiglu")?,
            moe6_iq2_s_down_add: m.function("k_moe6_iq2_s_down_add")?,
            moe6_iq3_xxs_gate_up_swiglu: m.function("k_moe6_iq3_xxs_gate_up_swiglu")?,
            moe6_iq3_xxs_down_add: m.function("k_moe6_iq3_xxs_down_add")?,
            moe6_iq3_s_gate_up_swiglu: m.function("k_moe6_iq3_s_gate_up_swiglu")?,
            moe6_iq3_s_down_add: m.function("k_moe6_iq3_s_down_add")?,
            moe6_q3_k_gate_up_swiglu: m.function("k_moe6_q3_k_gate_up_swiglu")?,
            moe6_q3_k_down_add: m.function("k_moe6_q3_k_down_add")?,
            moe6_mxfp4_gate_up_swiglu: m.function("k_moe6_mxfp4_gate_up_swiglu")?,
            moe6_mxfp4_down_add: m.function("k_moe6_mxfp4_down_add")?,
            moe6_iq1_m_gate_up_swiglu: m.function("k_moe6_iq1_m_gate_up_swiglu")?,
            moe6_iq1_m_down_add: m.function("k_moe6_iq1_m_down_add")?,
            moe6_iq1_m_gate_up_swiglu_q8: m.function("k_moe6_iq1_m_gate_up_swiglu_q8")?,
            moe6_iq1_m_down_add_p4: m.function("k_moe6_iq1_m_down_add_p4")?,
            moe6_reduce_add: m.function("k_moe6_reduce_add")?,
            moe_grouped_iq1_m_gate_up_swiglu_q8: m.function("k_moe_grouped_iq1_m_gate_up_swiglu_q8")?,
            moe_grouped_iq1_m_down_scatter_add: m.function("k_moe_grouped_iq1_m_down_scatter_add")?,
            moe_grouped_iq2_xxs_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_xxs_gate_up_swiglu_q8")?,
            moe_grouped_iq2_xxs_down_scatter_add: m.function("k_moe_grouped_iq2_xxs_down_scatter_add")?,
            moe_grouped_iq2_xs_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_xs_gate_up_swiglu_q8")?,
            moe_grouped_iq2_xs_down_scatter_add: m.function("k_moe_grouped_iq2_xs_down_scatter_add")?,
            moe_grouped_iq2_s_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_s_gate_up_swiglu_q8")?,
            moe_grouped_iq2_s_down_scatter_add: m.function("k_moe_grouped_iq2_s_down_scatter_add")?,
            moe_grouped_iq3_xxs_gate_up_swiglu_q8: m.function("k_moe_grouped_iq3_xxs_gate_up_swiglu_q8")?,
            moe_grouped_iq3_xxs_down_scatter_add: m.function("k_moe_grouped_iq3_xxs_down_scatter_add")?,
            moe_grouped_iq3_s_gate_up_swiglu_q8: m.function("k_moe_grouped_iq3_s_gate_up_swiglu_q8")?,
            moe_grouped_iq3_s_down_scatter_add: m.function("k_moe_grouped_iq3_s_down_scatter_add")?,
            moe_grouped_q3_k_gate_up_swiglu_q8: m.function("k_moe_grouped_q3_k_gate_up_swiglu_q8")?,
            moe_grouped_q3_k_down_scatter_add: m.function("k_moe_grouped_q3_k_down_scatter_add")?,
            moe_grouped_mxfp4_gate_up_swiglu_q8: m.function("k_moe_grouped_mxfp4_gate_up_swiglu_q8")?,
            moe_grouped_mxfp4_down_scatter_add: m.function("k_moe_grouped_mxfp4_down_scatter_add")?,
            dequant_iq2_xxs_f16: m.function("k_dequant_iq2_xxs_f16")?,
            dequant_iq2_xs_f16: m.function("k_dequant_iq2_xs_f16")?,
            dequant_iq2_s_f16: m.function("k_dequant_iq2_s_f16")?,
            dequant_iq3_xxs_f16: m.function("k_dequant_iq3_xxs_f16")?,
            dequant_iq3_s_f16: m.function("k_dequant_iq3_s_f16")?,
            dequant_q3_k_f16: m.function("k_dequant_q3_k_f16")?,
            dequant_mxfp4_f16: m.function("k_dequant_mxfp4_f16")?,
            dequant_iq1_m_f16: m.function("k_dequant_iq1_m_f16")?,
            gather_rows_f32: m.function("k_gather_rows_f32")?,
            gather_rows_f16: m.function("k_gather_rows_f16")?,
            weighted_add_rows: m.function("k_weighted_add_rows")?,

            gemv_q5_k_f32: m.function("k_gemv_q5_k_f32")?,
            grouped_gemv_q5_k_f32: m.function("k_grouped_gemv_q5_k_f32")?,
            dequant_q5_k_f16: m.function("k_dequant_q5_k_f16")?,
            gemv_q8_0_f32: m.function("k_gemv_q8_0_f32")?,
            dequant_q8_0_f16: m.function("k_dequant_q8_0_f16")?,
            gemv_bf16_f32: m.function("k_gemv_bf16_f32")?,
            gemv_bf16_f32_vec: m.function("k_gemv_bf16_f32_vec")?,
            gemv_bf16_f32_m1_vec: m.function("k_gemv_bf16_f32_m1_vec")?,
            gemv_bf16_f32_m1_add: m.function("k_gemv_bf16_f32_m1_add")?,
            dequant_bf16_f16: m.function("k_dequant_bf16_f16")?,
            gemv_f32_f32: m.function("k_gemv_f32_f32")?,
            gemv_f32_f32_splitk4_rmsnorm: m.function("k_gemv_f32_f32_splitk4_rmsnorm")?,
            reduce_splitk_rmsnorm_f32: m.function("k_reduce_splitk_rmsnorm_f32")?,
            reduce_splitk_rmsnorm_hc_mix_m1: m.function("k_reduce_splitk_rmsnorm_hc_mix_m1")?,
            gemv_f32_f32_splitk_rmsnorm_mt: m.function("k_gemv_f32_f32_splitk_rmsnorm_mt")?,
            reduce_splitk_rmsnorm_hc_mix_mt: m.function("k_reduce_splitk_rmsnorm_hc_mix_mt")?,
            gemv_f32_f32_batched: m.function("k_gemv_f32_f32_batched")?,
            f32_to_f16: m.function("k_f32_to_f16")?,
            rms_norm_f32: m.function("k_rms_norm_f32")?,
            rope_dsv41: m.function("k_rope_dsv41")?,
            rope_dsv41_to_f16: m.function("k_rope_dsv41_to_f16")?,
            hc_init: m.function("k_hc_init")?,
            hc_take0: m.function("k_hc_take0")?,
            hc_mix_sinkhorn: m.function("k_hc_mix_sinkhorn")?,
            hc_pre: m.function("k_hc_pre")?,
            hc_post: m.function("k_hc_post")?,
            hc_post_inplace: m.function("k_hc_post_inplace")?,
            engram_apply: m.function("k_engram_apply")?,
            swiglu_clamp: m.function("k_swiglu_clamp")?,
            swiglu_clamp_f16: m.function("k_swiglu_clamp_f16")?,
            add_inplace: m.function("k_add_inplace")?,
            scale_inplace: m.function("k_scale_inplace")?,
            moe_route: m.function("k_moe_route")?,
            moe_route_fast: m.function("k_moe_route_fast")?,
            moe_route_warp: m.function("k_moe_route_warp")?,
            moe_route_warp_ddio: m.function("k_moe_route_warp_ddio")?,
            moe_route_steer: m.function("k_moe_route_steer")?,
            moe_route_fast_steer: m.function("k_moe_route_fast_steer")?,
            moe_route_warp_steer: m.function("k_moe_route_warp_steer")?,
            dsv41_mla_latent_frontend: m.function("k_dsv41_mla_latent_frontend")?,
            kv_write_raw_f16: m.function("k_kv_write_raw_f16")?,
            compress_r2_finish: m.function("k_compress_r2_finish")?,
            pack_comp_cache_f16: m.function("k_pack_comp_cache_f16")?,
            fill_neg_inf: m.function("k_fill_neg_inf")?,
            indexer_reduce_relu_w: m.function("k_indexer_reduce_relu_w")?,
            lightning_indexer_score: m.function("k_lightning_indexer_score")?,
            lightning_indexer_score_cand: m.function("k_lightning_indexer_score_cand")?,
            lightning_indexer_score_fast: m.function("k_lightning_indexer_score_fast")?,
            lightning_indexer_score_cand_fast: m.function("k_lightning_indexer_score_cand_fast")?,
            cand_pool_topk: m.function("k_cand_pool_topk")?,
            indexer_topk_sort: m.function("k_indexer_topk_sort")?,
            gather_attn_kv_f16: m.function("k_gather_attn_kv_f16")?,
            attn_softmax_sinks_f16: m.function("k_attn_softmax_sinks_f16")?,
            gather_raw_span_f16: m.function("k_gather_raw_span_f16")?,
            attn_softmax_sinks_swa_f16: m.function("k_attn_softmax_sinks_swa_f16")?,
            dsv41_attn_f16: m.function("k_dsv41_attn_f16")?,

            dequant_q8_0_soa_f16: m.function("k_dequant_q8_0_soa_f16")?,
            gemv_q8_0_soa_f32: m.function("k_gemv_q8_0_soa_f32")?,
            gemv_q8_0_soa_q8_1_m1_sk2: m.function("k_gemv_q8_0_soa_q8_1_m1_sk2")?,
            gemv_q8_0_soa_q8_1_m1_2rows: m.function("k_gemv_q8_0_soa_q8_1_m1_2rows")?,
            gemv_q8_0_soa_pair_m1: m.function("k_gemv_q8_0_soa_pair_m1")?,
            gemv_q8_0_soa_q8_1_mt: m.function("k_gemv_q8_0_soa_q8_1_mt")?,
            gemv_q8_0_soa_q8_1_mt_2rows: m.function("k_gemv_q8_0_soa_q8_1_mt_2rows")?,
            q8_0_soa_gate_up_swiglu_q8_m1: m.function("k_q8_0_soa_gate_up_swiglu_q8_m1")?,
            q8_0_soa_gate_up_swiglu_q8_mt: m.function("k_q8_0_soa_gate_up_swiglu_q8_mt")?,
            q5_k_gate_up_swiglu_m1_sk5: m.function("k_q5_k_gate_up_swiglu_m1_sk5")?,
            gemv_q5_k_q8_1_m1_2rows_sk3: m.function("k_gemv_q5_k_q8_1_m1_2rows_sk3")?,
            gemv_q5_k_q8_1_m1_2rows_sk4: m.function("k_gemv_q5_k_q8_1_m1_2rows_sk4")?,
            grouped_gemv_q5_k_q8_1_m1_q8out: m.function("k_grouped_gemv_q5_k_q8_1_m1_q8out")?,
            hc_post_inplace_pre_rms_norm_q8_1: m.function("k_hc_post_inplace_pre_rms_norm_q8_1")?,
            gemv_bf16_f32_m1_3rows: m.function("k_gemv_bf16_f32_m1_3rows")?,
            dsv41_attn_mqa_tc_f16: m.function("k_dsv41_attn_mqa_tc_f16")?,
            dsv41_attn_split_reduce_f16: m.function("k_dsv41_attn_split_reduce_f16")?,
            moe6_iq1_m_gate_up_swiglu_q8_r2: m.function("k_moe6_iq1_m_gate_up_swiglu_q8_r2")?,
            moe6_iq1_m_down_p4_r2: m.function("k_moe6_iq1_m_down_p4_r2")?,
            moe6_iq2_xxs_down_p4_r2: m.function("k_moe6_iq2_xxs_down_p4_r2")?,
            moe6_iq2_xs_down_p4_r2: m.function("k_moe6_iq2_xs_down_p4_r2")?,
            pool_mhc_mean: m.function("k_pool_mhc_mean")?,
            dspark_attn_bidir_swa: m.function("k_dspark_attn_bidir_swa")?,

            repack_iq1_m_soa16: m.function("k_repack_iq1_m_soa16")?,
            repack_iq2_xxs_soa16: m.function("k_repack_iq2_xxs_soa16")?,
            repack_iq2_xs_soa16: m.function("k_repack_iq2_xs_soa16")?,
            repack_iq2_s_soa16: m.function("k_repack_iq2_s_soa16")?,
            repack_iq3_xxs_soa16: m.function("k_repack_iq3_xxs_soa16")?,
            repack_iq3_s_soa16_oop: m.function("k_repack_iq3_s_soa16_oop")?,
            repack_q3_k_soa16_oop: m.function("k_repack_q3_k_soa16_oop")?,
            repack_mxfp4_soa16_oop: m.function("k_repack_mxfp4_soa16_oop")?,
            repack_r4_to_soa16_iq1_m: m.function("k_repack_r4_to_soa16_iq1_m")?,
            repack_r4_to_soa16_iq2_xxs: m.function("k_repack_r4_to_soa16_iq2_xxs")?,
            repack_r4_to_soa16_iq2_xs: m.function("k_repack_r4_to_soa16_iq2_xs")?,
            repack_r4_to_soa16_iq2_s: m.function("k_repack_r4_to_soa16_iq2_s")?,
            repack_r4_to_soa16_iq3_xxs: m.function("k_repack_r4_to_soa16_iq3_xxs")?,
            repack_r4_to_soa16_iq3_s: m.function("k_repack_r4_to_soa16_iq3_s")?,
            repack_r4_to_soa16_q3_k: m.function("k_repack_r4_to_soa16_q3_k")?,
            repack_r4_to_soa16_mxfp4: m.function("k_repack_r4_to_soa16_mxfp4")?,
            moe6_iq1_m_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq1_m_soa16_gate_up_swiglu_q8")?,
            moe6_iq1_m_soa16_down_p4: m.function("k_moe6_iq1_m_soa16_down_p4")?,
            moe6_iq2_xxs_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq2_xxs_soa16_gate_up_swiglu_q8")?,
            moe6_iq2_xxs_soa16_down_p4: m.function("k_moe6_iq2_xxs_soa16_down_p4")?,
            moe6_iq2_xs_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq2_xs_soa16_gate_up_swiglu_q8")?,
            moe6_iq2_xs_soa16_down_p4: m.function("k_moe6_iq2_xs_soa16_down_p4")?,
            moe6_iq2_s_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq2_s_soa16_gate_up_swiglu_q8")?,
            moe6_iq2_s_soa16_down_p4: m.function("k_moe6_iq2_s_soa16_down_p4")?,
            moe6_iq3_xxs_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq3_xxs_soa16_gate_up_swiglu_q8")?,
            moe6_iq3_xxs_soa16_down_p4: m.function("k_moe6_iq3_xxs_soa16_down_p4")?,
            moe6_iq3_s_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq3_s_soa16_gate_up_swiglu_q8")?,
            moe6_iq3_s_soa16_down_p4: m.function("k_moe6_iq3_s_soa16_down_p4")?,
            moe6_q3_k_soa16_gate_up_swiglu_q8: m.function("k_moe6_q3_k_soa16_gate_up_swiglu_q8")?,
            moe6_q3_k_soa16_down_p4: m.function("k_moe6_q3_k_soa16_down_p4")?,
            moe6_mxfp4_soa16_gate_up_swiglu_q8: m.function("k_moe6_mxfp4_soa16_gate_up_swiglu_q8")?,
            moe6_mxfp4_soa16_down_p4: m.function("k_moe6_mxfp4_soa16_down_p4")?,
            moe_grouped_iq1_m_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq1_m_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq1_m_soa16_down_scatter_add: m.function("k_moe_grouped_iq1_m_soa16_down_scatter_add")?,
            moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq2_xxs_soa16_down_scatter_add: m.function("k_moe_grouped_iq2_xxs_soa16_down_scatter_add")?,
            moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq2_xs_soa16_down_scatter_add: m.function("k_moe_grouped_iq2_xs_soa16_down_scatter_add")?,
            moe_grouped_iq2_s_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_s_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq2_s_soa16_down_scatter_add: m.function("k_moe_grouped_iq2_s_soa16_down_scatter_add")?,
            moe_grouped_iq3_xxs_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq3_xxs_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq3_xxs_soa16_down_scatter_add: m.function("k_moe_grouped_iq3_xxs_soa16_down_scatter_add")?,
            moe_grouped_iq3_s_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq3_s_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq3_s_soa16_down_scatter_add: m.function("k_moe_grouped_iq3_s_soa16_down_scatter_add")?,
            moe_grouped_q3_k_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_q3_k_soa16_gate_up_swiglu_q8")?,
            moe_grouped_q3_k_soa16_down_scatter_add: m.function("k_moe_grouped_q3_k_soa16_down_scatter_add")?,
            moe_grouped_mxfp4_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_mxfp4_soa16_gate_up_swiglu_q8")?,
            moe_grouped_mxfp4_soa16_down_scatter_add: m.function("k_moe_grouped_mxfp4_soa16_down_scatter_add")?,
            gemv_iq1_m_soa16_q8_1: m.function("k_gemv_iq1_m_soa16_q8_1")?,
            gemv_iq2_xxs_soa16_q8_1: m.function("k_gemv_iq2_xxs_soa16_q8_1")?,
            gemv_iq2_xs_soa16_q8_1: m.function("k_gemv_iq2_xs_soa16_q8_1")?,
            gemv_iq2_s_soa16_q8_1: m.function("k_gemv_iq2_s_soa16_q8_1")?,
            gemv_iq3_xxs_soa16_q8_1: m.function("k_gemv_iq3_xxs_soa16_q8_1")?,
            gemv_iq3_s_soa16_q8_1: m.function("k_gemv_iq3_s_soa16_q8_1")?,
            gemv_q3_k_soa16_q8_1: m.function("k_gemv_q3_k_soa16_q8_1")?,
            gemv_mxfp4_soa16_q8_1: m.function("k_gemv_mxfp4_soa16_q8_1")?,
            dequant_iq1_m_soa16_f16: m.function("k_dequant_iq1_m_soa16_f16")?,
            dequant_iq2_xxs_soa16_f16: m.function("k_dequant_iq2_xxs_soa16_f16")?,
            dequant_iq2_xs_soa16_f16: m.function("k_dequant_iq2_xs_soa16_f16")?,
            dequant_iq2_s_soa16_f16: m.function("k_dequant_iq2_s_soa16_f16")?,
            dequant_iq3_xxs_soa16_f16: m.function("k_dequant_iq3_xxs_soa16_f16")?,
            dequant_iq3_s_soa16_f16: m.function("k_dequant_iq3_s_soa16_f16")?,
            dequant_q3_k_soa16_f16: m.function("k_dequant_q3_k_soa16_f16")?,
            dequant_mxfp4_soa16_f16: m.function("k_dequant_mxfp4_soa16_f16")?,
        })
    }
}

impl Dsv41Runtime {
    pub fn load(model_path: &Path, max_ctx: usize) -> Result<Self, String> {
        let rt_cfg = Dsv41RuntimeConfig::from_env()?;
        Self::load_with_options(model_path, max_ctx, rt_cfg.vram_cache_mib)
    }

    pub fn load_with_options(
        model_path: &Path,
        max_ctx: usize,
        vram_cache_mib: Option<usize>,
    ) -> Result<Self, String> {
        let rt_cfg = Dsv41RuntimeConfig::from_env()?;
        Self::load_with_config(
            model_path,
            Dsv41RuntimeOptions {
                max_ctx,
                max_slots: 1,
                vram_cache_mib,
                prefill_pcie_frac: None,
                expert_profile_path: rt_cfg.expert_profile_path,
                record_profile_path: rt_cfg.record_profile_path,
                ..Default::default()
            },
        )
    }

    pub fn load_with_config(
        model_path: &Path,
        opts: Dsv41RuntimeOptions,
    ) -> Result<Self, String> {
        Self::load_with_config_and_engram(model_path, opts, None)
    }

    pub fn load_with_config_and_engram(
        model_path: &Path,
        opts: Dsv41RuntimeOptions,
        engram_gguf_override: Option<&Path>,
    ) -> Result<Self, String> {
        let mut rt_cfg = Dsv41RuntimeConfig::from_env()?;
        if opts.draft_shortlist_path.is_some() {
            rt_cfg.dspark_shortlist_path = opts.draft_shortlist_path.clone();
        }
        let engram_gguf_path = engram_gguf_override
            .map(Path::to_path_buf)
            .or_else(|| rt_cfg.engram_gguf.clone());
        rt_cfg.engram_gguf = engram_gguf_path.clone();
        let max_ctx = opts.max_ctx;
        if max_ctx == 0 || max_ctx > 1_048_576 {
            return Err(format!("invalid max_ctx {max_ctx} (expected 1..=1048576)"));
        }
        let max_slots = opts.max_slots;
        if max_slots == 0 || max_slots > DSV41_MAX_SPEC_M {
            return Err(format!(
                "invalid max_slots {max_slots} (expected 1..={DSV41_MAX_SPEC_M})"
            ));
        }
        let vram_cache_mib = opts.vram_cache_mib;
        let t0 = Instant::now();
        let spec_wants_dspark = rt_cfg.spec_mode_wants_dspark;
        let dspark_gguf_present = spec_wants_dspark
            && rt_cfg
                .dspark_gguf
                .as_ref()
                .is_some_and(|p| !p.as_os_str().is_empty() && p.is_file());
        let pre_dspark_zone_a_avail_mib =
            linux_zone_a_mem_bytes().map(|(_, avail)| avail / (1024 * 1024));
        let dspark_r4_preload = if rt_cfg.dspark_q2k_r4 && dspark_gguf_present {
            rt_cfg
                .dspark_gguf
                .as_ref()
                .map(|p| crate::dspark::spawn_dspark_r4_preload(p.clone()))
        } else {
            None
        };

        let max_chunk = DEFAULT_MAX_CHUNK;
        let cpu_threads = rt_cfg.cpu_threads;
        let (ptx_res, init_res) = std::thread::scope(|s| {
            let ptx_handle = s.spawn(load_or_compile_dsv41_ptx);
            let main_res = (|| -> Result<_, String> {
                let model = if let Some(ep) = engram_gguf_path.as_deref() {
                    GgufModel::open_with_extra_shards(model_path, &[ep]).map_err(|e| {
                        format!(
                            "failed opening GGUF {} with engram shard {}: {e}",
                            model_path.display(),
                            ep.display()
                        )
                    })?
                } else {
                    GgufModel::open(model_path).map_err(|e| {
                        format!("failed opening GGUF {}: {e}", model_path.display())
                    })?
                };
                let cfg = Dsv41Config::from_gguf(&model)
                    .map_err(|e| format!("failed parsing dsv41 config: {e}"))?;

                let mut moe = CpuMoeExperts::from_gguf_with_config(&model, &cfg, max_chunk, &rt_cfg)
                    .map_err(|e| format!("failed initializing CpuMoeExperts: {e}"))?;
                let detected_dax = moe.backing_is_dax();
                let resolved_dax = match rt_cfg.backing_storage {
                    BackingStoragePolicy::Auto => detected_dax,
                    BackingStoragePolicy::Dax => true,
                    BackingStoragePolicy::PageCache => false,
                };
                moe.set_backing_is_dax(resolved_dax);
                let pool = Dsv41CpuPool::global(cpu_threads);

                let ctx = CudaContext::new(0)?;
                ctx.set_current()?;
                let stream = ctx.new_stream()?;
                let stream_d2h = ctx.new_stream()?;
                let stream_pcie = ctx.new_stream()?;
                let stream_soa_repack = ctx.new_stream()?;
                let ev_router_ready = ctx.new_event()?;
                let ev_d2h_done = ctx.new_event()?;
                let ev_soa_repack = ctx.new_event()?;
                let ev_pcie_ready = [
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                ];
                let ev_pcie_done = [
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                ];
                let ev_pcie_h2d_done = [
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                ];
                for i in 0..4 {
                    ev_pcie_done[i].record(&stream)?;
                    ev_pcie_h2d_done[i].record(&stream_pcie)?;
                }
                let cublas = CublasHandle::new()?;
                Ok((
                    model,
                    cfg,
                    moe,
                    detected_dax,
                    pool,
                    ctx,
                    stream,
                    stream_d2h,
                    stream_pcie,
                    stream_soa_repack,
                    ev_router_ready,
                    ev_d2h_done,
                    ev_soa_repack,
                    ev_pcie_ready,
                    ev_pcie_done,
                    ev_pcie_h2d_done,
                    cublas,
                ))
            })();
            let ptx_out = match ptx_handle.join() {
                Ok(r) => r,
                Err(_) => Err("dsv41 PTX compilation thread panicked".to_string()),
            };
            (ptx_out, main_res)
        });
        let (
            model,
            cfg,
            mut moe,
            detected_dax,
            pool,
            ctx,
            stream,
            stream_d2h,
            stream_pcie,
            stream_soa_repack,
            ev_router_ready,
            ev_d2h_done,
            ev_soa_repack,
            ev_pcie_ready,
            ev_pcie_done,
            ev_pcie_h2d_done,
            cublas,
        ) = init_res?;
        let ptx = ptx_res?;
        let module = ctx.load_ptx(&ptx)?;
        let kernels = Kernels::load(&module)?;
        let lora_ptx = Dsv41LoraPtx::from_module(&module)?;
        let compact_shortlist_ptx = Dsv41CompactShortlistPtx::from_module(&module)?;

        let d_iq1s_grid = ctx.alloc_bytes(IQ1S_GRID.len() * 8)?;
        d_iq1s_grid.upload_async(&IQ1S_GRID, &stream)?;
        let d_iq2xxs_grid = ctx.alloc_bytes(IQ2XXS_GRID.len() * 8)?;
        d_iq2xxs_grid.upload_async(&IQ2XXS_GRID, &stream)?;
        let tex_iq2xxs_grid = ctx.create_tex1d_u32x2(&d_iq2xxs_grid, IQ2XXS_GRID.len())?;
        let d_iq2xs_grid = ctx.alloc_bytes(IQ2XS_GRID.len() * 8)?;
        d_iq2xs_grid.upload_async(&IQ2XS_GRID, &stream)?;
        let d_iq2s_grid = ctx.alloc_bytes(IQ2S_GRID.len() * 8)?;
        d_iq2s_grid.upload_async(&IQ2S_GRID, &stream)?;
        let d_iq3xxs_grid = ctx.alloc_bytes(IQ3XXS_GRID.len() * 4)?;
        d_iq3xxs_grid.upload_async(&IQ3XXS_GRID, &stream)?;
        let d_iq3s_grid = ctx.alloc_bytes(IQ3S_GRID.len() * 4)?;
        d_iq3s_grid.upload_async(&IQ3S_GRID, &stream)?;
        let d_ksigns_iq2xs = ctx.alloc_bytes(KSIGNS_IQ2XS.len())?;
        d_ksigns_iq2xs.upload_async(&KSIGNS_IQ2XS, &stream)?;

        let opt_r2_moe6 = rt_cfg.opt_r2_moe6;
        let opt_r2_q5k = rt_cfg.opt_r2_q5k;
        let opt_r2_hc = rt_cfg.opt_r2_hc;
        let opt_r2_attn = rt_cfg.opt_r2_attn;
        let opt_r2_q80 = rt_cfg.opt_r2_q80;
        let opt_gpu_soa_req = rt_cfg.opt_gpu_soa;
        let max_moe_blk_bytes = moe
            .layers
            .iter()
            .flat_map(|l| [l.gate_ty, l.up_ty, l.down_ty])
            .map(|ty| match ty {
                GgmlType::IQ1_M => 56usize,
                GgmlType::IQ2_XXS => 66usize,
                GgmlType::IQ2_XS => 74usize,
                GgmlType::IQ2_S => 82usize,
                GgmlType::IQ3_XXS => 98usize,
                GgmlType::IQ3_S | GgmlType::Q3_K | GgmlType::MXFP4 => 0usize,
                _ => usize::MAX / 32,
            })
            .max()
            .unwrap_or(74);
        let opt_gpu_soa = opt_gpu_soa_req
            && (cfg.n_ff_exp & 63) == 0
            && (cfg.n_embd & 63) == 0
            && (cfg.n_embd & 255) == 0
            && (cfg.n_ff_exp & 255) == 0
            && 16usize
                .saturating_mul(cfg.n_embd >> 8)
                .saturating_mul(max_moe_blk_bytes)
                <= 49152
            && 16usize
                .saturating_mul(cfg.n_ff_exp >> 8)
                .saturating_mul(max_moe_blk_bytes)
                <= 49152
            && moe.layers.iter().all(|l| {
                matches!(
                    l.gate_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::Q3_K
                        | GgmlType::MXFP4
                ) && matches!(
                    l.up_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::Q3_K
                        | GgmlType::MXFP4
                ) && matches!(
                    l.down_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::Q3_K
                        | GgmlType::MXFP4
                )
            });
        let needs_oop_soa_scratch = opt_gpu_soa
            && moe.layers.iter().any(|l| {
                matches!(l.gate_ty, GgmlType::IQ3_S | GgmlType::Q3_K | GgmlType::MXFP4)
                    || matches!(l.up_ty, GgmlType::IQ3_S | GgmlType::Q3_K | GgmlType::MXFP4)
                    || matches!(l.down_ty, GgmlType::IQ3_S | GgmlType::Q3_K | GgmlType::MXFP4)
            });
        let max_oop_mat_bytes = moe
            .layers
            .iter()
            .flat_map(|l| [l.gate_mat_bytes, l.up_mat_bytes, l.down_mat_bytes])
            .max()
            .unwrap_or(0);
        let d_soa_repack_scratch = if needs_oop_soa_scratch && max_oop_mat_bytes > 0 {
            Some(ctx.alloc_bytes(max_oop_mat_bytes)?)
        } else {
            None
        };
        let d_pcie_soa_scratch = if needs_oop_soa_scratch && max_oop_mat_bytes > 0 {
            Some(ctx.alloc_bytes(max_oop_mat_bytes)?)
        } else {
            None
        };

        let mut weight_bufs = Vec::new();
        let mut trunk_vram_bytes = 0usize;
        let mut trunk_host_ranges: Vec<(usize, usize)> = Vec::new();
        let mut soa_scratch = Vec::<u8>::new();

        let mut upload_with_groups = |name: &str,
                                      soa_groups: usize,
                                      bufs: &mut Vec<CudaBuffer>,
                                      vram_sum: &mut usize,
                                      host_ranges: &mut Vec<(usize, usize)>|
         -> Result<DevWeight, String> {
            let info = model
                .tensor_info(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let raw = model
                .tensor_bytes(name)
                .ok_or_else(|| format!("missing bytes for {name}"))?;
            let k_in = info.dims[0] as usize;
            let n_out: usize = info.dims[1..].iter().map(|&x| x as usize).product::<usize>().max(1);
            let buf = ctx.alloc_bytes(raw.len())?;
            let is_q8_0_soa = opt_r2_q80
                && info.ggml_type == GgmlType::Q8_0
                && (k_in & 31) == 0
                && raw.len() == n_out * (k_in >> 5) * 34
                && if soa_groups <= 1 {
                    true
                } else {
                    raw.len() % soa_groups == 0
                        && (raw.len() / soa_groups) % 34 == 0
                        && (raw.len() / soa_groups) % 16 == 0
                };
            if is_q8_0_soa {
                if soa_groups > 1 {
                    repack_q8_0_grouped_to_soa_into(raw, soa_groups, &mut soa_scratch);
                } else {
                    repack_q8_0_to_soa_into(raw, &mut soa_scratch);
                }
                buf.upload_async(&soa_scratch, &stream)?;
                stream.synchronize()?;
            } else {
                buf.upload_async(raw, &stream)?;
            }
            *vram_sum += buf.bytes();
            if !model.tensor_is_dax(name) {
                host_ranges.push((raw.as_ptr() as usize, raw.len()));
            }
            let buf_idx = bufs.len();
            bufs.push(buf);
            Ok(DevWeight {
                buf_idx,
                ty: info.ggml_type,
                n_out,
                k_in,
                is_q8_0_soa,
            })
        };

        let output_norm = upload_with_groups("output_norm.weight", 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
        let output_weight = upload_with_groups("output.weight", 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
        let tok_info = model
            .tensor_info("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let vocab_size = tok_info.dims[1] as usize;
        let token_embd_ty = tok_info.ggml_type;
        if !matches!(
            token_embd_ty,
            GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0 | GgmlType::F16 | GgmlType::BF16 | GgmlType::F32
        ) {
            return Err(format!("unsupported token_embd.weight dtype {token_embd_ty:?}"));
        }
        let engram_ty = model
            .tensor_info("per_layer_token_embd.weight")
            .map(|info| info.ggml_type);
        if let Some(ep) = engram_gguf_path.as_deref() {
            if engram_ty.is_none() {
                return Err(format!(
                    "engram shard {} does not provide per_layer_token_embd.weight",
                    ep.display()
                ));
            }
        }
        if let Some(ety) = engram_ty {
            if cfg.ple_head_dim > 0 {
                engram_row_bytes(ety, cfg.ple_head_dim)
                    .map_err(|e| format!("unsupported per_layer_token_embd.weight dtype {ety:?}: {e}"))?;
            }
        }

        let mut layers = Vec::with_capacity(cfg.block_count);
        let mut host_exp_probs_b = Vec::with_capacity(cfg.block_count);
        for il in 0..cfg.block_count {
            let is_kv_src = cfg.kv_src[il] == il as i32;
            let is_idx_src = cfg.topk_src[il] == il as i32;
            let has_engram = cfg.engram_index(il).is_some();
            let ratio = cfg.compress_ratios[il];

            let attn_norm = upload_with_groups(&format!("blk.{il}.attn_norm.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let attn_sinks = upload_with_groups(&format!("blk.{il}.attn_sinks.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wq_a = upload_with_groups(&format!("blk.{il}.attn_q_a.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let attn_q_a_norm = upload_with_groups(&format!("blk.{il}.attn_q_a_norm.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wq_b = upload_with_groups(&format!("blk.{il}.attn_q_b.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wkv = upload_with_groups(&format!("blk.{il}.attn_kv.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let attn_kv_a_norm = upload_with_groups(&format!("blk.{il}.attn_kv_a_norm.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wo_a = upload_with_groups(&format!("blk.{il}.attn_output_a.weight"), cfg.o_group_count, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wo_b = upload_with_groups(&format!("blk.{il}.attn_output_b.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_attn_fn = upload_with_groups(&format!("blk.{il}.hc_attn_fn.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_attn_base = upload_with_groups(&format!("blk.{il}.hc_attn_base.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_attn_scale = upload_with_groups(&format!("blk.{il}.hc_attn_scale.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_ffn_fn = upload_with_groups(&format!("blk.{il}.hc_ffn_fn.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_ffn_base = upload_with_groups(&format!("blk.{il}.hc_ffn_base.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_ffn_scale = upload_with_groups(&format!("blk.{il}.hc_ffn_scale.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_norm = upload_with_groups(&format!("blk.{il}.ffn_norm.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_gate_inp = upload_with_groups(&format!("blk.{il}.ffn_gate_inp.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let bias_name = format!("blk.{il}.exp_probs_b.bias");
            let exp_probs_b = upload_with_groups(&bias_name, 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            host_exp_probs_b.push(decode_host_f32_tensor(&model, &bias_name, cfg.n_expert)?);
            let ffn_gate_shexp = upload_with_groups(&format!("blk.{il}.ffn_gate_shexp.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_up_shexp = upload_with_groups(&format!("blk.{il}.ffn_up_shexp.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_down_shexp = upload_with_groups(&format!("blk.{il}.ffn_down_shexp.weight"), 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;

            let mut opt_up = |suffix: &str, present: bool| -> Result<Option<DevWeight>, String> {
                if !present {
                    return Ok(None);
                }
                let name = format!("blk.{il}.{suffix}");
                Ok(Some(upload_with_groups(&name, 1, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?))
            };
            let attn_comp_wkv = opt_up("attn_compressor_kv.weight", is_kv_src)?;
            let attn_comp_wgate = opt_up("attn_compressor_gate.weight", is_kv_src && ratio > 1)?;
            let attn_comp_norm = opt_up("attn_compressor_norm.weight", is_kv_src)?;
            let indexer_attn_k = opt_up("indexer.attn_k.weight", is_kv_src)?;
            let indexer_k_norm = opt_up("indexer.k_norm.weight", is_kv_src)?;
            let indexer_attn_q_b = opt_up("indexer.attn_q_b.weight", is_idx_src)?;
            let indexer_proj = opt_up("indexer.proj.weight", is_idx_src)?;
            let engram_kv = opt_up("engram_kv.weight", has_engram)?;
            let engram_gate = opt_up("engram_gate.weight", has_engram)?;

            layers.push(TrunkLayer {
                attn_norm,
                attn_sinks,
                wq_a,
                attn_q_a_norm,
                wq_b,
                wkv,
                attn_kv_a_norm,
                wo_a,
                wo_b,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
                attn_comp_wkv,
                attn_comp_wgate,
                attn_comp_norm,
                indexer_attn_k,
                indexer_k_norm,
                indexer_attn_q_b,
                indexer_proj,
                engram_kv,
                engram_gate,
                wo_b_lora: None,
                ffn_down_shexp_lora: None,
                engram_kv_lora: None,
                ortho_proj: None,
                ortho_proj_host: None,
                router_steer: None,
                cassette_bias: None,
            });
        }

        let (lora_hash, lora_pair_count, lora_skipped_3d_pairs, lora_vram_bytes) =
            if let Some(ref lp) = opts.lora_path {
                let adapter = LoraAdapter::open(lp)?;
                let (pairs, skipped_3d, bytes) = upload_lora_pairs_into_layers(
                    &ctx,
                    &stream,
                    &cfg,
                    &mut layers,
                    &adapter,
                    opts.lora_include_experts,
                )?;
                let hash = if pairs > 0 {
                    adapter.adapter_hash_u64()
                } else {
                    0
                };
                eprintln!(
                    "[ti-dsv41] loaded LoRA {} (pairs={}, skipped_3d={}, vram={:.2} MiB, hash=0x{:016x})",
                    lp.display(),
                    pairs,
                    skipped_3d,
                    (bytes as f64) / (1024.0 * 1024.0),
                    hash
                );
                (hash, pairs, skipped_3d, bytes)
            } else {
                (0u64, 0usize, 0usize, 0usize)
            };

        let raw_ring_size = cfg.sliding_window + ATTN_SUBCHUNK + 32;
        let mut kv = Dsv41KvCache::new(&ctx, max_ctx, raw_ring_size)?;
        kv.reset(&stream)?;
        let mut extra_kv = Vec::with_capacity(max_slots - 1);
        for _ in 1..max_slots {
            let mut slot_kv = Dsv41KvCache::new(&ctx, max_ctx, raw_ring_size)?;
            slot_kv.reset(&stream)?;
            extra_kv.push(slot_kv);
        }

        let d = cfg.n_embd;
        let hc = cfg.hc_mult;
        let n_head = cfg.n_head;
        let ff_exp = cfg.n_ff_exp;
        let n_eng_cols = cfg.ple_n_heads * cfg.ple_head_dim;
        let ple_n_heads = cfg.ple_n_heads.max(1);
        let q8_max_cols = n_head * DSV41_HEAD_DIM;

        let pcie_slot_stride = moe
            .layers
            .iter()
            .map(|l| align256(l.gate_mat_bytes) + align256(l.up_mat_bytes) + align256(l.down_mat_bytes))
            .max()
            .unwrap_or(16 * 1024 * 1024);
        let nb_embd_r4 = d / 256;
        let nb_ff_r4 = ff_exp / 256;
        let max_pcie_r4_bytes = if opt_gpu_soa && rt_cfg.vcache_r4_dma {
            moe.layers
                .iter()
                .filter_map(|l| {
                    let g = r4_matrix_bytes(l.gate_ty, ff_exp, nb_embd_r4)?;
                    let u = r4_matrix_bytes(l.up_ty, ff_exp, nb_embd_r4)?;
                    let dn = r4_matrix_bytes(l.down_ty, d, nb_ff_r4)?;
                    Some(align256(g) + align256(u) + align256(dn))
                })
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let pcie_pin_stride = pcie_slot_stride.max(max_pcie_r4_bytes);

        let w_f16_stage = ctx.alloc_bytes(FP16_STAGE_BYTES)?;
        let x_f16_stage = ctx.alloc_bytes((ATTN_SUBCHUNK * q8_max_cols * 2).max(GPU_MOE_MAX_M * d * 2))?;
        let x_q8_1 = ctx.alloc_bytes(8 * (q8_max_cols / 32) * BLOCK_Q8_1_BYTES)?;
        let cur_q8_1 = ctx.alloc_bytes(8 * (d / 32) * BLOCK_Q8_1_BYTES)?;
        let inp_buf = ctx.alloc_bytes(max_chunk * hc * d * 4)?;
        let sub_inp_tmp = ctx.alloc_bytes(if hc == 4 && (d & 3) == 0 { 16 } else { ATTN_SUBCHUNK * hc * d * 4 })?;
        let cur_f32 = ctx.alloc_bytes((max_chunk * d * 4).max(ATTN_SUBCHUNK * q8_max_cols * 4))?;
        let hc_flat = ctx.alloc_bytes(ATTN_SUBCHUNK * hc * d * 4)?;
        let hc_mixes = ctx.alloc_bytes((ATTN_SUBCHUNK * (2 + hc) * hc * 4).max(8 * 25 * 8 * 4 + 256))?;
        let attn_pre = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let attn_post = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let attn_comb = ctx.alloc_bytes(max_chunk * hc * hc * 4)?;
        let pre_prev = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let ffn_post = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let ffn_comb = ctx.alloc_bytes(max_chunk * hc * hc * 4)?;
        let qr = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.n_lora_q * 4)?;
        let q = ctx.alloc_bytes(ATTN_SUBCHUNK * n_head * DSV41_HEAD_DIM * 4)?;
        let kv_cur = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_HEAD_DIM * 4)?;
        let attn_out = ctx.alloc_bytes(ATTN_SUBCHUNK * n_head * DSV41_HEAD_DIM * 4)?;
        let oa = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.o_group_count * cfg.o_lora_rank * 4)?;
        let comp_kv = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_HEAD_DIM * 4)?;
        let comp_score = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_HEAD_DIM * 4)?;
        let comp_latent = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_HEAD_DIM * 4)?;
        let ik_buf = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_IDX_DIM * 4)?;
        let iq_buf = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.indexer_head_count * DSV41_IDX_DIM * 4)?;
        let iw_buf = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.indexer_head_count * 4)?;
        let idx_scores = ctx.alloc_bytes(IDX_SUBCHUNK * max_ctx * 4)?;
        let cand_blocks = ctx.alloc_bytes(max_chunk * cfg.cand_topk_blocks * 4)?;
        let topk_idx = ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?;
        let shexp_gate = ctx.alloc_bytes(ATTN_SUBCHUNK * ff_exp * 4)?;
        let shexp_up = ctx.alloc_bytes(ATTN_SUBCHUNK * ff_exp * 4)?;
        let gpu_moe_x_tmp = ctx.alloc_bytes(GPU_MOE_MAX_M * d * 4)?;
        let gpu_moe_q8_x = ctx.alloc_bytes(8 * (d / 32) * BLOCK_Q8_1_BYTES)?;
        let gpu_moe_gate = ctx.alloc_bytes(GPU_MOE_MAX_M * ff_exp * 4)?;
        let gpu_moe_up = ctx.alloc_bytes(GPU_MOE_MAX_M * ff_exp * 4)?;
        let gpu_moe_q8_mid = ctx.alloc_bytes(MAX_GROUPED_MOE_SLOTS * (ff_exp / 32) * BLOCK_Q8_1_BYTES)?;
        let gpu_moe_down = ctx.alloc_bytes(GPU_MOE_MAX_M * d * 4)?;
        let d_pcie_scratch = [
            ctx.alloc_bytes(pcie_slot_stride)?,
            ctx.alloc_bytes(pcie_slot_stride)?,
            ctx.alloc_bytes(pcie_slot_stride)?,
            ctx.alloc_bytes(pcie_slot_stride)?,
        ];
        let d_pcie_r4_stage = if max_pcie_r4_bytes > 0 {
            Some(ctx.alloc_bytes(max_pcie_r4_bytes)?)
        } else {
            None
        };
        let dev_row_idxs = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_row_weights = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_moe_descs = ctx.alloc_bytes(MAX_GROUPED_MOE_DESCS * core::mem::size_of::<MoeGroupDesc>())?;
        let moe_logits = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.n_expert * 4)?;
        let dev_topk_ids = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_topk_weights = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_moe_out = ctx.alloc_bytes(max_chunk * d * 4)?;
        let dev_logits = ctx.alloc_bytes(DSV41_MAX_SPEC_M * vocab_size * 4)?;
        let compact_topk_layout = Dsv41CompactLogitsScratchLayout::for_batch(DSV41_MAX_SPEC_M);
        let compact_argmax_layout = Dsv41ArgmaxProbScratchLayout::for_batch(DSV41_MAX_SPEC_M);
        let compact_hist1024_layout = Dsv41Hist1024ScratchLayout::for_batch(DSV41_MAX_SPEC_M);
        let compact_scratch_bytes = compact_topk_layout
            .total_bytes
            .max(compact_argmax_layout.total_bytes)
            .max(compact_hist1024_layout.total_bytes);
        let compact_wire_stride = core::mem::size_of::<Dsv41CompactLogitsWire>()
            .max(core::mem::size_of::<Dsv41ArgmaxProbWire>());
        let compact_out_bytes = DSV41_MAX_SPEC_M * compact_wire_stride;
        let hist1024_out_bytes = DSV41_MAX_SPEC_M * core::mem::size_of::<Dsv41Hist1024Wire>();
        let dev_compact_scratch = ctx.alloc_bytes(compact_scratch_bytes)?;
        let dev_compact_inv_temps = ctx.alloc_bytes(DSV41_MAX_SPEC_M * 4)?;
        let dev_compact_top_ps = ctx.alloc_bytes(DSV41_MAX_SPEC_M * 4)?;
        let dev_compact_top_ks = ctx.alloc_bytes(DSV41_MAX_SPEC_M * 4)?;
        let dev_compact_out = ctx.alloc_bytes(compact_out_bytes)?;
        let dev_hist1024_out = ctx.alloc_bytes(hist1024_out_bytes)?;
        let host_mailbox = MappedHostMailbox::alloc(&ctx)?;
        let d_mailbox_seq_counter = ctx.alloc_bytes(8)?;
        d_mailbox_seq_counter.memset_zero_async(0, 8, &stream)?;
        let dev_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let dev_comp_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let dev_n_vis_r2 = ctx.alloc_bytes(max_chunk * 4)?;
        let dev_n_vis_r1 = ctx.alloc_bytes(max_chunk * 4)?;
        let n_ple = cfg.ple_layers.len().max(1);
        let mut engram_rows_dev = Vec::with_capacity(n_ple);
        let mut pin_engram_rows = Vec::with_capacity(n_ple);
        let mut ev_engram_ready = Vec::with_capacity(n_ple);
        for _ in 0..n_ple {
            engram_rows_dev.push(ctx.alloc_bytes(ATTN_SUBCHUNK * n_eng_cols.max(1) * 4)?);
            pin_engram_rows.push(ctx.alloc_pinned_bytes(max_chunk * n_eng_cols.max(1) * 4)?);
            let ev = ctx.new_event()?;
            ev.record(&stream_pcie)?;
            ev_engram_ready.push(ev);
        }
        let engram_kv_proj = ctx.alloc_bytes(ATTN_SUBCHUNK * (hc + 1) * d * 4)?;
        let d_lora_scales = ctx.alloc_bytes(max_chunk * 4)?;
        let d_proj_scales = ctx.alloc_bytes(max_chunk * 4)?;
        let d_steer_scales = ctx.alloc_bytes(max_chunk * 4)?;

        let pin_emb = ctx.alloc_pinned_bytes(max_chunk * d * 4)?;
        let pin_pos = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_comp_pos = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_n_vis_r2 = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_n_vis_r1 = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_row_idxs = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_row_weights = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_moe_descs = ctx.alloc_pinned_bytes(MAX_GROUPED_MOE_DESCS * core::mem::size_of::<MoeGroupDesc>())?;
        let pin_ids = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_weights = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_moe_logits = ctx.alloc_pinned_bytes(8 * cfg.n_expert * 4)?;
        let pin_cur = ctx.alloc_pinned_bytes(max_chunk * d * 4)?;
        let pin_moe_out = ctx.alloc_pinned_bytes(max_chunk * d * 4)?;
        let pin_logits = ctx.alloc_pinned_bytes(DSV41_MAX_SPEC_M * vocab_size * 4)?;
        let mut pin_compact_inv_temps = ctx.alloc_pinned_bytes(DSV41_MAX_SPEC_M * 4)?;
        let mut pin_compact_top_ps = ctx.alloc_pinned_bytes(DSV41_MAX_SPEC_M * 4)?;
        let mut pin_compact_top_ks = ctx.alloc_pinned_bytes(DSV41_MAX_SPEC_M * 4)?;
        let mut pin_compact_out = ctx.alloc_pinned_bytes(compact_out_bytes)?;
        let mut pin_hist1024_out = ctx.alloc_pinned_bytes(hist1024_out_bytes)?;
        {
            // SAFETY: pin_compact_* and pin_hist1024_out hold their allocated byte sizes.
            unsafe {
                pin_mut_slice::<u8>(&mut pin_compact_inv_temps, DSV41_MAX_SPEC_M * 4).fill(0);
                pin_mut_slice::<u8>(&mut pin_compact_top_ps, DSV41_MAX_SPEC_M * 4).fill(0);
                pin_mut_slice::<u8>(&mut pin_compact_top_ks, DSV41_MAX_SPEC_M * 4).fill(0);
                pin_mut_slice::<u8>(&mut pin_compact_out, compact_out_bytes).fill(0);
                pin_mut_slice::<u8>(&mut pin_hist1024_out, hist1024_out_bytes).fill(0);
            }
        }
        let pin_lora_scales = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_proj_scales = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_steer_scales = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_pcie_stage = [
            ctx.alloc_pinned_bytes(pcie_pin_stride)?,
            ctx.alloc_pinned_bytes(pcie_pin_stride)?,
            ctx.alloc_pinned_bytes(pcie_pin_stride)?,
            ctx.alloc_pinned_bytes(pcie_pin_stride)?,
        ];

        stream.synchronize()?;
        for (ptr, len) in trunk_host_ranges {
            madvise_dontneed(ptr as *const u8, len);
        }

        let expert_profile_path = opts
            .expert_profile_path
            .as_deref()
            .or(rt_cfg.expert_profile_path.as_deref());
        let initial_profile = match expert_profile_path {
            Some(p) if p.is_file() => {
                let c = load_expert_profile(p, cfg.block_count, cfg.n_expert)?;
                eprintln!("[ti-dsv41] loaded expert profile {}", p.display());
                Some(c)
            }
            Some(p) => {
                eprintln!(
                    "[ti-dsv41] expert profile {} not found; continuing unprofiled",
                    p.display()
                );
                None
            }
            None => None,
        };
        let mut vcache = Dsv41Vcache::new_with_config(
            &ctx,
            &moe,
            cfg.n_expert,
            vram_cache_mib,
            pool,
            initial_profile.as_deref(),
            &rt_cfg,
        )?;
        let mut vcache_soa_repacks = 0u64;
        if opt_gpu_soa && vcache.enabled {
            let t_soa = Instant::now();
            for il in 0..cfg.block_count {
                let eids = vcache.first_resident_eids(il, cfg.n_expert);
                for eid in eids {
                    if let Some(loc) = vcache.lookup(il, eid, &moe) {
                        Self::launch_repack_expert_soa(
                            &kernels,
                            loc,
                            ff_exp,
                            d,
                            d_soa_repack_scratch.as_ref(),
                            &stream,
                        )?;
                        vcache_soa_repacks += 1;
                    }
                }
                stream.synchronize()?;
            }
            eprintln!(
                "[ti-dsv41] repacked {} resident vcache experts to SoA16 in {:.1} ms",
                vcache_soa_repacks,
                t_soa.elapsed().as_secs_f64() * 1000.0
            );
        }
        let per_layer_pinned = if vcache.enabled {
            vcache.per_layer_pinned_counts()
        } else {
            Vec::new()
        };
        let non_pinned_r4_bytes = moe.non_vram_r4_footprint_bytes(&per_layer_pinned);
        let model_non_vram_r4_mib = if non_pinned_r4_bytes > 0 {
            Some((non_pinned_r4_bytes.saturating_add(1024 * 1024 - 1)) / (1024 * 1024))
        } else {
            None
        };
        let mut rt_cfg = rt_cfg;
        if dspark_gguf_present && rt_cfg.r4_dspark_reserve_mib.is_none() {
            rt_cfg.r4_dspark_reserve_mib = rt_cfg.dspark_gguf.as_ref().and_then(|p| {
                estimate_dspark_r4_reserve_mib_from_gguf_path(
                    p,
                    rt_cfg.dspark_q2k_r4,
                    detected_dax,
                )
                .or_else(|| {
                    std::fs::metadata(p)
                        .ok()
                        .map(|m| estimate_dspark_r4_reserve_mib_from_file_bytes(m.len()))
                })
            });
        }
        let dspark_res_eff = if dspark_gguf_present {
            rt_cfg
                .r4_dspark_reserve_mib
                .unwrap_or(DEFAULT_R4_DSPARK_RESERVE_MIB)
        } else {
            0
        };
        let post_zone_a_avail_mib =
            linux_zone_a_mem_bytes().map(|(_, avail)| avail / (1024 * 1024));
        let zone_a_avail_mib = effective_pre_dspark_zone_a_avail_mib(
            pre_dspark_zone_a_avail_mib,
            post_zone_a_avail_mib,
            dspark_res_eff,
            dspark_r4_preload.is_some(),
        );
        let r4_plan = compute_r4_budget_plan(
            &rt_cfg,
            R4BudgetInput {
                detected_dax,
                dspark_active: dspark_gguf_present,
                zone_a_avail_mib,
                model_non_vram_r4_mib,
            },
        );
        moe.set_backing_is_dax(r4_plan.effective_dax);
        moe.set_r4_evict_pagecache(r4_plan.evict_pagecache);
        moe.set_r4_optane_max_gb_s(rt_cfg.optane_max_gb_s as f64);
        if rt_cfg.cpu_r4 && !rt_cfg.r4_eager {
            let target_bytes = r4_plan.budget_mib.saturating_mul(1024 * 1024);
            if target_bytes != moe.r4_budget_bytes() {
                moe.set_r4_limits_mode_nolut_cap(
                    target_bytes,
                    rt_cfg.r4_min_hits.max(1),
                    rt_cfg.r4_max_repack_nt,
                    rt_cfg.r4_async,
                    rt_cfg.r4_iq1m_nolut,
                    rt_cfg.r4_iq1m_nolut_max_experts,
                );
            }
            moe.set_r4_evict_pagecache(r4_plan.evict_pagecache);
            moe.set_r4_optane_max_gb_s(rt_cfg.optane_max_gb_s as f64);
            if r4_plan.effective_dax {
                eprintln!(
                    "[ti-dsv41] backing=fsdax R4 Zone-A budget={} MiB (node0_avail={:?} MiB, reserve={} MiB, dspark_res={} MiB, nolut={}/{}, cold_win={} ep, step_cap={}, optane_cap={:.1} GB/s)",
                    r4_plan.budget_mib,
                    zone_a_avail_mib,
                    rt_cfg.r4_zone_a_reserve_mib,
                    r4_plan.dspark_reserved_mib,
                    rt_cfg.r4_iq1m_nolut as u8,
                    rt_cfg.r4_iq1m_nolut_max_experts,
                    r4_plan.cold_window_epochs,
                    r4_plan.cold_step_cap,
                    rt_cfg.optane_max_gb_s,
                );
            } else if r4_plan.evict_pagecache {
                eprintln!(
                    "[ti-dsv41] backing=pagecache+evict R4 Zone-A budget={} MiB (node0_avail={:?} MiB, reserve={} MiB, dspark_res={} MiB)",
                    r4_plan.budget_mib,
                    zone_a_avail_mib,
                    rt_cfg.r4_zone_a_reserve_mib,
                    r4_plan.dspark_reserved_mib,
                );
            } else if dspark_gguf_present
                && !rt_cfg.r4_max_mib_explicit
                && rt_cfg.r4_max_mib == DEFAULT_R4_MAX_MIB
            {
                eprintln!(
                    "[ti-dsv41] pre-capped target CPU R4 arena to {} MiB for hybrid host-RAM headroom",
                    r4_plan.budget_mib
                );
            }
        }
        moe.set_r4_evict_policy(
            rt_cfg.r4_evict_min_age_epochs,
            rt_cfg.r4_evict_cooldown_epochs,
        );
        moe.set_r4_cold_tail_policy(r4_plan.cold_window_epochs, r4_plan.cold_step_cap);
        let tier0_pmem0_layers = moe.tier0_pmem0_layer_count();
        let has_tier0_pmem0 = tier0_pmem0_layers > 0;
        let inclusive_prewarm =
            should_use_inclusive_r4_prewarm_with_excl(r4_plan.effective_dax, rt_cfg.arena_excl);
        let arena_excl_eff = rt_cfg.effective_arena_excl(r4_plan.effective_dax);
        let h1_near_full_fit = is_h1_full_r4_coverage(
            r4_plan.effective_dax,
            r4_plan.budget_mib,
            model_non_vram_r4_mib.unwrap_or(0),
        );
        if !rt_cfg.deterministic
            && rt_cfg.cpu_r4
            && (rt_cfg.r4_prewarm_mib > 0 || rt_cfg.r4_bg_prewarm_mib > 0 || has_tier0_pmem0)
            && (initial_profile.is_some() || has_tier0_pmem0 || h1_near_full_fit)
        {
            let t_pw = Instant::now();
            let vram_mask = if vcache.enabled {
                let pinned_mask = vcache.pinned_expert_mask();
                let resident_mask = vcache.resident_expert_mask();
                build_r4_prewarm_vram_mask(
                    cfg.block_count,
                    cfg.n_expert,
                    inclusive_prewarm,
                    &pinned_mask,
                    &resident_mask,
                )
            } else {
                vec![false; cfg.block_count * cfg.n_expert]
            };
            let sync_bytes = rt_cfg.r4_prewarm_mib.saturating_mul(1024 * 1024);
            let effective_prewarm_ms = if !rt_cfg.r4_prewarm_ms_explicit
                && r4_plan.effective_dax
                && rt_cfg.r4_prewarm_mib >= 32_768
            {
                60_000
            } else {
                rt_cfg.r4_prewarm_ms
            };
            let bg_bytes = if rt_cfg.r4_bg_prewarm_mib > 0 {
                rt_cfg.r4_bg_prewarm_mib.saturating_mul(1024 * 1024)
            } else if has_tier0_pmem0 || h1_near_full_fit {
                moe.r4_budget_bytes()
            } else {
                0
            };
            let bg_cap_mib = bg_bytes / (1024 * 1024);
            let (sync_n, bg_n) = moe.prewarm_r4_tier0_and_profile_ext(
                initial_profile.as_deref(),
                &vram_mask,
                sync_bytes,
                effective_prewarm_ms,
                bg_bytes,
                h1_near_full_fit,
                pool,
            );
            if sync_n > 0 || bg_n > 0 {
                eprintln!(
                    "[ti-dsv41] prewarmed {} hot CPU R4 experts ({:.1} MiB alloc / {:.1} MiB committed across {} Zone-A THP slabs) in {:.1} ms; queued {} for idle bg prewarm (cap {} MiB, tier0_pmem0_layers={}, full_fit={}, inclusive={}, arena_excl={})",
                    sync_n,
                    (moe.r4_arena_bytes() as f64) / (1024.0 * 1024.0),
                    (moe.r4_committed_bytes() as f64) / (1024.0 * 1024.0),
                    moe.r4_arena_slabs().len(),
                    t_pw.elapsed().as_secs_f64() * 1000.0,
                    bg_n,
                    bg_cap_mib,
                    tier0_pmem0_layers,
                    h1_near_full_fit as u8,
                    inclusive_prewarm as u8,
                    arena_excl_eff as u8,
                );
            }
        }
        let mut dax_throttle_cfg = DaxThrottleConfig::default();
        let max_read_mb_s = (rt_cfg.optane_max_gb_s * 1000.0).round();
        if max_read_mb_s.is_finite() && max_read_mb_s >= 1.0 {
            dax_throttle_cfg.max_read_mb_per_s = (max_read_mb_s as u32).max(1);
        }
        let cache_prior_cfg = rt_cfg.effective_cache_prior_config();
        let mut dax_throttle =
            DaxThermalThrottle::new_with_cache_prior(dax_throttle_cfg, cache_prior_cfg)?;
        let thermal_poller =
            if r4_plan.effective_dax && rt_cfg.thermal_pacing && !rt_cfg.deterministic {
                let poller = OptaneThermalPoller::spawn(rt_cfg.thermal_poll_ms)?;
                let snap = poller.snapshot();
                eprintln!(
                    "[ti-dsv41] optane_thermal_poller: live={} dimms={} max_temp={}C media_all_ok={} poll_ms={} cache_prior={}",
                    snap.live_sensor,
                    snap.dimm_count,
                    snap.max_temp_c,
                    snap.media_all_ok,
                    poller.poll_interval_ms(),
                    rt_cfg.cache_prior.as_str(),
                );
                Some(poller)
            } else {
                None
            };
        let mut last_optane_temp_c = 0i32;
        if let Some(ref poller) = thermal_poller {
            let snap = poller.snapshot();
            if snap.live_sensor {
                last_optane_temp_c = snap.max_temp_c;
                let epoch_ms = dax_throttle.config().epoch_ms.max(1);
                let dec = dax_throttle.observe_epoch(0, epoch_ms, snap.max_temp_c, snap.media_all_ok);
                let eff_pace_us = effective_dsv41_thermal_pace_us(
                    dec.mode,
                    snap.max_temp_c,
                    dec.window_read_mb_per_s,
                    dec.pace_delay_us,
                );
                let st = dax_throttle.state();
                let cp = dax_throttle.cache_prior_decision().cache_prior_active;
                if st != DaxThrottleState::Nominal || cp {
                    eprintln!(
                        "[ti-dsv41] dax_thermal: Nominal -> {:?} (optane={}C, media_ok={}, cache_prior={}, bw={}MB/s, pace_us={})",
                        st,
                        snap.max_temp_c,
                        snap.media_all_ok,
                        cp,
                        dec.window_read_mb_per_s,
                        eff_pace_us,
                    );
                }
            }
        }
        let last_dax_state = dax_throttle.state();
        let last_dax_cache_prior_active = dax_throttle.cache_prior_decision().cache_prior_active;
        if rt_cfg.vcache_r4_dma && rt_cfg.vcache_r4_pin_mib > 0 && opt_gpu_soa && vcache.enabled {
            let n_slabs = vcache.try_register_r4_slabs_capped(
                &ctx,
                &moe,
                rt_cfg.vcache_r4_pin_mib.saturating_mul(1024 * 1024),
            );
            if n_slabs > 0 {
                eprintln!(
                    "[ti-dsv41] vcache direct R4->VRAM DMA registered {} Zone-A THP slabs ({:.2} GiB)",
                    n_slabs,
                    vcache.pinned_dma_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }
        let record_profile_path = opts
            .record_profile_path
            .or_else(|| rt_cfg.record_profile_path.clone());
        let profile_counts = if let Some(ref rec_path) = record_profile_path {
            if rec_path.is_file() {
                match load_expert_profile(rec_path, cfg.block_count, cfg.n_expert) {
                    Ok(existing) => {
                        eprintln!(
                            "[ti-dsv41] accumulating expert profile onto {}",
                            rec_path.display()
                        );
                        Some(existing)
                    }
                    Err(_) => Some(vec![0u64; cfg.block_count * cfg.n_expert]),
                }
            } else {
                Some(vec![0u64; cfg.block_count * cfg.n_expert])
            }
        } else {
            None
        };
        let profile_phases = rt_cfg.profile_phases;
        let gpu_breakdown = if rt_cfg.gpu_breakdown {
            Some(GpuBreakdown::new(&ctx, cfg.block_count)?)
        } else {
            None
        };
        let use_cuda_graphs = rt_cfg.use_cuda_graphs;
        let use_trunk_q8_1 = rt_cfg.use_trunk_q8_1;
        let use_f32_splitk = rt_cfg.use_f32_splitk;
        let prefill_pcie_frac = opts
            .prefill_pcie_frac
            .unwrap_or(rt_cfg.prefill_pcie_frac)
            .clamp(0.0, 1.0);
        let decode_pcie_min = rt_cfg.decode_pcie_min;
        let opt_moe6 = rt_cfg.opt_moe6;
        let opt_mt = rt_cfg.opt_mt;
        let opt_trunk = rt_cfg.opt_trunk;
        let opt_attn = rt_cfg.opt_attn;
        let opt_engram = rt_cfg.opt_engram;
        let decode_mt_pcie_frac = rt_cfg.decode_mt_pcie_frac;
        let decode_mt_pcie_min_mult = rt_cfg.decode_mt_pcie_min_mult;
        let deterministic = rt_cfg.deterministic;
        let debug_stats = rt_cfg.debug_stats;
        let prefill_profile = rt_cfg.prefill_profile;

        let exp_pairs = (0..cfg.n_expert).map(|_| Vec::with_capacity(64)).collect();
        let cpu_misses = (0..cfg.n_expert)
            .map(|_| (0, Vec::with_capacity(64)))
            .collect::<Vec<_>>();

        let kv_vram_bytes = kv.total_vram_bytes()
            + extra_kv.iter().map(|k| k.total_vram_bytes()).sum::<usize>();
        eprintln!(
            "[ti-dsv41] loaded {} in {:.2}s (trunk={:.3} GiB, kv={:.1} MiB x{}, vcache={:.2} GiB / {} exps [{} pinned], graphs={}, trunk_q8_1={}, f32_splitk={}, pcie_frac={:.2}, dec_pcie_min={}, opts=m{}/mt{}/tr{}/at{}/en{}, r2=m{}/q5{}/hc{}/at{}/q8{}, gpu_soa={})",
            model_path.display(),
            t0.elapsed().as_secs_f64(),
            (trunk_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            (kv_vram_bytes as f64) / (1024.0 * 1024.0),
            max_slots,
            (vcache.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            vcache.resident_experts,
            vcache.pinned_experts,
            use_cuda_graphs,
            use_trunk_q8_1,
            use_f32_splitk,
            prefill_pcie_frac,
            decode_pcie_min,
            opt_moe6,
            opt_mt as u8,
            opt_trunk as u8,
            opt_attn as u8,
            opt_engram as u8,
            opt_r2_moe6 as u8,
            opt_r2_q5k as u8,
            opt_r2_hc as u8,
            opt_r2_attn,
            opt_r2_q80 as u8,
            opt_gpu_soa as u8,
        );

        let output_head_vram_bytes = (weight_bufs[output_norm.buf_idx].bytes()
            + weight_bufs[output_weight.buf_idx].bytes()) as u64;
        let trunk_shexp_vram_bytes: u64 = layers
            .iter()
            .map(|l| {
                (weight_bufs[l.ffn_gate_shexp.buf_idx].bytes()
                    + weight_bufs[l.ffn_up_shexp.buf_idx].bytes()
                    + weight_bufs[l.ffn_down_shexp.buf_idx].bytes()) as u64
            })
            .sum();
        let trunk_non_shexp_vram_bytes = (trunk_vram_bytes as u64)
            .saturating_sub(output_head_vram_bytes)
            .saturating_sub(trunk_shexp_vram_bytes);

        let mut rt = Self {
            cfg: cfg.clone(),
            max_chunk,
            max_ctx,
            model,
            moe,
            vcache,
            pool,
            stats: RuntimeStats::default(),
            phase_telemetry: Dsv41PhaseTelemetry::default(),
            cpu_moe_r4_us: 0,
            cpu_moe_dax_us: 0,
            profile_phases,
            use_cuda_graphs,
            use_trunk_q8_1,
            use_f32_splitk,
            prefill_pcie_frac,
            decode_pcie_min,
            opt_moe6,
            opt_mt,
            opt_trunk,
            opt_attn,
            opt_engram,
            opt_r2_moe6,
            opt_r2_q5k,
            opt_r2_hc,
            opt_r2_attn,
            opt_r2_q80,
            opt_gpu_soa,
            decode_mt_pcie_frac,
            decode_mt_pcie_min_mult,
            deterministic,
            runtime_cfg: rt_cfg,
            debug_stats,
            prefill_profile,
            decode_graphs_slots: (0..max_slots)
                .map(|_| {
                    [
                        [None, None, None, None, None, None, None, None, None],
                        [None, None, None, None, None, None, None, None, None],
                    ]
                })
                .collect(),
            decode_graphs_batch: [
                [None, None, None, None, None, None, None, None, None],
                [None, None, None, None, None, None, None, None, None],
            ],
            gpu_breakdown,
            dspark_main_hidden: None,
            dspark_captured_tokens: 0,
            dspark_r4_preload,
            _cublas: cublas,
            stream,
            stream_d2h,
            stream_pcie,
            stream_soa_repack,
            ev_router_ready,
            ev_d2h_done,
            ev_soa_repack,
            soa_repack_in_flight: false,
            ev_pcie_ready,
            ev_pcie_done,
            ev_pcie_h2d_done,
            ev_engram_ready,
            kernels,
            lora_ptx,
            compact_shortlist_ptx,
            _module: module,
            weight_bufs,
            kv,
            extra_kv,
            d_iq1s_grid,
            tex_iq2xxs_grid,
            d_iq2xxs_grid,
            d_iq2xs_grid,
            d_iq2s_grid,
            d_iq3xxs_grid,
            d_iq3s_grid,
            d_ksigns_iq2xs,
            d_soa_repack_scratch,
            d_pcie_soa_scratch,
            layers,
            output_norm,
            output_weight,
            w_f16_stage,
            x_f16_stage,
            x_q8_1,
            cur_q8_1,
            inp_buf,
            sub_inp_tmp,
            cur_f32,
            hc_flat,
            hc_mixes,
            attn_pre,
            attn_post,
            attn_comb,
            pre_prev,
            ffn_post,
            ffn_comb,
            qr,
            q,
            kv_cur,
            attn_out,
            oa,
            comp_kv,
            comp_score,
            comp_latent,
            ik_buf,
            iq_buf,
            iw_buf,
            idx_scores,
            cand_blocks,
            topk_idx,
            shexp_gate,
            shexp_up,
            gpu_moe_x_tmp,
            gpu_moe_q8_x,
            gpu_moe_gate,
            gpu_moe_up,
            gpu_moe_q8_mid,
            gpu_moe_down,
            d_pcie_scratch,
            d_pcie_r4_stage,
            pcie_slot_stride,
            dev_row_idxs,
            dev_row_weights,
            dev_moe_descs,
            moe_logits,
            dev_topk_ids,
            dev_topk_weights,
            dev_moe_out,
            dev_logits,
            compact_topk_layout,
            compact_argmax_layout,
            compact_hist1024_layout,
            dev_compact_scratch,
            dev_compact_inv_temps,
            dev_compact_top_ps,
            dev_compact_top_ks,
            dev_compact_out,
            dev_hist1024_out,
            last_logits_rows: 0,
            host_mailbox,
            d_mailbox_seq_counter,
            mailbox_seq: 0,
            ddio_mailbox_layers_total: 0,
            dev_pos,
            dev_comp_pos,
            dev_n_vis_r2,
            dev_n_vis_r1,
            engram_rows_dev,
            engram_kv_proj,
            d_lora_scales,
            d_proj_scales,
            d_steer_scales,
            pin_emb,
            pin_engram_rows,
            pin_pos,
            pin_comp_pos,
            pin_n_vis_r2,
            pin_n_vis_r1,
            pin_row_idxs,
            pin_row_weights,
            pin_moe_descs,
            pin_ids,
            pin_weights,
            pin_moe_logits,
            pin_cur,
            pin_moe_out,
            pin_logits,
            pin_compact_inv_temps,
            pin_compact_top_ps,
            pin_compact_top_ks,
            pin_compact_out,
            pin_hist1024_out,
            pin_lora_scales,
            pin_proj_scales,
            pin_steer_scales,
            h_pcie_stage,
            lora_active: false,
            lora_hash,
            lora_pair_count,
            lora_vram_bytes,
            lora_skipped_3d_pairs,
            pending_row_lora_scales: Vec::with_capacity(max_chunk),
            default_lora_scale: 0.0,
            ortho_proj_ptx: None,
            ortho_proj_active: false,
            ortho_proj_mode: OrthoProjMode::HalfSpace,
            ortho_proj_hash: 0,
            ortho_proj_active_layers: 0,
            ortho_proj_vram_bytes: 0,
            pending_row_proj_scales: Vec::with_capacity(max_chunk),
            default_proj_scale: 0.0,
            router_steer_active: false,
            router_steer_space: RouterSteerSpace::Selection,
            router_steer_hash: 0,
            router_steer_active_layers: 0,
            router_steer_vram_bytes: 0,
            pending_row_steer_scales: Vec::with_capacity(max_chunk),
            default_steer_scale: 0.0,
            cassette_active: false,
            cassette_hash: 0,
            cassette_active_layers: 0,
            cassette_vram_bytes: 0,
            pending_row_cassette_betas: Vec::new(),
            default_cassette_beta: 0.0,
            d_cassette_betas: None,
            pin_cassette_betas: None,
            short_followup_graph_steps: 0,
            ced_yoco_skipped_layers: 0,
            greedy_argmax_4b_steps: 0,
            active_prefill_raw_valid_start: 0,
            active_prefill_skip_l20_comp: false,
            active_prompt_end_pos: None,
            extract_last_tok_residuals: None,
            exp_pairs,
            gpu_hits: Vec::with_capacity(cfg.n_expert),
            pcie_misses: Vec::with_capacity(cfg.n_expert),
            cpu_misses,
            access_eids: Vec::with_capacity(max_chunk * cfg.n_expert_used),
            prefill_prompt_counts: vec![0u64; cfg.block_count * cfg.n_expert],
            host_engram_ids: vec![0; ATTN_SUBCHUNK * ple_n_heads],
            decode_scratch: Dsv41DecodeHostScratch::new(max_chunk, cfg.block_count),
            vcache_soa_repacks,
            host_exp_probs_b,
            dax_throttle,
            thermal_poller,
            last_dax_epoch_at: Instant::now(),
            last_dax_observed_bytes: 0,
            last_optane_temp_c,
            last_dax_state,
            last_dax_cache_prior_active,
            profile_counts,
            record_profile_path,
            vocab_size,
            token_embd_ty,
            engram_ty,
            trunk_vram_bytes,
            trunk_non_shexp_vram_bytes,
            trunk_shexp_vram_bytes,
            output_head_vram_bytes,
            ctx,
        };
        if let Some(steer_path) = rt.runtime_cfg.router_steer_path.clone() {
            let bias = RouterSteerBias::load(&steer_path)?;
            rt.attach_router_steer(&bias)?;
        }
        Ok(rt)
    }

    pub fn total_vram_bytes(&self) -> usize {
        let extra_kv_bytes: usize = self.extra_kv.iter().map(|k| k.total_vram_bytes()).sum();
        self.trunk_vram_bytes
            + self.lora_vram_bytes
            + self.ortho_proj_vram_bytes
            + self.router_steer_vram_bytes
            + self.cassette_vram_bytes
            + self.kv.total_vram_bytes()
            + extra_kv_bytes
            + self.vcache.total_vram_bytes
    }

    pub fn set_deterministic(&mut self, deterministic: bool) {
        self.deterministic = deterministic;
        self.vcache.set_deterministic(deterministic);
        if deterministic {
            self.moe.stop_r4_prewarm();
        }
    }

    pub fn enter_step_deterministic(&mut self) -> Result<Dsv41DetGuard, String> {
        let pause_r4 = R4IdlePauseGuard::new();
        let prev_det = self.deterministic;
        let prev_vcache_det = self.vcache.deterministic;
        let prev_r4_paused = self.moe.r4_mutations_paused();
        self.deterministic = true;
        self.vcache.set_deterministic(true);
        self.moe.set_r4_mutations_paused(true);
        self.vcache.sync_copy_stream()?;
        self.poll_vcache_and_repack()?;
        let _ = self.moe.wait_r4_repack_idle(Duration::from_millis(200));
        Ok(Dsv41DetGuard {
            prev_det,
            prev_vcache_det,
            prev_r4_paused,
            _pause_r4: pause_r4,
        })
    }

    pub fn restore_step_deterministic(&mut self, guard: Dsv41DetGuard) {
        self.deterministic = guard.prev_det;
        self.vcache.set_deterministic(guard.prev_vcache_det);
        self.moe.set_r4_mutations_paused(guard.prev_r4_paused);
        drop(guard._pause_r4);
    }

    pub fn launch_repack_iq_soa(
        kernels: &Kernels,
        ty: GgmlType,
        w_ptr: u64,
        n_out: usize,
        k_in: usize,
        oop_scratch: Option<&CudaBuffer>,
        stream: &CudaStream,
    ) -> Result<(), String> {
        debug_assert_eq!(n_out & 15, 0);
        debug_assert_eq!(k_in & 255, 0);
        let nb = k_in >> 8;
        if matches!(ty, GgmlType::IQ3_S | GgmlType::Q3_K | GgmlType::MXFP4) {
            let scratch =
                oop_scratch.ok_or_else(|| format!("missing OOP SoA16 scratch for {ty:?}"))?;
            let (blk_bytes, func) = match ty {
                GgmlType::IQ3_S => (110usize, &kernels.repack_iq3_s_soa16_oop),
                GgmlType::Q3_K => (110usize, &kernels.repack_q3_k_soa16_oop),
                _ => (136usize, &kernels.repack_mxfp4_soa16_oop),
            };
            let mat_bytes = n_out * nb * blk_bytes;
            if mat_bytes > scratch.bytes() {
                return Err(format!(
                    "OOP SoA16 scratch too small for {ty:?}: need {mat_bytes}, have {}",
                    scratch.bytes()
                ));
            }
            scratch.copy_from_dev_async(0, w_ptr, mat_bytes, stream)?;
            let mut sp = scratch.as_device_ptr();
            let mut dp = w_ptr;
            let mut n_i = n_out as i32;
            let mut k_i = k_in as i32;
            // SAFETY: scratch holds a copy of the raw n_out x k_in matrix and w_ptr is a disjoint device buffer of equal size.
            return unsafe {
                func.launch(
                    ((n_out >> 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut sp as *mut _ as *mut c_void,
                        &mut dp as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        let (func, blk_bytes) = match ty {
            GgmlType::IQ1_M => (&kernels.repack_iq1_m_soa16, 56usize),
            GgmlType::IQ2_XXS => (&kernels.repack_iq2_xxs_soa16, 66usize),
            GgmlType::IQ2_XS => (&kernels.repack_iq2_xs_soa16, 74usize),
            GgmlType::IQ2_S => (&kernels.repack_iq2_s_soa16, 82usize),
            GgmlType::IQ3_XXS => (&kernels.repack_iq3_xxs_soa16, 98usize),
            other => return Err(format!("unsupported SoA16 repack type {other:?}")),
        };
        let smem_bytes = (16 * nb * blk_bytes) as u32;
        debug_assert!(smem_bytes <= 49152);
        let mut wp = w_ptr;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;
        // SAFETY: w_ptr holds an n_out x k_in IQ matrix with 16-row tile alignment and smem_bytes <= 49152.
        unsafe {
            func.launch(
                ((n_out >> 4) as u32, 1, 1),
                (256, 1, 1),
                smem_bytes,
                stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_repack_expert_soa(
        kernels: &Kernels,
        loc: VramExpertLoc,
        ff_exp: usize,
        d: usize,
        oop_scratch: Option<&CudaBuffer>,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_repack_iq_soa(kernels, loc.gate_ty, loc.gate_ptr, ff_exp, d, oop_scratch, stream)?;
        Self::launch_repack_iq_soa(kernels, loc.up_ty, loc.up_ptr, ff_exp, d, oop_scratch, stream)?;
        Self::launch_repack_iq_soa(kernels, loc.down_ty, loc.down_ptr, d, ff_exp, oop_scratch, stream)
    }

    pub(super) fn repack_pending_vcache_slots(&mut self) -> Result<(), String> {
        if !self.vcache.enabled {
            return Ok(());
        }
        let newly = self.vcache.drain_newly_resident_ext();
        if newly.is_empty() {
            return Ok(());
        }
        let ff_exp = self.cfg.n_ff_exp;
        let d = self.cfg.n_embd;
        for (il, eid, already_soa) in newly {
            if should_recycle_r4_on_vcache_promote(self.moe.backing_is_dax()) {
                let _ = self.moe.recycle_r4_expert(il, eid);
            }
            if self.opt_gpu_soa && !already_soa {
                if let Some(loc) = self.vcache.lookup(il, eid, &self.moe) {
                    Self::launch_repack_expert_soa(
                        &self.kernels,
                        loc,
                        ff_exp,
                        d,
                        self.d_soa_repack_scratch.as_ref(),
                        &self.stream_soa_repack,
                    )?;
                    self.vcache_soa_repacks += 1;
                    self.soa_repack_in_flight = true;
                }
            }
        }
        Ok(())
    }

    pub(super) fn sync_soa_repack_on_main_stream(&mut self) -> Result<(), String> {
        if self.soa_repack_in_flight {
            self.ev_soa_repack.record(&self.stream_soa_repack)?;
            self.stream.wait_event(&self.ev_soa_repack)?;
            self.soa_repack_in_flight = false;
        }
        Ok(())
    }

    pub(super) fn poll_vcache_and_repack(&mut self) -> Result<(), String> {
        if self.vcache.has_pending_promotions() {
            self.vcache.poll_completions(&self.moe)?;
            self.repack_pending_vcache_slots()?;
        }
        self.sync_soa_repack_on_main_stream()
    }

    pub(super) fn record_and_promote_vcache(
        &mut self,
        il: usize,
        eids: &[usize],
        allow_promote: bool,
        decay: f32,
        hysteresis: f32,
    ) -> Result<(), String> {
        let eff_promote = allow_promote && !self.deterministic;
        let swaps_before = self.vcache.swaps;
        let r4_dma_before = self.vcache.r4_dma_promotes;
        if !self.opt_gpu_soa || !self.vcache.enabled {
            self.vcache.record_and_maybe_promote(
                il,
                eids,
                &self.moe,
                &self.stream,
                self.pool,
                eff_promote,
                decay,
                hysteresis,
            )?;
            let swaps_delta = self.vcache.swaps.saturating_sub(swaps_before);
            if swaps_delta > 0 && self.moe.backing_is_dax() {
                let expert_bytes = (self.moe.layers[il].gate_mat_bytes
                    + self.moe.layers[il].up_mat_bytes
                    + self.moe.layers[il].down_mat_bytes) as u64;
                self.phase_telemetry.optane_dax_bytes_moved = self
                    .phase_telemetry
                    .optane_dax_bytes_moved
                    .saturating_add(swaps_delta.saturating_mul(expert_bytes));
            }
            return self.repack_pending_vcache_slots();
        }
        if self.vcache.has_pending_promotions() {
            self.vcache.poll_completions(&self.moe)?;
            self.repack_pending_vcache_slots()?;
        }
        self.sync_soa_repack_on_main_stream()?;
        if eff_promote && self.runtime_cfg.vcache_r4_dma && self.runtime_cfg.vcache_r4_pin_mib > 0 {
            let _ = self.vcache.try_register_r4_slabs_capped(
                &self.ctx,
                &self.moe,
                self.runtime_cfg.vcache_r4_pin_mib.saturating_mul(1024 * 1024),
            );
        }
        let hooks = VcacheR4DmaHooks {
            repack_r4_iq1_m: &self.kernels.repack_r4_to_soa16_iq1_m,
            repack_r4_iq2_xxs: &self.kernels.repack_r4_to_soa16_iq2_xxs,
            repack_r4_iq2_xs: &self.kernels.repack_r4_to_soa16_iq2_xs,
            repack_r4_iq2_s: &self.kernels.repack_r4_to_soa16_iq2_s,
            repack_r4_iq3_xxs: &self.kernels.repack_r4_to_soa16_iq3_xxs,
            repack_r4_iq3_s: &self.kernels.repack_r4_to_soa16_iq3_s,
            repack_r4_q3_k: &self.kernels.repack_r4_to_soa16_q3_k,
            repack_r4_mxfp4: &self.kernels.repack_r4_to_soa16_mxfp4,
            ff_exp: self.cfg.n_ff_exp,
            d: self.cfg.n_embd,
        };
        let hooks_opt = if self.runtime_cfg.vcache_r4_dma {
            Some(&hooks)
        } else {
            None
        };
        self.vcache.record_and_maybe_promote_with_r4_dma(
            il,
            eids,
            &self.moe,
            &self.stream,
            self.pool,
            eff_promote,
            decay,
            hysteresis,
            hooks_opt,
        )?;
        let swaps_delta = self.vcache.swaps.saturating_sub(swaps_before);
        let r4_dma_delta = self.vcache.r4_dma_promotes.saturating_sub(r4_dma_before);
        let raw_swaps = swaps_delta.saturating_sub(r4_dma_delta);
        if raw_swaps > 0 && self.moe.backing_is_dax() {
            let expert_bytes = (self.moe.layers[il].gate_mat_bytes
                + self.moe.layers[il].up_mat_bytes
                + self.moe.layers[il].down_mat_bytes) as u64;
            self.phase_telemetry.optane_dax_bytes_moved = self
                .phase_telemetry
                .optane_dax_bytes_moved
                .saturating_add(raw_swaps.saturating_mul(expert_bytes));
        }
        self.repack_pending_vcache_slots()
    }

    pub fn is_h1_full_r4_resident(&self) -> bool {
        if !self.moe.backing_is_dax() || !self.moe.use_r4() {
            return false;
        }
        let per_layer_pinned = if self.vcache.enabled {
            self.vcache.per_layer_pinned_counts()
        } else {
            Vec::new()
        };
        let target_r4_bytes = self.moe.non_vram_r4_footprint_bytes(&per_layer_pinned);
        is_h1_full_r4_coverage(true, self.moe.r4_budget_bytes(), target_r4_bytes)
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.vcache.sync_copy_stream()?;
        self.poll_vcache_and_repack()?;
        self.last_logits_rows = 0;
        self.kv.reset(&self.stream)?;
        for slot_kv in &mut self.extra_kv {
            slot_kv.reset(&self.stream)?;
        }
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.max_slots() {
            return Err(format!("reset_slot: slot {slot} out of range 0..{}", self.max_slots()));
        }
        self.vcache.sync_copy_stream()?;
        self.poll_vcache_and_repack()?;
        self.last_logits_rows = 0;
        if slot == 0 {
            self.kv.reset(&self.stream)
        } else {
            self.extra_kv[slot - 1].reset(&self.stream)
        }
    }
}
