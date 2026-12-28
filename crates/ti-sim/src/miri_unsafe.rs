use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ti_cpu::gguf_kquant::{
    dequantize_row_any as kq_dequantize_row_any, dequantize_row_q2_k as kq_dequantize_row_q2_k,
    dequantize_row_q3_k as kq_dequantize_row_q3_k, dot_q2_k_q8_k_scalar as kq_dot_q2_k_q8_k_scalar,
    dot_q3_k_q8_k_scalar as kq_dot_q3_k_q8_k_scalar, eval_kquant_moe_batch_r4,
    matmul_kquant_r4_f32, matmul_kquant_r4_q8_k, matmul_q8_0_r4_act, matmul_row_major_f32,
    plan_kquant_hugetlb_1g_bytes, quantize_row_q8_0_act, quantize_row_q8_k as kq_quantize_row_q8_k,
    repack_kquant_to_r4_bytes, repack_kquant_to_r4_vec, swiglu_limit_inplace,
    swiglu_unclamped_inplace, unpack_q3_k_scales as kq_unpack_q3_k_scales, BlockQ8K as KqBlockQ8K,
    BlockQ8_0Act, KQuantExpertR4View, ZoneAKQuantArena, DEFAULT_ZONE_A_CAP_BYTES,
    HUGE_PAGE_1GIB as KQ_HUGE_PAGE_1GIB, HY4_ROUTED_SWIGLU_LIMIT, QK_Q8_0 as KQ_QK_Q8_0,
};
use ti_cpu::{
    dot_sk_q8_1_row_scalar, dot_sk_r4_q8_1_row_scalar, fp32_to_fp16_bits, fwht64_f32,
    quantize_act_row, quantize_dyn_act_row, quantize_q8_1_g64, quantize_q8_1_g64_scalar,
    repack_sk_matrix_r4_to_row_inplace, repack_sk_matrix_row_to_r4_inplace, residual_blocks_q8_1,
    rows_gemm_dispatch, rows_gemm_dispatch_layout, ActRow, ActSb, BlockQ8_1G64, DynActRow,
    ExpertArenaLayout, PinnedWorkerPool, SkCode, SpinBarrier, WorkerPoolConfig, HY4_D, HY4_NB,
};
use ti_dsv41::config::{Dsv41RuntimeConfig, NumaNode0Policy};
use ti_dsv41::cpu_iq::repack_r4::{
    build_r4_prewarm_vram_mask, dspark_r4_block_bytes, effective_arena_excl,
    estimate_dspark_r4_reserve_mib_from_shapes, should_try_hugetlb_1g_slab,
    should_use_inclusive_r4_prewarm_with_excl, AlignedR4Buf, ThpArena,
    HUGE_PAGE_1GIB as DSV41_HUGE_PAGE_1GIB,
};
use ti_dsv41::cpu_iq::{
    matmul_r4_m1, matmul_r4_m1_ext, matmul_r4_packed, matmul_r4_packed_ext, matmul_r4_scalar,
    matmul_r4_scalar_ext,
};
use ti_dsv41::dspark::{repack_bf16_to_f16_into, PrunedDraftVocab};
use ti_dsv41::moe::{
    choose_dax_down_stripe_count, choose_stage1_schedule, dax_down_stripe_range, Stage1Schedule,
};
use ti_dsv41::ptx::{
    validate_compact_shortlist_smem_caps, Dsv41Hist1024ScratchLayout, Dsv41Hist1024Wire,
    DSV41_HIST1024_MAX_CANDS, DSV41_LOGITS_HIST1024_S2_SMEM_BYTES,
};
use ti_dsv41::vcache::{
    effective_r4_pin_cap_bytes, effective_vcache_step_policy, effective_vcache_warmup_max_swaps,
    should_protect_warm_decode_from_prefill_scan, vcache_policy_touch_scan,
    vcache_policy_try_admit_d2d_soa16,
};
use ti_dsv41::quants::{
    dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar,
    dot_iq3_s_q8_k_scalar, dot_iq3_xxs_q8_k_scalar, dot_mxfp4_q8_k_scalar,
    quantize_row_q8_k as dsv41_quantize_row_q8_k, BlockQ8K as Dsv41BlockQ8K, QK_K as DSV41_QK_K,
};
use ti_dsv41::runtime::{
    cpu_combine_and_hc_post_inplace, cpu_hc_post_inplace, effective_dsv41_thermal_pace_us,
    parse_mem_available_mib, plan_gpu_row_slabs, plan_layer_major_prefill_spans,
    rerank_dsv41_cache_prior_into, split_cpu_moe_waves, Dsv41HostMailbox, Dsv41PhaseTelemetry,
    DSV41_MAILBOX_OFF_CUR_F32, DSV41_MAILBOX_OFF_SEQ, DSV41_MAILBOX_OFF_TOPK_IDS,
    DSV41_MAILBOX_OFF_TOPK_WEIGHTS, DSV41_MAILBOX_TIMEOUT_MS, DSV41_THERMAL_PACE_ACTIVE_TEMP_C,
    DSV41_THERMAL_PACE_HARD_TEMP_C, DSV41_THERMAL_PACE_MIN_BW_MB_S,
};
use ti_engram::donor_bpe::{build_gpt2_byte_tables, DonorBpeTokenizer};
use ti_engram::gguf_engram::{
    dequant_bf16_row as gguf_dequant_bf16_row, dequant_f8_e4m3_row as gguf_dequant_f8_e4m3_row,
    dequant_gguf_engram_row, dequant_iq4_nl_row as gguf_dequant_iq4_nl_row,
    dequant_q8_0_row as gguf_dequant_q8_0_row, GgufEngramReader,
};
use ti_engram::graft::{
    apply_engram_gate_inject_f32, apply_engram_gate_inject_f64, compute_ds41_engram_row_ids,
    dequant_q8_0_row, dequant_q8_0_row_scalar, engram_signed_sqrt_gate_f32,
    engram_signed_sqrt_gate_f64, f32_to_f16 as engram_f32_to_f16, matvec_f16_rows_f32,
    matvec_q8_0_rows_f32, parse_token_map_bytes, quantize_f16_rows_to_q8_0,
    shuffle_in_bucket_splitmix64, CausalSuffixBridge, Ds41Q8EngramTable, EngramGraftMeta,
    NemoSandAdapterWeights, DS41_BLK1_MULTIPLIERS, DS41_ENGRAM_N_COLS,
    DS41_ENGRAM_Q8_0_BLOCK_BYTES,
};
use ti_server::http::{
    is_unrecoverable_step_error, parse_decensor_strength, parse_engram_alpha,
    parse_router_steer_strength, resolve_adapter_request, resolve_adapter_request_v3,
    ServerEngramConfig, ServerLoraConfig, ServerOrthoProjConfig, ServerRouterSteerConfig,
    MAX_CONSECUTIVE_STEP_ERRORS,
};
use ti_format::gguf::{f8_e4m3_to_f32, GgmlType, GgufMemoryModel, F8_E4M3_BF16_LUT, F8_E4M3_LUT};
use ti_format::json::parse_json;
use ti_format::lora::{adapter_cache_key, validate_lora_scale, LoraAdapter};
use ti_format::ortho_proj::{
    apply_ortho_proj_layer_f32, apply_ortho_proj_layer_f64, build_multi_mode_ortho_proj_basis_f64,
    build_ortho_proj_basis_f64, composite_adapter_cache_key, composite_adapter_cache_key_v3,
    composite_adapter_cache_key_with_engram, select_interior_positions, select_middle_band_layers,
    serialize_ortho_proj_gguf, validate_engram_alpha, validate_engram_tau, validate_proj_strength,
    OrthoProjBasis, OrthoProjBuildConfig, OrthoProjMode, DEFAULT_MAX_ACTIVE_LAYERS,
};
use ti_format::router_steer::{
    compute_router_steer_bias_f64, serialize_router_steer_gguf, validate_steer_strength,
    RouterSteerBias, RouterSteerSpace,
};
use ti_sched::{
    compact_row_covers_top_p, sample_token_compact_with_entropy_and_z, RequestAdapter,
    SamplingParams,
};
use ti_kv::{KvDtype, PagedKvPool, RadixPrefixTree, KV_BLOCK_SIZE};
use ti_format::safetensors::{
    classify_shard_dax_paths, parse_safetensors_header_bytes, parse_safetensors_index_json,
    write_safetensors_bytes, write_safetensors_index_json, SafetensorsDtype, SafetensorsWriteEntry,
};
use ti_format::zstd_dec::{decompress_zstd, decompress_zstd_with_lib};
use ti_glm53::exl3_cpu::{
    exl3_fused_gate_up_silu_swizzled, exl3_trellis_matvec_raw, exl3_trellis_matvec_raw_scalar,
    exl3_trellis_matvec_swizzled, fp8_e4m3_block128_matvec, fwht128_inplace, int8_g64_matvec,
};
use ti_glm53::exl3_loader::{build_tiberius_hxh_manifest, Exlr8Manifest, TiberiusHxhConfig};
use ti_glm53::exl3_math::{
    swizzle_trellis_tiles_8band, unswizzle_trellis_tiles_8band, TrellisCodebook,
};
use ti_glm53::repack_r4::R4Matrix;
use ti_hy4::gguf::config::{
    DFly21QuantMode, Hy4GgufConfig, Hy4GgufRuntimeConfig, Hy4GgufTensorMap,
};
use ti_hy4::gguf::cpu_forward::{
    route_topk_hy4_gguf, Hy4GgufCpuAdapters, Hy4GgufCpuRuntime,
};
use ti_hy4::gguf::dfly21::{
    dfly21_draft_block_cpu, DFly21TargetKvLayerView, DFly21Weights, DFLY21_DEFAULT_MASK_TOKEN_ID,
};
use ti_hy4::gguf::ptx::{
    validate_smem_caps as hy4g_validate_smem_caps, Hy4gCompactTopK64Wire, Hy4gHist1024Wire,
};
use ti_inkling2::config::{
    INKLING2_DEFAULT_EXPERT_NORM_EPS, INKLING2_DEFAULT_ROUTE_SCALE, INKLING2_DEFAULT_SITU_BETA,
    INKLING2_DEFAULT_SITU_LINEAR_BETA,
};
use ti_inkling2::moe::{
    dequantize_row_any as inkling2_dequantize_row_any,
    dequantize_row_q2_0 as inkling2_dequantize_row_q2_0,
    dequantize_row_q2_0_scalar as inkling2_dequantize_row_q2_0_scalar,
    dot_f32_slice as inkling2_dot_f32_slice, dot_q2_0_f32 as inkling2_dot_q2_0_f32,
    dot_q2_0_f32_scalar as inkling2_dot_q2_0_f32_scalar, f32_to_f16 as inkling2_f32_to_f16,
    quant_dot_row_f32 as inkling2_quant_dot_row_f32, route_sigmoid_bias_inkling2,
    Inkling2ExpertBank, BLOCK_Q2_0_BYTES as INKLING2_BLOCK_Q2_0_BYTES, QK2_0 as INKLING2_QK2_0,
};
use ti_moe::dax_throttle::{
    apply_cache_prior_rerank, thermal_pace_delay_us, DaxCachePriorConfig, DaxThermalThrottle,
    DaxThrottleConfig, DaxThrottleMode, DaxThrottleState,
};
use ti_moe::thermal::{
    parse_ndctl_list_dh_json as moe_parse_ndctl_list_dh_json,
    parse_sysfs_optane_entries as moe_parse_sysfs_optane_entries,
    parse_thermal_poll_interval_ms_for as moe_parse_thermal_poll_interval_ms_for,
};
use ti_moe::vcache_policy::{
    compute_global_slot_allocation_weighted, VcacheMode, VcachePolicy, VcachePolicyConfig,
};
use ti_muse::config::MuseRuntimeConfig;
use ti_muse::ptx::{
    validate_smem_caps as muse_validate_smem_caps, MuseHist1024Wire, MUSE_HIST1024_MAX_CANDS,
};
use ti_muse::quants::{
    apply_rope_neox_inplace as muse_apply_rope_neox_inplace,
    apply_rope_norm_inplace as muse_apply_rope_norm_inplace, bf16_to_f32 as muse_bf16_to_f32,
    dequantize_row_any as muse_dequantize_row_any, dequantize_row_bf16 as muse_dequantize_row_bf16,
    dequantize_row_f16 as muse_dequantize_row_f16, dequantize_row_f32 as muse_dequantize_row_f32,
    dequantize_row_q4_0 as muse_dequantize_row_q4_0,
    dequantize_row_q4_k as muse_dequantize_row_q4_k,
    dequantize_row_q5_k as muse_dequantize_row_q5_k,
    dequantize_row_q6_k as muse_dequantize_row_q6_k,
    dequantize_row_q8_0 as muse_dequantize_row_q8_0, dot_any_f32 as muse_dot_any_f32,
    dot_f32 as muse_dot_f32, dot_q4_0_f32 as muse_dot_q4_0_f32,
    dot_q4_k_f32 as muse_dot_q4_k_f32, dot_q5_k_f32 as muse_dot_q5_k_f32,
    dot_q6_k_f32 as muse_dot_q6_k_f32, dot_q8_0_f32 as muse_dot_q8_0_f32,
    f16_to_f32 as muse_f16_to_f32, f32_to_bf16 as muse_f32_to_bf16,
    f32_to_f16 as muse_f32_to_f16, gemv_any_f32 as muse_gemv_any_f32,
    quantize_row_q4_0 as muse_quantize_row_q4_0, quantize_row_q4_k as muse_quantize_row_q4_k,
    quantize_row_q8_0 as muse_quantize_row_q8_0, quantize_row_q8_1 as muse_quantize_row_q8_1,
    rmsnorm as muse_rmsnorm, rmsnorm_inplace as muse_rmsnorm_inplace,
    rmsnorm_no_weight as muse_rmsnorm_no_weight, sigmoid_f32 as muse_sigmoid_f32,
    silu_f32 as muse_silu_f32, softmax_inplace as muse_softmax_inplace,
    BlockQ4_0 as MuseBlockQ4_0, BlockQ8_0 as MuseBlockQ8_0, BlockQ8_1 as MuseBlockQ8_1,
    QK4_0 as MUSE_QK4_0, QK8_0 as MUSE_QK8_0, QK8_1 as MUSE_QK8_1, QK_K as MUSE_QK_K,
};
use ti_nemochonk::config::{
    parse_nemochonk_shortlist_text, NemoChonkConfig, NemoChonkRuntimeConfig, RouterBiasSpace,
    NEMOCHONK_DEFAULT_ROUTED_SCALE, NEMOCHONK_RELU2_TANH_CLAMP, NEMOCHONK_ZONE_A_CAP_MIB,
};
use ti_nemochonk::cpu_moe::{
    accumulate_span_expert_groups_parallel, eval_cold_dax_expert_batch, eval_cold_dax_expert_m1,
    eval_expert_group_batched, eval_expert_group_batched_with_q8, eval_owned_expert_m1,
    eval_routed_expert_m1, eval_span_expert_groups_parallel, route_nemochonk_topk,
    AsyncCpuMoeRunner, BatchExpertRoute, CpuMoeBatchScratch, CpuMoePrecision, CpuMoeScratch,
    NemochonkCpuMoeDispatcher, SpanExpertGroup,
};
use ti_nemochonk::forward_cpu::route_nemochonk_topk_steered;
use ti_nemochonk::ptx::{
    validate_smem_caps as nc_validate_smem_caps, NcCompactLogitsWire, NcHist1024Wire,
    NC_HIST1024_MAX_CANDS,
};
use ti_nemochonk::runtime::hybrid_graph::WholeStepGraphKey;
use ti_nemochonk::runtime::NemoChonkTelemetry;
use ti_nemochonk::quants::{
    convert_mxfp4_r4_to_q8_0_r16_strip, convert_mxfp4_r4_to_q8_0_r16_strip_scalar,
    dequantize_row_any, dequantize_row_bf16, dequantize_row_q4_k, dot_mxfp4_f32_scalar,
    dot_mxfp4_q8_0_scalar, dot_mxfp4_q8_1, dot_mxfp4_q8_1_scalar, dot_q4_k_f32, f32_to_bf16,
    f32_to_f16 as nc_f32_to_f16, matmul_mxfp4_r4_f32_exact, matmul_mxfp4_r4_q8_1,
    matmul_mxfp4_r4_q8_1_r16, matmul_mxfp4_r4_q8_1_r16_scalar, matmul_mxfp4_r4_q8_1_scalar,
    matmul_mxfp4_raw_f32_exact, matmul_mxfp4_raw_q8_1, matmul_mxfp4_raw_q8_1_scalar,
    matvec_row_major_any, q8_0_r16_gemm_strip, q8_0_r16_gemm_strip_scalar,
    quantize_bf16_matrix_to_q8_0_parallel, quantize_bf16_to_q4_k_row,
    quantize_bf16_to_q8_0_parallel, quantize_bf16_to_q8_0_row, quantize_bf16_to_q8_0_row_scalar,
    quantize_matrix_to_q4_k_parallel, quantize_row_q4_k, quantize_row_q8_0, quantize_row_q8_1,
    quantize_row_q8_1_scalar, quantize_src_row_to_q4_k, relu2_tanh_clamp_inplace, BlockMxfp4R4,
    BlockQ8_0R16, BlockQ8_1 as NcBlockQ8_1, R16ActBlock,
    BLOCK_MXFP4_BYTES as NC_BLOCK_MXFP4_BYTES, BLOCK_Q4_K_BYTES as NC_BLOCK_Q4_K_BYTES,
    QK8_1 as NC_QK8_1, QK_K as NC_QK_K, QK_MXFP4 as NC_QK_MXFP4,
};
use ti_nemochonk::repack_r4::{
    col_major_mxfp4_bytes, default_dax_throttle_config, plan_nemochonk_hugetlb_1g_bytes,
    r4_block_count, r4_matrix_bytes as nc_r4_matrix_bytes, repack_mxfp4_to_r4_bytes,
    repack_mxfp4_to_r4_into, repack_mxfp4_wdown_to_col_major_into,
    sparse_matmul_mxfp4_raw_wdown_batch, sparse_matmul_mxfp4_raw_wdown_into,
    sparse_matmul_mxfp4_raw_wdown_rows_batch, sparse_matmul_mxfp4_raw_wdown_rows_into,
    unrepack_col_major_mxfp4_wdown_into, unrepack_col_major_mxfp4_wdown_parallel,
    unrepack_mxfp4_from_r4_into, unrepack_mxfp4_from_r4_parallel, ColdDaxLayerInit,
    ColMajorMxfp4WDown, Mxfp4R4Matrix, NemochonkCpuArena, OptaneDaxDirectStore,
    HUGE_PAGE_1GIB as NC_HUGE_PAGE_1GIB,
};
use ti_nemochonk::runtime::span_prefill::{
    partition_span_misses_for_borrowed_owners, select_span_borrow_candidates, VcacheBorrowState,
};
use ti_nemochonk::runtime::{
    build_nemochonk_layer_weights, parse_mtp_vram_weight_env, resolve_vcache_min_floor_slots,
};
use ti_nemochonk::thermal::{
    parse_ndctl_list_dh_json, parse_optane_temp_millic, parse_sysfs_optane_entries,
    parse_thermal_poll_interval_ms, DEFAULT_THERMAL_POLL_INTERVAL_MS,
};
use ti_nemochonk::vcache::{NemoChonkExpertTier, NemoChonkVcache};
use ti_qwen4::cpu_iq::{
    matmul_q8_1_r4_m1_slice, matmul_q8_1_r4_packed_ptr, matmul_q8_1_raw_m1_slice,
    matmul_q8_1_raw_packed_ptr, matmul_q8k_r4_m1_slice, matmul_q8k_r4_packed_ptr,
    matmul_q8k_raw_m1_slice, matmul_q8k_raw_packed_ptr,
};
use ti_qwen4::quants::{
    f32_to_f16, quantize_row_q8_1 as qwen4_quantize_row_q8_1,
    quantize_row_q8_k as qwen4_quantize_row_q8_k, BlockQ8K as Qwen4BlockQ8K,
    BlockQ8_1 as Qwen4BlockQ8_1, QK8_1 as QWEN4_QK8_1, QK_K as QWEN4_QK_K,
};
use ti_qwen4::repack_r4::{r4_matrix_bytes, repack_matrix_to_r4, unrepack_matrix_from_r4};

use crate::diff_inkling2::oracle::{
    oracle_dequant_q2_0_f64, oracle_dot_q2_0_f64, oracle_eval_expert_f64,
    oracle_eval_routed_moe_f64, route_sigmoid_bias_f64 as inkling2_route_sigmoid_bias_f64,
    OracleExpertF64,
};
use crate::diff_lora::{
    build_malformed_lora_gguf_cases, build_synth_dsv41_lora_gguf, build_synth_nemochonk_lora_gguf,
    rel_l2_f64 as lora_rel_l2_f64, SynthLoraAlphaMode,
};
use crate::diff_muse::{make_synth_gsq_matrix, MUSE_GSQ_RCO_DTYPES};
use crate::diff_nemochonk::{
    oracle_cache_prior_rerank_f64, oracle_matvec_mxfp4_f64, oracle_relu2_tanh_clamp_f64,
};
use crate::harness::{check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng};
use crate::oracle_quants::{independent_dequant_f64, independent_dequant_q4_k_f64};

pub const SUITE: &str = "miri_unsafe";

const ALL_SK_CODES: [SkCode; 8] = [
    SkCode::S1_25,
    SkCode::S1_5,
    SkCode::S2K,
    SkCode::S3K,
    SkCode::S4K,
    SkCode::S5K,
    SkCode::S6K,
    SkCode::S8K,
];

#[cfg(not(miri))]
const TEST_ZSTD_FRAME: &[u8] = &[
    0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x91, 0x00, 0x00, 0x7b, 0x22, 0x68, 0x65, 0x6c, 0x6c,
    0x6f, 0x22, 0x3a, 0x22, 0x73, 0x74, 0x72, 0x61, 0x74, 0x61, 0x22, 0x7d, 0x9e, 0x99, 0xa6,
    0x87,
];

#[inline]
fn fold_digest(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

#[inline]
fn fold_f32_slice(acc: &mut u64, xs: &[f32]) {
    for &x in xs {
        fold_digest(acc, x.to_bits() as u64);
    }
}

fn rand_f16_scale(rng: &mut SimRng) -> u16 {
    let mag = 0.05f32 + rng.next_f32() * 0.55f32;
    let s = if rng.chance(1, 2) { mag } else { -mag };
    f32_to_f16(s)
}

fn make_sk_matrix(rng: &mut SimRng, code: SkCode, nrows: usize, n_sb: usize) -> Vec<u8> {
    let sb_b = code.superblock_bytes();
    let mut buf = vec![0u8; nrows * n_sb * sb_b];
    for r in 0..nrows {
        for s in 0..n_sb {
            let off = (r * n_sb + s) * sb_b;
            let blk = &mut buf[off..off + sb_b];
            let scale = 0.05f32 + rng.next_f32() * 0.45f32;
            let signed = if rng.chance(1, 2) { scale } else { -scale };
            let d16 = fp32_to_fp16_bits(signed);
            blk[0..2].copy_from_slice(&d16.to_le_bytes());
            for u in &mut blk[2..6] {
                *u = 16u8.wrapping_add((rng.next_u32() % 220) as u8);
            }
            let pl = &mut blk[6..];
            if code == SkCode::S1_5 {
                for b in &mut pl[..51] {
                    *b = (rng.next_u32() % 243) as u8;
                }
                pl[51] = (rng.next_u32() % 3) as u8;
            } else {
                rng.fill_bytes(pl);
            }
        }
    }
    buf
}

fn make_qwen_quant_matrix(rng: &mut SimRng, ty: GgmlType, nrows: usize, k_cols: usize) -> Vec<u8> {
    let rb = ty.nbytes(k_cols).expect("valid quant row bytes");
    let mut buf = vec![0u8; nrows * rb];
    rng.fill_bytes(&mut buf);
    for r in 0..nrows {
        let row = &mut buf[r * rb..(r + 1) * rb];
        match ty {
            GgmlType::Q2_0 | GgmlType::IQ4_NL => {
                for blk in row.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ4_XS => {
                for blk in row.chunks_exact_mut(136) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ3_S => {
                for blk in row.chunks_exact_mut(110) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ3_XXS => {
                for blk in row.chunks_exact_mut(98) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_S => {
                for blk in row.chunks_exact_mut(82) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_XS => {
                for blk in row.chunks_exact_mut(74) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_XXS => {
                for blk in row.chunks_exact_mut(66) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ1_M => {
                for blk in row.chunks_exact_mut(56) {
                    let h = rand_f16_scale(rng);
                    let mut sc = [
                        u16::from_le_bytes([blk[48], blk[49]]) & 0x0fff,
                        u16::from_le_bytes([blk[50], blk[51]]) & 0x0fff,
                        u16::from_le_bytes([blk[52], blk[53]]) & 0x0fff,
                        u16::from_le_bytes([blk[54], blk[55]]) & 0x0fff,
                    ];
                    sc[0] |= (h & 0x000f) << 12;
                    sc[1] |= (h & 0x00f0) << 8;
                    sc[2] |= (h & 0x0f00) << 4;
                    sc[3] |= h & 0xf000;
                    for k in 0..4 {
                        blk[48 + k * 2..50 + k * 2].copy_from_slice(&sc[k].to_le_bytes());
                    }
                }
            }
            GgmlType::MXFP4 => {
                for blk in row.chunks_exact_mut(136) {
                    for sb in 0..8 {
                        blk[sb * 17] = 123u8.wrapping_add((rng.next_u32() % 8) as u8);
                    }
                }
            }
            GgmlType::Q8_0 => {
                for blk in row.chunks_exact_mut(34) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            other => panic!("unexpected miri quant type {other:?}"),
        }
    }
    buf
}

#[cfg(not(miri))]
fn encode_zstd_block_header(last: bool, block_type: u8, block_size: usize) -> [u8; 3] {
    let hdr = (last as u32) | (((block_type & 3) as u32) << 1) | ((block_size as u32) << 3);
    [hdr as u8, (hdr >> 8) as u8, (hdr >> 16) as u8]
}

#[cfg(not(miri))]
fn build_zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(9 + payload.len());
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    frame.extend_from_slice(&encode_zstd_block_header(true, 0, payload.len()));
    frame.extend_from_slice(payload);
    frame
}

#[cfg(not(miri))]
fn build_zstd_rle_frame(byte: u8, repeat: usize) -> Vec<u8> {
    let mut frame = Vec::with_capacity(10);
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    frame.extend_from_slice(&encode_zstd_block_header(true, 1, repeat));
    frame.push(byte);
    frame
}

#[cfg(not(miri))]
fn build_zstd_compressed_literals_frame(raw_lits: &[u8], rle_byte: u8, rle_len: usize) -> Vec<u8> {
    assert!(raw_lits.len() <= 31);
    assert!(rle_len <= 31);
    let mut frame = Vec::with_capacity(32 + raw_lits.len());
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    let b0_size = 1 + raw_lits.len() + 1;
    frame.extend_from_slice(&encode_zstd_block_header(false, 2, b0_size));
    frame.push((raw_lits.len() as u8) << 3);
    frame.extend_from_slice(raw_lits);
    frame.push(0x00);
    let b1_size = 3;
    frame.extend_from_slice(&encode_zstd_block_header(true, 2, b1_size));
    frame.push(((rle_len as u8) << 3) | 0x01);
    frame.push(rle_byte);
    frame.push(0x00);
    frame
}

#[cfg(not(miri))]
fn build_zstd_multiblock_frame(p0: &[u8], rle_byte: u8, rle_len: usize, p2: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(16 + p0.len() + p2.len());
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    frame.extend_from_slice(&encode_zstd_block_header(false, 0, p0.len()));
    frame.extend_from_slice(p0);
    frame.extend_from_slice(&encode_zstd_block_header(false, 1, rle_len));
    frame.push(rle_byte);
    frame.extend_from_slice(&encode_zstd_block_header(true, 0, p2.len()));
    frame.extend_from_slice(p2);
    frame
}

pub fn run_miri_ti_cpu_q8_and_gemm(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_ti_cpu_q8_and_gemm";
    let mut rng = SimRng::new(seed ^ 0x51A1_0001);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_1001u64;

    let mut fwht_in = [0.0f32; 128];
    for v in &mut fwht_in {
        *v = rng.signed_f32(2.0);
    }
    let mut fwht_mid = [0.0f32; 128];
    let mut fwht_back = [0.0f32; 128];
    fwht64_f32(&fwht_in, &mut fwht_mid);
    fwht64_f32(&fwht_mid, &mut fwht_back);
    for i in 0..fwht_in.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "fwht64_f32 involution roundtrip",
            fwht_back[i] as f64,
            fwht_in[i] as f64,
            1e-5,
            1e-5,
        )?;
    }
    fold_f32_slice(&mut digest, &fwht_back);
    checks += 1;

    for &ncols in &[256usize, 512usize] {
        let nb = ncols / 64;
        let x: Vec<f32> = (0..ncols).map(|_| rng.signed_f32(1.5)).collect();
        let mut q1 = vec![BlockQ8_1G64::default(); nb];
        let mut q1_sc = vec![BlockQ8_1G64::default(); nb];
        quantize_q8_1_g64(&x, &mut q1);
        quantize_q8_1_g64_scalar(&x, &mut q1_sc);
        let mut q2 = vec![BlockQ8_1G64::default(); nb];
        residual_blocks_q8_1(&x, &q1, &mut q2);
        for b in 0..nb {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (ncols + b) as u64,
                "quantize_q8_1_g64 matches scalar d",
                q1[b].d as f64,
                q1_sc[b].d as f64,
                1e-6,
                1e-6,
            )?;
            fold_digest(&mut digest, q1[b].d.to_bits() as u64);
            fold_digest(&mut digest, q2[b].d.to_bits() as u64);
        }

        for &hi in &[false, true] {
            let mut dyn_row = DynActRow::new(ncols);
            quantize_dyn_act_row(&x, hi, &mut dyn_row);
            let mut aos = vec![ActSb::default(); dyn_row.n_sb];
            dyn_row.pack_aos(hi, &mut aos);
            for s in 0..dyn_row.n_sb {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((ncols << 4) | s) as u64,
                    aos[s].xj == dyn_row.xj[s].0
                        && aos[s].xd == dyn_row.xd[s].0
                        && aos[s].xs4 == dyn_row.xs4[s].0,
                    "DynActRow::pack_aos matches quantize_dyn_act_row lanes",
                    || format!("ncols={ncols} hi={hi} s={s}"),
                )?;
                fold_f32_slice(&mut digest, &aos[s].xd);
                fold_f32_slice(&mut digest, &aos[s].xs4);
                if hi {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((ncols << 4) | s | 0x8000) as u64,
                        aos[s].xjb == dyn_row.xjb[s].0 && aos[s].xdb == dyn_row.xdb[s].0,
                        "DynActRow::pack_aos hi residual lanes match",
                        || format!("ncols={ncols} s={s}"),
                    )?;
                    fold_f32_slice(&mut digest, &aos[s].xdb);
                }
            }
            checks += 1;
        }
    }

    let x0: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(1.2)).collect();
    let x1: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(1.2)).collect();
    let mut q1_0 = [BlockQ8_1G64::default(); HY4_NB];
    let mut q2_0 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64(&x0, &mut q1_0);
    residual_blocks_q8_1(&x0, &q1_0, &mut q2_0);

    let nrows = 8usize;
    let n_sb = 6usize;
    for &hi in &[false, true] {
        let mut act0 = ActRow::default();
        let mut act1 = ActRow::default();
        quantize_act_row(&x0, hi, &mut act0);
        quantize_act_row(&x1, hi, &mut act1);
        let xs_ptrs = [&act0 as *const ActRow, &act1 as *const ActRow];
        let mut out_row = vec![0.0f32; xs_ptrs.len() * nrows];
        let mut out_r4 = vec![0.0f32; xs_ptrs.len() * nrows];

        for (ci, &code) in ALL_SK_CODES.iter().enumerate() {
            let row_w = make_sk_matrix(&mut rng, code, nrows, n_sb);
            let mut r4_w = row_w.clone();
            repack_sk_matrix_row_to_r4_inplace(code, nrows, n_sb, &mut r4_w);
            let mut roundtrip = r4_w.clone();
            repack_sk_matrix_r4_to_row_inplace(code, nrows, n_sb, &mut roundtrip);
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((hi as u64) << 8) | (ci as u64),
                roundtrip == row_w,
                "SkCode R4 inplace repack/unrepack roundtrip bit-exact",
                || format!("code={code:?} hi={hi}"),
            )?;

            rows_gemm_dispatch(code, &row_w, nrows, &xs_ptrs, &mut out_row, hi, 2);
            rows_gemm_dispatch_layout(
                code,
                ExpertArenaLayout::InterleavedR4,
                &r4_w,
                nrows,
                &xs_ptrs,
                &mut out_r4,
                hi,
                2,
            );
            let row_b = n_sb * code.superblock_bytes();
            for r in 0..nrows {
                let ref_row = dot_sk_q8_1_row_scalar(
                    &row_w[r * row_b..(r + 1) * row_b],
                    code,
                    &q1_0,
                    if hi { Some(&q2_0) } else { None },
                );
                let ref_r4 = dot_sk_r4_q8_1_row_scalar(
                    &r4_w,
                    code,
                    n_sb,
                    r,
                    &q1_0,
                    if hi { Some(&q2_0) } else { None },
                );
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ci << 8) | r) as u64,
                    &format!("{code:?} hi={hi} rows_gemm_dispatch vs scalar"),
                    out_row[r] as f64,
                    ref_row as f64,
                    1e-4,
                    1e-4,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ci << 8) | r | 0x40) as u64,
                    &format!("{code:?} hi={hi} rows_gemm_dispatch_layout(R4) vs scalar"),
                    out_r4[r] as f64,
                    ref_r4 as f64,
                    1e-4,
                    1e-4,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ci << 8) | r | 0x80) as u64,
                    &format!("{code:?} hi={hi} row vs r4 parity token 1"),
                    out_row[nrows + r] as f64,
                    out_r4[nrows + r] as f64,
                    1e-4,
                    1e-4,
                )?;
            }
            fold_f32_slice(&mut digest, &out_r4);
            checks += 1;
        }
    }

    Ok((checks, digest))
}

pub fn run_miri_r4_repack_and_matmul(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_r4_repack_and_matmul";
    let mut rng = SimRng::new(seed ^ 0x51A1_0002);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_2002u64;

    let qwen_q8k_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
    ];
    let n_rows = 4usize;
    let k_256 = QWEN4_QK_K;
    let nb_qwen = k_256 / QWEN4_QK_K;
    let m = 2usize;
    let mut y_q8k = vec![Qwen4BlockQ8K::default(); m * nb_qwen];
    for t in 0..m {
        let x: Vec<f32> = (0..k_256).map(|_| rng.signed_f32(1.0)).collect();
        qwen4_quantize_row_q8_k(&x, &mut y_q8k[t * nb_qwen..(t + 1) * nb_qwen]);
    }
    for (ti, &ty) in qwen_q8k_types.iter().enumerate() {
        let raw = make_qwen_quant_matrix(&mut rng, ty, n_rows, k_256);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_256).expect("valid qwen4 r4 bytes");
        let mut r4_storage = vec![0u8; r4_bytes + 2];
        let align_off = (r4_storage.as_ptr() as usize) & 1;
        let r4 = &mut r4_storage[align_off..align_off + r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_256, r4);
        let mut unrepacked = vec![0u8; raw.len()];
        unrepack_matrix_from_r4(ty, r4, n_rows, k_256, &mut unrepacked);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            unrepacked == raw,
            "ti-qwen4 R4 repack/unrepack roundtrip bit-exact",
            || format!("ty={ty:?}"),
        )?;

        let mut out_r4 = vec![0.0f32; m * n_rows];
        let mut out_raw = vec![0.0f32; m * n_rows];
        let mut out_m1_r4 = vec![0.0f32; n_rows];
        let mut out_m1_raw = vec![0.0f32; n_rows];
        matmul_q8k_r4_packed_ptr(
            ty,
            r4.as_ptr(),
            k_256,
            0,
            n_rows,
            y_q8k.as_ptr(),
            m,
            out_r4.as_mut_ptr(),
            n_rows,
        );
        matmul_q8k_raw_packed_ptr(
            ty,
            &raw,
            k_256,
            0,
            n_rows,
            y_q8k.as_ptr(),
            m,
            out_raw.as_mut_ptr(),
            n_rows,
        );
        matmul_q8k_r4_m1_slice(
            ty,
            r4.as_ptr(),
            k_256,
            0,
            n_rows,
            &y_q8k[..nb_qwen],
            &mut out_m1_r4,
        );
        matmul_q8k_raw_m1_slice(
            ty,
            &raw,
            k_256,
            0,
            n_rows,
            &y_q8k[..nb_qwen],
            &mut out_m1_raw,
        );
        for i in 0..(m * n_rows) {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((ti << 8) | i) as u64,
                &format!("ti-qwen4 {ty:?} r4 vs raw packed_ptr"),
                out_r4[i] as f64,
                out_raw[i] as f64,
                1e-4,
                1e-4,
            )?;
        }
        for r in 0..n_rows {
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((ti << 8) | r | 0x80) as u64,
                out_m1_r4[r].to_bits() == out_r4[r].to_bits()
                    && out_m1_raw[r].to_bits() == out_raw[r].to_bits(),
                "ti-qwen4 Q8K M=1 slice matches packed_ptr bit-exact",
                || format!("ty={ty:?} r={r}"),
            )?;
        }
        fold_f32_slice(&mut digest, &out_r4);
        checks += 1;
    }

    let k_128 = 128usize;
    let nb_q8_1 = k_128 / QWEN4_QK8_1;
    let mut y_q8_1 = vec![Qwen4BlockQ8_1::default(); m * nb_q8_1];
    for t in 0..m {
        let x: Vec<f32> = (0..k_128).map(|_| rng.signed_f32(1.0)).collect();
        qwen4_quantize_row_q8_1(&x, &mut y_q8_1[t * nb_q8_1..(t + 1) * nb_q8_1]);
    }
    for (ti, &ty) in [GgmlType::IQ4_NL, GgmlType::Q2_0].iter().enumerate() {
        let raw = make_qwen_quant_matrix(&mut rng, ty, n_rows, k_128);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_128).expect("valid q8_1 r4 bytes");
        let mut r4_storage = vec![0u8; r4_bytes + 2];
        let align_off = (r4_storage.as_ptr() as usize) & 1;
        let r4 = &mut r4_storage[align_off..align_off + r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_128, r4);
        let mut unrepacked = vec![0u8; raw.len()];
        unrepack_matrix_from_r4(ty, r4, n_rows, k_128, &mut unrepacked);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (0x1000 + ti) as u64,
            unrepacked == raw,
            "ti-qwen4 Q8_1 R4 repack/unrepack roundtrip bit-exact",
            || format!("ty={ty:?}"),
        )?;

        let mut out_r4 = vec![0.0f32; m * n_rows];
        let mut out_raw = vec![0.0f32; m * n_rows];
        let mut out_m1_r4 = vec![0.0f32; n_rows];
        let mut out_m1_raw = vec![0.0f32; n_rows];
        matmul_q8_1_r4_packed_ptr(
            ty,
            r4.as_ptr(),
            k_128,
            0,
            n_rows,
            y_q8_1.as_ptr(),
            m,
            out_r4.as_mut_ptr(),
            n_rows,
        );
        matmul_q8_1_raw_packed_ptr(
            ty,
            &raw,
            k_128,
            0,
            n_rows,
            y_q8_1.as_ptr(),
            m,
            out_raw.as_mut_ptr(),
            n_rows,
        );
        matmul_q8_1_r4_m1_slice(
            ty,
            r4.as_ptr(),
            k_128,
            0,
            n_rows,
            &y_q8_1[..nb_q8_1],
            &mut out_m1_r4,
        );
        matmul_q8_1_raw_m1_slice(
            ty,
            &raw,
            k_128,
            0,
            n_rows,
            &y_q8_1[..nb_q8_1],
            &mut out_m1_raw,
        );
        for i in 0..(m * n_rows) {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (0x1100 + (ti << 8) + i) as u64,
                &format!("ti-qwen4 {ty:?} Q8_1 r4 vs raw"),
                out_r4[i] as f64,
                out_raw[i] as f64,
                1e-4,
                1e-4,
            )?;
        }
        for r in 0..n_rows {
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x1200 + (ti << 8) + r) as u64,
                out_m1_r4[r].to_bits() == out_r4[r].to_bits()
                    && out_m1_raw[r].to_bits() == out_raw[r].to_bits(),
                "ti-qwen4 Q8_1 M=1 slice matches packed_ptr bit-exact",
                || format!("ty={ty:?} r={r}"),
            )?;
        }
        fold_f32_slice(&mut digest, &out_r4);
        checks += 1;
    }

    let dsv_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::MXFP4,
    ];
    let nb_dsv = 1usize;
    let mut dsv_y_vecs = Vec::with_capacity(m);
    for _ in 0..m {
        let x: Vec<f32> = (0..DSV41_QK_K).map(|_| rng.signed_f32(1.0)).collect();
        let mut q = vec![Dsv41BlockQ8K::default(); nb_dsv];
        dsv41_quantize_row_q8_k(&x, &mut q);
        dsv_y_vecs.push(q);
    }
    let mut dsv_packed = vec![Dsv41BlockQ8K::default(); nb_dsv * m];
    for i in 0..nb_dsv {
        for t in 0..m {
            dsv_packed[i * m + t] = dsv_y_vecs[t][i];
        }
    }
    for &nrows in &[4usize, 5usize] {
        for (ti, &ty) in dsv_types.iter().enumerate() {
            let raw = make_qwen_quant_matrix(&mut rng, ty, nrows, DSV41_QK_K);
            let rb = ty.nbytes(DSV41_QK_K).expect("valid dsv41 row bytes");
            let r4 = AlignedR4Buf::from_raw(ty, &raw, nrows, nb_dsv);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x2000 + (nrows << 8) + ti) as u64,
                !r4.is_empty() && (r4.as_ptr() as usize) % 64 == 0,
                "ti-dsv41 AlignedR4Buf 64-byte aligned",
                || format!("ty={ty:?} nrows={nrows} len={}", r4.len()),
            )?;

            let mut out_m1 = vec![0.0f32; nrows];
            let mut out_packed = vec![0.0f32; m * nrows];
            let mut out_scalar = vec![0.0f32; m * nrows];
            matmul_r4_m1(ty, &r4, nb_dsv, 0, nrows, &dsv_y_vecs[0], &mut out_m1);
            matmul_r4_packed(ty, &r4, nb_dsv, 0, nrows, &dsv_packed, m, &mut out_packed, nrows);
            matmul_r4_scalar(ty, &r4, nb_dsv, 0, nrows, &dsv_packed, m, &mut out_scalar, nrows);
            for t in 0..m {
                for r in 0..nrows {
                    let idx = t * nrows + r;
                    let row = &raw[r * rb..(r + 1) * rb];
                    let ref_dot = match ty {
                        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ3_S => dot_iq3_s_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::MXFP4 => dot_mxfp4_q8_k_scalar(row, &dsv_y_vecs[t]),
                        _ => unreachable!(),
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (0x2100 + (ti << 8) + idx) as u64,
                        out_packed[idx].to_bits() == out_scalar[idx].to_bits(),
                        "ti-dsv41 matmul_r4_packed matches matmul_r4_scalar bit-exact",
                        || format!("ty={ty:?} nrows={nrows} t={t} r={r}"),
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        (0x2200 + (ti << 8) + idx) as u64,
                        &format!("ti-dsv41 {ty:?} nrows={nrows} R4 vs raw scalar"),
                        out_packed[idx] as f64,
                        ref_dot as f64,
                        1e-4,
                        1e-4,
                    )?;
                }
            }
            for r in 0..nrows {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (0x2300 + (ti << 8) + r) as u64,
                    out_m1[r].to_bits() == out_packed[r].to_bits(),
                    "ti-dsv41 matmul_r4_m1 matches packed t=0 bit-exact",
                    || format!("ty={ty:?} nrows={nrows} r={r}"),
                )?;
            }

            if ty == GgmlType::IQ1_M {
                let r4_nl = AlignedR4Buf::from_raw_ext(GgmlType::IQ1_M, &raw, nrows, nb_dsv, true);
                let mut out_nl_m1 = vec![0.0f32; nrows];
                let mut out_nl_p = vec![0.0f32; m * nrows];
                let mut out_nl_s = vec![0.0f32; m * nrows];
                matmul_r4_m1_ext(
                    GgmlType::IQ1_M,
                    &r4_nl,
                    nb_dsv,
                    0,
                    nrows,
                    &dsv_y_vecs[0],
                    &mut out_nl_m1,
                    true,
                );
                matmul_r4_packed_ext(
                    GgmlType::IQ1_M,
                    &r4_nl,
                    nb_dsv,
                    0,
                    nrows,
                    &dsv_packed,
                    m,
                    &mut out_nl_p,
                    nrows,
                    true,
                );
                matmul_r4_scalar_ext(
                    GgmlType::IQ1_M,
                    &r4_nl,
                    nb_dsv,
                    0,
                    nrows,
                    &dsv_packed,
                    m,
                    &mut out_nl_s,
                    nrows,
                    true,
                );
                for idx in 0..(m * nrows) {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (0x2400 + idx) as u64,
                        out_nl_p[idx].to_bits() == out_nl_s[idx].to_bits()
                            && out_nl_p[idx].to_bits() == out_packed[idx].to_bits(),
                        "ti-dsv41 IQ1_M NOLUT R4 bit-exact vs compact R4",
                        || format!("nrows={nrows} idx={idx}"),
                    )?;
                }
                for r in 0..nrows {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (0x2480 + r) as u64,
                        out_nl_m1[r].to_bits() == out_nl_p[r].to_bits(),
                        "ti-dsv41 IQ1_M NOLUT M=1 bit-exact",
                        || format!("nrows={nrows} r={r}"),
                    )?;
                }
            }
            fold_f32_slice(&mut digest, &out_packed);
            checks += 1;
        }
    }

    let glm_rows = 5usize;
    let glm_cols = 64usize;
    let glm_raw = make_qwen_quant_matrix(&mut rng, GgmlType::Q8_0, glm_rows, glm_cols);
    let glm_r4 = R4Matrix::from_row_major(GgmlType::Q8_0, &glm_raw, glm_rows, glm_cols)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3000, "R4Matrix::from_row_major", e))?;
    let glm_unrepacked = glm_r4.unrepack_to_row_major();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0x3001,
        glm_unrepacked == glm_raw,
        "ti-glm53 R4Matrix roundtrip bit-exact",
        || "glm53 Q8_0 roundtrip mismatch".to_string(),
    )?;
    let glm_x: Vec<f32> = (0..glm_cols).map(|_| rng.signed_f32(1.0)).collect();
    let mut glm_out = vec![0.0f32; glm_rows];
    glm_r4.matvec(&glm_x, &mut glm_out);
    fold_f32_slice(&mut digest, &glm_out);
    checks += 1;

    let exl3_bits: &[u8] = if cfg!(miri) { &[3] } else { &[2, 3, 4, 6, 8] };
    let exl3_cbs = [
        TrellisCodebook::Mul1E4m3,
        TrellisCodebook::Mul1F16,
        TrellisCodebook::Mcg,
        TrellisCodebook::ThreeInst,
    ];
    for (bi, &bits) in exl3_bits.iter().enumerate() {
        let (k, n) = (32usize, 48usize);
        let cb = exl3_cbs[bi % exl3_cbs.len()];
        let mut raw = vec![0u8; (k / 16) * (n / 16) * 32 * bits as usize];
        rng.fill_bytes(&mut raw);
        let sw = swizzle_trellis_tiles_8band(&raw, k, n, bits)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3100, "swizzle_trellis_tiles_8band", e))?;
        let unsw = unswizzle_trellis_tiles_8band(&sw, k, n, bits)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3101, "unswizzle_trellis_tiles_8band", e))?;
        let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(1.0)).collect();
        let mut z_raw = vec![0.0f32; n];
        let mut z_scalar = vec![0.0f32; n];
        let mut z_sw = vec![0.0f32; n];
        exl3_trellis_matvec_raw(&raw, k, n, bits, cb, &x, &mut z_raw)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3102, "exl3_trellis_matvec_raw", e))?;
        exl3_trellis_matvec_raw_scalar(&raw, k, n, bits, cb, &x, &mut z_scalar)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3103, "exl3_trellis_matvec_raw_scalar", e))?;
        exl3_trellis_matvec_swizzled(&sw, k, n, bits, cb, &x, &mut z_sw)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3104, "exl3_trellis_matvec_swizzled", e))?;
        let close = z_scalar
            .iter()
            .zip(z_raw.iter().zip(z_sw.iter()))
            .all(|(&s, (&r, &w))| {
                let tol = 1e-4 * (1.0 + s.abs());
                s.is_finite() && (s - r).abs() <= tol && (s - w).abs() <= tol
            });
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x3105 + bi as u64,
            unsw == raw && close && exl3_trellis_matvec_raw(&raw[1..], k, n, bits, cb, &x, &mut z_raw).is_err(),
            "ti-glm53 EXL3 trellis raw/scalar/swizzled (partial band) agree and reject truncated input",
            || format!("bits={bits} cb={cb:?}"),
        )?;
        fold_f32_slice(&mut digest, &z_scalar);
        checks += 1;
    }

    let (fk, fn_) = (128usize, 128usize);
    let fbits = if cfg!(miri) { 2u8 } else { 4u8 };
    let mut g_raw = vec![0u8; (fk / 16) * (fn_ / 16) * 32 * fbits as usize];
    let mut u_raw = vec![0u8; g_raw.len()];
    rng.fill_bytes(&mut g_raw);
    rng.fill_bytes(&mut u_raw);
    let g_sw = swizzle_trellis_tiles_8band(&g_raw, fk, fn_, fbits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3200, "swizzle gate", e))?;
    let u_sw = swizzle_trellis_tiles_8band(&u_raw, fk, fn_, fbits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3201, "swizzle up", e))?;
    let suh: Vec<f32> = (0..fk).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
    let svh_g: Vec<f32> = (0..fn_).map(|i| if i % 5 == 0 { -1.0 } else { 1.0 }).collect();
    let svh_u: Vec<f32> = (0..fn_).map(|i| if i % 7 == 0 { -1.0 } else { 1.0 }).collect();
    let fx: Vec<f32> = (0..fk).map(|_| rng.signed_f32(1.0)).collect();
    let mut fused = vec![0.0f32; fn_];
    exl3_fused_gate_up_silu_swizzled(
        &g_sw,
        &u_sw,
        &suh,
        &svh_g,
        &svh_u,
        fk,
        fn_,
        fbits,
        fbits,
        TrellisCodebook::Mul1E4m3,
        &fx,
        &mut fused,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3202, "exl3_fused_gate_up_silu_swizzled", e))?;
    let mut fw = fx.clone();
    fwht128_inplace(&mut fw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3203, "fwht128_inplace", e))?;
    fwht128_inplace(&mut fw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3204, "fwht128_inplace twice", e))?;
    let involution = fw.iter().zip(fx.iter()).all(|(&a, &b)| (a - b).abs() <= 1e-5);

    let (qr, qc) = (4usize, 128usize);
    let mut qbytes = vec![0u8; qr * qc];
    rng.fill_bytes(&mut qbytes);
    let q_i8: Vec<i8> = qbytes.iter().map(|&b| b as i8).collect();
    let q_scales: Vec<u16> = vec![0x2000u16; qr * (qc / 64)];
    let mut q_out = vec![0.0f32; qr];
    int8_g64_matvec(&q_i8, &q_scales, qr, qc, &fx, &mut q_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3205, "int8_g64_matvec", e))?;
    let fp8_w: Vec<u8> = qbytes.iter().map(|&b| if (b & 0x7F) == 0x7F { b & 0xF0 } else { b }).collect();
    let fp8_s = vec![0.05f32; 1];
    let mut f_out = vec![0.0f32; qr];
    fp8_e4m3_block128_matvec(&fp8_w, &fp8_s, qr, qc, &fx, &mut f_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3206, "fp8_e4m3_block128_matvec", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0x3207,
        involution
            && fused.iter().all(|v| v.is_finite())
            && q_out.iter().all(|v| v.is_finite())
            && f_out.iter().all(|v| v.is_finite()),
        "ti-glm53 EXL3 fused gate+up+SiLU, FWHT-128 involution, Int8G64 and FP8 scalar paths are UB-free and finite",
        || format!("involution={involution}"),
    )?;
    fold_f32_slice(&mut digest, &fused);
    fold_f32_slice(&mut digest, &q_out);
    fold_f32_slice(&mut digest, &f_out);
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_worker_pool_and_zstd(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_worker_pool_and_zstd";
    let mut rng = SimRng::new(seed ^ 0x51A1_0003);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_3003u64;

    let bar = SpinBarrier::new(1);
    let mut sense = 0usize;
    bar.wait(&mut sense);
    bar.reset(1);
    bar.wait(&mut sense);
    checks += 1;

    struct AtomicCtx {
        slots: Vec<AtomicUsize>,
    }
    fn write_slot(ctx: &AtomicCtx, idx: usize) {
        ctx.slots[idx].store(idx.wrapping_mul(7).wrapping_add(3), Ordering::Release);
    }
    fn team_step(ctx: &AtomicCtx, tid: usize, team: usize, bar: &SpinBarrier) {
        let mut s = 0usize;
        for round in 0..3usize {
            for idx in (tid..ctx.slots.len()).step_by(team) {
                ctx.slots[idx].fetch_add(round + 1, Ordering::AcqRel);
            }
            bar.wait(&mut s);
        }
    }

    let pool1 = PinnedWorkerPool::with_config(WorkerPoolConfig {
        n_threads: 1,
        spin_us: 0,
        pin_main_core0: false,
        idle_poll: None,
    });
    let n_items = 24usize;
    let ctx1 = AtomicCtx {
        slots: (0..n_items).map(|_| AtomicUsize::new(0)).collect(),
    };
    pool1.parallel_for(n_items, &ctx1, write_slot);
    pool1.run_team(&ctx1, team_step);
    pool1.stop_idle();
    pool1.wait_bg();
    for i in 0..n_items {
        let got = ctx1.slots[i].load(Ordering::Acquire);
        let exp = i.wrapping_mul(7).wrapping_add(3) + 6;
        check_invariant(
            SUITE,
            scenario,
            seed,
            i as u64,
            got == exp,
            "PinnedWorkerPool(1) parallel_for + run_team exact",
            || format!("i={i} got={got} exp={exp}"),
        )?;
        fold_digest(&mut digest, got as u64);
    }
    checks += 1;

    #[cfg(not(miri))]
    {
        let pool2 = PinnedWorkerPool::with_config(WorkerPoolConfig {
            n_threads: 2,
            spin_us: 50,
            pin_main_core0: false,
            idle_poll: None,
        });
        let ctx2 = AtomicCtx {
            slots: (0..n_items).map(|_| AtomicUsize::new(0)).collect(),
        };
        pool2.parallel_for(n_items, &ctx2, write_slot);
        pool2.run_team(&ctx2, team_step);
        for i in 0..n_items {
            let got = ctx2.slots[i].load(Ordering::Acquire);
            let exp = i.wrapping_mul(7).wrapping_add(3) + 6;
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x100 + i) as u64,
                got == exp,
                "PinnedWorkerPool(2) parallel_for + run_team exact",
                || format!("i={i} got={got} exp={exp}"),
            )?;
            fold_digest(&mut digest, got as u64);
        }

        let glm_rows = 16usize;
        let glm_cols = 64usize;
        let glm_vals: Vec<f32> = (0..glm_rows * glm_cols)
            .map(|_| rng.signed_f32(1.0))
            .collect();
        let glm_x: Vec<f32> = (0..glm_cols).map(|_| rng.signed_f32(1.0)).collect();
        let glm_mat = R4Matrix::from_f32_slice(&glm_vals, glm_rows, glm_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x180, "R4Matrix::from_f32_slice", e))?;
        let mut out_seq = vec![0.0f32; glm_rows];
        let mut out_par = vec![0.0f32; glm_rows];
        glm_mat.matvec(&glm_x, &mut out_seq);
        glm_mat.matvec_parallel(&glm_x, &mut out_par, Some(&pool2));
        for r in 0..glm_rows {
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x190 + r) as u64,
                out_seq[r].to_bits() == out_par[r].to_bits(),
                "R4Matrix::matvec_parallel matches serial matvec bit-exact",
                || format!("r={r} seq={} par={}", out_seq[r], out_par[r]),
            )?;
        }
        fold_f32_slice(&mut digest, &out_par);
        checks += 1;
    }

    let empty = decompress_zstd(&[])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x200, "zstd empty", e))?;
    let empty_custom = decompress_zstd_with_lib(&[], Some("/nonexistent/libzstd.so"))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x201, "zstd empty custom", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0x202,
        empty.is_empty() && empty_custom.is_empty(),
        "decompress_zstd empty slice returns empty vec",
        || format!("len={} custom_len={}", empty.len(), empty_custom.len()),
    )?;
    checks += 1;

    #[cfg(not(miri))]
    {
        let dec_ref = decompress_zstd(TEST_ZSTD_FRAME)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x210, "TEST_ZSTD_FRAME", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x211,
            dec_ref == br#"{"hello":"strata"}"#,
            "TEST_ZSTD_FRAME decompresses exact payload",
            || format!("got={:?}", String::from_utf8_lossy(&dec_ref)),
        )?;

        let mut raw_payload = vec![0u8; 40 + rng.next_usize(48)];
        rng.fill_bytes(&mut raw_payload);
        let raw_frame = build_zstd_raw_frame(&raw_payload);
        let dec_raw = decompress_zstd(&raw_frame)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x212, "zstd raw frame", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x213,
            dec_raw == raw_payload,
            "zstd single raw block frame roundtrips exact",
            || format!("got_len={} exp_len={}", dec_raw.len(), raw_payload.len()),
        )?;

        let rle_byte = rng.next_u8();
        let rle_len = 17 + rng.next_usize(64);
        let rle_frame = build_zstd_rle_frame(rle_byte, rle_len);
        let dec_rle = decompress_zstd(&rle_frame)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x214, "zstd rle frame", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x215,
            dec_rle.len() == rle_len && dec_rle.iter().all(|&b| b == rle_byte),
            "zstd single RLE block frame roundtrips exact",
            || format!("got_len={} exp_len={rle_len}", dec_rle.len()),
        )?;

        let mut cmp_lits = vec![0u8; 11 + rng.next_usize(16)];
        rng.fill_bytes(&mut cmp_lits);
        let cmp_rle_byte = rng.next_u8();
        let cmp_rle_len = 7 + rng.next_usize(16);
        let cmp_frame = build_zstd_compressed_literals_frame(&cmp_lits, cmp_rle_byte, cmp_rle_len);
        let dec_cmp = decompress_zstd(&cmp_frame)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x216, "zstd compressed block", e))?;
        let mut exp_cmp = cmp_lits.clone();
        exp_cmp.resize(cmp_lits.len() + cmp_rle_len, cmp_rle_byte);
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x217,
            dec_cmp == exp_cmp,
            "zstd compressed raw+RLE literals frame roundtrips exact",
            || format!("got_len={} exp_len={}", dec_cmp.len(), exp_cmp.len()),
        )?;

        let mut p0 = vec![0u8; 19 + rng.next_usize(24)];
        let mut p2 = vec![0u8; 23 + rng.next_usize(24)];
        rng.fill_bytes(&mut p0);
        rng.fill_bytes(&mut p2);
        let mb_frame = build_zstd_multiblock_frame(&p0, rle_byte, 29, &p2);
        let dec_mb = decompress_zstd_with_lib(&mb_frame, Some("/nonexistent/libzstd.so"))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x218, "zstd multi-block", e))?;
        let mut exp_mb = Vec::with_capacity(p0.len() + 29 + p2.len());
        exp_mb.extend_from_slice(&p0);
        exp_mb.resize(p0.len() + 29, rle_byte);
        exp_mb.extend_from_slice(&p2);
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x219,
            dec_mb == exp_mb,
            "zstd multi-block raw+RLE+raw frame roundtrips exact",
            || format!("got_len={} exp_len={}", dec_mb.len(), exp_mb.len()),
        )?;
        for &b in &dec_mb {
            fold_digest(&mut digest, b as u64);
        }

        for cut in 1..mb_frame.len() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x300 + cut) as u64,
                decompress_zstd(&mb_frame[..cut]).is_err(),
                "truncated multi-block ZSTD frame rejected cleanly",
                || format!("cut={cut}/{}", mb_frame.len()),
            )?;
        }

        for trial in 0..16usize {
            let len = 1 + rng.next_usize(64);
            let mut junk = vec![0u8; len];
            rng.fill_bytes(&mut junk);
            if junk.len() >= 4 && junk[..4] == [0x28, 0xb5, 0x2f, 0xfd] {
                junk[0] ^= 0xff;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x400 + trial) as u64,
                decompress_zstd(&junk).is_err(),
                "adversarial non-ZSTD payload rejected cleanly",
                || format!("trial={trial} len={len}"),
            )?;
        }
        checks += 1;
    }

    let mut st_meta = BTreeMap::new();
    st_meta.insert("format".to_string(), "exlr8-e4m3-v4".to_string());
    let mut st_trellis = vec![0u8; 16 * 3 * 2];
    rng.fill_bytes(&mut st_trellis);
    let mut st_suh = vec![0u8; 16 * 2];
    rng.fill_bytes(&mut st_suh);
    let st_raw = write_safetensors_bytes(
        Some(&st_meta),
        &[
            SafetensorsWriteEntry {
                name: "w.trellis",
                dtype: SafetensorsDtype::I16,
                shape: &[1, 1, 48],
                data: &st_trellis,
            },
            SafetensorsWriteEntry {
                name: "w.suh",
                dtype: SafetensorsDtype::F16,
                shape: &[16],
                data: &st_suh,
            },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x500, "write_safetensors_bytes", e))?;
    let (_, st_data_start, st_parsed_meta, st_headers) =
        parse_safetensors_header_bytes(&st_raw, st_raw.len()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 0x501, "parse_safetensors_header_bytes", e.to_string())
        })?;
    let mut st_wm = BTreeMap::new();
    st_wm.insert("w.trellis".to_string(), "shard-00001.safetensors".to_string());
    st_wm.insert("w.suh".to_string(), "shard-00001.safetensors".to_string());
    let st_idx = write_safetensors_index_json(&st_wm, st_raw.len() as u64);
    let (st_wm_rt, st_shards_rt) = parse_safetensors_index_json(&st_idx)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x502, "parse_safetensors_index_json", e))?;
    let dax_cls = classify_shard_dax_paths(
        "10 1 259:1 / /optane-pool rw - ext4 /dev/pmem1 rw,dax=always\n",
        &[PathBuf::from("/optane-pool/a.safetensors")],
    );
    let hxh_cfg = TiberiusHxhConfig {
        first_moe_layer: 3,
        n_moe_layers: 2,
        n_experts: 8,
        vram_hot_slots: 2,
        zone_a_hot_slots: 4,
        cold_hessian_k4_pct: 20,
        cold_hessian_k2_pct: 20,
        include_mtp_layer: Some(5),
    };
    let hxh_counts: Vec<u64> = (0..16).map(|i| (i * 3 + 1) as u64).collect();
    let hxh_hess: Vec<f64> = (0..16).map(|i| (16 - i) as f64 * 0.5).collect();
    let hxh_mf = build_tiberius_hxh_manifest(&hxh_cfg, &hxh_counts, &hxh_hess)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x503, "build_tiberius_hxh_manifest", e))?;
    let hxh_rt = Exlr8Manifest::parse_json(&hxh_mf.to_json_bytes())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x504, "Exlr8Manifest::parse_json", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0x505,
        st_data_start % 64 == 0
            && st_parsed_meta.get("format").map(String::as_str) == Some("exlr8-e4m3-v4")
            && st_headers.len() == 2
            && st_wm_rt == st_wm
            && st_shards_rt == vec!["shard-00001.safetensors".to_string()]
            && dax_cls == vec![true]
            && hxh_rt == hxh_mf,
        "Miri in-memory safetensors + EXLR8 manifest + HxH planner round-trip cleanly",
        || format!("headers={} data_start={st_data_start}", st_headers.len()),
    )?;
    fold_digest(&mut digest, st_raw.len() as u64);
    fold_digest(&mut digest, hxh_mf.expert_widths.len() as u64);
    checks += 1;

    Ok((checks, digest))
}

fn make_nc_mxfp4_matrix(rng: &mut SimRng, rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % NC_QK_MXFP4, 0);
    let nb = cols / NC_QK_MXFP4;
    let total_blks = rows * nb;
    let mut out = vec![0u8; total_blks * NC_BLOCK_MXFP4_BYTES];
    for b in 0..total_blks {
        let off = b * NC_BLOCK_MXFP4_BYTES;
        out[off] = 121u8.wrapping_add((rng.next_u32() % 6) as u8);
        rng.fill_bytes(&mut out[off + 1..off + NC_BLOCK_MXFP4_BYTES]);
    }
    out
}

pub fn run_miri_nemochonk_mxfp4_r4_and_col_wdown(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_nemochonk_mxfp4_r4_and_col_wdown";
    let mut rng = SimRng::new(seed ^ 0x51A1_0004);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_4004u64;

    for (ei, &exp_byte) in [0u8, 1, 2, 127, 252, 254].iter().enumerate() {
        let mut blk = [0u8; NC_BLOCK_MXFP4_BYTES];
        blk[0] = exp_byte;
        for j in 0..16 {
            blk[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let mut dec = [0.0f32; NC_QK_MXFP4];
        dequantize_row_any(GgmlType::MXFP4, &blk, &mut dec)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ei as u64, "dequant MXFP4", e))?;
        let ok = if exp_byte <= 252 {
            dec.iter().all(|v| v.is_finite())
        } else {
            dec.iter().all(|v| !v.is_nan())
                && dec[0..4].iter().all(|v| v.is_finite())
                && dec[4..8].iter().all(|v| v.is_infinite() && v.is_sign_positive())
                && dec[12..16].iter().all(|v| v.is_infinite() && v.is_sign_negative())
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            ei as u64,
            ok,
            "ti-nemochonk MXFP4 edge e8m0 dequantize matches IEEE-754 finite/overflow bounds and is UB-free",
            || format!("exp_byte={exp_byte} dec={dec:?}"),
        )?;
        fold_f32_slice(&mut digest, &dec);
    }
    checks += 1;

    let k_cols = 64usize;
    let nb = k_cols / NC_QK8_1;
    let x0: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.4)).collect();
    let x1: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.4)).collect();
    let mut q8_0_x = vec![0u8; (k_cols / 32) * 34];
    quantize_row_q8_0(&x0, &mut q8_0_x)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "quantize_row_q8_0", e))?;
    let mut q8_1_batch = vec![NcBlockQ8_1::default(); 2 * nb];
    let mut q8_1_sc = vec![NcBlockQ8_1::default(); nb];
    quantize_row_q8_1(&x0, &mut q8_1_batch[..nb])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "quantize_row_q8_1 t0", e))?;
    quantize_row_q8_1(&x1, &mut q8_1_batch[nb..2 * nb])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "quantize_row_q8_1 t1", e))?;
    quantize_row_q8_1_scalar(&x0, &mut q8_1_sc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "quantize_row_q8_1_scalar", e))?;
    for b in 0..nb {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (20 + b) as u64,
            "ti-nemochonk quantize_row_q8_1 d vs scalar",
            q8_1_batch[b].d as f64,
            q8_1_sc[b].d as f64,
            1e-6,
            1e-6,
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            (20 + b) as u64,
            q8_1_batch[b].qs == q8_1_sc[b].qs && q8_1_batch[b].sum_q == q8_1_sc[b].sum_q,
            "ti-nemochonk quantize_row_q8_1 matches scalar bit-exact",
            || format!("b={b}"),
        )?;
    }
    checks += 1;

    let bf16_rows = 35usize;
    let bf16_cols = k_cols;
    let mut bf16_raw = Vec::with_capacity(bf16_rows * bf16_cols * 2);
    for r in 0..bf16_rows {
        for c in 0..bf16_cols {
            let bits = if r == bf16_rows - 1 && c < 32 {
                0u16
            } else {
                f32_to_bf16(rng.signed_f32(1.5))
            };
            bf16_raw.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let q8_len = bf16_rows * (bf16_cols / 32) * 34;
    let mut bf16_f32 = vec![0.0f32; bf16_rows * bf16_cols];
    dequantize_row_bf16(&bf16_raw, &mut bf16_f32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 24, "dequantize_row_bf16", e))?;
    let mut q8_ref = vec![0u8; q8_len];
    quantize_row_q8_0(&bf16_f32, &mut q8_ref)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 25, "quantize_row_q8_0 bf16", e))?;
    let mut q8_sc = vec![0u8; q8_len];
    let mut q8_row = vec![0u8; q8_len];
    let mut q8_par0 = vec![0u8; q8_len];
    quantize_bf16_to_q8_0_row_scalar(&bf16_raw, &mut q8_sc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "quantize_bf16_to_q8_0_row_scalar", e))?;
    quantize_bf16_to_q8_0_row(&bf16_raw, &mut q8_row)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 27, "quantize_bf16_to_q8_0_row", e))?;
    quantize_bf16_to_q8_0_parallel(&bf16_raw, bf16_rows, bf16_cols, &mut q8_par0, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "quantize_bf16_to_q8_0_parallel", e))?;
    let q8_mat0 = quantize_bf16_matrix_to_q8_0_parallel(&bf16_raw, bf16_rows, bf16_cols, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 29, "quantize_bf16_matrix_to_q8_0_parallel", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        29,
        q8_sc == q8_ref && q8_row == q8_ref && q8_par0 == q8_ref && q8_mat0 == q8_ref,
        "Miri quantize_bf16_to_q8_0_* matches scalar quantize_row_q8_0 byte-exact and is UB-free",
        || format!("rows={bf16_rows} cols={bf16_cols}"),
    )?;
    for &b in q8_row.iter().take(68) {
        fold_digest(&mut digest, b as u64);
    }
    checks += 1;

    for &nrows in &[4usize, 5usize] {
        let raw = make_nc_mxfp4_matrix(&mut rng, nrows, k_cols);
        let row_b = nb * NC_BLOCK_MXFP4_BYTES;
        let n_blks = r4_block_count(nrows, k_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "r4_block_count", e))?;
        let n_bytes = nc_r4_matrix_bytes(nrows, k_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "r4_matrix_bytes", e))?;
        let mut blks = vec![BlockMxfp4R4::default(); n_blks];
        repack_mxfp4_to_r4_into(&raw, nrows, k_cols, &mut blks)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 32, "repack_mxfp4_to_r4_into", e))?;
        let mut r4_bytes = vec![0u8; n_bytes];
        repack_mxfp4_to_r4_bytes(&raw, nrows, k_cols, &mut r4_bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 33, "repack_mxfp4_to_r4_bytes", e))?;
        let mut rt = vec![0u8; raw.len()];
        unrepack_mxfp4_from_r4_into(&blks, nrows, k_cols, &mut rt)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 34, "unrepack_mxfp4_from_r4_into", e))?;
        let mut rt_par0 = vec![0u8; raw.len()];
        unrepack_mxfp4_from_r4_parallel(&blks, nrows, k_cols, &mut rt_par0, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 34, "unrepack_mxfp4_from_r4_parallel", e))?;
        let mat = Mxfp4R4Matrix::from_row_major(&raw, nrows, k_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 35, "Mxfp4R4Matrix", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            (40 + nrows) as u64,
            rt == raw && rt_par0 == raw && mat.blocks == blks && r4_bytes.len() == mat.total_bytes(),
            "ti-nemochonk MXFP4 R4 repack/unrepack roundtrip (sequential & parallel API) bit-exact",
            || format!("nrows={nrows}"),
        )?;

        let mut out_q8 = vec![0.0f32; 2 * nrows];
        let mut out_q8_sc = vec![0.0f32; 2 * nrows];
        let mut out_raw_q8 = vec![0.0f32; 2 * nrows];
        let mut out_raw_q8_sc = vec![0.0f32; 2 * nrows];
        let mut out_ex = vec![0.0f32; nrows];
        let mut out_raw_ex = vec![0.0f32; nrows];
        let mut out_any = vec![0.0f32; nrows];
        matmul_mxfp4_r4_q8_1(&blks, nrows, nb, 0, nrows, &q8_1_batch, 2, &mut out_q8, nrows)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "matmul_mxfp4_r4_q8_1", e))?;
        matmul_mxfp4_r4_q8_1_scalar(
            &blks,
            nrows,
            nb,
            0,
            nrows,
            &q8_1_batch,
            2,
            &mut out_q8_sc,
            nrows,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 51, "matmul_mxfp4_r4_q8_1_scalar", e))?;
        matmul_mxfp4_raw_q8_1(&raw, nrows, nb, 0, nrows, &q8_1_batch, 2, &mut out_raw_q8, nrows)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 51, "matmul_mxfp4_raw_q8_1", e))?;
        matmul_mxfp4_raw_q8_1_scalar(
            &raw,
            nrows,
            nb,
            0,
            nrows,
            &q8_1_batch,
            2,
            &mut out_raw_q8_sc,
            nrows,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 51, "matmul_mxfp4_raw_q8_1_scalar", e))?;
        matmul_mxfp4_r4_f32_exact(&blks, nrows, nb, 0, nrows, &x0, &mut out_ex)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 52, "matmul_mxfp4_r4_f32_exact", e))?;
        matmul_mxfp4_raw_f32_exact(&raw, nrows, nb, 0, nrows, &x0, &mut out_raw_ex)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 52, "matmul_mxfp4_raw_f32_exact", e))?;
        matvec_row_major_any(GgmlType::MXFP4, &raw, nrows, k_cols, &x0, &mut out_any)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 53, "matvec_row_major_any", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            54,
            out_raw_q8
                .iter()
                .zip(out_q8.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && out_raw_q8_sc
                    .iter()
                    .zip(out_q8_sc.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && out_raw_ex
                    .iter()
                    .zip(out_ex.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "Miri matmul_mxfp4_raw_q8_1 / raw_f32_exact match R4 bit-exact and are UB-free",
            || format!("nrows={nrows}"),
        )?;

        for r in 0..nrows {
            let row = &raw[r * row_b..(r + 1) * row_b];
            let d_f32 = dot_mxfp4_f32_scalar(row, &x0);
            let d_q8_0 = dot_mxfp4_q8_0_scalar(row, &q8_0_x);
            let d_q8_1 = dot_mxfp4_q8_1(row, &q8_1_batch[..nb]);
            let d_q8_1_sc = dot_mxfp4_q8_1_scalar(row, &q8_1_batch[..nb]);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (60 + nrows * 8 + r) as u64,
                "ti-nemochonk MXFP4 R4 exact vs scalar f32 dot",
                out_ex[r] as f64,
                d_f32 as f64,
                1e-5,
                1e-5,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (100 + nrows * 8 + r) as u64,
                "ti-nemochonk MXFP4 matvec_row_major_any vs scalar f32 dot",
                out_any[r] as f64,
                d_f32 as f64,
                1e-5,
                1e-5,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (140 + nrows * 8 + r) as u64,
                "ti-nemochonk MXFP4 R4 Q8_1 vs scalar Q8_1",
                out_q8[r] as f64,
                d_q8_1_sc as f64,
                1e-4,
                1e-4,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (180 + nrows * 8 + r) as u64,
                "ti-nemochonk MXFP4 R4 Q8_1 token 1 vs scalar",
                out_q8[nrows + r] as f64,
                out_q8_sc[nrows + r] as f64,
                1e-4,
                1e-4,
            )?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                (220 + nrows * 8 + r) as u64,
                d_q8_0.is_finite() && ((d_q8_1 - d_q8_1_sc).abs() <= 1e-4 * (1.0 + d_q8_1_sc.abs())),
                "ti-nemochonk dot_mxfp4_q8_0_scalar finite and dot_mxfp4_q8_1 matches scalar",
                || format!("r={r} q8_0={d_q8_0} q8_1={d_q8_1} sc={d_q8_1_sc}"),
            )?;
        }
        fold_f32_slice(&mut digest, &out_q8);
        fold_f32_slice(&mut digest, &out_ex);
        checks += 1;
    }

    for &out_dim in &[32usize, 37usize] {
        let inter_dim = 64usize;
        let raw = make_nc_mxfp4_matrix(&mut rng, out_dim, inter_dim);
        let row_b = (inter_dim / NC_QK_MXFP4) * NC_BLOCK_MXFP4_BYTES;
        let cm_bytes = col_major_mxfp4_bytes(out_dim, inter_dim)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 300, "col_major_mxfp4_bytes", e))?;
        let mut cm_buf = vec![0u8; cm_bytes];
        repack_mxfp4_wdown_to_col_major_into(&raw, out_dim, inter_dim, &mut cm_buf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 301, "repack_mxfp4_wdown_to_col_major_into", e)
        })?;
        let mut rt = vec![0u8; raw.len()];
        unrepack_col_major_mxfp4_wdown_into(&cm_buf, out_dim, inter_dim, &mut rt).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 302, "unrepack_col_major_mxfp4_wdown_into", e)
        })?;
        let mut rt_par0 = vec![0u8; raw.len()];
        unrepack_col_major_mxfp4_wdown_parallel(&cm_buf, out_dim, inter_dim, &mut rt_par0, None)
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    302,
                    "unrepack_col_major_mxfp4_wdown_parallel",
                    e,
                )
            })?;
        let cm = ColMajorMxfp4WDown::from_row_major(&raw, out_dim, inter_dim)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 303, "ColMajorMxfp4WDown", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            (310 + out_dim) as u64,
            rt == raw && rt_par0 == raw && cm.data == cm_buf,
            "ti-nemochonk ColMajorMxfp4WDown repack/unrepack roundtrip (sequential & parallel API) bit-exact",
            || format!("out_dim={out_dim}"),
        )?;

        let mut h_batch = vec![0.0f32; 2 * inter_dim];
        for c in 0..inter_dim {
            h_batch[c] = if c % 4 == 0 { 0.3 + rng.next_f32() * 2.5 } else { -0.5 };
            h_batch[inter_dim + c] = if c % 3 == 0 { 0.4 + rng.next_f32() * 2.0 } else { -0.2 };
        }
        let _ = relu2_tanh_clamp_inplace(&mut h_batch, NEMOCHONK_RELU2_TANH_CLAMP);

        let stride = out_dim + 3;
        let mut out_batch = vec![0.0f32; 2 * stride];
        let weights = [0.75f32, 1.25f32];
        let st_b = cm
            .as_view()
            .sparse_matmul_accumulate_batch(&h_batch, &weights, 2, &mut out_batch, stride)
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 320, "sparse_matmul_accumulate_batch", e)
            })?;
        let mut out_raw_m1 = vec![0.0f32; out_dim];
        let (st_raw_m1, raw_m1_bytes) = sparse_matmul_mxfp4_raw_wdown_into(
            &raw,
            out_dim,
            inter_dim,
            &h_batch[..inter_dim],
            &mut out_raw_m1,
        )
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 320, "sparse_matmul_mxfp4_raw_wdown_into", e)
        })?;
        let mut out_cm_m1 = vec![0.0f32; out_dim];
        let st_cm_m1 = cm
            .sparse_matvec_into(&h_batch[..inter_dim], &mut out_cm_m1)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 320, "cm sparse_matvec_into", e))?;
        let mut out_raw_batch = vec![0.0f32; 2 * stride];
        let (st_raw_batch, raw_b_bytes) = sparse_matmul_mxfp4_raw_wdown_batch(
            &raw,
            out_dim,
            inter_dim,
            &h_batch,
            2,
            &mut out_raw_batch,
            stride,
        )
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 320, "sparse_matmul_mxfp4_raw_wdown_batch", e)
        })?;
        let mut out_cm_batch = vec![0.0f32; 2 * stride];
        let st_cm_batch = cm
            .as_view()
            .sparse_matmul_into_batch(&h_batch, 2, &mut out_cm_batch, stride)
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 320, "cm sparse_matmul_into_batch", e)
            })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            (325 + out_dim) as u64,
            out_raw_m1
                .iter()
                .zip(out_cm_m1.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && (0..2usize).all(|t| {
                    out_raw_batch[t * stride..t * stride + out_dim]
                        .iter()
                        .zip(out_cm_batch[t * stride..t * stride + out_dim].iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                })
                && st_raw_m1 == st_cm_m1
                && st_raw_batch == st_cm_batch
                && raw_m1_bytes > 0
                && raw_b_bytes > 0,
            "Miri sparse_matmul_mxfp4_raw_wdown_{into,batch} match ColMajorMxfp4WDown bit-exact and are UB-free",
            || format!("out_dim={out_dim} raw_m1_b={raw_m1_bytes} raw_b_b={raw_b_bytes}"),
        )?;
        for t in 0..2usize {
            let ht = &h_batch[t * inter_dim..(t + 1) * inter_dim];
            let mut single = vec![0.0f32; out_dim];
            let _ = cm
                .sparse_matvec_accumulate(ht, weights[t], &mut single)
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 321, "sparse_matvec_accumulate", e)
                })?;
            for r in 0..out_dim {
                let row = &raw[r * row_b..(r + 1) * row_b];
                let ref_v = dot_mxfp4_f32_scalar(row, ht) * weights[t];
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    (330 + out_dim * 2 + t * out_dim + r) as u64,
                    "ColMajorMxfp4WDown strided batch matches single and dense scalar",
                    out_batch[t * stride + r] as f64,
                    ref_v as f64,
                    1e-4,
                    1e-4,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    (420 + out_dim * 2 + t * out_dim + r) as u64,
                    "ColMajorMxfp4WDown strided batch matches sparse_matvec_accumulate",
                    out_batch[t * stride + r] as f64,
                    single[r] as f64,
                    1e-5,
                    1e-5,
                )?;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            (500 + out_dim) as u64,
            st_b.skipped_cols > 0 && st_b.bytes_read < st_b.dense_bytes,
            "ColMajorMxfp4WDown batch skips zero columns and saves bandwidth",
            || format!("out_dim={out_dim} st={st_b:?}"),
        )?;
        fold_f32_slice(&mut digest, &out_batch);
        checks += 1;
    }

    let dl = 32usize;
    let fe = 64usize;
    let n_exp = 4usize;
    let up_b = nc_r4_matrix_bytes(fe, dl)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 600, "up r4 bytes", e))?;
    let dn_b = col_major_mxfp4_bytes(dl, fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 601, "dn col bytes", e))?;
    let per_exp = ((up_b + 63) & !63) + ((dn_b + 63) & !63);
    let mut arena = NemochonkCpuArena::new_indexed(n_exp * per_exp, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 602, "NemochonkCpuArena::new_indexed", e))?;
    let mut raw_ups = Vec::with_capacity(n_exp);
    let mut raw_dns = Vec::with_capacity(n_exp);
    for eid in 0..n_exp {
        let up = make_nc_mxfp4_matrix(&mut rng, fe, dl);
        let dn = make_nc_mxfp4_matrix(&mut rng, dl, fe);
        arena
            .insert_expert_mxfp4(0, eid, dl, fe, &up, &dn)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 603, "insert_expert_mxfp4", e))?;
        raw_ups.push(up);
        raw_dns.push(dn);
    }
    let used_before_oom = arena.used_bytes();
    let oom_rejected = arena
        .insert_expert_mxfp4(0, n_exp, dl, fe, &raw_ups[0], &raw_dns[0])
        .is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        604,
        oom_rejected
            && arena.used_bytes() == used_before_oom
            && arena.expert_count() == n_exp
            && arena.contains_expert(0, 0)
            && !arena.contains_expert(0, n_exp)
            && arena.zone_b_spill_bytes() == 0,
        "NemochonkCpuArena enforces hard Zone-A capacity, rolls back used_bytes on OOM, and has 0 Zone-B spill",
        || format!("oom={oom_rejected} used={}/{}", arena.used_bytes(), used_before_oom),
    )?;

    let z_batch: Vec<f32> = (0..2 * dl).map(|_| rng.signed_f32(1.2)).collect();
    let sel0: [(usize, f32); 3] = [(0, 0.5), (2, 0.3), (3, 0.2)];
    let sel1: [(usize, f32); 3] = [(1, 0.4), (2, 0.4), (0, 0.2)];
    let sel_slices: [&[(usize, f32)]; 2] = [&sel0, &sel1];
    let mut scratch = CpuMoeScratch::new(dl, fe, 3)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 605, "CpuMoeScratch::new", e))?;

    let w_up0 = Mxfp4R4Matrix::from_row_major(&raw_ups[0], fe, dl)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 606, "owned up", e))?;
    let w_dn0 = ColMajorMxfp4WDown::from_row_major(&raw_dns[0], dl, fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 607, "owned dn", e))?;
    let mut owned_q8 = vec![NcBlockQ8_1::default(); dl / NC_QK8_1];
    let mut owned_inter = vec![0.0f32; fe];
    let mut owned_out = vec![0.0f32; dl];
    let _ = eval_owned_expert_m1(
        &w_up0,
        &w_dn0,
        &z_batch[..dl],
        &mut owned_q8,
        CpuMoePrecision::ExactF32,
        NEMOCHONK_RELU2_TANH_CLAMP,
        &mut owned_inter,
        &mut owned_out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 608, "eval_owned_expert_m1", e))?;

    let mut arena_single = vec![0.0f32; dl];
    let disp_ex = NemochonkCpuMoeDispatcher::new(CpuMoePrecision::ExactF32, NEMOCHONK_RELU2_TANH_CLAMP);
    let _ = disp_ex
        .dispatch_m1(&arena, 0, &z_batch[..dl], &[(0, 1.0)], &mut arena_single, false, &mut scratch, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 609, "dispatch_m1 single", e))?;
    for i in 0..dl {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (610 + i) as u64,
            "NemochonkCpuArena::get_expert matches owned Mxfp4R4Matrix+ColMajorMxfp4WDown",
            arena_single[i] as f64,
            owned_out[i] as f64,
            1e-5,
            1e-5,
        )?;
    }

    for (pi, prec) in [CpuMoePrecision::ExactF32, CpuMoePrecision::FastQ8_1]
        .iter()
        .enumerate()
    {
        let disp = NemochonkCpuMoeDispatcher::new(*prec, NEMOCHONK_RELU2_TANH_CLAMP);
        let mut y_m1_0 = vec![0.0f32; dl];
        let mut y_m1_1 = vec![0.0f32; dl];
        let mut y_batch = vec![0.0f32; 2 * dl];
        let _ = disp
            .dispatch_m1(&arena, 0, &z_batch[..dl], &sel0, &mut y_m1_0, false, &mut scratch, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 650 + pi as u64, "dispatch_m1 0", e))?;
        let _ = disp
            .dispatch_m1(&arena, 0, &z_batch[dl..2 * dl], &sel1, &mut y_m1_1, false, &mut scratch, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 652 + pi as u64, "dispatch_m1 1", e))?;
        let _ = disp
            .dispatch_batch(&arena, 0, &z_batch, 2, &sel_slices, &mut y_batch, false, &mut scratch, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 654 + pi as u64, "dispatch_batch", e))?;
        for i in 0..dl {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (660 + pi * 64 + i) as u64,
                "dispatch_batch token 0 matches dispatch_m1",
                y_batch[i] as f64,
                y_m1_0[i] as f64,
                1e-4,
                1e-4,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (692 + pi * 64 + i) as u64,
                "dispatch_batch token 1 matches dispatch_m1",
                y_batch[dl + i] as f64,
                y_m1_1[i] as f64,
                1e-4,
                1e-4,
            )?;
        }
        fold_f32_slice(&mut digest, &y_batch);
    }
    checks += 1;

    let mut all_up_cat = Vec::new();
    let mut all_dn_cat = Vec::new();
    for eid in 0..n_exp {
        all_up_cat.extend_from_slice(&raw_ups[eid]);
        all_dn_cat.extend_from_slice(&raw_dns[eid]);
    }
    let eids_all: Vec<usize> = (0..n_exp).collect();
    let exp_tuples: Vec<(usize, &[u8], &[u8])> = (0..n_exp)
        .map(|eid| (eid, raw_ups[eid].as_slice(), raw_dns[eid].as_slice()))
        .collect();
    let mut arena_sl = NemochonkCpuArena::new_indexed(n_exp * per_exp, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 740, "arena_sl", e))?;
    arena_sl
        .insert_layer_mxfp4_from_slices_parallel(0, dl, fe, &eids_all, &all_up_cat, &all_dn_cat, None)
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 741, "insert_layer_mxfp4_from_slices_parallel", e)
        })?;
    let mut arena_ex = NemochonkCpuArena::new_indexed(n_exp * per_exp, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 742, "arena_ex", e))?;
    arena_ex
        .insert_experts_mxfp4_parallel(0, dl, fe, &exp_tuples, None)
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 743, "insert_experts_mxfp4_parallel", e)
        })?;
    let mut repack_match = arena.used_bytes() == arena_sl.used_bytes()
        && arena.used_bytes() == arena_ex.used_bytes();
    for eid in 0..n_exp {
        match (
            arena.get_expert(0, eid),
            arena_sl.get_expert(0, eid),
            arena_ex.get_expert(0, eid),
        ) {
            (Some(v0), Some(v1), Some(v2)) => {
                if v0.w_up_r4 != v1.w_up_r4
                    || v0.w_up_r4 != v2.w_up_r4
                    || v0.w_down_col.data != v1.w_down_col.data
                    || v0.w_down_col.data != v2.w_down_col.data
                {
                    repack_match = false;
                }
            }
            _ => repack_match = false,
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        744,
        repack_match,
        "Miri parallel-API arena repack (slices & tuples) matches sequential insert_expert_mxfp4 bit-exact",
        || "arena repack mismatch".to_string(),
    )?;

    let mut flat_routes = Vec::new();
    for (slot_idx, &(eid, wt)) in sel0.iter().enumerate() {
        flat_routes.push(BatchExpertRoute {
            token_idx: 0,
            slot_idx,
            expert_id: eid,
            weight: wt,
        });
    }
    for (slot_idx, &(eid, wt)) in sel1.iter().enumerate() {
        flat_routes.push(BatchExpertRoute {
            token_idx: 1,
            slot_idx,
            expert_id: eid,
            weight: wt,
        });
    }
    let mut batch_scratch = CpuMoeBatchScratch::new(dl, fe, 2, flat_routes.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 745, "CpuMoeBatchScratch::new", e))?;
    let mut runner = AsyncCpuMoeRunner::new(dl, fe, 3, 2)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 746, "AsyncCpuMoeRunner::new", e))?;

    for (pi, prec) in [CpuMoePrecision::ExactF32, CpuMoePrecision::FastQ8_1]
        .iter()
        .enumerate()
    {
        let disp = NemochonkCpuMoeDispatcher::new(*prec, NEMOCHONK_RELU2_TANH_CLAMP);
        let mut y_sync_m1 = vec![0.0f32; dl];
        let _ = disp
            .dispatch_m1(&arena, 0, &z_batch[..dl], &sel0, &mut y_sync_m1, false, &mut scratch, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 747, "sync m1", e))?;
        let mut y_sync_bg = vec![0.0f32; 2 * dl];
        let _ = disp
            .dispatch_batch_grouped(
                &arena,
                0,
                &z_batch,
                2,
                &flat_routes,
                &mut y_sync_bg,
                false,
                &mut batch_scratch,
                None,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 748, "sync grouped", e))?;

        let g_m1 = disp
            .spawn_async_m1(&mut runner, &arena, None, 0, &z_batch[..dl], &sel0)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 749, "async m1", e))?;
        let mut y_am1 = vec![0.0f32; dl];
        let _ = disp
            .join_async_m1(g_m1, &mut y_am1, false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 750, "join m1", e))?;

        let g_sl = disp
            .spawn_async_m1(&mut runner, &arena, None, 0, &z_batch[..dl], &sel0)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 751, "async m1 slice", e))?;
        let (sl_ref, _) = g_sl
            .join_slice()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 752, "join_slice", e))?;
        let sl_copy = sl_ref.to_vec();

        let g_bg = disp
            .spawn_async_batch_grouped(&mut runner, &arena, None, 0, &z_batch, 2, &flat_routes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 753, "async bg", e))?;
        let mut y_abg = vec![0.25f32; 2 * dl];
        let _ = disp
            .join_async_batch_grouped(g_bg, &mut y_abg, true)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 754, "join bg", e))?;

        let g_drop = disp
            .spawn_async_m1(&mut runner, &arena, None, 0, &z_batch[..dl], &sel0)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 755, "async drop", e))?;
        drop(g_drop);

        let g_empty = disp
            .spawn_async_m1(&mut runner, &arena, None, 0, &z_batch[..dl], &[])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 756, "async empty", e))?;
        let mut y_empty = vec![1.0f32; dl];
        let _ = disp
            .join_async_m1(g_empty, &mut y_empty, false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 757, "join empty", e))?;

        let g_err = disp
            .spawn_async_m1(&mut runner, &arena, None, 0, &z_batch[..dl], &[(99, 1.0)])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 758, "async err spawn", e))?;
        let mut y_err = vec![0.0f32; dl];
        let async_missing_err = disp.join_async_m1(g_err, &mut y_err, false).is_err();

        for i in 0..dl {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (760 + pi * 32 + i) as u64,
                "Miri AsyncCpuMoeRunner m1 join_into & join_slice match sync",
                y_am1[i] as f64,
                y_sync_m1[i] as f64,
                1e-4,
                1e-4,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (760 + pi * 32 + i) as u64,
                "Miri AsyncCpuMoeRunner join_slice matches sync",
                sl_copy[i] as f64,
                y_sync_m1[i] as f64,
                1e-4,
                1e-4,
            )?;
        }
        for i in 0..(2 * dl) {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (770 + pi * 64 + i) as u64,
                "Miri AsyncCpuMoeRunner batch_grouped accumulate matches sync",
                y_abg[i] as f64,
                (y_sync_bg[i] + 0.25) as f64,
                1e-4,
                1e-4,
            )?;
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            795 + pi as u64,
            !runner.is_in_flight()
                && y_empty.iter().all(|&v| v == 0.0)
                && async_missing_err
                && batch_scratch.last_unique_experts() == 4,
            "Miri AsyncCpuMoeRunner raw payload ownership, early drop, empty job, and error propagation are UB-free",
            || format!("in_flight={} err={async_missing_err}", runner.is_in_flight()),
        )?;
    }

    let mut half_arena = NemochonkCpuArena::new_indexed(n_exp * per_exp, 1, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "half_arena", e))?;
    for eid in (0..n_exp).step_by(2) {
        half_arena
            .insert_expert_mxfp4(0, eid, dl, fe, &raw_ups[eid], &raw_dns[eid])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "half_arena insert", e))?;
    }
    let mut dax_store = OptaneDaxDirectStore::from_raw_layers(
        1,
        vec![ColdDaxLayerInit {
            layer_idx: 0,
            n_expert: n_exp,
            latent_dim: dl,
            inter_dim: fe,
            all_up_raw: all_up_cat.clone(),
            all_down_raw: all_dn_cat.clone(),
        }],
        default_dax_throttle_config(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "OptaneDaxDirectStore::from_raw_layers", e))?;
    let cold_view = dax_store
        .get_expert(0, 1)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 796, "dax get_expert(0,1)", "missing"))?;
    let mut cold_q8 = vec![NcBlockQ8_1::default(); 2 * (dl / NC_QK8_1)];
    quantize_row_q8_1(&z_batch[..dl], &mut cold_q8[..(dl / NC_QK8_1)])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "cold_q8 t0", e))?;
    quantize_row_q8_1(&z_batch[dl..2 * dl], &mut cold_q8[(dl / NC_QK8_1)..])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "cold_q8 t1", e))?;
    let mut cold_inter = vec![0.0f32; 2 * fe];
    let mut cold_out = vec![0.0f32; 2 * dl];
    let (cold_st_m1, cold_b_m1) = eval_cold_dax_expert_m1(
        cold_view,
        &z_batch[..dl],
        &cold_q8[..(dl / NC_QK8_1)],
        CpuMoePrecision::FastQ8_1,
        NEMOCHONK_RELU2_TANH_CLAMP,
        &mut cold_inter[..fe],
        &mut cold_out[..dl],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "eval_cold_dax_expert_m1", e))?;
    let (cold_st_mb, cold_b_mb) = eval_cold_dax_expert_batch(
        cold_view,
        &z_batch,
        &cold_q8,
        2,
        CpuMoePrecision::FastQ8_1,
        NEMOCHONK_RELU2_TANH_CLAMP,
        &mut cold_inter,
        &mut cold_out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "eval_cold_dax_expert_batch", e))?;

    let disp_tiered = NemochonkCpuMoeDispatcher::new(CpuMoePrecision::FastQ8_1, NEMOCHONK_RELU2_TANH_CLAMP);
    let mut y_t_m1_ref = vec![0.0f32; dl];
    let _ = disp_tiered
        .dispatch_m1(&arena, 0, &z_batch[..dl], &sel0, &mut y_t_m1_ref, false, &mut scratch, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "tiered ref m1", e))?;
    let mut y_t_m1 = vec![0.0f32; dl];
    let st_t_m1 = disp_tiered
        .dispatch_m1_tiered(
            Some(&half_arena),
            Some(&dax_store),
            0,
            &z_batch[..dl],
            &sel0,
            &mut y_t_m1,
            false,
            &mut scratch,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "dispatch_m1_tiered", e))?;
    let mut y_t_bg_ref = vec![0.0f32; 2 * dl];
    let _ = disp_tiered
        .dispatch_batch_grouped(
            &arena,
            0,
            &z_batch,
            2,
            &flat_routes,
            &mut y_t_bg_ref,
            false,
            &mut batch_scratch,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "tiered ref bg", e))?;
    let mut y_t_bg = vec![0.0f32; 2 * dl];
    let st_t_bg = disp_tiered
        .dispatch_batch_grouped_tiered(
            Some(&half_arena),
            Some(&dax_store),
            0,
            &z_batch,
            2,
            &flat_routes,
            &mut y_t_bg,
            false,
            &mut batch_scratch,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "dispatch_batch_grouped_tiered", e))?;
    let g_t_m1 = disp_tiered
        .spawn_async_m1_tiered(
            &mut runner,
            Some(&half_arena),
            Some(&dax_store),
            None,
            0,
            &z_batch[..dl],
            &sel0,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "spawn_async_m1_tiered", e))?;
    let (sl_t_m1, _) = g_t_m1
        .join_slice()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "join_slice tiered", e))?;
    let sl_t_m1_copy = sl_t_m1.to_vec();
    let g_t_bg = disp_tiered
        .spawn_async_batch_grouped_tiered(
            &mut runner,
            Some(&half_arena),
            Some(&dax_store),
            None,
            0,
            &z_batch,
            2,
            &flat_routes,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "spawn_async_batch_grouped_tiered", e))?;
    let mut y_at_bg = vec![0.0f32; 2 * dl];
    let _ = disp_tiered
        .join_async_batch_grouped(g_t_bg, &mut y_at_bg, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "join async tiered bg", e))?;
    let g_t_drop = disp_tiered
        .spawn_async_m1_tiered(
            &mut runner,
            Some(&half_arena),
            Some(&dax_store),
            None,
            0,
            &z_batch[..dl],
            &sel0,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 796, "spawn_async_m1_tiered drop", e))?;
    drop(g_t_drop);

    for i in 0..dl {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (796 + i) as u64,
            "Miri tiered dispatch_m1 & async match ZoneAR4",
            y_t_m1[i] as f64,
            y_t_m1_ref[i] as f64,
            1e-4,
            1e-4,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (796 + i) as u64,
            "Miri async tiered join_slice matches ZoneAR4",
            sl_t_m1_copy[i] as f64,
            y_t_m1_ref[i] as f64,
            1e-4,
            1e-4,
        )?;
    }
    for i in 0..(2 * dl) {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (797 + i) as u64,
            "Miri tiered batch_grouped & async match ZoneAR4",
            y_t_bg[i] as f64,
            y_t_bg_ref[i] as f64,
            1e-4,
            1e-4,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (797 + i) as u64,
            "Miri async tiered batch_grouped matches ZoneAR4",
            y_at_bg[i] as f64,
            y_t_bg_ref[i] as f64,
            1e-4,
            1e-4,
        )?;
    }
    fold_digest(&mut digest, dax_store.total_optane_hits());
    fold_digest(&mut digest, dax_store.total_optane_bytes_read());

    let halt_d = dax_store.observe_epoch(50_000_000, 25, 77, true);
    let g_halt = disp_tiered
        .spawn_async_m1_tiered(
            &mut runner,
            Some(&half_arena),
            Some(&dax_store),
            None,
            0,
            &z_batch[..dl],
            &sel0,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 798, "spawn halt", e))?;
    let mut y_halt_out = vec![0.0f32; dl];
    let async_halt_err = disp_tiered.join_async_m1(g_halt, &mut y_halt_out, false).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        798,
        cold_st_m1.total_cols == fe
            && cold_st_mb.total_cols == 2 * fe
            && (cold_b_m1 > 0 || cold_st_m1.active_cols == 0)
            && (cold_b_mb > 0 || cold_st_mb.active_cols == 0)
            && st_t_m1.zone_a_experts == 2
            && st_t_m1.optane_hits == 1
            && st_t_bg.zone_a_experts == 4
            && st_t_bg.optane_hits == 2
            && halt_d.mode == DaxThrottleMode::ThermalHalt
            && async_halt_err
            && !runner.is_in_flight()
            && dax_store.zone_b_spill_bytes() == 0,
        "Miri OptaneDaxDirectStore cold eval, tiered sync/async dispatch, and ThermalHalt error propagation are UB-free",
        || format!("st_m1={st_t_m1:?} st_bg={st_t_bg:?} halt_err={async_halt_err}"),
    )?;
    let _ = dax_store.observe_epoch(10_000_000, 25, 60, true);
    checks += 1;

    let cm_v = arena
        .get_expert(0, 0)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 797, "get_expert(0,0)", "missing"))?
        .w_down_col;
    let mut h_mb = vec![0.0f32; 3 * fe];
    for c in 0..(3 * fe) {
        h_mb[c] = if c % 5 == 0 { 0.5 } else { -0.5 };
    }
    let _ = relu2_tanh_clamp_inplace(&mut h_mb, NEMOCHONK_RELU2_TANH_CLAMP);
    let mut mb_out = vec![0.0f32; 3 * (dl + 2)];
    let mb_st = cm_v
        .sparse_matmul_into_batch(&h_mb, 3, &mut mb_out, dl + 2)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 798, "sparse_matmul_into_batch", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        799,
        mb_st.skipped_cols > 0 && mb_out.iter().all(|v| v.is_finite()),
        "Miri ColMajorMxfp4View::sparse_matmul_into_batch is finite and UB-free",
        || format!("st={mb_st:?}"),
    )?;
    checks += 1;

    let r16_rows = 21usize;
    let r16_nb = 2usize;
    let r16_k = r16_nb * NC_QK_MXFP4;
    let r16_raw = make_nc_mxfp4_matrix(&mut rng, r16_rows, r16_k);
    let r16_mat = Mxfp4R4Matrix::from_row_major(&r16_raw, r16_rows, r16_k)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 800, "r16_mat", e))?;
    let mut r16_strip = vec![BlockQ8_0R16::default(); r16_nb];
    let mut r16_strip_sc = vec![BlockQ8_0R16::default(); r16_nb];
    convert_mxfp4_r4_to_q8_0_r16_strip(&r16_mat.blocks, r16_nb, 0, &mut r16_strip)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 801, "conv_r16", e))?;
    convert_mxfp4_r4_to_q8_0_r16_strip_scalar(&r16_mat.blocks, r16_nb, 0, &mut r16_strip_sc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 802, "conv_r16_sc", e))?;
    let r16_m = 5usize;
    let mut r16_yq = vec![NcBlockQ8_1::default(); r16_m * r16_nb];
    let mut r16_ya = vec![R16ActBlock::default(); r16_m * r16_nb];
    for t in 0..r16_m {
        let xt: Vec<f32> = (0..r16_k).map(|_| rng.signed_f32(1.1)).collect();
        quantize_row_q8_1(&xt, &mut r16_yq[t * r16_nb..(t + 1) * r16_nb])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 803, "r16_yq", e))?;
        for b in 0..r16_nb {
            let q = r16_yq[t * r16_nb + b];
            r16_ya[t * r16_nb + b] = R16ActBlock {
                d: q.d,
                sum_q: q.sum_q,
                qs: q.qs,
            };
        }
    }
    let r16_stride = r16_rows + 2;
    let mut o_strip = vec![0.0f32; r16_m * r16_stride];
    let mut o_strip_sc = vec![0.0f32; r16_m * r16_stride];
    q8_0_r16_gemm_strip(&r16_strip, r16_nb, &r16_ya, r16_m, &mut o_strip, r16_stride, 1, 15)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 804, "r16_gemm", e))?;
    q8_0_r16_gemm_strip_scalar(&r16_strip_sc, r16_nb, &r16_ya, r16_m, &mut o_strip_sc, r16_stride, 1, 15)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 805, "r16_gemm_sc", e))?;
    let mut o_r16 = vec![0.0f32; r16_m * r16_stride];
    let mut o_r16_sc = vec![0.0f32; r16_m * r16_stride];
    let mut o_r4 = vec![0.0f32; r16_m * r16_stride];
    matmul_mxfp4_r4_q8_1_r16(&r16_mat.blocks, r16_rows, r16_nb, 0, r16_rows, &r16_yq, r16_m, &mut o_r16, r16_stride)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 806, "mm_r16", e))?;
    matmul_mxfp4_r4_q8_1_r16_scalar(&r16_mat.blocks, r16_rows, r16_nb, 0, r16_rows, &r16_yq, r16_m, &mut o_r16_sc, r16_stride)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 807, "mm_r16_sc", e))?;
    matmul_mxfp4_r4_q8_1_scalar(&r16_mat.blocks, r16_rows, r16_nb, 0, r16_rows, &r16_yq, r16_m, &mut o_r4, r16_stride)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 808, "mm_r4_sc", e))?;

    let exp0_m = arena
        .get_expert(0, 0)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 809, "exp0_m", "missing"))?;
    let span_m = 5usize;
    let z_sp: Vec<f32> = (0..span_m * dl).map(|_| rng.signed_f32(1.0)).collect();
    let nb_dl_m = dl / NC_QK_MXFP4;
    let mut z_sp_q8 = vec![NcBlockQ8_1::default(); span_m * nb_dl_m];
    for t in 0..span_m {
        quantize_row_q8_1(&z_sp[t * dl..(t + 1) * dl], &mut z_sp_q8[t * nb_dl_m..(t + 1) * nb_dl_m])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 810, "z_sp_q8", e))?;
    }
    let idx_g = [0usize, 2, 4, 1];
    let wts_g = [0.5f32, 0.4, 0.6, 0.3];
    let mut g_out1 = vec![0.0f32; idx_g.len() * dl];
    let mut g_out2 = vec![0.0f32; idx_g.len() * dl];
    let mut g_q8_sc = vec![NcBlockQ8_1::default(); idx_g.len() * nb_dl_m];
    let mut g_z_sc = vec![0.0f32; idx_g.len() * dl];
    let mut g_inter_sc = vec![0.0f32; idx_g.len() * fe];
    let gst1 = eval_expert_group_batched(
        exp0_m,
        &z_sp,
        &idx_g,
        CpuMoePrecision::FastQ8_1,
        NEMOCHONK_RELU2_TANH_CLAMP,
        &mut g_out1,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 811, "miri_egb", e))?;
    let gst2 = eval_expert_group_batched_with_q8(
        exp0_m,
        &z_sp,
        &z_sp_q8,
        &idx_g,
        CpuMoePrecision::FastQ8_1,
        NEMOCHONK_RELU2_TANH_CLAMP,
        &mut g_q8_sc,
        &mut g_z_sc,
        &mut g_inter_sc,
        &mut g_out2,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 812, "miri_egb_q8", e))?;
    let sp_groups = [
        SpanExpertGroup {
            expert_id: 0,
            token_indices: &idx_g,
            token_weights: &wts_g,
        },
        SpanExpertGroup {
            expert_id: 1,
            token_indices: &[1, 3],
            token_weights: &[0.5, 0.5],
        },
    ];
    let mut y_sp = vec![0.0f32; span_m * dl];
    let sp_st = eval_span_expert_groups_parallel(
        None,
        Some(&half_arena),
        Some(&dax_store),
        0,
        &z_sp,
        span_m,
        &sp_groups,
        CpuMoePrecision::FastQ8_1,
        NEMOCHONK_RELU2_TANH_CLAMP,
        &mut y_sp,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 813, "miri_span_eval", e))?;
    let mut y_sp_acc = vec![0.25f32; span_m * dl];
    let _ = accumulate_span_expert_groups_parallel(
        None,
        Some(&half_arena),
        Some(&dax_store),
        0,
        &z_sp,
        span_m,
        &sp_groups,
        CpuMoePrecision::FastQ8_1,
        NEMOCHONK_RELU2_TANH_CLAMP,
        &mut y_sp_acc,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 814, "miri_span_acc", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        815,
        r16_strip == r16_strip_sc
            && o_strip.iter().zip(o_strip_sc.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
            && o_r16.iter().zip(o_r16_sc.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
            && o_r16.iter().zip(o_r4.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
            && gst1 == gst2
            && g_out1.iter().zip(g_out2.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
            && sp_st.zone_a_experts == 4
            && sp_st.optane_hits == 2
            && y_sp.iter().all(|v| v.is_finite())
            && y_sp_acc.iter().all(|v| v.is_finite()),
        "Miri Q8_0_R16 strip GEMM, MXFP4 R16 matmul, and SpanExpertGroup batched/tiered evaluators are bit-exact and UB-free",
        || format!("sp_st={sp_st:?}"),
    )?;
    fold_f32_slice(&mut digest, &o_r16);
    fold_f32_slice(&mut digest, &y_sp);
    checks += 1;

    #[cfg(not(miri))]
    {
        let pool2 = PinnedWorkerPool::with_config(WorkerPoolConfig {
            n_threads: 2,
            spin_us: 50,
            pin_main_core0: false,
            idle_poll: None,
        });
        let p_bf16_rows = 70usize;
        let mut p_bf16_raw = Vec::with_capacity(p_bf16_rows * k_cols * 2);
        for _ in 0..(p_bf16_rows * k_cols) {
            p_bf16_raw.extend_from_slice(&f32_to_bf16(rng.signed_f32(1.4)).to_le_bytes());
        }
        let mut p_q8_ser = vec![0u8; p_bf16_rows * (k_cols / 32) * 34];
        let mut p_q8_par = vec![0u8; p_q8_ser.len()];
        quantize_bf16_to_q8_0_row_scalar(&p_bf16_raw, &mut p_q8_ser)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 bf16 ser", e))?;
        quantize_bf16_to_q8_0_parallel(&p_bf16_raw, p_bf16_rows, k_cols, &mut p_q8_par, Some(&pool2))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 bf16 par", e))?;
        let p_q8_mat =
            quantize_bf16_matrix_to_q8_0_parallel(&p_bf16_raw, p_bf16_rows, k_cols, Some(&pool2))
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 bf16 mat", e))?;

        let ur_rows = 68usize;
        let ur_raw = make_nc_mxfp4_matrix(&mut rng, ur_rows, k_cols);
        let ur_mat = Mxfp4R4Matrix::from_row_major(&ur_raw, ur_rows, k_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 ur_mat", e))?;
        let mut ur_par = vec![0u8; ur_raw.len()];
        unrepack_mxfp4_from_r4_parallel(&ur_mat.blocks, ur_rows, k_cols, &mut ur_par, Some(&pool2))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 ur_r4 par", e))?;

        let wd_out = 69usize;
        let wd_raw = make_nc_mxfp4_matrix(&mut rng, wd_out, k_cols);
        let wd_cm = ColMajorMxfp4WDown::from_row_major(&wd_raw, wd_out, k_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 wd_cm", e))?;
        let mut wd_par = vec![0u8; wd_raw.len()];
        unrepack_col_major_mxfp4_wdown_parallel(&wd_cm.data, wd_out, k_cols, &mut wd_par, Some(&pool2))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 ur_wdown par", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            799,
            p_q8_par == p_q8_ser && p_q8_mat == p_q8_ser && ur_par == ur_raw && wd_par == wd_raw,
            "2-thread parallel BF16->Q8_0, unrepack_r4, and unrepack_col_major_wdown match serial byte-exact",
            || "parallel Wave 3 quant/unrepack mismatch".to_string(),
        )?;

        let m_strag = 40usize;
        let z_strag: Vec<f32> = (0..m_strag * dl).map(|_| rng.signed_f32(1.1)).collect();
        let mut strag_routes = Vec::with_capacity(m_strag * 2);
        for t in 0..m_strag {
            strag_routes.push(BatchExpertRoute {
                token_idx: t,
                slot_idx: 0,
                expert_id: 0,
                weight: 0.6,
            });
            strag_routes.push(BatchExpertRoute {
                token_idx: t,
                slot_idx: 1,
                expert_id: 1 + (t % 3),
                weight: 0.4,
            });
        }
        let mut strag_bs = CpuMoeBatchScratch::new(dl, fe, m_strag, strag_routes.len())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "strag_bs", e))?;
        let mut y_strag_ser = vec![0.0f32; m_strag * dl];
        let mut y_strag_par = vec![0.0f32; m_strag * dl];
        let _ = disp_tiered
            .dispatch_batch_grouped_tiered(
                Some(&half_arena),
                Some(&dax_store),
                0,
                &z_strag,
                m_strag,
                &strag_routes,
                &mut y_strag_ser,
                false,
                &mut strag_bs,
                None,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 strag ser", e))?;
        let _ = disp_tiered
            .dispatch_batch_grouped_tiered(
                Some(&half_arena),
                Some(&dax_store),
                0,
                &z_strag,
                m_strag,
                &strag_routes,
                &mut y_strag_par,
                false,
                &mut strag_bs,
                Some(&pool2),
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 strag par", e))?;
        let g_strag_bg = disp_tiered
            .spawn_async_batch_grouped_tiered(
                &mut runner,
                Some(&half_arena),
                Some(&dax_store),
                Some(&pool2),
                0,
                &z_strag,
                m_strag,
                &strag_routes,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 strag async", e))?;
        let mut y_strag_async = vec![0.0f32; m_strag * dl];
        let _ = disp_tiered
            .join_async_batch_grouped(g_strag_bg, &mut y_strag_async, false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "p2 strag join", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            799,
            y_strag_par
                .iter()
                .zip(y_strag_ser.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && y_strag_async
                    .iter()
                    .zip(y_strag_ser.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && strag_bs.last_unique_experts() == 4,
            "2-thread straggler-split M=40 tiered sync & async match serial bit-exact with exact unique expert count",
            || format!("uniq={}", strag_bs.last_unique_experts()),
        )?;

        let mut arena_p2_sl = NemochonkCpuArena::new_indexed(n_exp * per_exp, 1, n_exp, false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "arena_p2_sl", e))?;
        arena_p2_sl
            .insert_layer_mxfp4_from_slices_parallel(
                0,
                dl,
                fe,
                &eids_all,
                &all_up_cat,
                &all_dn_cat,
                Some(&pool2),
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "par2 slices", e))?;
        let mut arena_p2_ex = NemochonkCpuArena::new_indexed(n_exp * per_exp, 1, n_exp, false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "arena_p2_ex", e))?;
        arena_p2_ex
            .insert_experts_mxfp4_parallel(0, dl, fe, &exp_tuples, Some(&pool2))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 799, "par2 exps", e))?;
        for eid in 0..n_exp {
            let v0 = arena.get_expert(0, eid).expect("seq expert");
            let v1 = arena_p2_sl.get_expert(0, eid).expect("par2 sl expert");
            let v2 = arena_p2_ex.get_expert(0, eid).expect("par2 ex expert");
            check_invariant(
                SUITE,
                scenario,
                seed,
                800 + eid as u64,
                v0.w_up_r4 == v1.w_up_r4
                    && v0.w_up_r4 == v2.w_up_r4
                    && v0.w_down_col.data == v1.w_down_col.data
                    && v0.w_down_col.data == v2.w_down_col.data,
                "2-thread parallel arena repack matches sequential bit-exact",
                || format!("eid={eid}"),
            )?;
        }
        for (pi, prec) in [CpuMoePrecision::ExactF32, CpuMoePrecision::FastQ8_1]
            .iter()
            .enumerate()
        {
            let disp = NemochonkCpuMoeDispatcher::new(*prec, NEMOCHONK_RELU2_TANH_CLAMP);
            let mut y_ser = vec![0.0f32; dl];
            let mut y_par = vec![0.0f32; dl];
            let _ = disp
                .dispatch_m1(&arena, 0, &z_batch[..dl], &sel0, &mut y_ser, false, &mut scratch, None)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 800 + pi as u64, "ser m1", e))?;
            let _ = disp
                .dispatch_m1(
                    &arena,
                    0,
                    &z_batch[..dl],
                    &sel0,
                    &mut y_par,
                    false,
                    &mut scratch,
                    Some(&pool2),
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 802 + pi as u64, "par m1", e))?;
            let mut b_ser = vec![0.0f32; 2 * dl];
            let mut b_par = vec![0.0f32; 2 * dl];
            let _ = disp
                .dispatch_batch(&arena, 0, &z_batch, 2, &sel_slices, &mut b_ser, false, &mut scratch, None)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 804 + pi as u64, "ser batch", e))?;
            let _ = disp
                .dispatch_batch(
                    &arena,
                    0,
                    &z_batch,
                    2,
                    &sel_slices,
                    &mut b_par,
                    false,
                    &mut scratch,
                    Some(&pool2),
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 806 + pi as u64, "par batch", e))?;
            let g_bg_p = disp
                .spawn_async_batch_grouped(
                    &mut runner,
                    &arena_p2_sl,
                    Some(&pool2),
                    0,
                    &z_batch,
                    2,
                    &flat_routes,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 807 + pi as u64, "async bg p2", e))?;
            let mut b_async = vec![0.0f32; 2 * dl];
            let _ = disp
                .join_async_batch_grouped(g_bg_p, &mut b_async, false)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 808 + pi as u64, "join bg p2", e))?;
            let g_bg_drop = disp
                .spawn_async_batch_grouped(
                    &mut runner,
                    &arena_p2_sl,
                    Some(&pool2),
                    0,
                    &z_batch,
                    2,
                    &flat_routes,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 809 + pi as u64, "async bg drop", e))?;
            drop(g_bg_drop);
            for i in 0..dl {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    (810 + pi * 64 + i) as u64,
                    "parallel dispatch_m1 matches serial",
                    y_par[i] as f64,
                    y_ser[i] as f64,
                    1e-5,
                    1e-5,
                )?;
            }
            for i in 0..(2 * dl) {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (880 + pi * 64 + i) as u64,
                    b_par[i].to_bits() == b_ser[i].to_bits()
                        && b_async[i].to_bits() == b_ser[i].to_bits(),
                    "2-thread parallel & async batch_grouped match serial bit-exact",
                    || format!("i={i} ser={} par={} async={}", b_ser[i], b_par[i], b_async[i]),
                )?;
            }
            let missing_err = disp
                .dispatch_m1(
                    &arena,
                    0,
                    &z_batch[..dl],
                    &[(0, 0.5), (99, 0.5)],
                    &mut y_par,
                    false,
                    &mut scratch,
                    Some(&pool2),
                )
                .is_err();
            check_invariant(
                SUITE,
                scenario,
                seed,
                950 + pi as u64,
                missing_err && !runner.is_in_flight(),
                "parallel dispatch_m1 reports missing expert error cleanly without UB",
                || format!("prec={prec:?}"),
            )?;
        }
        checks += 1;
    }

    Ok((checks, digest))
}

pub fn run_miri_muse_quants(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_muse_quants";
    let mut rng = SimRng::new(seed ^ 0x4D55_5345_A1B2_C3D4);
    let mut checks = 0u64;
    let mut digest = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        core::mem::size_of::<MuseBlockQ4_0>() == 18
            && core::mem::size_of::<MuseBlockQ8_0>() == 34
            && core::mem::size_of::<MuseBlockQ8_1>() == 40
            && MUSE_QK4_0 == 32
            && MUSE_QK8_0 == 32
            && MUSE_QK8_1 == 32
            && MUSE_QK_K == 256,
        "ti-muse quant block ABI sizes and block lengths match GGML contract",
        || "unexpected ti-muse quant ABI size".to_string(),
    )?;
    checks += 1;

    let special_f32 = [
        0.0f32,
        -0.0f32,
        1.0,
        -1.0,
        0.5,
        -2.75,
        1e-5,
        65504.0,
        -65504.0,
        1e6,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for (idx, &v) in special_f32.iter().enumerate() {
        let h16 = muse_f32_to_f16(v);
        let rt16 = muse_f16_to_f32(h16);
        let hb = muse_f32_to_bf16(v);
        let rtb = muse_bf16_to_f32(hb);
        fold_digest(&mut digest, ((h16 as u64) << 16) | (hb as u64));
        if v.is_finite() && v.abs() <= 65504.0 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                1 + idx as u64,
                rt16.is_finite() && rtb.is_finite(),
                "f16/bf16 conversions stay finite in range",
                || format!("v={v} rt16={rt16} rtb={rtb}"),
            )?;
        }
    }
    checks += 1;

    let k = MUSE_QK_K;
    let rows = 3usize;
    let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(1.5)).collect();
    let y_tail: Vec<f32> = (0..(k + 15)).map(|_| rng.signed_f32(1.2)).collect();
    let x_tail: Vec<f32> = (0..(k + 15)).map(|_| rng.signed_f32(1.2)).collect();

    let dot_tail = muse_dot_f32(&x_tail, &y_tail)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "dot_f32", e))?;
    let mut dot_tail_ref = 0.0f64;
    for (&a, &b) in x_tail.iter().zip(y_tail.iter()) {
        dot_tail_ref += (a as f64) * (b as f64);
    }
    check_close_f64(
        SUITE,
        scenario,
        seed,
        21,
        "muse dot_f32 tail matches f64 ref",
        dot_tail as f64,
        dot_tail_ref,
        1e-4,
        1e-4,
    )?;
    checks += 1;

    let mut q8_0_raw = vec![0u8; (k / MUSE_QK8_0) * 34];
    muse_quantize_row_q8_0(&x, &mut q8_0_raw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "quantize_row_q8_0", e))?;
    let mut dq_q8_0 = vec![0.0f32; k];
    muse_dequantize_row_q8_0(&q8_0_raw, &mut dq_q8_0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "dequantize_row_q8_0", e))?;
    for &b in &q8_0_raw {
        fold_digest(&mut digest, b as u64);
    }

    let mut q8_1_blks = vec![MuseBlockQ8_1::default(); k / MUSE_QK8_1];
    muse_quantize_row_q8_1(&x, &mut q8_1_blks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 32, "quantize_row_q8_1", e))?;
    for blk in &q8_1_blks {
        let mut sum_q = 0i32;
        for &q in &blk.qs {
            sum_q += q as i32;
            fold_digest(&mut digest, (q as u8) as u64);
        }
        check_close_f64(
            SUITE,
            scenario,
            seed,
            33,
            "BlockQ8_1 s == d * sum(qs)",
            blk.s as f64,
            (blk.d as f64) * (sum_q as f64),
            1e-5,
            1e-5,
        )?;
    }
    checks += 1;

    let mut q4_0_raw = vec![0u8; (k / MUSE_QK4_0) * 18];
    muse_quantize_row_q4_0(&x, &mut q4_0_raw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 34, "quantize_row_q4_0", e))?;
    let mut dq_q4_0 = vec![0.0f32; k];
    muse_dequantize_row_q4_0(&q4_0_raw, &mut dq_q4_0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 35, "dequantize_row_q4_0", e))?;
    for &b in &q4_0_raw {
        fold_digest(&mut digest, b as u64);
    }

    let mut q4_k_raw = vec![0u8; (k / MUSE_QK_K) * 144];
    muse_quantize_row_q4_k(&x, &mut q4_k_raw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 36, "quantize_row_q4_k", e))?;
    let mut dq_q4_k = vec![0.0f32; k];
    muse_dequantize_row_q4_k(&q4_k_raw, &mut dq_q4_k)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 37, "dequantize_row_q4_k", e))?;
    for &b in &q4_k_raw {
        fold_digest(&mut digest, b as u64);
    }

    let mut q5_k_raw = vec![0u8; (k / MUSE_QK_K) * 176];
    q5_k_raw[0..2].copy_from_slice(&muse_f32_to_f16(0.03).to_le_bytes());
    q5_k_raw[2..4].copy_from_slice(&muse_f32_to_f16(0.42).to_le_bytes());
    rng.fill_bytes(&mut q5_k_raw[4..176]);
    let mut dq_q5_k = vec![0.0f32; k];
    muse_dequantize_row_q5_k(&q5_k_raw, &mut dq_q5_k)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 38, "dequantize_row_q5_k", e))?;

    let mut q6_k_raw = vec![0u8; (k / MUSE_QK_K) * 210];
    rng.fill_bytes(&mut q6_k_raw[0..208]);
    q6_k_raw[208..210].copy_from_slice(&muse_f32_to_f16(0.008).to_le_bytes());
    let mut dq_q6_k = vec![0.0f32; k];
    muse_dequantize_row_q6_k(&q6_k_raw, &mut dq_q6_k)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 39, "dequantize_row_q6_k", e))?;

    let mut f32_raw = Vec::with_capacity(k * 4);
    let mut f16_raw = Vec::with_capacity(k * 2);
    let mut bf16_raw = Vec::with_capacity(k * 2);
    for &v in &x {
        f32_raw.extend_from_slice(&v.to_le_bytes());
        f16_raw.extend_from_slice(&muse_f32_to_f16(v).to_le_bytes());
        bf16_raw.extend_from_slice(&muse_f32_to_bf16(v).to_le_bytes());
    }
    let mut dq_f32 = vec![0.0f32; k];
    let mut dq_f16 = vec![0.0f32; k];
    let mut dq_bf16 = vec![0.0f32; k];
    muse_dequantize_row_f32(&f32_raw, &mut dq_f32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40, "dequantize_row_f32", e))?;
    muse_dequantize_row_f16(&f16_raw, &mut dq_f16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 41, "dequantize_row_f16", e))?;
    muse_dequantize_row_bf16(&bf16_raw, &mut dq_bf16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 42, "dequantize_row_bf16", e))?;

    let probe: Vec<f32> = (0..k).map(|_| rng.signed_f32(1.1)).collect();
    let quant_cases: [(GgmlType, &[u8], &[f32]); 8] = [
        (GgmlType::F32, &f32_raw, &dq_f32),
        (GgmlType::F16, &f16_raw, &dq_f16),
        (GgmlType::BF16, &bf16_raw, &dq_bf16),
        (GgmlType::Q4_0, &q4_0_raw, &dq_q4_0),
        (GgmlType::Q8_0, &q8_0_raw, &dq_q8_0),
        (GgmlType::Q4_K, &q4_k_raw, &dq_q4_k),
        (GgmlType::Q5_K, &q5_k_raw, &dq_q5_k),
        (GgmlType::Q6_K, &q6_k_raw, &dq_q6_k),
    ];
    for (ti, &(ty, raw, dq_direct)) in quant_cases.iter().enumerate() {
        let mut dq_any = vec![0.0f32; k];
        muse_dequantize_row_any(ty, raw, &mut dq_any)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50 + ti as u64, "dequant_any", e))?;
        let dot_any = muse_dot_any_f32(ty, raw, &probe)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60 + ti as u64, "dot_any", e))?;
        let mut dot_from_dq = 0.0f64;
        for (&w, &xv) in dq_any.iter().zip(probe.iter()) {
            dot_from_dq += (w as f64) * (xv as f64);
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            70 + ti as u64,
            dq_any
                .iter()
                .zip(dq_direct.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "dequantize_row_any matches typed dequantizer bit-exact",
            || format!("ty={ty:?}"),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            80 + ti as u64,
            "dot_any_f32 matches dequantized dot",
            dot_any as f64,
            dot_from_dq,
            1e-4,
            1e-4,
        )?;

        let mut mat_raw = Vec::with_capacity(raw.len() * rows);
        for _ in 0..rows {
            mat_raw.extend_from_slice(raw);
        }
        let mut gemv_out = vec![0.0f32; rows];
        muse_gemv_any_f32(ty, &mat_raw, rows, k, &probe, &mut gemv_out)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 90 + ti as u64, "gemv_any", e))?;
        for r in 0..rows {
            check_invariant(
                SUITE,
                scenario,
                seed,
                100 + (ti * rows + r) as u64,
                gemv_out[r].to_bits() == dot_any.to_bits(),
                "gemv_any_f32 matches dot_any_f32 bit-exact",
                || format!("ty={ty:?} r={r}"),
            )?;
        }
        checks += 1;
    }

    for (gi, &ty) in MUSE_GSQ_RCO_DTYPES.iter().enumerate() {
        let raw = make_synth_gsq_matrix(ty, &mut rng, 1, k, 0.75);
        let mut dq_any = vec![0.0f32; k];
        muse_dequantize_row_any(ty, &raw, &mut dq_any).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 200 + gi as u64, "gsq_dequant_any", e)
        })?;
        let oracle_dq = independent_dequant_f64(ty, &raw, k);
        let mut max_elem_rel = 0.0f64;
        for (&g, &e) in dq_any.iter().zip(oracle_dq.iter()) {
            let r = ((g as f64) - e).abs() / e.abs().max(1.0);
            if r > max_elem_rel {
                max_elem_rel = r;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            220 + gi as u64,
            max_elem_rel <= 1e-5,
            "Miri GSQ-RCO dequantize_row_any matches independent_dequant_f64 with 0 UB",
            || format!("ty={ty:?} max_elem_rel={max_elem_rel:.3e}"),
        )?;

        let dot_any = muse_dot_any_f32(ty, &raw, &probe).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 240 + gi as u64, "gsq_dot_any", e)
        })?;
        let mut dot_ref = 0.0f64;
        for (&w, &xv) in oracle_dq.iter().zip(probe.iter()) {
            dot_ref += w * (xv as f64);
        }
        check_close_f64(
            SUITE,
            scenario,
            seed,
            260 + gi as u64,
            "Miri GSQ-RCO dot_any_f32 matches pure-f64 oracle",
            dot_any as f64,
            dot_ref,
            1e-4,
            1e-4,
        )?;
        fold_digest(&mut digest, dot_any.to_bits() as u64);

        let mut mat_raw = Vec::with_capacity(raw.len() * rows);
        for _ in 0..rows {
            mat_raw.extend_from_slice(&raw);
        }
        let mut gemv_out = vec![0.0f32; rows];
        muse_gemv_any_f32(ty, &mat_raw, rows, k, &probe, &mut gemv_out).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 280 + gi as u64, "gsq_gemv_any", e)
        })?;
        let mut bad_out = vec![0.0f32; k - 1];
        let mut bad_y = vec![0.0f32; rows];
        let err_ok = muse_dequantize_row_any(ty, &raw[..raw.len() - 1], &mut dq_any).is_err()
            && muse_dequantize_row_any(ty, &raw, &mut bad_out).is_err()
            && muse_dot_any_f32(ty, &raw[..raw.len() - 1], &probe).is_err()
            && muse_dot_any_f32(ty, &raw, &probe[..k - 1]).is_err()
            && muse_gemv_any_f32(ty, &mat_raw[..mat_raw.len() - 1], rows, k, &probe, &mut bad_y)
                .is_err();
        check_invariant(
            SUITE,
            scenario,
            seed,
            300 + gi as u64,
            err_ok && gemv_out.iter().all(|v| v.to_bits() == dot_any.to_bits()),
            "Miri GSQ-RCO gemv_any_f32 matches dot_any_f32 bit-exact and rejects malformed slices cleanly",
            || format!("ty={ty:?} err_ok={err_ok}"),
        )?;
        checks += 3;
    }

    let d_q4_0 = muse_dot_q4_0_f32(&q4_0_raw, &probe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 140, "dot_q4_0", e))?;
    let d_q8_0 = muse_dot_q8_0_f32(&q8_0_raw, &probe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 141, "dot_q8_0", e))?;
    let d_q4_k = muse_dot_q4_k_f32(&q4_k_raw, &probe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 142, "dot_q4_k", e))?;
    let d_q5_k = muse_dot_q5_k_f32(&q5_k_raw, &probe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 143, "dot_q5_k", e))?;
    let d_q6_k = muse_dot_q6_k_f32(&q6_k_raw, &probe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 144, "dot_q6_k", e))?;
    for v in [d_q4_0, d_q8_0, d_q4_k, d_q5_k, d_q6_k] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            145,
            v.is_finite(),
            "typed quant dot outputs are finite",
            || format!("v={v}"),
        )?;
        fold_digest(&mut digest, v.to_bits() as u64);
    }
    checks += 1;

    let w_norm: Vec<f32> = (0..32).map(|i| 0.75 + 0.02 * (i as f32)).collect();
    let v_in: Vec<f32> = x[..32].to_vec();
    let mut v_nw = vec![0.0f32; 32];
    let mut v_rn = vec![0.0f32; 32];
    let mut v_ip = v_in.clone();
    muse_rmsnorm_no_weight(&v_in, 1e-5, &mut v_nw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 150, "rmsnorm_no_weight", e))?;
    muse_rmsnorm(&v_in, &w_norm, 1e-8, &mut v_rn)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 151, "rmsnorm", e))?;
    muse_rmsnorm_inplace(&mut v_ip, &w_norm, 1e-8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 152, "rmsnorm_inplace", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        153,
        v_rn.iter()
            .zip(v_ip.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && v_nw.iter().all(|v| v.is_finite()),
        "rmsnorm_inplace matches out-of-place rmsnorm bit-exact",
        || "rmsnorm_inplace mismatch".to_string(),
    )?;
    checks += 1;

    let mut r_norm = v_in.clone();
    let mut r_neox = v_in.clone();
    muse_apply_rope_norm_inplace(&mut r_norm, 13, 500_000.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 154, "rope_norm", e))?;
    muse_apply_rope_neox_inplace(&mut r_neox, 13, 500_000.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 155, "rope_neox", e))?;
    let norm_in_sq: f64 = v_in.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm_n_sq: f64 = r_norm.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm_x_sq: f64 = r_neox.iter().map(|&v| (v as f64) * (v as f64)).sum();
    check_close_f64(
        SUITE,
        scenario,
        seed,
        156,
        "NORM RoPE preserves L2 norm",
        norm_n_sq,
        norm_in_sq,
        1e-4,
        1e-4,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        157,
        "NEOX RoPE preserves L2 norm",
        norm_x_sq,
        norm_in_sq,
        1e-4,
        1e-4,
    )?;

    let mut sm = vec![-2.0f32, 0.5, 1.25, -0.75, 3.0];
    muse_softmax_inplace(&mut sm);
    let sm_sum: f64 = sm.iter().map(|&v| v as f64).sum();
    let sig_v = muse_sigmoid_f32(0.75);
    let silu_v = muse_silu_f32(0.75);
    check_close_f64(
        SUITE,
        scenario,
        seed,
        158,
        "softmax sums to 1.0",
        sm_sum,
        1.0,
        1e-5,
        1e-5,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        159,
        "silu(x) == x * sigmoid(x)",
        silu_v as f64,
        0.75 * (sig_v as f64),
        1e-5,
        1e-5,
    )?;
    checks += 1;

    let mut bad_out = vec![0.0f32; 16];
    let mut bad_q8 = vec![0u8; 34];
    let mut bad_odd = vec![1.0f32; 7];
    let err_all = muse_dequantize_row_any(GgmlType::Q2_K, &[], &mut bad_out).is_err()
        && muse_dot_any_f32(GgmlType::Q2_K, &[], &v_in).is_err()
        && muse_quantize_row_q8_0(&v_in[..16], &mut bad_q8).is_err()
        && muse_quantize_row_q4_k(&v_in, &mut bad_q8).is_err()
        && muse_dot_f32(&v_in, &v_in[..16]).is_err()
        && muse_rmsnorm_no_weight(&[], 1e-5, &mut []).is_err()
        && muse_apply_rope_norm_inplace(&mut bad_odd, 1, 500_000.0).is_err()
        && muse_apply_rope_neox_inplace(&mut bad_odd, 1, 500_000.0).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        160,
        err_all,
        "ti-muse quant/op error paths fail explicitly without UB",
        || "expected Err on malformed ti-muse quant inputs".to_string(),
    )?;
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_lora_and_radix(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_lora_and_radix";
    let mut checks = 0u64;
    let mut digest = 0u64;

    let cases = [
        (3usize, SynthLoraAlphaMode::AdapterLoraAlpha(3.0f32.to_bits()), false),
        (3usize, SynthLoraAlphaMode::AdapterLoraAlpha(3.0f32.to_bits()), true),
        (1usize, SynthLoraAlphaMode::LegacyLoraAlpha(1.0f32.to_bits()), true),
        (8usize, SynthLoraAlphaMode::Omitted, false),
    ];
    for (ci, &(rank, alpha_mode, trailing)) in cases.iter().enumerate() {
        let (bytes, oracle_pairs) =
            build_synth_nemochonk_lora_gguf(seed ^ (ci as u64), rank, alpha_mode, trailing);
        let adapter = LoraAdapter::from_bytes(&bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ci as u64, "from_bytes", e))?;
        let hash = adapter.adapter_hash_u64();
        fold_digest(&mut digest, hash);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ci as u64,
            hash != 0
                && adapter.adapter_type() == "lora"
                && adapter.architecture() == Some("nemochonk")
                && adapter.num_2d_pairs() == oracle_pairs.len()
                && adapter.num_3d_pairs() == 0
                && adapter.max_rank_2d() == rank
                && adapter_cache_key(hash, 0.0) == 0
                && adapter_cache_key(hash, -0.0) == 0
                && adapter_cache_key(hash, 1.0) != 0
                && adapter_cache_key(hash, 0.5) != adapter_cache_key(hash, 1.0),
            "Miri LoraAdapter::from_bytes parses metadata, pairs, and cache keys UB-free",
            || format!("case={ci} hash={hash:#x}"),
        )?;

        for op in &oracle_pairs {
            let (got_a, got_bt) = adapter
                .load_pair_f32(&op.base_name)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + ci as u64, "load_pair", e))?;
            let exp_bt = op.b_transposed_scaled_f64();
            let got_a_f64: Vec<f64> = got_a.iter().map(|&v| v as f64).collect();
            let got_bt_f64: Vec<f64> = got_bt.iter().map(|&v| v as f64).collect();
            let err_a = lora_rel_l2_f64(&got_a_f64, &op.a_row_major);
            let err_bt = lora_rel_l2_f64(&got_bt_f64, &exp_bt);
            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + ci as u64,
                err_a <= 1e-6 && err_bt <= 1e-6,
                "Miri LoraAdapter::load_pair_f32 matches pure-f64 A and pre-scaled B_T",
                || format!("pair={} err_a={err_a:.3e} err_bt={err_bt:.3e}", op.base_name),
            )?;
            fold_digest(&mut digest, got_a.first().copied().unwrap_or(0.0).to_bits() as u64);
            fold_digest(&mut digest, got_bt.first().copied().unwrap_or(0.0).to_bits() as u64);
        }
        checks += 1;
    }

    let (ds_bytes, ds_pairs) = build_synth_dsv41_lora_gguf(
        seed ^ 0x4453_5634,
        1,
        SynthLoraAlphaMode::LegacyLoraAlpha(1.0f32.to_bits()),
        true,
        true,
    );
    let ds_adapter = LoraAdapter::from_bytes(&ds_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "ds_from_bytes", e))?;
    let pair_3d_err = ds_adapter.load_pair_f32("blk.0.ffn_down_exps.weight").is_err();
    let exp_oob_err = ds_adapter
        .load_pair_expert_f32("blk.0.ffn_down_exps.weight", 4)
        .is_err();
    let (e0_a, e0_bt) = ds_adapter
        .load_pair_expert_f32("blk.0.ffn_down_exps.weight", 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 51, "load_expert_0", e))?;
    let (e3_a, e3_bt) = ds_adapter
        .load_pair_expert_f32("blk.0.ffn_down_exps.weight", 3)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 52, "load_expert_3", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        53,
        ds_adapter.num_2d_pairs() == ds_pairs.len()
            && ds_adapter.num_3d_pairs() == 2
            && pair_3d_err
            && exp_oob_err
            && e0_a.len() == 32
            && e0_bt.len() == 48
            && e3_a.len() == 32
            && e3_bt.len() == 48,
        "Miri DSv4.1 2D+3D LoRA GGUF separates 2D trunk and 3D expert slices UB-free",
        || "DSv4.1 3D LoRA mismatch".to_string(),
    )?;
    fold_digest(&mut digest, ds_adapter.adapter_hash_u64());
    checks += 1;

    for (mi, (tag, bad)) in build_malformed_lora_gguf_cases().iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            60 + mi as u64,
            LoraAdapter::from_bytes(bad).is_err(),
            "Miri malformed LoRA GGUF fails explicitly without UB",
            || format!("malformed case={tag} succeeded"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        80,
        validate_lora_scale(0.0) == Ok(0.0)
            && validate_lora_scale(-0.0).map(f32::to_bits) == Ok(0.0f32.to_bits())
            && validate_lora_scale(2.0) == Ok(2.0)
            && validate_lora_scale(-0.1).is_err()
            && validate_lora_scale(2.1).is_err()
            && validate_lora_scale(f32::NAN).is_err(),
        "Miri validate_lora_scale enforces bounds without UB",
        || "validate_lora_scale check failed".to_string(),
    )?;
    checks += 1;

    let k1 = adapter_cache_key(ds_adapter.adapter_hash_u64(), 1.0);
    let k2 = adapter_cache_key(ds_adapter.adapter_hash_u64(), 0.5);
    let prompt: Vec<i32> = (0..(KV_BLOCK_SIZE * 2 + 1)).map(|i| (i % 7) as i32 + 1).collect();
    let mut tree = RadixPrefixTree::new();
    let refs = [0u32; 8];
    tree.insert_prefix_for_adapter(0, &prompt, &[0, 1], &[]);
    tree.insert_prefix_for_adapter(k1, &prompt, &[2, 3], &[]);
    let m0 = tree.match_prefix_for_adapter(0, &prompt, 4, false);
    let m1 = tree.match_prefix_for_adapter(k1, &prompt, 4, false);
    let m2 = tree.match_prefix_for_adapter(k2, &prompt, 4, false);
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        m0.block_ids == [0, 1]
            && m1.block_ids == [2, 3]
            && m2.block_ids.is_empty()
            && tree.check_invariants(&refs).is_ok(),
        "Miri RadixPrefixTree isolates identical prefixes across adapter_key namespaces",
        || format!("m0={:?} m1={:?} m2={:?}", m0.block_ids, m1.block_ids, m2.block_ids),
    )?;
    let mut pool = PagedKvPool::new(vec![true, false], 32, KvDtype::Q8, 8, 2);
    let (mut s0, _) = pool
        .allocate_seq_for_adapter(&prompt, 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 91, "alloc_0", e))?;
    let _ = pool
        .reserve_positions(&mut s0, prompt.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 92, "res_0", e))?;
    pool.commit_prefix(&s0, &prompt, &[]);
    let (s1, _) = pool
        .allocate_seq_for_adapter(&prompt, k1)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 93, "alloc_1", e))?;
    let s1_cached = s1.cached_tokens;
    pool.free_seq(s0);
    pool.free_seq(s1);
    let (s0_hit, _) = pool
        .allocate_seq_for_adapter(&prompt, 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 94, "alloc_0_hit", e))?;
    let hit_toks = s0_hit.cached_tokens;
    pool.free_seq(s0_hit);
    check_invariant(
        SUITE,
        scenario,
        seed,
        95,
        s1_cached == 0
            && hit_toks == KV_BLOCK_SIZE * 2
            && pool.active_dsa_blocks() == 0
            && pool.free_swa_rings() == 2
            && pool.check_invariants().is_ok(),
        "Miri PagedKvPool adapter isolation yields 0 bleed on k1 and full hit on 0 with 0 leaks",
        || format!("s1_cached={s1_cached} hit_toks={hit_toks}"),
    )?;
    fold_digest(&mut digest, hit_toks as u64);
    checks += 1;

    let d_op = 8usize;
    let h_op = vec![
        vec![2.0f32, 0.2, 1.5, 0.0, 0.1, -0.1, 0.0, 0.2],
        vec![2.2f32, -0.1, 1.8, 0.1, -0.2, 0.0, 0.1, -0.1],
        vec![1.9f32, 0.3, 1.4, -0.1, 0.2, 0.1, -0.1, 0.0],
    ];
    let b_op = vec![
        vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0f32, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.5f32, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let mut hm_op = BTreeMap::new();
    let mut bm_op = BTreeMap::new();
    hm_op.insert(4usize, h_op);
    bm_op.insert(4usize, b_op);
    let op_cfg = OrthoProjBuildConfig {
        max_rank: 2,
        strip_harmless_pcs: 1,
        mode: OrthoProjMode::HalfSpace,
        default_strength: 1.0,
        threshold_quantile: Some(0.95),
        center_harmless: true,
    };
    let op_basis = build_ortho_proj_basis_f64("deepseek41", d_op, &hm_op, &bm_op, None, &op_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 96, "miri build_ortho_proj", e))?;
    let op_bytes = serialize_ortho_proj_gguf(&op_basis)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 97, "miri serialize_ortho_proj", e))?;
    let op_rt = OrthoProjBasis::from_bytes(&op_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 98, "miri ortho_proj from_bytes", e))?;
    let op_lb = op_rt.layer(4).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 99, "miri ortho_proj layer 4", "missing".to_string())
    })?;
    let mut op_x32 = vec![0.5f32; d_op * 2];
    let mut op_x64 = vec![0.5f64; d_op * 2];
    apply_ortho_proj_layer_f32(&mut op_x32, d_op, op_lb, 1.0, OrthoProjMode::HalfSpace)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "miri apply_f32", e))?;
    apply_ortho_proj_layer_f64(&mut op_x64, d_op, op_lb, 1.0, OrthoProjMode::HalfSpace)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "miri apply_f64", e))?;
    let lh = ds_adapter.adapter_hash_u64();
    let ph = op_rt.proj_hash_u64();
    let ck_proj = composite_adapter_cache_key(0, 0.0, ph, 1.0, OrthoProjMode::HalfSpace);
    let ck_combo = composite_adapter_cache_key(lh, 1.0, ph, 1.0, OrthoProjMode::HalfSpace);
    let lc = ServerLoraConfig {
        alias: "m-uncensored".to_string(),
        adapter_hash: lh,
        default_scale: 1.0,
    };
    let pc = ServerOrthoProjConfig {
        alias: "m-decensored".to_string(),
        combo_alias: None,
        proj_hash: ph,
        default_strength: 1.0,
        mode: OrthoProjMode::HalfSpace,
    };
    let ra_combo = resolve_adapter_request("m", Some(&lc), Some(&pc), Some("m-uncensored-decensored"), None, None);
    let ds_parsed = parse_json(br#"{"decensor_strength":1.5}"#, false)
        .ok()
        .and_then(|v| parse_decensor_strength(&v).ok());
    let mut mm_m = BTreeMap::new();
    let mut mm_s = BTreeMap::new();
    mm_m.insert(
        8usize,
        vec![
            (
                vec![vec![1.0f32, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                vec![vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            ),
            (
                vec![vec![1.0f32, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                vec![vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            ),
        ],
    );
    mm_s.insert(
        8usize,
        vec![
            vec![2.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![3.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    );
    let mm_unc_cfg = OrthoProjBuildConfig {
        max_rank: 2,
        strip_harmless_pcs: 1,
        mode: OrthoProjMode::FullSpace,
        default_strength: 1.0,
        threshold_quantile: None,
        center_harmless: false,
    };
    let mm_unc = build_multi_mode_ortho_proj_basis_f64("deepseek41", 8, &mm_m, &mm_s, &mm_unc_cfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "miri multi_mode_unc", e))?;
    let a81_band_ok = select_middle_band_layers(40, DEFAULT_MAX_ACTIVE_LAYERS).len() == 22
        && select_middle_band_layers(48, DEFAULT_MAX_ACTIVE_LAYERS).len() == 22
        && select_interior_positions(64, 16).len() == 16
        && mm_unc.layer(8).is_some_and(|l| l.rank == 2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        102,
        op_rt == op_basis
            && ph != 0
            && ck_proj != 0
            && ck_combo != 0
            && ck_proj != ck_combo
            && ck_proj != k1
            && validate_proj_strength(1.5) == Ok(1.5)
            && validate_proj_strength(2.5).is_err()
            && ra_combo.as_ref().is_ok_and(|(_, a)| a.adapter_key == ck_combo && a.lora_scale == 1.0 && a.proj_scale == 1.0)
            && ds_parsed == Some(Some(1.5))
            && a81_band_ok
            && op_x32.iter().all(|v| v.is_finite())
            && op_x64.iter().all(|v| v.is_finite()),
        "Miri ortho_proj build/GGUF/apply, composite_adapter_cache_key, parse_decensor_strength, and resolve_adapter_request are UB-free",
        || format!("ph={ph:#x} ck_proj={ck_proj:#x} ck_combo={ck_combo:#x} ra={ra_combo:?}"),
    )?;
    fold_digest(&mut digest, ph ^ ck_combo ^ (op_x32[0].to_bits() as u64));
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_inkling2_q2_0(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_inkling2_q2_0";
    let mut rng = SimRng::new(seed ^ 0x1A2B_0200_4D49_5249);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_7007u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        INKLING2_QK2_0 == 64
            && INKLING2_BLOCK_Q2_0_BYTES == 18
            && GgmlType::Q2_0.block_info() == (64, 18),
        "Miri Inkling2 Q2_0 block ABI matches GGML (64 elems, 18 bytes)",
        || format!("qk={} bytes={}", INKLING2_QK2_0, INKLING2_BLOCK_Q2_0_BYTES),
    )?;
    checks += 1;

    let make_q2_0_rows = |rng: &mut SimRng, rows: usize, cols: usize| -> Vec<u8> {
        let nb = cols / INKLING2_QK2_0;
        let rb = nb * INKLING2_BLOCK_Q2_0_BYTES;
        let mut buf = vec![0u8; rows * rb];
        rng.fill_bytes(&mut buf);
        for r in 0..rows {
            for b in 0..nb {
                let off = r * rb + b * INKLING2_BLOCK_Q2_0_BYTES;
                let mag = 0.02 + 0.08 * rng.next_f32();
                let d = if rng.chance(1, 2) { mag } else { -mag };
                buf[off..off + 2].copy_from_slice(&inkling2_f32_to_f16(d).to_le_bytes());
            }
        }
        buf
    };

    for (ci, &cols) in [64usize, 128usize, 256usize].iter().enumerate() {
        let raw = make_q2_0_rows(&mut rng, 1, cols);
        let x32: Vec<f32> = (0..cols).map(|_| rng.signed_f32(1.4)).collect();
        let x64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();

        let mut dq_disp = vec![0.0f32; cols];
        let mut dq_scal = vec![0.0f32; cols];
        let mut dq_any = vec![0.0f32; cols];
        inkling2_dequantize_row_q2_0(&raw, &mut dq_disp)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "dequant_q2_0", e))?;
        inkling2_dequantize_row_q2_0_scalar(&raw, &mut dq_scal).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "dequant_q2_0_scalar", e)
        })?;
        inkling2_dequantize_row_any(GgmlType::Q2_0, &raw, &mut dq_any).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "dequant_any(Q2_0)", e)
        })?;
        let exp_dq = oracle_dequant_q2_0_f64(&raw, cols);
        let disp64: Vec<f64> = dq_disp.iter().map(|&v| v as f64).collect();
        let err_dq = lora_rel_l2_f64(&disp64, &exp_dq);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            dq_disp
                .iter()
                .zip(dq_scal.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && dq_disp
                    .iter()
                    .zip(dq_any.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && err_dq <= 1e-6,
            "Miri Inkling2 Q2_0 dequant matches scalar bit-exact and pure-f64 oracle UB-free",
            || format!("cols={cols} err_dq={err_dq:.3e}"),
        )?;

        let dot_disp = inkling2_dot_q2_0_f32(&raw, &x32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + ci as u64, "dot_q2_0", e))?;
        let dot_scal = inkling2_dot_q2_0_f32_scalar(&raw, &x32).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 20 + ci as u64, "dot_q2_0_scalar", e)
        })?;
        let dot_any = inkling2_quant_dot_row_f32(GgmlType::Q2_0, &raw, &x32).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 20 + ci as u64, "quant_dot(Q2_0)", e)
        })?;
        let exp_dot = oracle_dot_q2_0_f64(&raw, &x64);
        let disp_eq_scal_ok = !cfg!(miri) || dot_disp.to_bits() == dot_scal.to_bits();
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + ci as u64,
            disp_eq_scal_ok && dot_disp.to_bits() == dot_any.to_bits(),
            "Miri Inkling2 Q2_0 dot dispatches bit-exact with quant_dot_row_f32 and with scalar under Miri",
            || format!("cols={cols} disp={dot_disp} scal={dot_scal} any={dot_any}"),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            30 + ci as u64,
            "Miri Inkling2 dot_q2_0_f32 vs pure-f64 oracle",
            dot_disp as f64,
            exp_dot,
            1e-5,
            1e-5,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            35 + ci as u64,
            "Miri Inkling2 dot_q2_0_f32_scalar vs pure-f64 oracle",
            dot_scal as f64,
            exp_dot,
            1e-5,
            1e-5,
        )?;
        fold_f32_slice(&mut digest, &dq_disp);
        fold_digest(&mut digest, dot_disp.to_bits() as u64);
        checks += 3;
    }

    for (ti, &len) in [0usize, 1, 15, 16, 17, 32, 37, 64].iter().enumerate() {
        let a: Vec<f32> = (0..len).map(|_| rng.signed_f32(1.2)).collect();
        let b: Vec<f32> = (0..len).map(|_| rng.signed_f32(1.2)).collect();
        let got = inkling2_dot_f32_slice(&a, &b).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 40 + ti as u64, "dot_f32_slice", e)
        })?;
        let exp: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
        check_close_f64(
            SUITE,
            scenario,
            seed,
            40 + ti as u64,
            "Miri Inkling2 dot_f32_slice vs f64",
            got as f64,
            exp,
            1e-5,
            1e-5,
        )?;
        fold_digest(&mut digest, got.to_bits() as u64);
    }
    checks += 1;

    let cols_k = 256usize;
    let probe_k: Vec<f32> = (0..cols_k).map(|_| rng.signed_f32(1.0)).collect();
    for (qi, &ty) in [
        GgmlType::Q4_0,
        GgmlType::IQ4_NL,
        GgmlType::IQ4_XS,
        GgmlType::Q2_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
    ]
    .iter()
    .enumerate()
    {
        let rb = ty.nbytes(cols_k).expect("valid quant row bytes");
        let mut raw = vec![0u8; rb];
        rng.fill_bytes(&mut raw);
        let (be, bb) = ty.block_info();
        for b in 0..(cols_k / be) {
            let off = b * bb;
            match ty {
                GgmlType::Q4_0 | GgmlType::IQ4_NL | GgmlType::IQ4_XS => {
                    raw[off..off + 2].copy_from_slice(&inkling2_f32_to_f16(0.05).to_le_bytes());
                }
                GgmlType::Q2_K => {
                    raw[off + 80..off + 82].copy_from_slice(&inkling2_f32_to_f16(0.04).to_le_bytes());
                    raw[off + 82..off + 84].copy_from_slice(&inkling2_f32_to_f16(0.02).to_le_bytes());
                }
                GgmlType::Q5_K => {
                    raw[off..off + 2].copy_from_slice(&inkling2_f32_to_f16(0.04).to_le_bytes());
                    raw[off + 2..off + 4].copy_from_slice(&inkling2_f32_to_f16(0.02).to_le_bytes());
                }
                GgmlType::Q6_K => {
                    raw[off + 208..off + 210].copy_from_slice(&inkling2_f32_to_f16(0.01).to_le_bytes());
                }
                _ => {}
            }
        }
        let mut dq = vec![0.0f32; cols_k];
        inkling2_dequantize_row_any(ty, &raw, &mut dq)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60 + qi as u64, "dequant_any", e))?;
        let exp_dq = independent_dequant_f64(ty, &raw, cols_k);
        let dq64: Vec<f64> = dq.iter().map(|&v| v as f64).collect();
        let err = lora_rel_l2_f64(&dq64, &exp_dq);
        let got_dot = inkling2_quant_dot_row_f32(ty, &raw, &probe_k)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70 + qi as u64, "quant_dot", e))?;
        let exp_dot: f64 = exp_dq
            .iter()
            .zip(probe_k.iter())
            .map(|(&w, &x)| w * (x as f64))
            .sum();
        check_invariant(
            SUITE,
            scenario,
            seed,
            60 + qi as u64,
            err <= 1e-5,
            "Miri Inkling2 extended quant dequant matches pure-f64 UB-free",
            || format!("ty={ty:?} err={err:.3e}"),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            70 + qi as u64,
            "Miri Inkling2 extended quant dot matches pure-f64",
            got_dot as f64,
            exp_dot,
            1e-4,
            1e-4,
        )?;
        fold_digest(&mut digest, got_dot.to_bits() as u64);
        checks += 1;
    }

    let n_embd = 64usize;
    let n_ff_exp = 64usize;
    let n_expert = 3usize;
    let top_k = 2usize;
    let gu_raw = make_q2_0_rows(&mut rng, n_expert * 2 * n_ff_exp, n_embd);
    let dn_raw = make_q2_0_rows(&mut rng, n_expert * n_embd, n_ff_exp);
    let gu_rb = GgmlType::Q2_0.nbytes(n_embd).expect("q2_0 gu rb");
    let dn_rb = GgmlType::Q2_0.nbytes(n_ff_exp).expect("q2_0 dn rb");
    let mut oracle_experts = Vec::with_capacity(n_expert);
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
        oracle_experts.push(OracleExpertF64 {
            w_gate,
            w_up,
            w_down,
        });
    }
    let bank = Inkling2ExpertBank::from_raw(
        GgmlType::Q2_0,
        gu_raw,
        GgmlType::Q2_0,
        dn_raw,
        n_expert,
        n_embd,
        n_ff_exp,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 80, "bank::from_raw", e))?;
    let x_moe: Vec<f32> = (0..n_embd).map(|_| rng.signed_f32(1.1)).collect();
    let x_moe64: Vec<f64> = x_moe.iter().map(|&v| v as f64).collect();
    let mut single_out = vec![0.0f32; n_embd];
    bank.eval_single_expert(
        1,
        &x_moe,
        INKLING2_DEFAULT_SITU_BETA,
        INKLING2_DEFAULT_SITU_LINEAR_BETA,
        &mut single_out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 81, "eval_single_expert", e))?;
    let single_ref = oracle_eval_expert_f64(
        &oracle_experts[1].w_gate,
        &oracle_experts[1].w_up,
        &oracle_experts[1].w_down,
        n_embd,
        n_ff_exp,
        &x_moe64,
        INKLING2_DEFAULT_SITU_BETA as f64,
        INKLING2_DEFAULT_SITU_LINEAR_BETA as f64,
    );
    let single64: Vec<f64> = single_out.iter().map(|&v| v as f64).collect();
    let s_err = lora_rel_l2_f64(&single64, &single_ref);

    let rlog: Vec<f32> = (0..n_expert).map(|_| rng.signed_f32(1.8)).collect();
    let rbias: Vec<f32> = (0..n_expert).map(|_| rng.signed_f32(0.3)).collect();
    let rlog64: Vec<f64> = rlog.iter().map(|&v| v as f64).collect();
    let rbias64: Vec<f64> = rbias.iter().map(|&v| v as f64).collect();
    let sel = route_sigmoid_bias_inkling2(
        &rlog,
        Some(&rbias),
        top_k,
        INKLING2_DEFAULT_ROUTE_SCALE,
        INKLING2_DEFAULT_EXPERT_NORM_EPS,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 82, "route", e))?;
    let sel_ref = inkling2_route_sigmoid_bias_f64(
        &rlog64,
        Some(&rbias64),
        top_k,
        INKLING2_DEFAULT_ROUTE_SCALE as f64,
        INKLING2_DEFAULT_EXPERT_NORM_EPS as f64,
    );
    let mut moe_out = vec![0.0f32; n_embd];
    bank.eval_routed_moe(
        &sel,
        &x_moe,
        INKLING2_DEFAULT_SITU_BETA,
        INKLING2_DEFAULT_SITU_LINEAR_BETA,
        None,
        &mut moe_out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 83, "eval_routed_moe", e))?;
    let moe_ref = oracle_eval_routed_moe_f64(
        &oracle_experts,
        &sel_ref,
        n_embd,
        n_ff_exp,
        &x_moe64,
        INKLING2_DEFAULT_SITU_BETA as f64,
        INKLING2_DEFAULT_SITU_LINEAR_BETA as f64,
    );
    let moe64: Vec<f64> = moe_out.iter().map(|&v| v as f64).collect();
    let m_err = lora_rel_l2_f64(&moe64, &moe_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        84,
        s_err <= 1e-5 && m_err <= 1e-5,
        "Miri Inkling2ExpertBank Q2_0 single and routed MoE match pure-f64 oracle <= 1e-5 UB-free",
        || format!("s_err={s_err:.3e} m_err={m_err:.3e}"),
    )?;
    fold_f32_slice(&mut digest, &moe_out);
    checks += 1;

    let mut bad_out60 = vec![0.0f32; 60];
    let mut bad_out64 = vec![0.0f32; 64];
    let errs_ok = inkling2_dequantize_row_q2_0(&[0u8; 18], &mut bad_out60).is_err()
        && inkling2_dequantize_row_q2_0_scalar(&[0u8; 17], &mut bad_out64).is_err()
        && inkling2_dot_q2_0_f32(&[0u8; 19], &x_moe).is_err()
        && inkling2_dot_q2_0_f32_scalar(&[0u8; 18], &bad_out60).is_err()
        && inkling2_dot_f32_slice(&bad_out60, &x_moe).is_err()
        && Inkling2ExpertBank::from_raw(
            GgmlType::Q2_0,
            vec![0u8; 12],
            GgmlType::Q2_0,
            vec![0u8; 12],
            1,
            64,
            64,
        )
        .is_err()
        && bank
            .eval_single_expert(
                n_expert,
                &x_moe,
                INKLING2_DEFAULT_SITU_BETA,
                INKLING2_DEFAULT_SITU_LINEAR_BETA,
                &mut bad_out64,
            )
            .is_err()
        && bank
            .eval_single_expert(
                0,
                &bad_out60,
                INKLING2_DEFAULT_SITU_BETA,
                INKLING2_DEFAULT_SITU_LINEAR_BETA,
                &mut bad_out64,
            )
            .is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        errs_ok,
        "Miri Inkling2 Q2_0 malformed inputs fail explicitly without UB",
        || "expected Err on malformed Inkling2 Q2_0 inputs".to_string(),
    )?;
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_nemochonk_wave_a4(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_nemochonk_wave_a4";
    let mut rng = SimRng::new(seed ^ 0x51A1_A404);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_A404u64;

    let rows = 3usize;
    let cols = NC_QK_K;
    let mut base_f32 = vec![0.0f32; rows * cols];
    for g in 0..(cols / 32) {
        let m = if (g & 1) == 0 { 1.0f32 } else { -1.0f32 };
        for j in 0..32 {
            base_f32[g * 32 + j] = m + rng.signed_f32(0.10);
            base_f32[cols + g * 32 + j] = rng.signed_f32(1.4);
        }
    }
    let x_vec: Vec<f32> = (0..cols).map(|_| rng.signed_f32(1.0)).collect();

    for (ti, &src_ty) in [
        GgmlType::BF16,
        GgmlType::Q8_0,
        GgmlType::F16,
        GgmlType::F32,
    ]
    .iter()
    .enumerate()
    {
        let mut src_raw = Vec::new();
        for r in 0..rows {
            let row = &base_f32[r * cols..(r + 1) * cols];
            match src_ty {
                GgmlType::BF16 => {
                    for &v in row {
                        src_raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                }
                GgmlType::F16 => {
                    for &v in row {
                        src_raw.extend_from_slice(&nc_f32_to_f16(v).to_le_bytes());
                    }
                }
                GgmlType::F32 => {
                    for &v in row {
                        src_raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::Q8_0 => {
                    let mut q8 = vec![0u8; (cols / 32) * 34];
                    quantize_row_q8_0(row, &mut q8).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 1 + ti as u64, "quant q8_0", e)
                    })?;
                    src_raw.extend_from_slice(&q8);
                }
                _ => {}
            }
        }
        let q4k = quantize_matrix_to_q4_k_parallel(src_ty, &src_raw, rows, cols, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ti as u64, "quant q4k", e))?;
        let src_row_b = src_raw.len() / rows;
        let mut single = vec![0u8; NC_BLOCK_Q4_K_BYTES];
        quantize_src_row_to_q4_k(src_ty, &src_raw[..src_row_b], cols, &mut single)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15 + ti as u64, "quant row", e))?;
        let extra_ok = match src_ty {
            GgmlType::BF16 => {
                let mut bf = vec![0u8; NC_BLOCK_Q4_K_BYTES];
                quantize_bf16_to_q4_k_row(&src_raw[..src_row_b], &mut bf).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 16, "quantize_bf16_to_q4_k_row", e)
                })?;
                bf == single
            }
            GgmlType::F32 => {
                let mut f32r = vec![0u8; NC_BLOCK_Q4_K_BYTES];
                quantize_row_q4_k(&base_f32[..cols], &mut f32r).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 17, "quantize_row_q4_k", e)
                })?;
                f32r == single
            }
            _ => true,
        };

        let ind0 = independent_dequant_q4_k_f64(&single, 1);
        let mut deq0 = vec![0.0f32; cols];
        let mut deq0_any = vec![0.0f32; cols];
        dequantize_row_q4_k(&single, &mut deq0)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + ti as u64, "dequant q4k", e))?;
        dequantize_row_any(GgmlType::Q4_K, &single, &mut deq0_any).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 21 + ti as u64, "dequant any q4k", e)
        })?;
        let deq0_f64: Vec<f64> = deq0.iter().map(|&v| v as f64).collect();
        let src0_f64: Vec<f64> = base_f32[..cols].iter().map(|&v| v as f64).collect();
        let deq_err = lora_rel_l2_f64(&deq0_f64, &ind0);
        let rt_err = lora_rel_l2_f64(&ind0, &src0_f64);

        let got_dot = dot_q4_k_f32(&single, &x_vec)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 25 + ti as u64, "dot q4k", e))?;
        let ref_dot: f64 = ind0
            .iter()
            .zip(x_vec.iter())
            .map(|(&w, &x)| w * (x as f64))
            .sum();
        let mut mv_out = vec![0.0f32; rows];
        matvec_row_major_any(GgmlType::Q4_K, &q4k, rows, cols, &x_vec, &mut mv_out)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26 + ti as u64, "matvec q4k", e))?;
        let zero_ok = q4k[2 * NC_BLOCK_Q4_K_BYTES..].iter().all(|&b| b == 0) && mv_out[2] == 0.0;
        let dot_ok = ((got_dot as f64) - ref_dot).abs() <= 1e-5 * ref_dot.abs().max(1.0)
            && ((mv_out[0] as f64) - ref_dot).abs() <= 1e-5 * ref_dot.abs().max(1.0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            30 + ti as u64,
            single == q4k[..NC_BLOCK_Q4_K_BYTES]
                && extra_ok
                && deq0 == deq0_any
                && deq_err <= 1e-6
                && rt_err <= 2e-2
                && dot_ok
                && zero_ok,
            "Miri ti-nemochonk Q4_K quantize/dequantize/dot/matvec from BF16/Q8_0/F16/F32 matches pure-f64 oracle UB-free",
            || format!("src={src_ty:?} deq={deq_err:.3e} rt={rt_err:.3e} dot={dot_ok} zero={zero_ok}"),
        )?;
        for &b in single.iter().take(24) {
            fold_digest(&mut digest, b as u64);
        }
        checks += 1;
    }

    let q4k_err_ok = quantize_row_q4_k(&[0.0f32; 128], &mut [0u8; NC_BLOCK_Q4_K_BYTES]).is_err()
        && quantize_src_row_to_q4_k(
            GgmlType::MXFP4,
            &[0u8; 136],
            NC_QK_K,
            &mut [0u8; NC_BLOCK_Q4_K_BYTES],
        )
        .is_err()
        && dequantize_row_q4_k(&[0u8; 16], &mut [0.0f32; NC_QK_K]).is_err()
        && dot_q4_k_f32(&[0u8; NC_BLOCK_Q4_K_BYTES], &[0.0f32; 128]).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        39,
        q4k_err_ok,
        "Miri Q4_K malformed inputs fail explicitly without UB",
        || "expected Err on malformed Q4_K args".to_string(),
    )?;
    checks += 1;

    let n_layers = 2usize;
    let n_exp = 4usize;
    let latent = 32usize;
    let inter = 32usize;
    let mut raw_up: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_layers);
    let mut raw_dn: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let mut lup = Vec::with_capacity(n_exp);
        let mut ldn = Vec::with_capacity(n_exp);
        for _ in 0..n_exp {
            lup.push(make_nc_mxfp4_matrix(&mut rng, inter, latent));
            ldn.push(make_nc_mxfp4_matrix(&mut rng, latent, inter));
        }
        raw_up.push(lup);
        raw_dn.push(ldn);
    }

    let r4_b = nc_r4_matrix_bytes(inter, latent)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 40, "r4_matrix_bytes", e))?;
    let col_b = col_major_mxfp4_bytes(latent, inter)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 41, "col_major_mxfp4_bytes", e))?;
    let per_exp = (r4_b + 63) / 64 * 64 + (col_b + 63) / 64 * 64 + 128;
    let mut arena = NemochonkCpuArena::new_indexed(4 * per_exp, n_layers, n_exp, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 42, "NemochonkCpuArena::new_indexed", e))?;
    for il in 0..n_layers {
        for eid in 0..2usize {
            arena
                .insert_expert_mxfp4(il, eid, latent, inter, &raw_up[il][eid], &raw_dn[il][eid])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 43, "insert_expert_mxfp4", e))?;
        }
    }
    let mut dax_layers = Vec::with_capacity(n_layers);
    for il in 0..n_layers {
        let mut cu = Vec::new();
        let mut cd = Vec::new();
        for eid in 0..n_exp {
            cu.extend_from_slice(&raw_up[il][eid]);
            cd.extend_from_slice(&raw_dn[il][eid]);
        }
        dax_layers.push(ColdDaxLayerInit {
            layer_idx: il,
            n_expert: n_exp,
            latent_dim: latent,
            inter_dim: inter,
            all_up_raw: cu,
            all_down_raw: cd,
        });
    }
    let dax = OptaneDaxDirectStore::from_raw_layers(
        n_layers,
        dax_layers,
        default_dax_throttle_config(),
    )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 44, "OptaneDaxDirectStore", e))?;

    let used0 = arena.used_bytes();
    let rep1 = arena
        .replace_expert_slot_from_raw(0, 1, 0, 2, &raw_up[0][2], &raw_dn[0][2], latent, inter, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 45, "replace_from_raw", e))?;
    let rep2 = arena
        .replace_expert_slot_from_dax(1, 0, 0, 3, &dax, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 46, "replace_from_dax", e))?;
    let rep_edges = arena
        .replace_expert_slot_from_raw(0, 2, 0, 2, &raw_up[0][2], &raw_dn[0][2], latent, inter, None)
        == Ok(true)
        && arena
            .replace_expert_slot_from_raw(0, 1, 1, 2, &raw_up[1][2], &raw_dn[1][2], latent, inter, None)
            == Ok(false)
        && arena
            .replace_expert_slot_from_raw(0, 0, 0, 2, &raw_up[0][2], &raw_dn[0][2], latent, inter, None)
            == Ok(false)
        && arena
            .replace_expert_slot_from_raw(0, 0, 1, 2, &[0u8; 3], &raw_dn[1][2], latent, inter, None)
            .is_err();

    let z_in: Vec<f32> = (0..latent).map(|_| rng.signed_f32(1.0)).collect();
    let z_in_f64: Vec<f64> = z_in.iter().map(|&v| v as f64).collect();
    let mut z_q8 = vec![NcBlockQ8_1::default(); latent / NC_QK8_1];
    quantize_row_q8_1(&z_in, &mut z_q8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 47, "quantize_row_q8_1", e))?;
    let mut z_q8_f64 = vec![0.0f64; latent];
    for (bi, blk) in z_q8.iter().enumerate() {
        for j in 0..NC_QK8_1 {
            z_q8_f64[bi * NC_QK8_1 + j] = (blk.d as f64) * (blk.qs[j] as f64);
        }
    }
    let mut inter_buf = vec![0.0f32; inter];
    let mut all_eval_ok = true;
    for &(il, eid) in &[(0usize, 0usize), (0, 2), (0, 3), (1, 1)] {
        let view = arena.get_expert(il, eid).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 48, "get_expert", format!("({il},{eid})"))
        })?;
        let mut h_ex = oracle_matvec_mxfp4_f64(&raw_up[il][eid], inter, latent, &z_in_f64);
        for v in &mut h_ex {
            *v = oracle_relu2_tanh_clamp_f64(*v, NEMOCHONK_RELU2_TANH_CLAMP as f64);
        }
        let y_ex_ref = oracle_matvec_mxfp4_f64(&raw_dn[il][eid], latent, inter, &h_ex);
        let mut h_q8 = oracle_matvec_mxfp4_f64(&raw_up[il][eid], inter, latent, &z_q8_f64);
        for v in &mut h_q8 {
            *v = oracle_relu2_tanh_clamp_f64(*v, NEMOCHONK_RELU2_TANH_CLAMP as f64);
        }
        let y_q8_ref = oracle_matvec_mxfp4_f64(&raw_dn[il][eid], latent, inter, &h_q8);
        let mut y_ex = vec![0.0f32; latent];
        let mut y_q8 = vec![0.0f32; latent];
        eval_routed_expert_m1(
            view,
            &z_in,
            &z_q8,
            CpuMoePrecision::ExactF32,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut inter_buf,
            &mut y_ex,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 49, "eval exact", e))?;
        eval_routed_expert_m1(
            view,
            &z_in,
            &z_q8,
            CpuMoePrecision::FastQ8_1,
            NEMOCHONK_RELU2_TANH_CLAMP,
            &mut inter_buf,
            &mut y_q8,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "eval fast", e))?;
        let e1 = lora_rel_l2_f64(&y_ex.iter().map(|&v| v as f64).collect::<Vec<_>>(), &y_ex_ref);
        let e2 = lora_rel_l2_f64(&y_q8.iter().map(|&v| v as f64).collect::<Vec<_>>(), &y_q8_ref);
        if e1 > 1e-5 || e2 > 1e-5 {
            all_eval_ok = false;
        }
        fold_digest(&mut digest, (y_ex[0].to_bits() as u64) ^ (eid as u64));
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        51,
        rep1 && rep2
            && rep_edges
            && arena.used_bytes() == used0
            && arena.zone_b_spill_bytes() == 0
            && !arena.contains_expert(0, 1)
            && !arena.contains_expert(1, 0)
            && arena.contains_expert(0, 2)
            && arena.contains_expert(0, 3)
            && all_eval_ok,
        "Miri NemochonkCpuArena replace_expert_slot_from_{raw,dax} is UB-free, constant-footprint, and matches pure-f64 oracle <= 1e-5",
        || format!("rep1={rep1} rep2={rep2} edges={rep_edges} eval={all_eval_ok}"),
    )?;
    checks += 1;

    let r_logits: Vec<f32> = (0..16).map(|_| rng.signed_f32(2.5)).collect();
    let r_bias: Vec<f32> = (0..16).map(|_| rng.signed_f32(0.3)).collect();
    let r_logits64: Vec<f64> = r_logits.iter().map(|&v| v as f64).collect();
    let r_bias64: Vec<f64> = r_bias.iter().map(|&v| v as f64).collect();
    let r_mask = [0xA5A5u32];
    for &logit_space in &[false, true] {
        let (gid, gw) = apply_cache_prior_rerank(
            &r_logits,
            Some(&r_bias),
            logit_space,
            &r_mask,
            4,
            2,
            20_000,
            true,
            NEMOCHONK_DEFAULT_ROUTED_SCALE,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "apply_cache_prior_rerank", e))?;
        let (rid, rw) = oracle_cache_prior_rerank_f64(
            &r_logits64,
            Some(&r_bias64),
            logit_space,
            &r_mask,
            4,
            2,
            20_000,
            true,
            NEMOCHONK_DEFAULT_ROUTED_SCALE as f64,
        );
        let w_err = lora_rel_l2_f64(&gw.iter().map(|&v| v as f64).collect::<Vec<_>>(), &rw);
        check_invariant(
            SUITE,
            scenario,
            seed,
            61,
            gid == rid && w_err <= 1e-6,
            "Miri apply_cache_prior_rerank matches pure-f64 oracle UB-free",
            || format!("logit={logit_space} ids_eq={} w_err={w_err:.3e}", gid == rid),
        )?;
        for &id in &gid {
            fold_digest(&mut digest, id as u64);
        }
        checks += 1;
    }

    let mut dax_th =
        DaxThermalThrottle::new_with_cache_prior(DaxThrottleConfig::default(), DaxCachePriorConfig::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70, "new_with_cache_prior", e))?;
    let _ = dax_th.observe_epoch(0, 25, 70, true);
    let st70 = dax_th.state();
    let _ = dax_th.observe_epoch(0, 25, 68, true);
    let st68 = dax_th.state();
    let _ = dax_th.observe_epoch(0, 25, 67, true);
    let st67 = dax_th.state();

    let mut vc = NemoChonkVcache::new_with_global_zone_a(
        &[1024, 1024],
        8,
        4 * 1024,
        6,
        true,
        true,
        None,
        VcachePolicyConfig::default(),
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 71, "new_with_global_zone_a", e))?;
    let cands = select_span_borrow_candidates(&vc, 4);
    let mut bstate = VcacheBorrowState::new();
    let guard = bstate
        .acquire(&cands)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 72, "borrow acquire", e))?;
    let (p_forced, p_pcie, p_cpu) =
        partition_span_misses_for_borrowed_owners(0, guard.slots(), &[0, 2, 4], &[1, 3, 5]);
    let part_ok = p_forced.iter().all(|&e| guard.is_owner_borrowed(0, e))
        && p_pcie
            .iter()
            .chain(p_cpu.iter())
            .all(|&e| !guard.is_owner_borrowed(0, e))
        && p_forced.len() + p_pcie.len() + p_cpu.len() == 6;
    let n_rest = guard
        .restore_with(|_| Ok(()))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 73, "borrow restore", e))?;
    let bits0 = vc.resident_bitset_u32_words(0);
    let sl_ok = parse_nemochonk_shortlist_text("0 1, 2 # ok\n3", 8) == Ok(vec![0, 1, 2, 3])
        && parse_nemochonk_shortlist_text("0 0", 8).is_err()
        && parse_nemochonk_shortlist_text("8", 8).is_err();
    let za_e = (0..8).find(|&e| vc.lookup_tier(0, e) == NemoChonkExpertTier::ZoneAR4);
    let vr_e = (0..8).find(|&e| vc.lookup_tier(0, e) == NemoChonkExpertTier::Vram);
    let rec_ok = match (za_e, vr_e) {
        (Some(ze), Some(ve)) => vc.mark_zone_a_recycle(0, ze, 0, ve),
        _ => false,
    };
    let ndctl_s = parse_ndctl_list_dh_json(
        b"[{\"dev\":\"nmem0\",\"health\":{\"health_state\":\"ok\",\"temperature_celsius\":66.0,\"controller_temperature_celsius\":79.0}},{\"dev\":\"nmem1\",\"health\":{\"health_state\":\"ok\",\"temperature_celsius\":70.0,\"controller_temperature_celsius\":84.0}}]",
    );
    let sysfs_s = parse_sysfs_optane_entries(&[("nmem0", Some("active"), None, Some("71000"))]);
    let _ = vc.observe_dax_epoch(0, 25, 70, true);
    let therm_ok = parse_thermal_poll_interval_ms(None) == Ok(DEFAULT_THERMAL_POLL_INTERVAL_MS)
        && parse_optane_temp_millic("70000") == Some(70)
        && ndctl_s.is_some_and(|s| s.max_temp_c == 70 && s.dimm_count == 2 && s.media_all_ok)
        && sysfs_s.is_some_and(|s| s.max_temp_c == 71 && s.dimm_count == 1 && s.media_all_ok)
        && parse_ndctl_list_dh_json(b"{bad").is_none()
        && vc.dax_throttle().state() == DaxThrottleState::CachePrior;
    check_invariant(
        SUITE,
        scenario,
        seed,
        74,
        st70 == DaxThrottleState::CachePrior
            && st68 == DaxThrottleState::CachePrior
            && st67 == DaxThrottleState::Nominal
            && dax_th.verify_invariants().is_ok()
            && part_ok
            && n_rest == cands.len()
            && bstate.active_borrowed() == 0
            && bits0[0] != 0
            && sl_ok
            && rec_ok
            && therm_ok,
        "Miri Wave A4 CachePrior throttle, Optane thermal parsers, ARENA_EXCL vcache, span borrow, and shortlist parser are UB-free",
        || format!("st=({st70:?},{st68:?},{st67:?}) part={part_ok} n_rest={n_rest} sl={sl_ok} rec={rec_ok} therm={therm_ok}"),
    )?;
    fold_digest(&mut digest, bits0[0] as u64);
    checks += 1;

    let a5_dl = 64usize;
    let a5_fe = 64usize;
    let a5_up = make_nc_mxfp4_matrix(&mut rng, a5_fe, a5_dl);
    let a5_dn = make_nc_mxfp4_matrix(&mut rng, a5_dl, a5_fe);
    let a5_col = ColMajorMxfp4WDown::from_row_major(&a5_dn, a5_dl, a5_fe)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 80, "a5 col", e))?;
    let mut a5_h = vec![0.0f32; a5_fe];
    for (i, v) in a5_h.iter_mut().enumerate() {
        *v = if i % 2 == 0 { rng.next_f32() } else { 0.0 };
    }
    let mut a5_col_y = vec![0.0f32; a5_dl];
    let mut a5_raw_y = vec![0.0f32; a5_dl];
    let mut a5_acc_y = vec![0.25f32; a5_dl];
    for s in 0..2usize {
        let r0 = s * 32;
        let r1 = r0 + 32;
        let _ = a5_col
            .sparse_matvec_rows_into(&a5_h, r0, r1, &mut a5_col_y[r0..r1])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 81, "a5 col rows", e))?;
        let _ = a5_col
            .as_view()
            .sparse_matvec_rows_accumulate(&a5_h, 1.0, r0, r1, &mut a5_acc_y[r0..r1])
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 82, "a5 col acc rows", e))?;
        let _ = sparse_matmul_mxfp4_raw_wdown_rows_into(
            &a5_dn,
            a5_dl,
            a5_fe,
            &a5_h,
            r0,
            r1,
            &mut a5_raw_y[r0..r1],
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 83, "a5 raw rows", e))?;
    }
    let a5_h2 = [a5_h.clone(), a5_h.clone()].concat();
    let mut a5_col_b = vec![0.0f32; 2 * 32];
    let mut a5_raw_b = vec![0.0f32; 2 * 32];
    let _ = a5_col
        .sparse_matmul_rows_into_batch(&a5_h2, 2, 0, 32, &mut a5_col_b, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 84, "a5 col rows batch", e))?;
    let _ = sparse_matmul_mxfp4_raw_wdown_rows_batch(
        &a5_dn,
        a5_dl,
        a5_fe,
        &a5_h2,
        2,
        0,
        32,
        &mut a5_raw_b,
        32,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 85, "a5 raw rows batch", e))?;
    let mut a5_q8 = vec![NcBlockQ8_1::default(); 2 * (a5_dl / NC_QK8_1)];
    let a5_x: Vec<f32> = (0..a5_dl).map(|_| rng.signed_f32(1.0)).collect();
    quantize_row_q8_1(&a5_x, &mut a5_q8[..a5_dl / NC_QK8_1])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 86, "a5 quant q8", e))?;
    let mut a5_raw_q8_out = vec![0.0f32; 2 * a5_fe];
    matmul_mxfp4_raw_q8_1(
        &a5_up,
        a5_fe,
        a5_dl / NC_QK8_1,
        0,
        a5_fe,
        &a5_q8,
        2,
        &mut a5_raw_q8_out,
        a5_fe,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 87, "a5 matmul_mxfp4_raw_q8_1", e))?;
    let a5_bad_rows = a5_col.sparse_matvec_rows_into(&a5_h, 16, 48, &mut [0.0f32; 32]).is_err()
        && sparse_matmul_mxfp4_raw_wdown_rows_into(&a5_dn, a5_dl, a5_fe, &a5_h, 0, 96, &mut [0.0f32; 96])
            .is_err();
    let a5_eq = a5_col_y
        .iter()
        .zip(a5_raw_y.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && a5_col_b
            .iter()
            .zip(a5_raw_b.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && a5_acc_y
            .iter()
            .zip(a5_col_y.iter())
            .all(|(&acc, &v)| (acc - (0.25 + v)).abs() <= 1e-5)
        && a5_raw_q8_out[a5_fe..].iter().all(|&v| v == 0.0)
        && thermal_pace_delay_us(72, 72) == 0
        && thermal_pace_delay_us(73, 72) == 15_000
        && thermal_pace_delay_us(76, 72) == 150_000;
    check_invariant(
        SUITE,
        scenario,
        seed,
        88,
        a5_eq && a5_bad_rows,
        "Miri Wave A5 row-sliced ColMajor/ColdDax W_down, zero-skip matmul_mxfp4_raw_q8_1, and thermal_pace_delay_us are UB-free and bit-exact",
        || format!("eq={a5_eq} bad_rows={a5_bad_rows}"),
    )?;
    fold_digest(&mut digest, a5_col_y[0].to_bits() as u64);
    checks += 1;

    let a6_strides = [1024usize, 1024, 1024, 1088];
    let a6_prof: Vec<u64> = (0..32usize)
        .map(|i| if i >= 28 { 0 } else { 500 / ((i as u64 % 8) + 1) })
        .collect();
    let a6_w3 = [1.0f64, 1.0, 1.0, 3.0];
    let a6_w0 = [1.0f64, 1.0, 1.0, 0.0];
    let a6_alloc3 = compute_global_slot_allocation_weighted(
        &a6_strides,
        8,
        12 * 1024,
        Some(&a6_prof),
        Some(&a6_w3),
        VcacheMode::Global,
        1,
    );
    let a6_alloc0 = compute_global_slot_allocation_weighted(
        &a6_strides,
        8,
        12 * 1024,
        Some(&a6_prof),
        Some(&a6_w0),
        VcacheMode::Global,
        1,
    );
    let mut a6_vcfg = VcachePolicyConfig::default();
    a6_vcfg.min_floor_slots = 1;
    let a6_pol = VcachePolicy::new_weighted(
        &a6_strides,
        8,
        12 * 1024,
        Some(&a6_prof),
        Some(&a6_w3),
        a6_vcfg.clone(),
    );
    let a6_vc = NemoChonkVcache::new_with_global_zone_a_weighted(
        &a6_strides,
        8,
        12 * 1024,
        12,
        true,
        true,
        Some(&a6_prof),
        Some(&a6_w3),
        a6_vcfg,
        DaxThrottleConfig::default(),
        DaxCachePriorConfig::default(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 89, "a6 weighted vc", e))?;
    let (a6_mv, a6_mz, a6_mo) = a6_vc.count_layer_tiers(3);
    let a6_flash_w = build_nemochonk_layer_weights(&NemoChonkConfig::official_flash_422b(), 3.0);
    let a6_ok = a6_alloc0[3] == 0
        && a6_alloc3[3] > 0
        && a6_pol.verify_invariants().is_ok()
        && a6_vc.verify_invariants().is_ok()
        && a6_mo == 0
        && a6_mv + a6_mz == 8
        && parse_mtp_vram_weight_env(None, 3) == Ok(3.0)
        && parse_mtp_vram_weight_env(Some("NaN"), 3).is_err()
        && a6_flash_w.last() == Some(&3.0)
        && resolve_vcache_min_floor_slots(512, 37, 18 * 37 * 11_698_176, 11_698_176, true) == 6;
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        a6_ok,
        "Miri Wave A6 weighted vcache_policy, NemoChonkVcache blk.52 pinning, and runtime weight helpers are UB-free",
        || format!("alloc3={a6_alloc3:?} alloc0={a6_alloc0:?} mtp=({a6_mv},{a6_mz},{a6_mo})"),
    )?;
    fold_digest(&mut digest, ((a6_mv as u64) << 8) | (a6_mz as u64));
    checks += 1;

    let a7_mask_excl = build_r4_prewarm_vram_mask(
        2,
        4,
        should_use_inclusive_r4_prewarm_with_excl(true, true),
        &[true, false, false, false, false, false, false, false],
        &[true, true, false, false, true, false, false, false],
    );
    let a7_ns = choose_dax_down_stripe_count(5_120, 10);
    let a7_r0 = dax_down_stripe_range(5_120, a7_ns, 0);
    let a7_r3 = dax_down_stripe_range(5_120, a7_ns, 3);
    let a7_logits: Vec<f32> = (0..16usize).map(|i| -1.5 + (i as f32) * 0.35).collect();
    let a7_bias: Vec<f32> = (0..16usize).map(|i| 0.05 * ((i as f32) - 7.0)).collect();
    let a7_bits = [0x0000_0055u32];
    let mut a7_ids = [0usize; 4];
    let mut a7_ws = [0.0f32; 4];
    rerank_dsv41_cache_prior_into(
        &a7_logits,
        Some(&a7_bias),
        &a7_bits,
        4,
        2,
        20_000,
        2.5,
        &mut a7_ids,
        &mut a7_ws,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 91, "a7 rerank stack", e))?;
    let a7_big_logits: Vec<f32> = (0..520usize).map(|i| ((i % 29) as f32) * 0.1 - 1.2).collect();
    let a7_big_bits = vec![0x5555_5555u32; 17];
    let mut a7_big_ids = [0usize; 4];
    let mut a7_big_ws = [0.0f32; 4];
    rerank_dsv41_cache_prior_into(
        &a7_big_logits,
        None,
        &a7_big_bits,
        4,
        2,
        20_000,
        1.0,
        &mut a7_big_ids,
        &mut a7_big_ws,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 92, "a7 rerank heap", e))?;
    let a7_tokens: Vec<String> = (0..8usize).map(|i| format!("w{i}")).collect();
    let a7_counts = [1u64, 5, 20, 3, 9, 0, 15, 2];
    let a7_pv = PrunedDraftVocab::build_from_corpus_counts(&a7_tokens, &[], None, &[0], &a7_counts, 5)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 93, "a7 shortlist", e))?;
    let a7_sl_txt = a7_pv.format_shortlist_text(Some("miri a7"));
    let a7_sl_rt = PrunedDraftVocab::parse_shortlist_text(&a7_sl_txt, 8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 94, "a7 shortlist rt", e))?;
    let a7_cov = a7_pv.coverage_stats(&[-1, 0, 2, 6, 5, 99]);
    let mut a7_res = [0.1f32; 2 * 4 * 4];
    let a7_sh = [0.25f32; 2 * 4];
    let a7_gm = [0.15f32; 2 * 4];
    let a7_cm = [0.10f32; 2 * 4];
    let a7_post = [0.5f32; 2 * 4];
    let a7_comb = [0.25f32; 2 * 16];
    cpu_hc_post_inplace(&a7_sh, &mut a7_res, &a7_post, &a7_comb, 2, 4, 4, None);
    cpu_combine_and_hc_post_inplace(
        &a7_sh,
        Some(&a7_gm),
        Some(&a7_cm),
        &mut a7_res,
        &a7_post,
        &a7_comb,
        2,
        4,
        4,
        None,
    );
    let a7_spans = plan_layer_major_prefill_spans(32_000, 4_096, 16_384);
    let a7_slabs = plan_gpu_row_slabs(&[0, 64, 128], 100);
    let a7_waves = split_cpu_moe_waves(&[4, 4, 9], 8);
    let a7_eng_cfg = Dsv41RuntimeConfig::parse_from(|k| {
        (k == "TI_DSV41_ENGRAM_GGUF").then(|| "/optane-pool/engram-q8.gguf".to_string())
    });
    let a7_bf16_cases: [(u16, u16); 16] = [
        (0x0000, 0x0000),
        (0x8000, 0x8000),
        (0x3F80, 0x3C00),
        (0xBFC0, 0xBE00),
        (0x3880, 0x0400),
        (0xB880, 0x8400),
        (0x3380, 0x0001),
        (0xB380, 0x8001),
        (0x337F, 0x0000),
        (0x477F, 0x7BF8),
        (0x4780, 0x7BFF),
        (0xC780, 0xFBFF),
        (0x7F7F, 0x7BFF),
        (0xFF7F, 0xFBFF),
        (0x7F80, 0x7C00),
        (0xFF80, 0xFC00),
    ];
    let mut a7_bf16_raw = Vec::with_capacity(a7_bf16_cases.len() * 2 + 4);
    for &(bf, _) in &a7_bf16_cases {
        a7_bf16_raw.extend_from_slice(&bf.to_le_bytes());
    }
    a7_bf16_raw.extend_from_slice(&0x7FC0u16.to_le_bytes());
    a7_bf16_raw.extend_from_slice(&0xFFC0u16.to_le_bytes());
    let mut a7_f16_out = vec![0xFFu8; 3];
    repack_bf16_to_f16_into(&a7_bf16_raw, &mut a7_f16_out);
    let a7_bf16_exact = a7_f16_out.len() == a7_bf16_raw.len()
        && a7_bf16_cases.iter().enumerate().all(|(i, &(_, exp))| {
            u16::from_le_bytes([a7_f16_out[2 * i], a7_f16_out[2 * i + 1]]) == exp
        })
        && {
            let n0 = u16::from_le_bytes([a7_f16_out[32], a7_f16_out[33]]);
            let n1 = u16::from_le_bytes([a7_f16_out[34], a7_f16_out[35]]);
            (n0 & 0x7C00) == 0x7C00
                && (n0 & 0x03FF) != 0
                && (n1 & 0x7C00) == 0x7C00
                && (n1 & 0x03FF) != 0
        };
    repack_bf16_to_f16_into(&[], &mut a7_f16_out);
    let a7_bf16_ok = a7_bf16_exact && a7_f16_out.is_empty();
    let a8_hyst_cfg = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_VCACHE_HYSTERESIS" => Some("1.50".to_string()),
        "TI_DSV41_VCACHE_WARMUP_STEPS" => Some("64".to_string()),
        _ => None,
    });
    let mut a81_pol = VcachePolicy::new(
        &[8_600_000usize; 2],
        8,
        8 * 8_600_000,
        None,
        VcachePolicyConfig::default(),
    );
    let a81_tick0 = a81_pol.tick();
    let a81_swaps0 = a81_pol.swaps;
    let a81_touched = vcache_policy_touch_scan(&mut a81_pol, 0, &[0, 5, 7]);
    let a81_wu_ok = effective_vcache_warmup_max_swaps(2, 64) == 4
        && effective_vcache_warmup_max_swaps(0, 64) == 0
        && effective_vcache_step_policy(10, 64, 1.50, 2) == (1.15, 4)
        && effective_vcache_step_policy(64, 64, 1.50, 2) == (1.50, 2)
        && !should_protect_warm_decode_from_prefill_scan(63, 64)
        && should_protect_warm_decode_from_prefill_scan(64, 64)
        && a81_touched == 3
        && a81_pol.tick() == a81_tick0
        && a81_pol.swaps == a81_swaps0
        && a81_pol.verify_invariants().is_ok();
    let a8_q8_dax_mib = estimate_dspark_r4_reserve_mib_from_shapes(
        3,
        384,
        5_120,
        2_048,
        GgmlType::Q8_0,
        GgmlType::Q8_0,
        GgmlType::Q8_0,
        3_200 * 1024 * 1024,
        64 * 1024 * 1024,
        true,
        true,
    );
    let a8_track1_ok = choose_stage1_schedule(2_304, 1, 1, 1, 10) == Stage1Schedule::Sub64
        && choose_stage1_schedule(2_304, 2, 1, 1, 10) == Stage1Schedule::Sub128
        && choose_stage1_schedule(2_304, 3, 1, 1, 10) == Stage1Schedule::Direct256
        && choose_stage1_schedule(2_304, 3, 4, 4, 12) == Stage1Schedule::Direct256
        && effective_r4_pin_cap_bytes(64 << 30, Some(32u64 << 30)) == (32 << 30) - (512 << 20)
        && effective_r4_pin_cap_bytes(64 << 30, Some(256u64 << 20)) == 0
        && dspark_r4_block_bytes(GgmlType::IQ2_XXS) == Some(296)
        && dspark_r4_block_bytes(GgmlType::Q2_K) == Some(336)
        && dspark_r4_block_bytes(GgmlType::MXFP4) == Some(544)
        && a8_q8_dax_mib == 576
        && a8_hyst_cfg
            .as_ref()
            .is_ok_and(|c| (c.vcache_hysteresis - 1.5).abs() < 1e-6 && c.vcache_warmup_steps == 64)
        && a81_wu_ok;
    let a7_ok = effective_arena_excl(true, true)
        && a7_eng_cfg.as_ref().is_ok_and(|c| {
            c.engram_gguf.as_deref() == Some(std::path::Path::new("/optane-pool/engram-q8.gguf"))
        })
        && Dsv41RuntimeConfig::default().engram_gguf.is_none()
        && a7_mask_excl == vec![true, false, false, false, false, false, false, false]
        && DSV41_THERMAL_PACE_ACTIVE_TEMP_C == 73
        && DSV41_THERMAL_PACE_HARD_TEMP_C == 76
        && DSV41_THERMAL_PACE_MIN_BW_MB_S == 300
        && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalThrottled, 74, 19, 35_000) == 0
        && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalThrottled, 74, 300, 35_000) == 35_000
        && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalThrottled, 76, 0, 75_000) == 75_000
        && effective_dsv41_thermal_pace_us(DaxThrottleMode::ThermalHalt, 77, 0, 250_000) == 250_000
        && MAX_CONSECUTIVE_STEP_ERRORS == 3
        && is_unrecoverable_step_error("DSpark wo_a unsupported dtype BF16")
        && !is_unrecoverable_step_error("temporary retryable hiccup")
        && a7_bf16_ok
        && a8_track1_ok
        && a7_ns == 4
        && a7_r0 == (0, 1_280)
        && a7_r3 == (3_840, 5_120)
        && a7_ws.iter().all(|v| v.is_finite() && *v >= 0.0)
        && a7_big_ws.iter().all(|v| v.is_finite() && *v >= 0.0)
        && a7_sl_rt.shortlist_ids() == a7_pv.shortlist_ids()
        && a7_cov == (3, 4)
        && a7_res.iter().all(|v| v.is_finite())
        && a7_spans.len() == 2
        && a7_slabs == vec![(1, 0, 64), (2, 64, 36)]
        && a7_waves == vec![(0, 2), (2, 3)]
        && parse_mem_available_mib("MemAvailable: 8192 kB\n") == Some(8)
        && moe_parse_thermal_poll_interval_ms_for("TI_DSV41_THERMAL_POLL_MS", Some("2000"))
            == Ok(2_000)
        && moe_parse_ndctl_list_dh_json(
            b"[{\"dev\":\"nmem0\",\"health\":{\"health_state\":\"ok\",\"temperature_celsius\":69.0}}]",
        )
        .is_some_and(|s| s.max_temp_c == 69 && s.media_all_ok)
        && moe_parse_sysfs_optane_entries(&[("nmem0", Some("active"), Some("none"), Some("70000"))])
            .is_some_and(|s| s.max_temp_c == 70 && s.media_all_ok)
        && muse_validate_smem_caps().is_ok();
    check_invariant(
        SUITE,
        scenario,
        seed,
        95,
        a7_ok,
        "Miri Wave A7 ARENA_EXCL, cold-DAX striping, rerank_dsv41_cache_prior, corpus shortlist, layer-major prefill, hoisted ti_moe::thermal, and ti_muse SMEM table are UB-free",
        || format!("a7_ok={a7_ok} ids={a7_ids:?} cov={a7_cov:?}"),
    )?;
    fold_digest(&mut digest, (a7_ids[0] as u64) ^ (a7_res[0].to_bits() as u64));
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_wave_a9_nemosand_and_steer(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_wave_a9_nemosand_and_steer";
    let mut rng = SimRng::new(seed ^ 0xA9B1_C2D3_E4F5);
    let mut checks = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    let (b2c, _) = build_gpt2_byte_tables();
    let mut toks = Vec::with_capacity(264);
    let mut ttypes = Vec::with_capacity(264);
    toks.push("<|bos|>".to_string());
    ttypes.push(3i32);
    toks.push("<|eos|>".to_string());
    ttypes.push(3i32);
    toks.push("<|pad|>".to_string());
    ttypes.push(1i32);
    toks.push("<|unused|>".to_string());
    ttypes.push(5i32);
    for b in 0..256usize {
        toks.push(b2c[b].to_string());
        ttypes.push(1i32);
    }
    toks.push("ab".to_string());
    ttypes.push(1i32);
    toks.push("abc".to_string());
    ttypes.push(1i32);
    let merges = vec!["a b".to_string(), "ab c".to_string()];
    let mut donor = DonorBpeTokenizer::from_parts(toks, merges, Some(&ttypes))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "DonorBpeTokenizer", e))?;
    donor.set_cache_cap(4);
    let mut enc = Vec::new();
    donor.encode_bytes(&[0x80, 0xFF, b'a', b'b', b'c'], &mut enc);
    let dec = donor.decode_bytes(&enc);
    let mut enc2 = Vec::new();
    donor.encode_utf8("abc 12345 foo", &mut enc2);
    donor.clear_cache();

    let raw_tmap: Vec<i32> = (0..264i32).map(|i| if i == 2 { 2 } else if i < 4 { -1 } else { i - 1 }).collect();
    let tmap_i64: Vec<u8> = raw_tmap.iter().flat_map(|&v| (v as i64).to_le_bytes()).collect();
    let tmap_i32: Vec<u8> = raw_tmap.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let pm64 = parse_token_map_bytes(&tmap_i64, Some(raw_tmap.len()))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse_token_map i64", e))?;
    let pm32 = parse_token_map_bytes(&tmap_i32, Some(raw_tmap.len()))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse_token_map i32", e))?;

    let primes: [u32; DS41_ENGRAM_N_COLS] = core::array::from_fn(|c| 5u32 + (c as u32 % 4) * 2);
    let mut offs = [0u32; DS41_ENGRAM_N_COLS];
    let mut cur_off = 0u32;
    for c in 0..DS41_ENGRAM_N_COLS {
        offs[c] = cur_off;
        cur_off += primes[c];
    }
    let num_rows = cur_off as usize;
    let head_dim = 32usize;
    let row_dim = DS41_ENGRAM_N_COLS * head_dim;
    let meta = EngramGraftMeta::new(
        head_dim,
        num_rows as u64,
        2,
        2,
        DS41_BLK1_MULTIPLIERS,
        offs,
        primes,
        pm64.clone(),
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "EngramGraftMeta::new", e))?;

    let bridge = CausalSuffixBridge::new(8, 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "CausalSuffixBridge", e))?;
    let mut sb = Vec::new();
    let mut sids = Vec::new();
    let mut rids_t = [0u32; DS41_ENGRAM_N_COLS];
    let mut rids_s = [0u32; DS41_ENGRAM_N_COLS];
    let alive_t = bridge.bridge_split_to_rows(
        &[1001, 1002],
        &[1003, 1004],
        1,
        |_| false,
        |t, buf| buf.extend_from_slice(if t % 2 == 0 { b"abc" } else { b"xyz" }),
        &mut donor,
        &meta,
        false,
        42,
        0,
        &mut sb,
        &mut sids,
        &mut rids_t,
    );
    let alive_s = compute_ds41_engram_row_ids(&meta, &sids, true, 42, 0, &mut rids_s);
    let shuf0 = shuffle_in_bucket_splitmix64(rids_t[0], offs[0], primes[0], 42, 0, 0);

    let data_off = 32usize;
    let mut raw_tbl = vec![0u8; data_off + num_rows * DS41_ENGRAM_Q8_0_BLOCK_BYTES];
    for r in 0..num_rows {
        let boff = data_off + r * DS41_ENGRAM_Q8_0_BLOCK_BYTES;
        let d_bits = engram_f32_to_f16(0.02 + 0.001 * ((r % 7) as f32)).to_le_bytes();
        raw_tbl[boff] = d_bits[0];
        raw_tbl[boff + 1] = d_bits[1];
        for i in 0..32 {
            raw_tbl[boff + 2 + i] = (((r + i) % 17) as i8 - 8) as u8;
        }
    }
    let mut dq_sc = [0.0f32; 32];
    let mut dq_fn = [0.0f32; 32];
    dequant_q8_0_row_scalar(
        &raw_tbl[data_off..data_off + DS41_ENGRAM_Q8_0_BLOCK_BYTES],
        &mut dq_sc,
    );
    dequant_q8_0_row(
        &raw_tbl[data_off..data_off + DS41_ENGRAM_Q8_0_BLOCK_BYTES],
        &mut dq_fn,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "dequant_q8_0_row", e))?;

    let mut tbl0 = Ds41Q8EngramTable::from_bytes_with_head_dim(
        raw_tbl.clone(),
        data_off,
        num_rows,
        head_dim,
        0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "tbl0", e))?;
    let mut tbl16 = Ds41Q8EngramTable::from_bytes_with_head_dim(
        raw_tbl,
        data_off,
        num_rows,
        head_dim,
        16,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "tbl16", e))?;
    let mut erow0 = vec![0.0f32; row_dim];
    let mut erow16 = vec![0.0f32; row_dim];
    tbl0.gather_row(&rids_t, &mut erow0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "tbl0 gather", e))?;
    tbl16
        .gather_row(&rids_t, &mut erow16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "tbl16 gather 1", e))?;
    tbl16
        .gather_row(&rids_t, &mut erow16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "tbl16 gather 2", e))?;
    let mut batch_out = vec![0.0f32; 2 * row_dim];
    tbl16
        .gather_batch_rows(&[rids_t, rids_s], &[1.0, 0.0], &mut batch_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "gather_batch_rows", e))?;

    let d_m = 4usize;
    let blk_elems = d_m * row_dim;
    let mut k_blk = Vec::with_capacity(blk_elems * 2);
    let mut v_blk = Vec::with_capacity(blk_elems * 2);
    for _ in 0..blk_elems {
        k_blk.extend_from_slice(&engram_f32_to_f16(rng.signed_f32(0.15)).to_le_bytes());
        v_blk.extend_from_slice(&engram_f32_to_f16(rng.signed_f32(0.10)).to_le_bytes());
    }
    let mut kv_f16 = Vec::with_capacity(4 * blk_elems * 2);
    kv_f16.extend_from_slice(&k_blk);
    kv_f16.extend_from_slice(&k_blk);
    kv_f16.extend_from_slice(&k_blk);
    kv_f16.extend_from_slice(&v_blk);
    let gate_f32: Vec<u8> = (0..3 * d_m)
        .flat_map(|_| rng.signed_f32(1.0).to_le_bytes())
        .collect();
    let ad_pruned = NemoSandAdapterWeights::from_raw_slices(
        &kv_f16,
        &gate_f32,
        d_m,
        row_dim,
        3,
        &[0.0, 0.0, 1.0],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "NemoSandAdapterWeights", e))?;
    let q8_kv = quantize_f16_rows_to_q8_0(&kv_f16, 4 * d_m, row_dim)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "quantize_f16_rows_to_q8_0", e))?;
    let mut mv_f16 = vec![0.0f32; 4 * d_m];
    let mut mv_q8 = vec![0.0f32; 4 * d_m];
    matvec_f16_rows_f32(&kv_f16, 4 * d_m, row_dim, &erow0, &mut mv_f16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "matvec_f16_rows_f32", e))?;
    matvec_q8_0_rows_f32(&q8_kv, 4 * d_m, row_dim, &erow0, &mut mv_q8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "matvec_q8_0_rows_f32", e))?;
    let x0: Vec<f32> = (0..3 * d_m).map(|_| rng.signed_f32(1.0)).collect();
    let mut s_act = x0.clone();
    let mut s_a0 = x0.clone();
    ad_pruned
        .eval_layer1_cpu_f32(&mut s_act, &erow0, &[0.0, 0.0, 1.0], 1.0, 0.80, 1e-5, 0.05, 0.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "eval_layer1_cpu_f32", e))?;
    ad_pruned
        .eval_layer1_cpu_f32(&mut s_a0, &erow0, &[0.0, 0.0, 1.0], 1.0, 0.0, 1e-5, 0.05, 0.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "eval_layer1_cpu_f32 a0", e))?;
    let mut s_f32_sm = x0.clone();
    apply_engram_gate_inject_f32(
        &mut s_f32_sm,
        &mv_f16,
        &ad_pruned.w_gate_f32,
        &[0.0, 0.0, 1.0],
        1.0,
        0.80,
        d_m,
        3,
        false,
        1e-5,
        0.05,
        0.01,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "apply_engram_gate_inject_f32", e))?;
    let mut s_f64: Vec<f64> = x0.iter().map(|&v| v as f64).collect();
    let mv_f64: Vec<f64> = mv_q8.iter().map(|&v| v as f64).collect();
    let wg_f64: Vec<f64> = ad_pruned.w_gate_f32.iter().map(|&v| v as f64).collect();
    apply_engram_gate_inject_f64(
        &mut s_f64,
        &mv_f64,
        &wg_f64,
        &[0.0, 0.0, 1.0],
        1.0,
        0.80,
        d_m,
        3,
        false,
        1e-5,
        0.05,
        0.0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "apply_engram_gate_inject_f64", e))?;
    let gate_ok = (engram_signed_sqrt_gate_f64(1.0, 0.05, 0.0) * 0.80 - 0.544_846_862_904_003_9).abs()
        <= 1e-14
        && engram_signed_sqrt_gate_f32(0.0, 0.05, 0.0) > 0.4;

    let h_cnt = [12u64, 2, 1, 0, 0, 0, 0, 0];
    let b_cnt = [1u64, 10, 10, 10, 5, 5, 5, 5];
    let steer_vec = compute_router_steer_bias_f64(&h_cnt, &b_cnt, 2, 4, 1, 3.0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "compute_router_steer_bias_f64", e))?;
    let sb_obj = RouterSteerBias::new(
        "nemochonk".to_string(),
        2,
        4,
        RouterSteerSpace::Selection,
        1.0,
        steer_vec,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "RouterSteerBias::new", e))?;
    let sb_raw = serialize_router_steer_gguf(&sb_obj)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "serialize_router_steer_gguf", e))?;
    let sb_rt = RouterSteerBias::from_gguf_bytes(&sb_raw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "from_gguf_bytes", e))?;

    let mut rt_base = [(0usize, 0.0f32); 2];
    let mut rt_z0 = [(0usize, 0.0f32); 2];
    let mut rt_act = [(0usize, 0.0f32); 2];
    let rl = [1.5f32, 0.4, 0.3, 0.2];
    let rb = [0.0f32; 4];
    route_nemochonk_topk(&rl, &rb, RouterBiasSpace::Score, 2, true, 3.16, &mut rt_base)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "route base", e))?;
    route_nemochonk_topk_steered(
        &rl,
        &rb,
        RouterBiasSpace::Score,
        sb_rt.layer_bias(0),
        0.0,
        RouterSteerSpace::Selection,
        2,
        true,
        3.16,
        &mut rt_z0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "route z0", e))?;
    route_nemochonk_topk_steered(
        &rl,
        &rb,
        RouterBiasSpace::Score,
        sb_rt.layer_bias(0),
        2.0,
        RouterSteerSpace::Selection,
        2,
        true,
        3.16,
        &mut rt_act,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "route act", e))?;

    let k_v3 = composite_adapter_cache_key_v3(
        0x11,
        1.0,
        0x22,
        1.0,
        OrthoProjMode::HalfSpace,
        ad_pruned.adapter_hash_u64,
        0.80,
        0.05,
        false,
        sb_rt.steer_hash_u64(),
        1.5,
        RouterSteerSpace::Selection,
    );
    let k_eng = composite_adapter_cache_key_with_engram(
        0x11,
        1.0,
        0x22,
        1.0,
        OrthoProjMode::HalfSpace,
        ad_pruned.adapter_hash_u64,
        0.80,
        0.05,
        false,
    );
    let ra = RequestAdapter::with_all(1.0, 1.0, 0.80, 1.5, k_v3);
    let j_req = parse_json(br#"{"engram_alpha":0.8,"router_steer_strength":1.5}"#, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "parse_json a9", e))?;
    let (_, res_ad) = resolve_adapter_request_v3(
        "m",
        None,
        None,
        Some(&ServerEngramConfig {
            alias: "m-engram".to_string(),
            engram_hash: ad_pruned.adapter_hash_u64,
            default_alpha: 0.80,
            tau: 0.05,
            shuffled: false,
            default_on: false,
        }),
        Some(&ServerRouterSteerConfig {
            alias: "m-steered".to_string(),
            steer_hash: sb_rt.steer_hash_u64(),
            default_strength: 1.5,
            space: RouterSteerSpace::Selection,
            default_on: false,
        }),
        Some("m-engram-steered"),
        None,
        None,
        None,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "resolve_adapter_request_v3", e))?;

    let dsv_h = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_HUGETLB_1G" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "dsv_h", e))?;
    let nc_h = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_HUGETLB_1G" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "nc_h", e))?;
    let thp_a = ThpArena::with_max_bytes_numa_hugetlb(2048, NumaNode0Policy::Off, true);
    let thp_ok = thp_a.try_alloc_aligned64(128).is_some() && thp_a.thp_2m_slabs() == 1;
    let nc_a = NemochonkCpuArena::with_strict_node0_and_hugetlb(2048, false, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "nc_a", e))?;
    let mut nc_wire = NcCompactLogitsWire {
        max_logit: 4.5,
        count: 3,
        sum_exp_all: 1.8,
        ids: [i32::MAX; 64],
        vals: [f32::NEG_INFINITY; 64],
    };
    nc_wire.ids[0] = 11;
    nc_wire.vals[0] = 4.5;
    nc_wire.ids[1] = 22;
    nc_wire.vals[1] = 3.2;
    nc_wire.ids[2] = -1;
    nc_wire.vals[2] = 9.9;
    let (cw_pairs, cw_z) = nc_wire.to_pairs_and_z(64);
    let mut cw_rng = seed ^ 0xA9;
    let (cw_tok, _) = sample_token_compact_with_entropy_and_z(
        &cw_pairs,
        &SamplingParams::default(),
        cw_z,
        &mut cw_rng,
    );
    let gk_off = WholeStepGraphKey {
        m: 1,
        slot_tag: 0,
        kv_bucket: 1,
        snap_cnt: 0,
        lora_active: 0,
        cache_prior_active: 0,
        engram_active: 0,
    };
    let gk_on = WholeStepGraphKey {
        engram_active: 1,
        ..gk_off
    };
    let nc_tel = NemoChonkTelemetry::default();

    let a9_ok = dec == vec![0x80, 0xFF, b'a', b'b', b'c']
        && pm64 == raw_tmap
        && pm32 == raw_tmap
        && alive_t
        && alive_s
        && shuf0 == rids_s[0]
        && dq_sc.iter().zip(dq_fn.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
        && erow0.iter().zip(erow16.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
        && batch_out[row_dim..].iter().all(|&v| v == 0.0)
        && ad_pruned.shared_key
        && ad_pruned.kv_rows == 2 * d_m
        && s_act[..2 * d_m].iter().zip(x0[..2 * d_m].iter()).all(|(a, b)| a.to_bits() == b.to_bits())
        && s_a0.iter().zip(x0.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
        && s_f32_sm.iter().all(|v| v.is_finite())
        && s_f64.iter().all(|v| v.is_finite())
        && gate_ok
        && sb_rt == sb_obj
        && rt_base.iter().zip(rt_z0.iter()).all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits())
        && !rt_act.iter().any(|&(id, _)| id == 0)
        && k_v3 != 0
        && k_eng != 0
        && k_v3 != k_eng
        && validate_engram_alpha(0.8).is_ok()
        && validate_engram_tau(0.05).is_ok()
        && validate_steer_strength(1.5).is_ok()
        && ra.is_engram_active()
        && ra.is_steer_active()
        && parse_engram_alpha(&j_req) == Ok(Some(0.8))
        && parse_router_steer_strength(&j_req) == Ok(Some(1.5))
        && res_ad.is_engram_active()
        && res_ad.is_steer_active()
        && dsv_h.hugetlb_1g
        && nc_h.hugetlb_1g
        && should_try_hugetlb_1g_slab(DSV41_HUGE_PAGE_1GIB, true)
        && plan_nemochonk_hugetlb_1g_bytes(
            NC_HUGE_PAGE_1GIB,
            NEMOCHONK_ZONE_A_CAP_MIB * 1024 * 1024,
            true,
        ) == Some(NC_HUGE_PAGE_1GIB)
        && thp_ok
        && !nc_a.is_hugetlb_1g()
        && core::mem::size_of::<NcCompactLogitsWire>() == 528
        && nc_validate_smem_caps().is_ok()
        && cw_pairs == vec![(11, 4.5), (22, 3.2)]
        && cw_tok == 11
        && gk_off != gk_on
        && nc_tel.engram_us == 0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        15,
        a9_ok,
        "Miri Wave A9 NemoSand, DonorBpe, CausalSuffixBridge, Ds41Q8EngramTable, 2x pruning, SteerMoE, V3 keys, HTTP parser, and TI_HUGETLB_1G fallback are UB-free",
        || format!("a9_ok={a9_ok} k_v3={k_v3:#x}"),
    )?;
    fold_digest(&mut digest, k_v3 ^ ad_pruned.adapter_hash_u64 ^ sb_rt.steer_hash_u64());
    fold_f32_slice(&mut digest, &s_act);
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_wave_a10_mailbox_and_hist(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_wave_a10_mailbox_and_hist";
    let mut checks = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    let mut mb = Dsv41HostMailbox::new_boxed();
    let ptr_aligned = ((&*mb as *const Dsv41HostMailbox as usize) & 63) == 0;
    mb.init_zero();
    mb.topk_ids[0] = 7;
    mb.topk_ids[1] = 19;
    mb.topk_weights[0] = 0.625;
    mb.topk_weights[1] = 0.375;
    mb.cur_f32[0] = 1.25;
    mb.cur_f32[1] = -0.5;
    mb.publish_seq_for_test(1);
    let wait_hit = mb
        .wait_for_seq_with_clock(1, DSV41_MAILBOX_TIMEOUT_MS, || 0)
        .is_ok();
    let mut sim_clock = 0u64;
    let wait_timeout = mb
        .wait_for_seq_with_clock(2, DSV41_MAILBOX_TIMEOUT_MS, || {
            sim_clock = sim_clock.saturating_add(250);
            sim_clock
        })
        .is_err();
    let mb_ok = ptr_aligned
        && core::mem::align_of::<Dsv41HostMailbox>() == 64
        && core::mem::size_of::<Dsv41HostMailbox>() == 164_288
        && core::mem::offset_of!(Dsv41HostMailbox, seq) == DSV41_MAILBOX_OFF_SEQ
        && core::mem::offset_of!(Dsv41HostMailbox, topk_ids) == DSV41_MAILBOX_OFF_TOPK_IDS
        && core::mem::offset_of!(Dsv41HostMailbox, topk_weights) == DSV41_MAILBOX_OFF_TOPK_WEIGHTS
        && core::mem::offset_of!(Dsv41HostMailbox, cur_f32) == DSV41_MAILBOX_OFF_CUR_F32
        && mb.current_seq() == 1
        && wait_hit
        && wait_timeout
        && sim_clock >= DSV41_MAILBOX_TIMEOUT_MS;
    fold_digest(
        &mut digest,
        mb.current_seq() ^ (mb.topk_ids[0] as u64) ^ (mb.cur_f32[0].to_bits() as u64),
    );
    drop(mb);

    let mut d_wire = Dsv41Hist1024Wire {
        sum_exp_all: 1.30,
        global_max: 6.0,
        cutoff_bin: 960,
        count: 3,
        overflow: 0,
        log_z: 6.4,
        ids: [-1; DSV41_HIST1024_MAX_CANDS],
        vals: [f32::NEG_INFINITY; DSV41_HIST1024_MAX_CANDS],
    };
    d_wire.ids[0] = 4;
    d_wire.vals[0] = 6.0;
    d_wire.ids[1] = 17;
    d_wire.vals[1] = 4.9;
    d_wire.ids[2] = -1;
    d_wire.vals[2] = 9.0;
    let d_dec = d_wire.to_pairs_and_z(128);

    let mut n_wire = NcHist1024Wire {
        sum_exp_all: 1.30,
        global_max: 6.0,
        cutoff_bin: 960,
        count: 2,
        overflow: 0,
        log_z: 6.4,
        ids: [-1; NC_HIST1024_MAX_CANDS],
        vals: [f32::NEG_INFINITY; NC_HIST1024_MAX_CANDS],
    };
    n_wire.ids[0] = 4;
    n_wire.vals[0] = 6.0;
    n_wire.ids[1] = 17;
    n_wire.vals[1] = 4.9;
    let n_dec = n_wire.to_pairs_and_z(128);

    let mut m_wire = MuseHist1024Wire {
        sum_exp_all: 1.30,
        global_max: 6.0,
        cutoff_bin: 960,
        count: 2,
        overflow: 0,
        log_z: 6.4,
        ids: [-1; MUSE_HIST1024_MAX_CANDS],
        vals: [f32::NEG_INFINITY; MUSE_HIST1024_MAX_CANDS],
    };
    m_wire.ids[0] = 4;
    m_wire.vals[0] = 6.0;
    m_wire.ids[1] = 17;
    m_wire.vals[1] = 4.9;
    let m_dec = m_wire.to_pairs_and_z(128);

    let sp_top_p = SamplingParams {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 0,
        ..Default::default()
    };
    let mut samp_ok = false;
    if let Some((ref pairs, z)) = d_dec {
        let covers = compact_row_covers_top_p(pairs, &sp_top_p, z);
        let under_covers = !compact_row_covers_top_p(pairs, &sp_top_p, 1.5);
        let mut s_rng = seed ^ 0xA100_51A0;
        let (tok, _) = sample_token_compact_with_entropy_and_z(pairs, &sp_top_p, z, &mut s_rng);
        let (tok_g, _) =
            sample_token_compact_with_entropy_and_z(pairs, &SamplingParams::default(), z, &mut s_rng);
        samp_ok = covers && under_covers && (tok == 4 || tok == 17) && tok_g == 4;
        fold_digest(&mut digest, (tok_g as u64) ^ (pairs.len() as u64));
    }

    let lay = Dsv41Hist1024ScratchLayout::for_batch(4);
    let hist_ok = d_dec == Some((vec![(4, 6.0), (17, 4.9)], 1.30))
        && n_dec == d_dec
        && m_dec == d_dec
        && Dsv41Hist1024Wire::default().is_overflow()
        && NcHist1024Wire::default().is_overflow()
        && MuseHist1024Wire::default().is_overflow()
        && DSV41_LOGITS_HIST1024_S2_SMEM_BYTES == 8192
        && validate_compact_shortlist_smem_caps().is_ok()
        && nc_validate_smem_caps().is_ok()
        && muse_validate_smem_caps().is_ok()
        && (lay.total_bytes & 255) == 0
        && samp_ok;

    let mut pol = VcachePolicy::from_per_layer_slots(
        &[1024, 1024],
        &[2, 2],
        8,
        None,
        VcachePolicyConfig {
            mode: VcacheMode::Global,
            min_floor_slots: 1,
            max_swaps_per_layer: 2,
            admit_min_score: 0.0,
            ema_decay_override: None,
            deterministic: false,
        },
    );
    let mut soa_entries = Vec::new();
    let mut pf20_promotes = 0u64;
    let r_prot = vcache_policy_try_admit_d2d_soa16(
        &mut pol,
        false,
        true,
        0,
        5,
        8,
        1.25,
        &mut soa_entries,
        &mut pf20_promotes,
    );
    let r_pin = vcache_policy_try_admit_d2d_soa16(
        &mut pol,
        true,
        false,
        0,
        5,
        8,
        1.25,
        &mut soa_entries,
        &mut pf20_promotes,
    );
    let r_ok = vcache_policy_try_admit_d2d_soa16(
        &mut pol,
        false,
        false,
        0,
        5,
        8,
        1.25,
        &mut soa_entries,
        &mut pf20_promotes,
    );
    let r_dup = vcache_policy_try_admit_d2d_soa16(
        &mut pol,
        false,
        false,
        0,
        5,
        8,
        1.25,
        &mut soa_entries,
        &mut pf20_promotes,
    );
    let pf20_ok = r_prot.is_none()
        && r_pin.is_none()
        && r_ok.is_some()
        && r_dup.is_none()
        && pf20_promotes == 1
        && soa_entries == vec![(0, 5)]
        && pol.lookup_slot(0, 5).is_some()
        && pol.verify_invariants().is_ok();
    fold_digest(&mut digest, pf20_promotes ^ (pol.swaps << 8));

    let dsv_cfg = Dsv41RuntimeConfig::default();
    let dsv_on = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_PF20_D2D" | "TI_DSV41_DDIO_MAILBOX" | "TI_DSV41_HIST1024" => {
            Some("1".to_string())
        }
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "dsv_on", e))?;
    let nc_cfg = NemoChonkRuntimeConfig::default();
    let nc_on = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_NEMOCHONK_HIST1024" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "nc_on", e))?;
    let muse_cfg = MuseRuntimeConfig::from_env_with(|_| None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "muse_cfg", e))?;
    let muse_on = MuseRuntimeConfig::from_env_with(|k| match k {
        "TI_MUSE_HIST1024" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "muse_on", e))?;
    let tel = Dsv41PhaseTelemetry::default();
    let cfg_ok = !dsv_cfg.pf20_d2d
        && !dsv_cfg.ddio_mailbox
        && !dsv_cfg.hist1024_sampling
        && dsv_on.pf20_d2d
        && dsv_on.ddio_mailbox
        && dsv_on.hist1024_sampling
        && !nc_cfg.hist1024_sampling
        && nc_on.hist1024_sampling
        && !muse_cfg.hist1024_sampling
        && muse_on.hist1024_sampling
        && tel.pf20_d2d_promotes == 0
        && tel.ddio_mailbox_layers == 0;

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        mb_ok && hist_ok && pf20_ok && cfg_ok,
        "Miri Wave A10 Dsv41HostMailbox alloc/atomics, 3-engine Hist1024Wire, PF-20 vcache admission, and config toggles are UB-free",
        || format!("mb={mb_ok} hist={hist_ok} pf20={pf20_ok} cfg={cfg_ok}"),
    )?;
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_wave_a11_hy41_gguf(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_wave_a11_hy41_gguf";
    let mut rng = SimRng::new(seed ^ 0xA11_4141_660F);
    let mut checks = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    let mut f8_ok = GgmlType::from_u32(43).ok() == Some(GgmlType::F8E4M3)
        && GgmlType::F8E4M3.block_info() == (1, 1)
        && F8_E4M3_LUT[0x7F] == 0.0
        && F8_E4M3_LUT[0xFF] == 0.0;
    for c in 0u16..256u16 {
        let b = c as u8;
        let v = f8_e4m3_to_f32(b);
        if v.to_bits() != F8_E4M3_LUT[b as usize].to_bits()
            || ((v.to_bits() >> 16) as u16) != F8_E4M3_BF16_LUT[b as usize]
        {
            f8_ok = false;
        }
    }
    let all_f8: Vec<u8> = (0u8..=255u8).collect();
    let mut f8_dq = vec![0.0f32; 256];
    gguf_dequant_f8_e4m3_row(&all_f8, &mut f8_dq);
    f8_ok &= f8_dq[0x38].to_bits() == 1.0f32.to_bits() && f8_dq[0x7F] == 0.0;
    fold_digest(&mut digest, f8_dq[0x38].to_bits() as u64);

    let ple_dim = 64usize;
    let mut engram_ok = true;
    for &(ty_id, ty) in &[(20u32, GgmlType::IQ4_NL), (43, GgmlType::F8E4M3), (8, GgmlType::Q8_0), (30, GgmlType::BF16)] {
        let (gbytes, ref_f64) =
            crate::hy41_gguf_oracle::build_synth_hy41_engram_gguf_bytes(seed ^ (ty_id as u64), ty_id, 6, ple_dim);
        let mem = GgufMemoryModel::from_bytes(gbytes.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ty_id as u64, "GgufMemoryModel::from_bytes", e.to_string()))?;
        let rdr = GgufEngramReader::from_gguf_bytes(gbytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ty_id as u64, "GgufEngramReader::from_gguf_bytes", e))?;
        let mut out_rows = vec![0.0f32; 2 * ple_dim];
        rdr.fetch_dequant_f32(&[1, 4], &[1, 0], &mut out_rows)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ty_id as u64, "fetch_dequant_f32", e))?;
        let mut raw_row = vec![0u8; rdr.row_bytes()];
        rdr.fetch_raw(&[2], &mut raw_row)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ty_id as u64, "fetch_raw", e))?;
        let mut one = vec![0.0f32; ple_dim];
        dequant_gguf_engram_row(ty, &raw_row, &mut one)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ty_id as u64, "dequant_gguf_engram_row", e))?;
        match ty {
            GgmlType::IQ4_NL => gguf_dequant_iq4_nl_row(&raw_row, &mut one),
            GgmlType::Q8_0 => gguf_dequant_q8_0_row(&raw_row, &mut one),
            GgmlType::BF16 => gguf_dequant_bf16_row(&raw_row, &mut one),
            _ => {}
        }
        let err1 = crate::hy41_gguf_oracle::rel_l2_f32_vs_f64(&out_rows[..ple_dim], &ref_f64[ple_dim..2 * ple_dim]);
        let zeros_ok = out_rows[ple_dim..].iter().all(|&v| v == 0.0);
        engram_ok &= mem.tensor_info("per_layer_token_embd.weight").is_some()
            && rdr.dtype() == ty
            && err1 <= 1e-6
            && zeros_ok;
        fold_digest(&mut digest, out_rows[0].to_bits() as u64);
    }

    let k_cols = 256usize;
    let rows = 6usize;
    let mut kq_ok = true;
    let x_f32: Vec<f32> = (0..(2 * k_cols)).map(|_| rng.signed_f32(1.0)).collect();
    let mut x_q8k = [KqBlockQ8K::default(); 2];
    kq_quantize_row_q8_k(&x_f32[..k_cols], &mut x_q8k[..1]);
    kq_quantize_row_q8_k(&x_f32[k_cols..], &mut x_q8k[1..]);
    for &ty in &[
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_XS,
    ] {
        let raw = crate::hy41_gguf_oracle::oracle_make_random_kquant_blocks(&mut rng, ty, rows, k_cols, 0.3);
        let rb = raw.len() / rows;
        let mut dq = vec![0.0f32; k_cols];
        kq_dequantize_row_any(ty, &raw[..rb], &mut dq)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "kq_dequantize_row_any", e))?;
        if ty == GgmlType::Q2_K {
            let mut dq2 = vec![0.0f32; k_cols];
            kq_dequantize_row_q2_k(&raw[..rb], &mut dq2);
            let dot2 = kq_dot_q2_k_q8_k_scalar(&raw[..rb], &x_q8k[..1]);
            kq_ok &= dq2.iter().zip(dq.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
                && dot2.is_finite();
        } else if ty == GgmlType::Q3_K {
            let mut dq3 = vec![0.0f32; k_cols];
            kq_dequantize_row_q3_k(&raw[..rb], &mut dq3);
            let dot3 = kq_dot_q3_k_q8_k_scalar(&raw[..rb], &x_q8k[..1]);
            let sc3 = kq_unpack_q3_k_scales(&raw[96..108]);
            kq_ok &= dq3.iter().zip(dq.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
                && dot3.is_finite()
                && sc3.iter().all(|&s| (-32..=31).contains(&s));
        }
        let r4 = repack_kquant_to_r4_vec(ty, &raw, rows, k_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "repack_kquant_to_r4_vec", e))?;
        let mut arena = ZoneAKQuantArena::new(r4.len() + 64, r4.len() + 128, false, true)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "ZoneAKQuantArena::new", e))?;
        let slot = arena
            .alloc_slot(r4.len())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "alloc_slot", e))?;
        repack_kquant_to_r4_bytes(ty, &raw, rows, k_cols, arena.slot_bytes_mut(slot))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "repack_kquant_to_r4_bytes", e))?;
        let mut out_q8k = vec![0.0f32; 2 * rows];
        let mut out_f32 = vec![0.0f32; 2 * rows];
        let mut out_rm = vec![0.0f32; 2 * rows];
        matmul_kquant_r4_q8_k(ty, arena.slot_bytes(slot), rows, k_cols, &x_q8k, 2, &mut out_q8k)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15, "matmul_kquant_r4_q8_k", e))?;
        matmul_kquant_r4_f32(ty, &r4, rows, k_cols, &x_f32, 2, &mut out_f32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 16, "matmul_kquant_r4_f32", e))?;
        matmul_row_major_f32(ty, &raw, rows, k_cols, &x_f32, 2, &mut out_rm)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 17, "matmul_row_major_f32", e))?;
        kq_ok &= arena.slot_bytes(slot) == r4.as_slice()
            && out_q8k.iter().zip(out_f32.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
            && out_rm.iter().all(|v| v.is_finite());
        fold_digest(&mut digest, out_q8k[0].to_bits() as u64);
    }

    let q8_raw = crate::hy41_gguf_oracle::oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, rows, k_cols, 0.3);
    let q8_r4 = repack_kquant_to_r4_vec(GgmlType::Q8_0, &q8_raw, rows, k_cols)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 18, "Q8_0 R4", e))?;
    let nb8 = k_cols / KQ_QK_Q8_0;
    let mut act8 = vec![BlockQ8_0Act::default(); nb8];
    quantize_row_q8_0_act(&x_f32[..k_cols], &mut act8);
    let mut out_q8 = vec![0.0f32; rows];
    matmul_q8_0_r4_act(&q8_r4, rows, k_cols, &act8, 1, &mut out_q8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 19, "matmul_q8_0_r4_act", e))?;
    fold_digest(&mut digest, out_q8[0].to_bits() as u64);

    let g0_raw = crate::hy41_gguf_oracle::oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, 32, 32, 0.2);
    let u0_raw = crate::hy41_gguf_oracle::oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, 32, 32, 0.2);
    let d0_raw = crate::hy41_gguf_oracle::oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, 32, 32, 0.2);
    let g1_raw = crate::hy41_gguf_oracle::oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, 32, 32, 0.2);
    let u1_raw = crate::hy41_gguf_oracle::oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, 32, 32, 0.2);
    let d1_raw = crate::hy41_gguf_oracle::oracle_make_random_kquant_blocks(&mut rng, GgmlType::Q8_0, 32, 32, 0.2);
    let g0_r4 = repack_kquant_to_r4_vec(GgmlType::Q8_0, &g0_raw, 32, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "moe g0 r4", e))?;
    let u0_r4 = repack_kquant_to_r4_vec(GgmlType::Q8_0, &u0_raw, 32, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 21, "moe u0 r4", e))?;
    let d0_r4 = repack_kquant_to_r4_vec(GgmlType::Q8_0, &d0_raw, 32, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "moe d0 r4", e))?;
    let g1_r4 = repack_kquant_to_r4_vec(GgmlType::Q8_0, &g1_raw, 32, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "moe g1 r4", e))?;
    let u1_r4 = repack_kquant_to_r4_vec(GgmlType::Q8_0, &u1_raw, 32, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 21, "moe u1 r4", e))?;
    let d1_r4 = repack_kquant_to_r4_vec(GgmlType::Q8_0, &d1_raw, 32, 32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "moe d1 r4", e))?;
    let slot_len = g0_r4.len();
    let arena_cap = 6 * (slot_len + 64) + 256;
    let mut moe_a_asc = ZoneAKQuantArena::new(arena_cap, arena_cap + 256, false, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "moe_a_asc", e))?;
    let mut moe_a_rev = ZoneAKQuantArena::new(arena_cap, arena_cap + 256, false, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "moe_a_rev", e))?;
    let sa_g0 = moe_a_asc.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sa_g0", e))?;
    let sa_u0 = moe_a_asc.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sa_u0", e))?;
    let sa_d0 = moe_a_asc.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sa_d0", e))?;
    let sa_g1 = moe_a_asc.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sa_g1", e))?;
    let sa_u1 = moe_a_asc.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sa_u1", e))?;
    let sa_d1 = moe_a_asc.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sa_d1", e))?;
    moe_a_asc.slot_bytes_mut(sa_g0).copy_from_slice(&g0_r4);
    moe_a_asc.slot_bytes_mut(sa_u0).copy_from_slice(&u0_r4);
    moe_a_asc.slot_bytes_mut(sa_d0).copy_from_slice(&d0_r4);
    moe_a_asc.slot_bytes_mut(sa_g1).copy_from_slice(&g1_r4);
    moe_a_asc.slot_bytes_mut(sa_u1).copy_from_slice(&u1_r4);
    moe_a_asc.slot_bytes_mut(sa_d1).copy_from_slice(&d1_r4);
    let sr_g1 = moe_a_rev.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sr_g1", e))?;
    let sr_u1 = moe_a_rev.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sr_u1", e))?;
    let sr_d1 = moe_a_rev.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sr_d1", e))?;
    let sr_g0 = moe_a_rev.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sr_g0", e))?;
    let sr_u0 = moe_a_rev.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sr_u0", e))?;
    let sr_d0 = moe_a_rev.alloc_slot(slot_len).map_err(|e| SimFailure::new(SUITE, scenario, seed, 22, "sr_d0", e))?;
    moe_a_rev.slot_bytes_mut(sr_g1).copy_from_slice(&g1_r4);
    moe_a_rev.slot_bytes_mut(sr_u1).copy_from_slice(&u1_r4);
    moe_a_rev.slot_bytes_mut(sr_d1).copy_from_slice(&d1_r4);
    moe_a_rev.slot_bytes_mut(sr_g0).copy_from_slice(&g0_r4);
    moe_a_rev.slot_bytes_mut(sr_u0).copy_from_slice(&u0_r4);
    moe_a_rev.slot_bytes_mut(sr_d0).copy_from_slice(&d0_r4);
    let ev_asc = [
        Some(KQuantExpertR4View {
            gate_ty: GgmlType::Q8_0,
            gate_r4: moe_a_asc.slot_bytes(sa_g0),
            up_ty: GgmlType::Q8_0,
            up_r4: moe_a_asc.slot_bytes(sa_u0),
            down_ty: GgmlType::Q8_0,
            down_r4: moe_a_asc.slot_bytes(sa_d0),
        }),
        Some(KQuantExpertR4View {
            gate_ty: GgmlType::Q8_0,
            gate_r4: moe_a_asc.slot_bytes(sa_g1),
            up_ty: GgmlType::Q8_0,
            up_r4: moe_a_asc.slot_bytes(sa_u1),
            down_ty: GgmlType::Q8_0,
            down_r4: moe_a_asc.slot_bytes(sa_d1),
        }),
    ];
    let ev_rev = [
        Some(KQuantExpertR4View {
            gate_ty: GgmlType::Q8_0,
            gate_r4: moe_a_rev.slot_bytes(sr_g0),
            up_ty: GgmlType::Q8_0,
            up_r4: moe_a_rev.slot_bytes(sr_u0),
            down_ty: GgmlType::Q8_0,
            down_r4: moe_a_rev.slot_bytes(sr_d0),
        }),
        Some(KQuantExpertR4View {
            gate_ty: GgmlType::Q8_0,
            gate_r4: moe_a_rev.slot_bytes(sr_g1),
            up_ty: GgmlType::Q8_0,
            up_r4: moe_a_rev.slot_bytes(sr_u1),
            down_ty: GgmlType::Q8_0,
            down_r4: moe_a_rev.slot_bytes(sr_d1),
        }),
    ];
    let mut z_out = vec![0.0f32; 32];
    let mut z_out_rev = vec![0.0f32; 32];
    eval_kquant_moe_batch_r4(
        None,
        &ev_asc,
        32,
        32,
        2,
        1,
        &x_f32[..32],
        &[1, 0],
        &[2.5, 1.498],
        Some(HY4_ROUTED_SWIGLU_LIMIT),
        &mut z_out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 23, "eval_kquant_moe_batch_r4 asc", e))?;
    eval_kquant_moe_batch_r4(
        None,
        &ev_rev,
        32,
        32,
        2,
        1,
        &x_f32[..32],
        &[1, 0],
        &[2.5, 1.498],
        Some(HY4_ROUTED_SWIGLU_LIMIT),
        &mut z_out_rev,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 23, "eval_kquant_moe_batch_r4 rev", e))?;
    let moe_addr_parity = if cfg!(miri) {
        z_out
            .iter()
            .zip(z_out_rev.iter())
            .all(|(a, b)| (a - b).abs() <= 1e-5 * b.abs().max(1.0))
    } else {
        z_out
            .iter()
            .zip(z_out_rev.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    };

    let mut sw_c = [15.0f32, -12.0, 2.0, 0.0];
    let mut sw_u = sw_c;
    let sw_up = [20.0f32, -15.0, 3.0, 1.0];
    swiglu_limit_inplace(&mut sw_c, &sw_up, HY4_ROUTED_SWIGLU_LIMIT);
    swiglu_unclamped_inplace(&mut sw_u, &sw_up);
    let arena_plan_ok = plan_kquant_hugetlb_1g_bytes(KQ_HUGE_PAGE_1GIB, DEFAULT_ZONE_A_CAP_BYTES, true)
        == Some(KQ_HUGE_PAGE_1GIB)
        && plan_kquant_hugetlb_1g_bytes(KQ_HUGE_PAGE_1GIB, DEFAULT_ZONE_A_CAP_BYTES, false).is_none();
    let sw_ok = sw_c[0] <= 100.0 + 1e-4
        && sw_u[0] > 250.0
        && z_out.iter().all(|v| v.is_finite())
        && moe_addr_parity;

    let mut kv_pool = PagedKvPool::new(vec![false, true, true, false], 512, KvDtype::Fp16, 256, 2);
    let vram_w512 = kv_pool.total_vram_bytes();
    kv_pool.set_swa_ring_cap(768);
    kv_pool.set_require_swa_snapshots(true);
    let cold_t: Vec<i32> = (0..1408).map(|i| i + 500).collect();
    let mut warm_t: Vec<i32> = cold_t[..1344].to_vec();
    warm_t.extend((0..32).map(|j| 80_000 + j));
    let (mut s_cold, _) = kv_pool
        .allocate_seq(&cold_t[..1376])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 24, "miri swa cold alloc", e))?;
    let _ = kv_pool
        .reserve_positions(&mut s_cold, 1408)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 24, "miri swa cold reserve", e))?;
    let miss_m = kv_pool.missing_swa_blocks_in_window(&s_cold, &cold_t);
    let snaps_m: Vec<(usize, Arc<Vec<u8>>)> = miss_m
        .iter()
        .map(|&b| (b, Arc::new(vec![b as u8; 8])))
        .collect();
    kv_pool.commit_prefix(&s_cold, &cold_t, &snaps_m);
    kv_pool.free_seq(s_cold);
    let (s_warm, swa_m) = kv_pool
        .allocate_seq(&warm_t)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 24, "miri swa warm alloc", e))?;
    let swa_cap_ok = kv_pool.swa_ring_cap() == 768
        && kv_pool.total_vram_bytes() > vram_w512
        && miss_m == (40..88).collect::<Vec<usize>>()
        && s_warm.cached_tokens == 1344
        && swa_m.len() == 32
        && kv_pool.check_invariants().is_ok();
    fold_digest(&mut digest, s_warm.cached_tokens as u64);
    kv_pool.free_seq(s_warm);

    let scfg = crate::hy41_gguf_oracle::SynthHy41Cfg::mini_miri(43, true, "6124c78e");
    let (mbytes, ebytes, _) = crate::hy41_gguf_oracle::build_synth_hy41_gguf_bytes(seed ^ 0xA11_51A0, &scfg);
    let mmem = GgufMemoryModel::from_bytes(mbytes.clone())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 25, "Hy4Gguf mem", e.to_string()))?;
    let hcfg = Hy4GgufConfig::from_source(&mmem)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "Hy4GgufConfig::from_source", e))?;
    let htmap = Hy4GgufTensorMap::from_source(&mmem, &hcfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 27, "Hy4GgufTensorMap::from_source", e))?;
    let rcfg = Hy4GgufRuntimeConfig::parse_from(|k| match k {
        "TI_HY4_HIST1024" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "Hy4GgufRuntimeConfig", e))?;
    let eng_miri = GgufEngramReader::from_gguf_bytes(ebytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "miri engram reader", e))?;
    let mut cpu_rt = Hy4GgufCpuRuntime::from_gguf_bytes(mbytes, Some(eng_miri))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "Hy4GgufCpuRuntime::from_gguf_bytes", e))?;
    let miri_toks: &[i32] = if cfg!(miri) { &[4] } else { &[4, 7] };
    let miri_k_req = if cfg!(miri) { 1usize } else { 2usize };
    let mut cpu_st = cpu_rt.new_state();
    let cp_miri = cpu_st.checkpoint();
    let cpu_out1 = cpu_rt
        .forward_chunk_with_adapters(&mut cpu_st, miri_toks, &Hy4GgufCpuAdapters::default())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "Hy4GgufCpuRuntime::forward_chunk", e))?;
    cpu_st.rollback_to(cp_miri);
    let cpu_out2 = cpu_rt
        .forward_chunk(&mut cpu_st, miri_toks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "Hy4GgufCpuRuntime::forward_chunk rb", e))?;
    let (rt_ids, rt_w) = route_topk_hy4_gguf(
        &[-30.0f32, -32.0, -40.0, -42.0],
        &[0.0f32; 4],
        None,
        1,
        4,
        2,
        3.998,
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 28, "route_topk_hy4_gguf", e))?;

    let dcfg = crate::hy41_gguf_oracle::SynthDfly21Cfg::mini_miri();
    let (dg_bytes, _) = crate::hy41_gguf_oracle::build_synth_dfly21_gguf_bytes(seed ^ 0xDF1, &dcfg, false);
    let (dst_bytes, _) = crate::hy41_gguf_oracle::build_synth_dfly21_safetensors_bytes(
        seed ^ 0xDF2,
        dcfg.n_layers,
        dcfg.hid,
        dcfg.q_lora,
        dcfg.kv_lora,
        dcfg.n_head,
        dcfg.qk_nope,
        dcfg.qk_rope,
        dcfg.v_head,
        dcfg.ff,
        dcfg.lc_rank,
        dcfg.lc_inter,
        dcfg.lc_slots,
        dcfg.vocab,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 29, "synth dfly21 st", e))?;
    let dw_gguf = DFly21Weights::from_gguf_bytes(dg_bytes, DFly21QuantMode::Auto, &hcfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "DFly21Weights::from_gguf_bytes", e))?;
    let dw_st = DFly21Weights::from_safetensors_bytes(&dst_bytes, DFly21QuantMode::Auto, &hcfg)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "DFly21Weights::from_safetensors_bytes", e))?;
    let d_kv_row = dcfg.kv_lora + dcfg.qk_rope;
    let d_tkv = vec![0.1f32; 2 * d_kv_row];
    let d_emb: Vec<f32> = (0..(dcfg.vocab * dcfg.hid)).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let d_lm: Vec<f32> = (0..(dcfg.vocab * dcfg.hid)).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect();
    let d_th = vec![0.2f32; dcfg.hid];
    let d_views = [DFly21TargetKvLayerView {
        kv_cache: &d_tkv,
        kv_row_stride: d_kv_row,
        sparse_keys: None,
    }];
    let d_out_g = dfly21_draft_block_cpu(
        &dw_gguf,
        5,
        &d_th,
        2,
        miri_k_req,
        &d_views,
        |tok, dst| {
            let idx = if tok == DFLY21_DEFAULT_MASK_TOKEN_ID { 9 } else { tok as usize };
            dst.copy_from_slice(&d_emb[idx * dcfg.hid..(idx + 1) * dcfg.hid]);
            Ok(())
        },
        |hr, m, out_l| {
            for mi in 0..m {
                for v in 0..dcfg.vocab {
                    let mut a = 0.0f32;
                    for c in 0..dcfg.hid {
                        a += d_lm[v * dcfg.hid + c] * hr[mi * dcfg.hid + c];
                    }
                    out_l[mi * dcfg.vocab + v] = a;
                }
            }
            Ok(())
        },
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 32, "dfly21_draft_block_cpu gguf", e))?;
    let d_out_s = dfly21_draft_block_cpu(
        &dw_st,
        5,
        &d_th,
        2,
        miri_k_req,
        &d_views,
        |tok, dst| {
            let idx = if tok == DFLY21_DEFAULT_MASK_TOKEN_ID { 9 } else { tok as usize };
            dst.copy_from_slice(&d_emb[idx * dcfg.hid..(idx + 1) * dcfg.hid]);
            Ok(())
        },
        |hr, m, out_l| {
            for mi in 0..m {
                for v in 0..dcfg.vocab {
                    let mut a = 0.0f32;
                    for c in 0..dcfg.hid {
                        a += d_lm[v * dcfg.hid + c] * hr[mi * dcfg.hid + c];
                    }
                    out_l[mi * dcfg.vocab + v] = a;
                }
            }
            Ok(())
        },
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 33, "dfly21_draft_block_cpu st", e))?;

    cpu_rt.set_dfly21(Some(dw_gguf.clone()));
    let cpu_draft = cpu_rt
        .draft_block_dfly21(&cpu_st, 7, miri_k_req)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 33, "cpu_rt.draft_block_dfly21", e))?;

    let hy4g_wire_ok = hy4g_validate_smem_caps().is_ok()
        && Hy4gCompactTopK64Wire::default().count == 0
        && Hy4gHist1024Wire::default().is_overflow()
        && hcfg.n_layers == 2
        && htmap.layers.len() == 2
        && rcfg.hist1024_sampling
        && rcfg.drafter_fits(&[8, 8])
        && !rcfg.drafter_fits(&[7, 8])
        && dw_gguf.estimated_vram_bytes() > 0
        && dw_st.estimated_vram_bytes() > 0
        && d_out_g.draft_tokens.len() == miri_k_req
        && d_out_s.draft_tokens.len() == miri_k_req
        && d_out_g.confs.iter().all(|v| v.is_finite())
        && d_out_s.confs.iter().all(|v| v.is_finite())
        && cpu_out1.logits.len() == miri_toks.len() * scfg.vocab
        && cpu_out2.logits.iter().all(|v| v.is_finite())
        && cpu_draft.draft_tokens.len() == miri_k_req
        && rt_ids == vec![0, 1]
        && rt_w.iter().all(|v| v.is_finite());
    fold_digest(&mut digest, dw_gguf.estimated_vram_bytes() as u64);
    fold_digest(&mut digest, dw_st.estimated_vram_bytes() as u64);

    check_invariant(
        SUITE,
        scenario,
        seed,
        34,
        f8_ok
            && engram_ok
            && kq_ok
            && sw_ok
            && swa_cap_ok
            && arena_plan_ok
            && out_q8.iter().all(|v| v.is_finite())
            && hy4g_wire_ok,
        "Miri Wave A11/A11.2 F8_E4M3 LUT, GgufEngramReader (incl. BF16), Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS R4 repack/matmul/address-sorted MoE, swa_ring_cap=768 Radix hit, swiglu_limit=10, ZoneAKQuantArena, Hy4GgufConfig, and DFly2.1 dual loader are UB-free",
        || format!("f8={f8_ok} engram={engram_ok} kq={kq_ok} sw={sw_ok} swa_cap={swa_cap_ok} plan={arena_plan_ok} hy4g={hy4g_wire_ok}"),
    )?;
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_wave_a12_ptxgen_and_col_wdown(seed: u64) -> Result<(u64, u64), SimFailure> {
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let (c_ptx, d_ptx) = crate::ptxgen_oracle::run_miri_wave_a12_ptxgen(seed)?;
    let (c_col, d_col) = crate::nemochonk_oracle::run_miri_nemochonk_col_wdown(seed)?;
    fold_digest(&mut digest, d_ptx);
    fold_digest(&mut digest, d_col);
    Ok((c_ptx + c_col, digest))
}

pub fn run_miri_wave_a13a_cassette_and_draft_head(seed: u64) -> Result<(u64, u64), SimFailure> {
    crate::wave_a13a_oracle::run_miri_wave_a13a(seed)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(8) };
    let mut first_digest: Option<(u64, u64)> = None;

    for &seed in cfg.seeds.iter().take(max_seeds) {
        let (c1, d1) = run_miri_ti_cpu_q8_and_gemm(seed)?;
        let (c2, d2) = run_miri_r4_repack_and_matmul(seed)?;
        let (c3, d3) = run_miri_worker_pool_and_zstd(seed)?;
        let (c4, d4) = run_miri_nemochonk_mxfp4_r4_and_col_wdown(seed)?;
        let (c5, d5) = run_miri_muse_quants(seed)?;
        let (c6, d6) = run_miri_lora_and_radix(seed)?;
        let (c7, d7) = run_miri_inkling2_q2_0(seed)?;
        let (c8, d8) = run_miri_nemochonk_wave_a4(seed)?;
        let (c9, d9) = run_miri_wave_a9_nemosand_and_steer(seed)?;
        let (c10, d10) = run_miri_wave_a10_mailbox_and_hist(seed)?;
        let (c11, d11) = run_miri_wave_a11_hy41_gguf(seed)?;
        let (c12, d12) = run_miri_wave_a12_ptxgen_and_col_wdown(seed)?;
        let (c13, d13) = run_miri_wave_a13a_cassette_and_draft_head(seed)?;
        let mut combined = 0u64;
        fold_digest(&mut combined, d1);
        fold_digest(&mut combined, d2);
        fold_digest(&mut combined, d3);
        fold_digest(&mut combined, d4);
        fold_digest(&mut combined, d5);
        fold_digest(&mut combined, d6);
        fold_digest(&mut combined, d7);
        fold_digest(&mut combined, d8);
        fold_digest(&mut combined, d9);
        fold_digest(&mut combined, d10);
        fold_digest(&mut combined, d11);
        fold_digest(&mut combined, d12);
        fold_digest(&mut combined, d13);
        if first_digest.is_none() {
            first_digest = Some((seed, combined));
        }
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 + c10 + c11 + c12 + c13;
    }

    if let Some((seed0, exp_digest)) = first_digest {
        let (_, r1) = run_miri_ti_cpu_q8_and_gemm(seed0)?;
        let (_, r2) = run_miri_r4_repack_and_matmul(seed0)?;
        let (_, r3) = run_miri_worker_pool_and_zstd(seed0)?;
        let (_, r4) = run_miri_nemochonk_mxfp4_r4_and_col_wdown(seed0)?;
        let (_, r5) = run_miri_muse_quants(seed0)?;
        let (_, r6) = run_miri_lora_and_radix(seed0)?;
        let (_, r7) = run_miri_inkling2_q2_0(seed0)?;
        let (_, r8) = run_miri_nemochonk_wave_a4(seed0)?;
        let (_, r9) = run_miri_wave_a9_nemosand_and_steer(seed0)?;
        let (_, r10) = run_miri_wave_a10_mailbox_and_hist(seed0)?;
        let (_, r11) = run_miri_wave_a11_hy41_gguf(seed0)?;
        let (_, r12) = run_miri_wave_a12_ptxgen_and_col_wdown(seed0)?;
        let (_, r13) = run_miri_wave_a13a_cassette_and_draft_head(seed0)?;
        let mut replay = 0u64;
        fold_digest(&mut replay, r1);
        fold_digest(&mut replay, r2);
        fold_digest(&mut replay, r3);
        fold_digest(&mut replay, r4);
        fold_digest(&mut replay, r5);
        fold_digest(&mut replay, r6);
        fold_digest(&mut replay, r7);
        fold_digest(&mut replay, r8);
        fold_digest(&mut replay, r9);
        fold_digest(&mut replay, r10);
        fold_digest(&mut replay, r11);
        fold_digest(&mut replay, r12);
        fold_digest(&mut replay, r13);
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay == exp_digest,
            "miri_unsafe deterministic replay digest matches bit-exact",
            || format!("replay=0x{replay:016x} exp=0x{exp_digest:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
