mod config;
mod cpu_moe;
mod q2k_kernels;
mod r4_cache;
mod runner;
mod scheduler;
mod weights;

pub use config::{
    dspark_profile_enabled, dspark_prune_vocab_from_env, dspark_vram_reserve_bytes_from_env,
    estimate_dspark_vram_reserve_mib, estimate_dspark_vram_reserve_mib_with_flags,
    plan_dspark_prefill_chunks, Dspark1017Config, DsparkGgufManifest, DsparkLayerTensorManifest,
    DsparkRuntimeFlags, DsparkTensorSpec, DSPARK_BLOCK_SIZE, DSPARK_CAPTURE_MAX_M,
    DSPARK_CONF_PROJ_DIM, DSPARK_HIDDEN, DSPARK_HISTORY_RING_SLOTS,
    DSPARK_HYBRID_TARGET_R4_MAX_MIB, DSPARK_KV_RING_BYTES, DSPARK_LOGIT_COMPACT_CAP,
    DSPARK_MAIN_HIDDEN_DIM, DSPARK_MARKOV_RANK, DSPARK_NOISE_TOKEN_ID, DSPARK_NUM_LAYERS,
    DSPARK_PRUNED_VOCAB_SIZE, DSPARK_SLIDING_WINDOW, DSPARK_TARGET_LAYERS, DSPARK_VOCAB_SIZE,
};
pub use cpu_moe::{eval_dspark_q2_k_layer_raw_and_r4, eval_routed_expert_dspark_mt};
pub use q2k_kernels::{
    dequantize_row_q2_k, dot_q2_k_q8_k_mt, dot_q2_k_q8_k_mt_scalar, matmul_q2_k_r4_packed_safe,
    matmul_q2_k_r4_packed_slice, matmul_q2_k_r4_scalar, matmul_q2_k_r4_scalar_safe,
    q2_k_r4_matrix_bytes, repack_q2_k_r4_range, repack_q2_k_r4_safe, BlockQ2KR4, BLOCK_Q2_K_BYTES,
};
pub(crate) use r4_cache::{spawn_dspark_r4_preload, DsparkPreloadBundle, DsparkPreloadHandle};
pub use runner::{
    sample_compact_draft_candidates, Dspark1017Runner, DsparkBlockOutput, DsparkDraftToken,
    DsparkProfileAccum, DsparkRunnerStats,
};
pub use scheduler::{
    allow_dsv41_suffix_for_step, argmax_f32_fast, greedy_radix_tail_split,
    is_greedy_dsv41_sampling, CascadeDecision, DsparkConfidenceScheduler, HybridDraftCascade,
    LiveVerifyCostTracker, PrunedDraftVocab, TargetEntropyGate,
};
pub use weights::{
    build_dspark_block_inputs, decode_markov_row_f32, eval_confidence_head, f16_to_f32, f32_to_f16,
    plan_dspark_kv_injection, pool_mhc_mean, repack_bf16_to_f16_into,
    repack_q8_0_grouped_to_soa_into, repack_q8_0_to_f16_into, repack_q8_0_to_soa_into,
    Dspark1017Model, DsparkDevTensor, DsparkDeviceLayer,
};
