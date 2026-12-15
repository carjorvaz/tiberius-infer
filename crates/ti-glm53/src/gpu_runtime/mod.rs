pub mod arena;
pub mod gpu_weights;
pub mod imc_sched;
pub mod prefill;
pub mod spec_mtp;
pub mod trunk;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use ti_cpu::worker_pool::{pin_to_core, PinnedWorkerPool};
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::CudaGraphExec;
use ti_format::gguf::GgufModel;
use ti_format::safetensors::{SafetensorsDtype, SafetensorsModel};
use ti_kv::{SeqKvState, KV_BLOCK_SIZE};
use ti_moe::dax_throttle::{DaxStepDecision, DaxThermalThrottle, DaxThrottleMode};
use ti_moe::profile::save_expert_profile;
use ti_moe::suffix::SuffixDraftConfig;
use ti_sched::{compute_target_probs, DraftCandidate, RunnerStepMetrics, SamplingParams};

use crate::config::{
    Glm53Config, Glm53KvQuant, Glm53RuntimeConfig, Glm53Track, GLM53_DEFAULT_CUDA_OVERHEAD_MIB,
    GLM53_VRAM_HARD_CAP_MIB, GLM53_ZONE_A_CAP_MIB,
};
use crate::exl3_cpu::{
    apply_lowrank_residual_bf16_into, apply_signs_bytes_fwht128_into, apply_suh_fwht128,
    eval_matrix_view_cpu_into, exl3_cpu_isa_label, exl3_fused_gate_up_silu_from_xrot_swizzled,
    exl3_fused_gate_up_silu_swizzled_into, exl3_trellis_matvec_swizzled_into,
    exl3_unit128_apply_down_epilogue_weighted_into, exl3_unit128_down_proj_bytes_into,
    exl3_unit128_expert_batch_unit_range_raw_z_into, exl3_unit128_expert_prefill_into,
    exl3_unit128_fused_gate_up_silu_mixed_into, repack_unit128_to_row_major_tiles,
    Exlr8PrefetchHint, Exlr8UnitSlice, Unit128BatchScratch, Unit128PrefillScratch,
    EXL3_PREFILL_DEFAULT_PANEL, EXL3_UNIT128_MAX_BATCH,
};
use crate::exl3_loader::{
    DenseTensorSpec, Exl3KvBProj, Exl3LayerMlpTensors, Exl3LayerTensors, Exl3ModelMap,
    Exl3QuantizationConfig, Exlr8Manifest, Exlr8PlacementTier, Exlr8QhealOverlay,
    Exlr8V4DenseLayerMap, Exlr8V4OpenedRelease, Exlr8V4ReleaseLayout, Glm53MatrixSpec,
    Glm53MatrixView, TrellisCodebook, EXLR8_PROJ_DOWN, EXLR8_PROJ_GATE, EXLR8_PROJ_UP,
};
use crate::exl3_math::{
    decode_fp8_e4m3_block128_row_scalar, decode_mxfp8_row_scalar, decode_safetensors_vec_f32,
    EXL3_HADAMARD_DIM,
};
use crate::mla_dsa::LayerIndexerCache;
use crate::moe::route_sigmoid_bias;
use crate::quants::{apply_rope_interleaved_heads_f32, layernorm_f32, rmsnorm_f32, silu_f32};
use crate::runtime::{Glm53CpuModel, Glm53CpuState, Glm53CpuStateSnapshot};
use crate::vcache::load_glm53_expert_profile;

pub use arena::{
    build_glm53_gpu_scratch_layout, parse_optane_temp_millic, read_optane_telemetry, DecodeScratch,
    ExpertWorkerScratch, HostEmbeddingTable, OptaneTelemetrySnapshot, ZoneAExpertView,
    ZoneASlotMeta, ZoneASwizzledArena, ZoneAUnit128ExpertRef, PHASE_DECODE, PHASE_MOE_RECON,
    PHASE_PREFILL, ZONE_A_DEFAULT_MAX_BYTES, ZONE_A_DEFAULT_MAX_MIB,
    ZONE_A_MAX_UNIT128_PER_EXPERT,
};
pub use gpu_weights::{
    pinned_as_f32_mut, pinned_as_f32_slice, pinned_as_i32_mut, pinned_as_i32_slice,
    Glm53GpuKvCache, Glm53GpuWorkspace, Glm53PrefillBatchBuffers, Glm53VramExpertPool,
    GpuDenseTrunk, GpuExpertWeights, GpuIndexerWeights, GpuKvBProj, GpuLayerMlp, GpuLayerWeights,
    GpuMatrix, GpuMlaAttnWeights, GpuMtpWeights,
};
pub use imc_sched::{
    ImcDispatchPlan, ImcScheduleConfig, ImcScheduler, PrefetchCmd, PrefetchSlotState,
    ProMoEPrefetcher, IMC_BURST_PMEM0_THREADS, IMC_BURST_POOL_THREADS, IMC_CONCURRENT_DDR_THREADS,
    IMC_CONCURRENT_PMEM0_THREADS, IMC_CONCURRENT_POOL_THREADS, IMC_DEFAULT_TOTAL_WORKERS,
    PROMOE_MAX_PREFETCH_SLOTS, TIBERIUS_5DIMM_OPTANE_MB_S, TIBERIUS_CONCURRENT_DDR4_MB_S,
    TIBERIUS_CONCURRENT_ETA_X1000, TIBERIUS_CONCURRENT_OPTANE_MB_S, TIBERIUS_CONTENDED_ETA_X1000,
    TIBERIUS_SOLO_DDR4_MB_S, TIBERIUS_SOLO_PMEM0_MB_S, TIBERIUS_SOLO_POOL_MB_S,
};
pub use prefill::{
    group_routed_tokens_by_expert, plan_prefill_chunks, BatchedExpertRouting, Glm53PrefillPipeline,
    PrefillChunkPlan, GLM53_DEFAULT_ATTN_SUB_CHUNK, GLM53_DEFAULT_PREFILL_CHUNK,
};
pub use spec_mtp::{
    Glm53DraftSource, Glm53KvRollbackSnapshot, Glm53SpecConfig, Glm53SpecDecision,
    Glm53SpecGovernor, SpecVerifyPhase, GLM53_744B_MTP_DRAFT_PRIOR_MS, GLM53_744B_T1_PRIOR_MS,
    GLM53_744B_VERIFY_PRIOR_RATIOS, GLM53_GREEDY_MTP_K2_MIN_CONF, GLM53_MAX_MTP_K,
    GLM53_MAX_SUFFIX_K,
};
pub use trunk::{Glm53CudaKernels, Glm53GraphKey, Glm53KvPool};

const DEFAULT_GRAPH_CACHE_CAP: usize = 16;
const DEFAULT_H2D_STAGE_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_PROMOE_SLOTS: usize = 4;
const DEFAULT_PREFILL_STAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_ROUTED_PER_TOKEN: usize = 16;
const UNIT_SPLIT_MAX_TOKENS: usize = 8;

pub const GLM53_PMEM0_MISS_PENALTY_X100: u64 = 295;
pub const GLM53_POOL_MISS_PENALTY_X100: u64 = 100;
pub const GLM53_MTP_MISS_PENALTY_X100: u64 = 150;
pub const GLM53_LAPLACE_MIN_MEAN_HEAT: u64 = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertPlacementCandidate {
    pub layer: usize,
    pub expert_id: usize,
    pub storage_tier: Exlr8PlacementTier,
    pub manifest_tier: Exlr8PlacementTier,
    pub bytes: usize,
    pub heat: u64,
    pub is_mtp: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisjointPlacementPlan {
    pub vram_experts: Vec<(usize, usize)>,
    pub zone_a_experts: Vec<(usize, usize)>,
    pub vram_bytes: usize,
    pub zone_a_bytes: usize,
    pub pmem0_total: usize,
    pub pmem0_absorbed: usize,
}

#[inline]
pub fn effective_vram_alloc_cap_bytes(vram_cap_mib: usize) -> usize {
    vram_cap_mib
        .min(GLM53_VRAM_HARD_CAP_MIB)
        .saturating_sub(GLM53_DEFAULT_CUDA_OVERHEAD_MIB)
        .saturating_mul(1024 * 1024)
}

#[inline]
fn candidate_strict_tier_rank(c: &ExpertPlacementCandidate) -> u8 {
    if !c.is_mtp && c.storage_tier == Exlr8PlacementTier::OptanePmem0 {
        0
    } else if c.is_mtp {
        1
    } else {
        2
    }
}

pub fn rank_experts_for_placement(
    candidates: &[ExpertPlacementCandidate],
    vram_budget_bytes: usize,
    zone_a_budget_bytes: usize,
) -> DisjointPlacementPlan {
    rank_experts_for_placement_with_waterfill(
        candidates,
        vram_budget_bytes,
        zone_a_budget_bytes,
        false,
    )
}

pub fn rank_experts_for_placement_with_waterfill(
    candidates: &[ExpertPlacementCandidate],
    vram_budget_bytes: usize,
    zone_a_budget_bytes: usize,
    allow_waterfill: bool,
) -> DisjointPlacementPlan {
    let mut routed_heat_sum = 0u128;
    let mut routed_count = 0u64;
    for c in candidates {
        if !c.is_mtp && c.bytes > 0 {
            routed_heat_sum = routed_heat_sum.saturating_add(c.heat as u128);
            routed_count = routed_count.saturating_add(1);
        }
    }
    let mean_heat = if routed_count > 0 {
        (routed_heat_sum / (routed_count as u128)).min(u64::MAX as u128) as u64
    } else {
        0
    };
    let laplace_prior = GLM53_LAPLACE_MIN_MEAN_HEAT.saturating_sub(mean_heat);

    const WATERFILL_MIN_LAYER_HITS: u64 = 1_000;
    const WATERFILL_MAX_COLD_PER_LAYER: usize = 38;
    const WATERFILL_MAX_HIT_SHARE_BPS: u64 = 1_000;
    let mut waterfill_demoted: BTreeSet<(usize, usize)> = BTreeSet::new();
    if allow_waterfill {
        let mut pmem0_layer_hits: BTreeMap<usize, u64> = BTreeMap::new();
        for c in candidates {
            if !c.is_mtp && c.bytes > 0 && c.storage_tier == Exlr8PlacementTier::OptanePmem0 {
                let e = pmem0_layer_hits.entry(c.layer).or_insert(0);
                *e = e.saturating_add(c.heat);
            }
        }
        for (&layer, &layer_hits) in &pmem0_layer_hits {
            if layer_hits < WATERFILL_MIN_LAYER_HITS {
                continue;
            }
            let mut layer_cands: Vec<(u64, usize)> = candidates
                .iter()
                .filter(|c| {
                    !c.is_mtp
                        && c.bytes > 0
                        && c.layer == layer
                        && c.storage_tier == Exlr8PlacementTier::OptanePmem0
                        && !matches!(
                            c.manifest_tier,
                            Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA
                        )
                })
                .map(|c| (c.heat, c.expert_id))
                .collect();
            layer_cands.sort_unstable();
            let max_share_hits = ((layer_hits as u128) * (WATERFILL_MAX_HIT_SHARE_BPS as u128)
                / 10_000u128) as u64;
            let mut cum_heat = 0u64;
            for (heat, eid) in layer_cands.into_iter().take(WATERFILL_MAX_COLD_PER_LAYER) {
                if cum_heat.saturating_add(heat) > max_share_hits {
                    break;
                }
                cum_heat = cum_heat.saturating_add(heat);
                waterfill_demoted.insert((layer, eid));
            }
        }
    }

    let mut ordered: Vec<ExpertPlacementCandidate> = candidates.to_vec();
    ordered.sort_by(|a, b| {
        let ta = if waterfill_demoted.contains(&(a.layer, a.expert_id)) {
            2u8
        } else {
            candidate_strict_tier_rank(a)
        };
        let tb = if waterfill_demoted.contains(&(b.layer, b.expert_id)) {
            2u8
        } else {
            candidate_strict_tier_rank(b)
        };
        let ha = a.heat.saturating_add(laplace_prior);
        let hb = b.heat.saturating_add(laplace_prior);
        ta.cmp(&tb)
            .then_with(|| hb.cmp(&ha))
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });

    let mut vram_experts = Vec::new();
    let mut vram_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut vram_bytes = 0usize;

    if vram_budget_bytes > 0 {
        for pass in 0..2 {
            for c in &ordered {
                if c.is_mtp || c.bytes == 0 {
                    continue;
                }
                let is_pin = c.manifest_tier == Exlr8PlacementTier::Vram;
                if (pass == 0 && !is_pin) || (pass == 1 && is_pin) {
                    continue;
                }
                let key = (c.layer, c.expert_id);
                if vram_set.contains(&key) {
                    continue;
                }
                if vram_bytes.saturating_add(c.bytes) <= vram_budget_bytes {
                    vram_bytes = vram_bytes.saturating_add(c.bytes);
                    vram_set.insert(key);
                    vram_experts.push(key);
                }
            }
        }
    }

    let mut zone_a_experts = Vec::new();
    let mut zone_a_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut zone_a_bytes = 0usize;

    if zone_a_budget_bytes > 0 {
        for pass in 0..2 {
            for c in &ordered {
                if c.bytes == 0 {
                    continue;
                }
                let is_pin = c.manifest_tier == Exlr8PlacementTier::ZoneA;
                if (pass == 0 && !is_pin) || (pass == 1 && is_pin) {
                    continue;
                }
                let key = (c.layer, c.expert_id);
                if vram_set.contains(&key) || zone_a_set.contains(&key) {
                    continue;
                }
                if zone_a_bytes.saturating_add(c.bytes) <= zone_a_budget_bytes {
                    zone_a_bytes = zone_a_bytes.saturating_add(c.bytes);
                    zone_a_set.insert(key);
                    zone_a_experts.push(key);
                }
            }
        }
    }

    let mut pmem0_total = 0usize;
    let mut pmem0_absorbed = 0usize;
    for c in candidates {
        if !c.is_mtp && c.storage_tier == Exlr8PlacementTier::OptanePmem0 {
            pmem0_total = pmem0_total.saturating_add(1);
            let key = (c.layer, c.expert_id);
            if vram_set.contains(&key) || zone_a_set.contains(&key) {
                pmem0_absorbed = pmem0_absorbed.saturating_add(1);
            }
        }
    }

    DisjointPlacementPlan {
        vram_experts,
        zone_a_experts,
        vram_bytes,
        zone_a_bytes,
        pmem0_total,
        pmem0_absorbed,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Glm53ModelSource {
    Exlr8 {
        manifest_path: PathBuf,
        model_dir: PathBuf,
        extra_shard_dirs: Vec<PathBuf>,
    },
    Exl3 {
        model_dir: PathBuf,
        extra_shard_dirs: Vec<PathBuf>,
    },
    Gguf {
        path: PathBuf,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Glm53GpuConfig {
    pub source: Glm53ModelSource,
    pub runtime: Glm53RuntimeConfig,
    pub imc: ImcScheduleConfig,
    pub spec: Glm53SpecConfig,
    pub prefill_chunk_tokens: usize,
    pub attn_sub_chunk_tokens: usize,
    pub vram_vcache_bytes: usize,
    pub zone_a_arena_bytes: usize,
    pub graph_cache_capacity: usize,
    pub h2d_stage_bytes: usize,
    pub promoe_prefetch_slots: usize,
}

impl Glm53GpuConfig {
    pub fn default_for(source: Glm53ModelSource, runtime: Glm53RuntimeConfig) -> Self {
        let mut imc = ImcScheduleConfig::tiberius_calibrated();
        imc.total_workers = (runtime.n_threads.clamp(1, 128)) as u16;
        imc.burst_pool_max = runtime.pool_threads.clamp(1, imc.total_workers);
        if imc.concurrent_ddr_max > imc.total_workers {
            imc.concurrent_ddr_max = imc.total_workers;
        }
        if imc.burst_pool_max.saturating_add(imc.burst_pmem0_max) > imc.total_workers {
            imc.burst_pmem0_max = imc.total_workers.saturating_sub(imc.burst_pool_max);
        }
        imc.concurrent_pool_max = imc.concurrent_pool_max.min(imc.burst_pool_max);
        imc.concurrent_pmem0_max = imc.concurrent_pmem0_max.min(imc.burst_pmem0_max);
        let spec = Glm53SpecConfig {
            enable_suffix: runtime.enable_suffix_fallback,
            enable_mtp: runtime.enable_mtp,
            ..Glm53SpecConfig::default()
        };
        let zone_a_arena_bytes = runtime
            .zone_a_cap_mib
            .saturating_sub(4 * 1024)
            .max(64)
            .saturating_mul(1024 * 1024)
            .min(ZONE_A_DEFAULT_MAX_BYTES);
        let vram_vcache_bytes = effective_vram_alloc_cap_bytes(runtime.vram_cap_mib);
        Self {
            source,
            runtime,
            imc,
            spec,
            prefill_chunk_tokens: GLM53_DEFAULT_PREFILL_CHUNK,
            attn_sub_chunk_tokens: GLM53_DEFAULT_ATTN_SUB_CHUNK,
            vram_vcache_bytes,
            zone_a_arena_bytes,
            graph_cache_capacity: DEFAULT_GRAPH_CACHE_CAP,
            h2d_stage_bytes: DEFAULT_H2D_STAGE_BYTES,
            promoe_prefetch_slots: DEFAULT_PROMOE_SLOTS,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.runtime.validate()?;
        self.imc.validate()?;
        self.spec.validate()?;
        if self.prefill_chunk_tokens == 0 || self.attn_sub_chunk_tokens == 0 {
            return Err(
                "Glm53GpuConfig prefill_chunk_tokens and attn_sub_chunk_tokens must be > 0"
                    .to_string(),
            );
        }
        if self.promoe_prefetch_slots == 0 || self.promoe_prefetch_slots > PROMOE_MAX_PREFETCH_SLOTS
        {
            return Err(format!(
                "Glm53GpuConfig promoe_prefetch_slots {} out of range 1..={PROMOE_MAX_PREFETCH_SLOTS}",
                self.promoe_prefetch_slots
            ));
        }
        let hard_vram = GLM53_VRAM_HARD_CAP_MIB * 1024 * 1024;
        if self.vram_vcache_bytes > hard_vram {
            return Err(format!(
                "Glm53GpuConfig vram_vcache_bytes {} exceeds hard cap {hard_vram}",
                self.vram_vcache_bytes
            ));
        }
        let hard_zone_a = GLM53_ZONE_A_CAP_MIB * 1024 * 1024;
        if self.zone_a_arena_bytes > hard_zone_a {
            return Err(format!(
                "Glm53GpuConfig zone_a_arena_bytes {} exceeds Zone-A cap {hard_zone_a}",
                self.zone_a_arena_bytes
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuTrunkProfileUs {
    pub n_layers: usize,
    pub n_dense_layers: usize,
    pub n_moe_layers: usize,
    pub q_a_us: u64,
    pub q_b_us: u64,
    pub kv_a_us: u64,
    pub idx_us: u64,
    pub absorb_q_us: u64,
    pub splitk_us: u64,
    pub proj_v_us: u64,
    pub o_proj_us: u64,
    pub dense_mlp_us: u64,
    pub router_us: u64,
    pub shexp_us: u64,
    pub norm_rope_us: u64,
    pub head_us: u64,
}

impl GpuTrunkProfileUs {
    #[inline]
    pub const fn total_us(&self) -> u64 {
        self.q_a_us
            + self.q_b_us
            + self.kv_a_us
            + self.idx_us
            + self.absorb_q_us
            + self.splitk_us
            + self.proj_v_us
            + self.o_proj_us
            + self.dense_mlp_us
            + self.router_us
            + self.shexp_us
            + self.norm_rope_us
            + self.head_us
    }
}

#[derive(Clone, Debug)]
pub struct Glm53Telemetry {
    pub active_isa: &'static str,
    pub gpu_active: bool,
    pub vram_used_bytes: usize,
    pub zone_a_used_bytes: usize,
    pub zone_b_spill_bytes: usize,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub vram_hits: u64,
    pub zone_a_hits: u64,
    pub optane_pool_hits: u64,
    pub optane_pmem0_hits: u64,
    pub zone_a_bytes_read: u64,
    pub optane_bytes_read: u64,
    pub attn_router_us_total: u64,
    pub gpu_moe_us_total: u64,
    pub cpu_zone_a_us_total: u64,
    pub cpu_optane_us_total: u64,
    pub head_us_total: u64,
    pub mtp_draft_us_total: u64,
    pub last_optane_read_mb_s: u32,
    pub last_optane_temp_c: i32,
    pub dax_mode: DaxThrottleMode,
    pub spec_proposals: u64,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub spec_rollbacks: u64,
    pub promoe_hits: u64,
    pub promoe_preempts: u64,
    pub imc_concurrent_dispatches: u64,
    pub imc_burst_dispatches: u64,
    pub numa_node0_bound: bool,
}

impl Default for Glm53Telemetry {
    fn default() -> Self {
        Self {
            active_isa: exl3_cpu_isa_label(),
            gpu_active: false,
            vram_used_bytes: 0,
            zone_a_used_bytes: 0,
            zone_b_spill_bytes: 0,
            prefill_tokens: 0,
            decode_tokens: 0,
            vram_hits: 0,
            zone_a_hits: 0,
            optane_pool_hits: 0,
            optane_pmem0_hits: 0,
            zone_a_bytes_read: 0,
            optane_bytes_read: 0,
            attn_router_us_total: 0,
            gpu_moe_us_total: 0,
            cpu_zone_a_us_total: 0,
            cpu_optane_us_total: 0,
            head_us_total: 0,
            mtp_draft_us_total: 0,
            last_optane_read_mb_s: 0,
            last_optane_temp_c: 58,
            dax_mode: DaxThrottleMode::Nominal,
            spec_proposals: 0,
            spec_drafted: 0,
            spec_accepted: 0,
            spec_rollbacks: 0,
            promoe_hits: 0,
            promoe_preempts: 0,
            imc_concurrent_dispatches: 0,
            imc_burst_dispatches: 0,
            numa_node0_bound: false,
        }
    }
}

struct CachedLayerVectors {
    input_ln: Vec<f32>,
    post_ln: Vec<f32>,
    q_a_ln: Vec<f32>,
    kv_a_ln: Vec<f32>,
    idx_kn_w: Option<Vec<f32>>,
    idx_kn_b: Option<Vec<f32>>,
    router_bias: Option<Vec<f32>>,
    shared_layer_suh: Option<Vec<f32>>,
}

struct CachedMtpVectors {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_head_norm: Option<Vec<f32>>,
    layer: CachedLayerVectors,
}

struct Exl3LoadedBackend {
    st: SafetensorsModel,
    map: Exl3ModelMap,
    manifest: Option<Exlr8Manifest>,
    qheal: Option<Exlr8QhealOverlay>,
    embedding: Option<HostEmbeddingTable>,
    zone_a_arena: Option<ZoneASwizzledArena>,
    output_norm: Vec<f32>,
    layer_vecs: Vec<CachedLayerVectors>,
    mtp_vecs: Option<CachedMtpVectors>,
}

struct Exlr8V4LoadedBackend {
    rel: Exlr8V4OpenedRelease,
    embedding: Option<HostEmbeddingTable>,
    zone_a_arena: Option<ZoneASwizzledArena>,
    output_norm: Vec<f32>,
    layer_vecs: Vec<CachedLayerVectors>,
    mtp_vecs: Option<CachedMtpVectors>,
}

#[derive(Clone, Copy)]
enum CpuMoeBackendRef<'a> {
    Exl3(&'a Exl3LoadedBackend),
    Exlr8V4(&'a Exlr8V4LoadedBackend),
}

enum Glm53Backend {
    GgufCpu { model: Glm53CpuModel },
    Exl3Safetensors(Box<Exl3LoadedBackend>),
    Exlr8V4(Box<Exlr8V4LoadedBackend>),
}

struct DecodeGraphsM1 {
    dense_mega_causal: Option<CudaGraphExec>,
    pre_moe_causal: Vec<Option<CudaGraphExec>>,
    pre_idx: Vec<Option<CudaGraphExec>>,
    post_idx: Vec<Option<CudaGraphExec>>,
    shexp: Vec<Option<CudaGraphExec>>,
    head_logits: Option<CudaGraphExec>,
    head_no_logits: Option<CudaGraphExec>,
}

impl DecodeGraphsM1 {
    fn new(n_layers: usize) -> Self {
        let mut pre_moe_causal = Vec::with_capacity(n_layers);
        let mut pre_idx = Vec::with_capacity(n_layers);
        let mut post_idx = Vec::with_capacity(n_layers);
        let mut shexp = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            pre_moe_causal.push(None);
            pre_idx.push(None);
            post_idx.push(None);
            shexp.push(None);
        }
        Self {
            dense_mega_causal: None,
            pre_moe_causal,
            pre_idx,
            post_idx,
            shexp,
            head_logits: None,
            head_no_logits: None,
        }
    }

    fn clear(&mut self) {
        self.dense_mega_causal = None;
        for slot in &mut self.pre_moe_causal {
            *slot = None;
        }
        for slot in &mut self.pre_idx {
            *slot = None;
        }
        for slot in &mut self.post_idx {
            *slot = None;
        }
        for slot in &mut self.shexp {
            *slot = None;
        }
        self.head_logits = None;
        self.head_no_logits = None;
    }
}

struct DecodeGraphsBatch {
    dense_mega_causal: Option<CudaGraphExec>,
    pre_moe_causal: Vec<Option<CudaGraphExec>>,
    shexp: Vec<Option<CudaGraphExec>>,
    head_all_logits: Option<CudaGraphExec>,
}

impl DecodeGraphsBatch {
    fn new(n_layers: usize) -> Self {
        let mut pre_moe_causal = Vec::with_capacity(n_layers);
        let mut shexp = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            pre_moe_causal.push(None);
            shexp.push(None);
        }
        Self {
            dense_mega_causal: None,
            pre_moe_causal,
            shexp,
            head_all_logits: None,
        }
    }

    fn clear(&mut self) {
        self.dense_mega_causal = None;
        for slot in &mut self.pre_moe_causal {
            *slot = None;
        }
        for slot in &mut self.shexp {
            *slot = None;
        }
        self.head_all_logits = None;
    }
}

struct Glm53DecodeGraphs {
    enabled: bool,
    m1: DecodeGraphsM1,
    m2: DecodeGraphsBatch,
    m3: DecodeGraphsBatch,
}

impl Glm53DecodeGraphs {
    fn new(n_layers: usize) -> Self {
        Self {
            enabled: true,
            m1: DecodeGraphsM1::new(n_layers),
            m2: DecodeGraphsBatch::new(n_layers),
            m3: DecodeGraphsBatch::new(n_layers),
        }
    }

    fn clear(&mut self) {
        self.m1.clear();
        self.m2.clear();
        self.m3.clear();
    }
}

struct GpuLiveState {
    kernels: Glm53CudaKernels,
    prefill: Glm53PrefillPipeline,
    prefill_batch: Option<Glm53PrefillBatchBuffers>,
    trunk: Option<GpuDenseTrunk>,
    vcache: Option<Glm53VramExpertPool>,
    kv: Option<Glm53GpuKvCache>,
    ws: Option<Glm53GpuWorkspace>,
    decode_graphs: Glm53DecodeGraphs,
}

pub const GLM53_DAX_DEEP_THROTTLE_TEMP_C: i32 = 74;
pub const GLM53_DAX_DEEP_THROTTLE_WORKERS: u16 = 2;
pub const GLM53_DAX_HALT_RESUME_MAX_TEMP_C: i32 = 73;
pub const GLM53_DAX_PACE_STEP_US: u64 = 250_000;
pub const GLM53_DAX_MAX_PACE_DELAY_US: u64 = 750_000;
pub const GLM53_DAX_HALT_POLL_MIN_US: u64 = 100_000;
pub const GLM53_DAX_HALT_POLL_DEFAULT_US: u64 = 250_000;
pub const GLM53_DAX_HALT_POLL_MAX_US: u64 = 500_000;
pub const GLM53_DAX_MID_STEP_COOL_MAX_ITERS: usize = 240;
const GLM53_DAX_LAYER_POLL_STRIDE: usize = 16;

#[inline]
pub fn effective_dax_decision_for_temp(
    mut dax_dec: DaxStepDecision,
    optane_temp_c: i32,
) -> DaxStepDecision {
    if dax_dec.mode == DaxThrottleMode::ThermalThrottled
        && optane_temp_c >= GLM53_DAX_DEEP_THROTTLE_TEMP_C
    {
        dax_dec.allowed_cold_experts = dax_dec
            .allowed_cold_experts
            .min(GLM53_DAX_DEEP_THROTTLE_WORKERS);
    }
    dax_dec
}

#[inline]
pub fn effective_dax_pace_delay_us(dax_dec: DaxStepDecision, optane_temp_c: i32) -> u64 {
    if dax_dec.mode == DaxThrottleMode::ThermalThrottled
        && optane_temp_c >= GLM53_DAX_DEEP_THROTTLE_TEMP_C
    {
        let deg_over = (optane_temp_c - (GLM53_DAX_DEEP_THROTTLE_TEMP_C - 1)) as u64;
        let scaled_us = deg_over.saturating_mul(GLM53_DAX_PACE_STEP_US);
        scaled_us
            .max(dax_dec.pace_delay_us as u64)
            .min(GLM53_DAX_MAX_PACE_DELAY_US)
    } else {
        0
    }
}

#[inline]
pub fn dax_thermal_halt_cooldown_us(dax_dec: DaxStepDecision) -> u64 {
    if dax_dec.mode == DaxThrottleMode::ThermalHalt {
        (dax_dec.pace_delay_us as u64)
            .clamp(GLM53_DAX_HALT_POLL_MIN_US, GLM53_DAX_HALT_POLL_MAX_US)
    } else {
        0
    }
}

#[inline]
pub fn dax_thermal_halt_should_stay_halted(
    next: DaxStepDecision,
    optane_temp_c: i32,
    media_all_ok: bool,
) -> bool {
    !media_all_ok
        || next.mode == DaxThrottleMode::ThermalHalt
        || optane_temp_c > GLM53_DAX_HALT_RESUME_MAX_TEMP_C
}

#[inline]
pub fn step_dax_halt_latch(
    latched: bool,
    next: DaxStepDecision,
    optane_temp_c: i32,
    media_all_ok: bool,
) -> bool {
    if !media_all_ok || next.mode == DaxThrottleMode::ThermalHalt {
        true
    } else if latched {
        dax_thermal_halt_should_stay_halted(next, optane_temp_c, media_all_ok)
    } else {
        false
    }
}

pub fn run_mid_step_thermal_cooldown_with<F>(
    dax: &mut DaxThermalThrottle,
    initial_dec: DaxStepDecision,
    initial_temp_c: i32,
    initial_media_ok: bool,
    max_iters: usize,
    mut poll_after_sleep: F,
) -> Result<(DaxStepDecision, i32, bool, usize), String>
where
    F: FnMut(u64) -> (i32, bool),
{
    if initial_dec.mode != DaxThrottleMode::ThermalHalt {
        return Ok((
            effective_dax_decision_for_temp(initial_dec, initial_temp_c),
            initial_temp_c,
            initial_media_ok,
            0,
        ));
    }
    if !initial_media_ok {
        return Err(format!(
            "Optane DAX media health fault mid-step (temp={initial_temp_c}C); aborting"
        ));
    }
    let mut cur = initial_dec;
    let mut last_temp = initial_temp_c;
    for iter in 0..max_iters {
        let sleep_us = if cur.mode == DaxThrottleMode::ThermalHalt {
            dax_thermal_halt_cooldown_us(cur)
        } else {
            GLM53_DAX_HALT_POLL_DEFAULT_US
        };
        let (temp_c, media_ok) = poll_after_sleep(sleep_us);
        let elapsed_ms = ((sleep_us / 1000).max(1)).min(u32::MAX as u64) as u32;
        let next = dax.observe_epoch(0, elapsed_ms, temp_c, media_ok);
        last_temp = temp_c;
        if !media_ok {
            return Err(format!(
                "Optane DAX media health fault during mid-step cooldown (temp={temp_c}C)"
            ));
        }
        if !dax_thermal_halt_should_stay_halted(next, temp_c, media_ok) {
            return Ok((
                effective_dax_decision_for_temp(next, temp_c),
                temp_c,
                media_ok,
                iter + 1,
            ));
        }
        cur = next;
    }
    Err(format!(
        "Optane DAX mid-step cooldown timeout after {max_iters} polls (temp={last_temp}C > {GLM53_DAX_HALT_RESUME_MAX_TEMP_C}C)"
    ))
}

fn refresh_mid_step_dax_and_pace(
    dax: &mut DaxThermalThrottle,
    telemetry: &mut Glm53Telemetry,
    dax_halt_latched: &mut bool,
    obs_optane_bytes: &mut u64,
    optane_bytes: u64,
    t_dax_epoch: &mut Instant,
) -> Result<DaxStepDecision, String> {
    let optane_snap = read_optane_telemetry();
    let delta_b = optane_bytes.saturating_sub(*obs_optane_bytes);
    let dt_ms = ((t_dax_epoch.elapsed().as_micros() as u64 / 1000).max(1))
        .min(u32::MAX as u64) as u32;
    let next_dax = dax.observe_epoch(
        delta_b,
        dt_ms,
        optane_snap.max_temp_c,
        optane_snap.media_all_ok,
    );
    *obs_optane_bytes = optane_bytes;
    *t_dax_epoch = Instant::now();
    if next_dax.mode == DaxThrottleMode::ThermalHalt {
        *dax_halt_latched = true;
        telemetry.last_optane_temp_c = optane_snap.max_temp_c;
        telemetry.last_optane_read_mb_s = dax.window_read_mb_per_s();
        telemetry.dax_mode = DaxThrottleMode::ThermalHalt;
        let (cooled_dec, cooled_temp, _ok, _iters) = run_mid_step_thermal_cooldown_with(
            dax,
            next_dax,
            optane_snap.max_temp_c,
            optane_snap.media_all_ok,
            GLM53_DAX_MID_STEP_COOL_MAX_ITERS,
            |sleep_us| {
                std::thread::sleep(std::time::Duration::from_micros(sleep_us));
                let snap = read_optane_telemetry();
                (snap.max_temp_c, snap.media_all_ok)
            },
        )?;
        *dax_halt_latched = false;
        *t_dax_epoch = Instant::now();
        telemetry.last_optane_temp_c = cooled_temp;
        telemetry.last_optane_read_mb_s = dax.window_read_mb_per_s();
        telemetry.dax_mode = cooled_dec.mode;
        return Ok(cooled_dec);
    }
    telemetry.last_optane_temp_c = optane_snap.max_temp_c;
    telemetry.last_optane_read_mb_s = dax.window_read_mb_per_s();
    telemetry.dax_mode = next_dax.mode;
    let eff = effective_dax_decision_for_temp(next_dax, optane_snap.max_temp_c);
    let pace_us = effective_dax_pace_delay_us(eff, optane_snap.max_temp_c);
    if pace_us > 0 {
        std::thread::sleep(std::time::Duration::from_micros(pace_us));
    }
    Ok(eff)
}

struct PrefillWorkerBatchSlot {
    scratch: Unit128BatchScratch,
    prefill_scratch: Unit128PrefillScratch,
}

struct V4ExpertMetaSlot {
    su_block_gate: Vec<f32>,
    su_block_up: Vec<f32>,
    svh_gate: Vec<f32>,
    svh_up: Vec<f32>,
    suh_down: Vec<f32>,
    sv_block_down: Vec<f32>,
}

impl V4ExpertMetaSlot {
    fn new(hidden_dim: usize, inter_dim: usize) -> Self {
        let n_blocks = hidden_dim.div_ceil(EXL3_HADAMARD_DIM).max(1);
        Self {
            su_block_gate: vec![0.0f32; 8 * n_blocks],
            su_block_up: vec![0.0f32; 8 * n_blocks],
            svh_gate: vec![0.0f32; inter_dim.max(EXL3_HADAMARD_DIM)],
            svh_up: vec![0.0f32; inter_dim.max(EXL3_HADAMARD_DIM)],
            suh_down: vec![0.0f32; inter_dim.max(EXL3_HADAMARD_DIM)],
            sv_block_down: vec![0.0f32; n_blocks],
        }
    }
}

#[inline]
fn phys_token_slot(seq: &SeqKvState, pos: usize) -> Result<usize, String> {
    let blk_idx = pos / KV_BLOCK_SIZE;
    let blk_off = pos % KV_BLOCK_SIZE;
    let &phys_blk = seq.block_table.get(blk_idx).ok_or_else(|| {
        format!(
            "seq block_table len {} missing logical block {blk_idx} for pos {pos}",
            seq.block_table.len()
        )
    })?;
    Ok((phys_blk as usize) * KV_BLOCK_SIZE + blk_off)
}

#[inline]
fn next_mtp_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn sample_mtp_step(
    logits: &[f32],
    sampling: &SamplingParams,
    rng_state: &mut u64,
    step: usize,
) -> (i32, f32, Vec<(i32, f32)>) {
    let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
    if is_greedy {
        let (best_id, conf) = top1_with_prob(logits);
        let tok = best_id as i32;
        return (tok, conf, vec![(tok, 1.0)]);
    }
    let probs = compute_target_probs(logits, sampling);
    if probs.is_empty() {
        let (best_id, conf) = top1_with_prob(logits);
        let tok = best_id as i32;
        return (tok, conf, vec![(tok, 1.0)]);
    }
    let mut q_dist = Vec::with_capacity(probs.len());
    for &(id, p) in &probs {
        q_dist.push((id as i32, p as f32));
    }
    let u = ((next_mtp_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64);
    let mut cum = 0.0f64;
    let mut chosen = probs[probs.len() - 1].0 as i32;
    let mut chosen_p = probs[probs.len() - 1].1 as f32;
    for &(id, p) in &probs {
        cum += p;
        if u <= cum {
            chosen = id as i32;
            chosen_p = p as f32;
            break;
        }
    }
    let floor_conf = match step {
        0 => 0.85f32,
        1 => 0.78f32,
        _ => 0.70f32,
    };
    (chosen, chosen_p.max(floor_conf), q_dist)
}

struct DisjointBatchSlots {
    ptr: *mut PrefillWorkerBatchSlot,
    len: usize,
}

// SAFETY: Each worker tid accesses exclusively its own disjoint batch slot tid < len.
unsafe impl Sync for DisjointBatchSlots {}

impl DisjointBatchSlots {
    fn new(slots: &mut [PrefillWorkerBatchSlot]) -> Self {
        Self {
            ptr: slots.as_mut_ptr(),
            len: slots.len(),
        }
    }

    // SAFETY: Caller guarantees idx < self.len and exclusive access per worker thread.
    unsafe fn slot_mut(&self, idx: usize) -> &mut PrefillWorkerBatchSlot {
        debug_assert!(idx < self.len);
        // SAFETY: Bounds checked above and caller guarantees disjoint access per worker.
        unsafe { &mut *self.ptr.add(idx) }
    }
}

pub struct Glm53GpuRuntime {
    cfg: Glm53Config,
    gpu_cfg: Glm53GpuConfig,
    backend: Glm53Backend,
    gpu: Option<GpuLiveState>,
    kv_pool: Glm53KvPool,
    decode_scratch: DecodeScratch,
    idx_scores_host: Vec<f32>,
    idx_scored_pairs: Vec<(usize, f32)>,
    sel_pos_i32_host: Vec<i32>,
    prefill_worker_acc: Vec<f32>,
    prefill_batch_slots: Vec<PrefillWorkerBatchSlot>,
    v4_meta_slots: Vec<V4ExpertMetaSlot>,
    unit_split_partials: Vec<f32>,
    prefill_host_emb: Vec<f32>,
    prefill_host_norm: Vec<f32>,
    prefill_host_cpu_moe: Vec<f32>,
    prefill_host_xrot: Vec<f32>,
    prefill_topk_ids_host: Vec<i32>,
    prefill_topk_wts_host: Vec<f32>,
    prefill_vcache_ids_host: Vec<i32>,
    prefill_vcache_wts_host: Vec<f32>,
    prefill_idx_scores_host: Vec<f32>,
    prefill_idx_worker_pairs: Vec<Vec<(usize, f32)>>,
    prefill_idx_topk_flat: Vec<i32>,
    prefill_batch_pos_host: Vec<i32>,
    prefill_batch_phys_host: Vec<i32>,
    prefill_batch_sel_len_host: Vec<i32>,
    prefill_batch_sel_pos_host: Vec<i32>,
    seq_states: BTreeMap<usize, Glm53CpuState>,
    seq_snapshots: BTreeMap<usize, Glm53CpuStateSnapshot>,
    seq_last_hidden: BTreeMap<usize, Vec<f32>>,
    seq_verify_hiddens: BTreeMap<usize, Vec<Option<Vec<f32>>>>,
    seq_verify_tokens: BTreeMap<usize, Vec<i32>>,
    imc: ImcScheduler,
    promoe: ProMoEPrefetcher,
    spec: Glm53SpecGovernor,
    dax: DaxThermalThrottle,
    dax_halt_latched: bool,
    worker_pool: Option<PinnedWorkerPool>,
    main_pinned: bool,
    pending_step_metrics: RunnerStepMetrics,
    telemetry: Glm53Telemetry,
    expert_profile_counts: Vec<u64>,
    last_draft_p_hats: Vec<f32>,
    pmem0_total: usize,
    pmem0_absorbed: usize,
}

const _: () = {
    const fn assert_send_static<T: Send + 'static>() {}
    assert_send_static::<Glm53GpuRuntime>();
};

struct DisjointWorkerSlots {
    ptr: *mut ExpertWorkerScratch,
    len: usize,
}

// SAFETY: Each ExpertWorkerScratch slot index is claimed exclusively by at most one worker via atomic cursor.
unsafe impl Sync for DisjointWorkerSlots {}

impl DisjointWorkerSlots {
    fn new(slots: &mut [ExpertWorkerScratch]) -> Self {
        Self {
            ptr: slots.as_mut_ptr(),
            len: slots.len(),
        }
    }

    // SAFETY: Caller must guarantee idx < self.len and no other thread accesses slot idx concurrently.
    unsafe fn slot_mut(&self, idx: usize) -> &mut ExpertWorkerScratch {
        debug_assert!(idx < self.len);
        // SAFETY: idx < self.len and caller guarantees disjoint exclusive access to slot idx.
        unsafe { &mut *self.ptr.add(idx) }
    }
}

struct DisjointI32Slices {
    ptr: *mut i32,
    len: usize,
}

// SAFETY: Each worker writes exclusively to disjoint row ranges [r*stride..r*stride+take].
unsafe impl Sync for DisjointI32Slices {}

impl DisjointI32Slices {
    fn new(buf: &mut [i32]) -> Self {
        Self {
            ptr: buf.as_mut_ptr(),
            len: buf.len(),
        }
    }

    // SAFETY: Caller must guarantee offset + count <= self.len and disjoint access across threads.
    unsafe fn slice_mut(&self, offset: usize, count: usize) -> &mut [i32] {
        debug_assert!(offset.saturating_add(count) <= self.len);
        // SAFETY: Bounds checked above and caller guarantees disjoint exclusive access.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(offset), count) }
    }
}

struct DisjointPairVecs {
    ptr: *mut Vec<(usize, f32)>,
    len: usize,
}

// SAFETY: Each worker tid exclusively owns pair scratch vector tid.
unsafe impl Sync for DisjointPairVecs {}

impl DisjointPairVecs {
    fn new(vecs: &mut [Vec<(usize, f32)>]) -> Self {
        Self {
            ptr: vecs.as_mut_ptr(),
            len: vecs.len(),
        }
    }

    // SAFETY: Caller must guarantee tid < self.len and exclusive access per worker tid.
    unsafe fn slot_mut(&self, tid: usize) -> &mut Vec<(usize, f32)> {
        debug_assert!(tid < self.len);
        // SAFETY: tid < self.len and caller guarantees exclusive access per worker tid.
        unsafe { &mut *self.ptr.add(tid) }
    }
}

fn select_single_indexer_row_into(
    row_sc: &[f32],
    take: usize,
    block_table: &[u32],
    pairs: &mut Vec<(usize, f32)>,
    dst: &mut [i32],
) -> Result<(), String> {
    pairs.clear();
    pairs.reserve(row_sc.len().saturating_sub(pairs.capacity()));
    for (t, &sv) in row_sc.iter().enumerate() {
        pairs.push((t, sv));
    }
    if take > 0 && row_sc.len() > take {
        pairs.select_nth_unstable_by(take - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
    }
    pairs.truncate(take);
    pairs.sort_unstable_by_key(|&(t, _)| t);
    for (i, &(t, _)) in pairs.iter().enumerate() {
        let blk_idx = t / KV_BLOCK_SIZE;
        let blk_off = t % KV_BLOCK_SIZE;
        let &phys_blk = block_table.get(blk_idx).ok_or_else(|| {
            format!(
                "indexer top-k block_table len {} missing logical block {blk_idx} for pos {t}",
                block_table.len()
            )
        })?;
        dst[i] = ((phys_blk as usize) * KV_BLOCK_SIZE + blk_off) as i32;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn select_indexer_topk_rows_into(
    scores_flat: &[f32],
    seq_lens: &[i32],
    max_sl: usize,
    sel_lim: usize,
    block_table: &[u32],
    worker_pool: Option<&PinnedWorkerPool>,
    worker_pairs: &mut [Vec<(usize, f32)>],
    single_pairs: &mut Vec<(usize, f32)>,
    topk_flat: &mut Vec<i32>,
    out_sel: &mut [Vec<i32>],
) -> Result<(), String> {
    let cnt = seq_lens.len().min(out_sel.len());
    if cnt == 0 || sel_lim == 0 {
        for dst in out_sel.iter_mut().take(cnt) {
            dst.clear();
        }
        return Ok(());
    }
    if cnt >= 4 {
        if let Some(pool) = worker_pool {
            if pool.n_threads() > 1 && worker_pairs.len() >= pool.n_threads() {
                let need_flat = cnt.saturating_mul(sel_lim);
                if topk_flat.len() < need_flat {
                    topk_flat.resize(need_flat, 0);
                }
                struct IdxTopkCtx<'a> {
                    scores_flat: &'a [f32],
                    seq_lens: &'a [i32],
                    max_sl: usize,
                    sel_lim: usize,
                    cnt: usize,
                    block_table: &'a [u32],
                    next_row: AtomicUsize,
                    err_flag: AtomicUsize,
                    worker_pairs: DisjointPairVecs,
                    out_flat: DisjointI32Slices,
                }
                let ctx = IdxTopkCtx {
                    scores_flat,
                    seq_lens,
                    max_sl,
                    sel_lim,
                    cnt,
                    block_table,
                    next_row: AtomicUsize::new(0),
                    err_flag: AtomicUsize::new(0),
                    worker_pairs: DisjointPairVecs::new(worker_pairs),
                    out_flat: DisjointI32Slices::new(&mut topk_flat[..need_flat]),
                };
                fn run_topk_worker(
                    ctx: &IdxTopkCtx<'_>,
                    tid: usize,
                    _team: usize,
                    _bar: &ti_cpu::worker_pool::SpinBarrier,
                ) {
                    if tid >= ctx.worker_pairs.len {
                        return;
                    }
                    // SAFETY: tid < worker_pairs.len and each worker exclusively owns slot tid.
                    let pairs = unsafe { ctx.worker_pairs.slot_mut(tid) };
                    loop {
                        let r = ctx.next_row.fetch_add(1, Ordering::Relaxed);
                        if r >= ctx.cnt {
                            break;
                        }
                        let sl_r = ctx.seq_lens[r].max(0) as usize;
                        let take = sl_r.min(ctx.sel_lim);
                        let row_sc = &ctx.scores_flat[r * ctx.max_sl..r * ctx.max_sl + sl_r];
                        // SAFETY: Row r exclusively owns [r * sel_lim .. r * sel_lim + take].
                        let dst = unsafe { ctx.out_flat.slice_mut(r * ctx.sel_lim, take) };
                        if select_single_indexer_row_into(
                            row_sc,
                            take,
                            ctx.block_table,
                            pairs,
                            dst,
                        )
                        .is_err()
                        {
                            ctx.err_flag.store(1, Ordering::Release);
                            break;
                        }
                    }
                }
                pool.run_team(&ctx, run_topk_worker);
                if ctx.err_flag.load(Ordering::Acquire) != 0 {
                    return Err("parallel indexer top-k block_table out of bounds".to_string());
                }
                for r in 0..cnt {
                    let sl_r = seq_lens[r].max(0) as usize;
                    let take = sl_r.min(sel_lim);
                    let dst = &mut out_sel[r];
                    dst.clear();
                    dst.extend_from_slice(&topk_flat[r * sel_lim..r * sel_lim + take]);
                }
                return Ok(());
            }
        }
    }
    for r in 0..cnt {
        let sl_r = seq_lens[r].max(0) as usize;
        let take = sl_r.min(sel_lim);
        let row_sc = &scores_flat[r * max_sl..r * max_sl + sl_r];
        let dst = &mut out_sel[r];
        dst.resize(take, 0);
        select_single_indexer_row_into(row_sc, take, block_table, single_pairs, dst)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct CpuExpertJob {
    slot_idx: usize,
    expert_id: usize,
    weight: f32,
    tier: Exlr8PlacementTier,
}

impl Default for CpuExpertJob {
    fn default() -> Self {
        Self {
            slot_idx: 0,
            expert_id: 0,
            weight: 0.0,
            tier: Exlr8PlacementTier::ZoneA,
        }
    }
}

fn decode_dense_spec_with_qheal(
    st: &SafetensorsModel,
    spec: &DenseTensorSpec,
    layer: Option<usize>,
    qheal: Option<&Exlr8QhealOverlay>,
) -> Result<Vec<f32>, String> {
    let raw = if let Some(ov) = qheal {
        if let Some(il) = layer {
            if let Some(b) = ov.dense_override_bytes(il, &spec.key) {
                b
            } else if let Some(b) = ov.vocab_override_bytes(&spec.key) {
                b
            } else {
                st.tensor_bytes(&spec.key)
                    .ok_or_else(|| format!("missing safetensors tensor {}", spec.key))?
            }
        } else if let Some(b) = ov.vocab_override_bytes(&spec.key) {
            b
        } else if let Some(b) = ov.dense_overrides.get(&spec.key) {
            b.as_slice()
        } else {
            st.tensor_bytes(&spec.key)
                .ok_or_else(|| format!("missing safetensors tensor {}", spec.key))?
        }
    } else {
        st.tensor_bytes(&spec.key)
            .ok_or_else(|| format!("missing safetensors tensor {}", spec.key))?
    };
    let elems = raw.len() / spec.dtype.elem_bytes().max(1);
    let mut out = vec![0.0f32; elems];
    decode_safetensors_vec_f32(raw, spec.dtype, &mut out)?;
    Ok(out)
}

fn cache_layer_vectors(
    st: &SafetensorsModel,
    l: &Exl3LayerTensors,
    qheal: Option<&Exlr8QhealOverlay>,
) -> Result<CachedLayerVectors, String> {
    let il = Some(l.layer);
    let input_ln = decode_dense_spec_with_qheal(st, &l.input_layernorm, il, qheal)?;
    let post_ln = decode_dense_spec_with_qheal(st, &l.post_attention_layernorm, il, qheal)?;
    let q_a_ln = decode_dense_spec_with_qheal(st, &l.attn.q_a_layernorm, il, qheal)?;
    let kv_a_ln = decode_dense_spec_with_qheal(st, &l.attn.kv_a_layernorm, il, qheal)?;
    let (idx_kn_w, idx_kn_b) = match &l.attn.indexer {
        Some(ix) => (
            Some(decode_dense_spec_with_qheal(st, &ix.k_norm_weight, il, qheal)?),
            Some(decode_dense_spec_with_qheal(st, &ix.k_norm_bias, il, qheal)?),
        ),
        None => (None, None),
    };
    let (router_bias, shared_layer_suh) = match &l.mlp {
        Exl3LayerMlpTensors::Dense { .. } => (None, None),
        Exl3LayerMlpTensors::SparseMoE {
            router_bias,
            shared_layer_suh,
            ..
        } => {
            let rb = match router_bias {
                Some(b) => Some(decode_dense_spec_with_qheal(st, b, il, qheal)?),
                None => None,
            };
            let ss = match shared_layer_suh {
                Some(s) => Some(decode_dense_spec_with_qheal(st, s, il, qheal)?),
                None => None,
            };
            (rb, ss)
        }
    };
    Ok(CachedLayerVectors {
        input_ln,
        post_ln,
        q_a_ln,
        kv_a_ln,
        idx_kn_w,
        idx_kn_b,
        router_bias,
        shared_layer_suh,
    })
}

fn cache_v4_layer_vectors(
    rel: &Exlr8V4OpenedRelease,
    dm: &Exlr8V4DenseLayerMap,
) -> Result<CachedLayerVectors, String> {
    let il = dm.layer;
    let dec = |spec: &DenseTensorSpec| -> Result<Vec<f32>, String> {
        let mut v = vec![0.0f32; spec.nbytes / spec.dtype.elem_bytes().max(1)];
        rel.decode_dense_norm_f32(il, spec, &mut v)?;
        Ok(v)
    };
    let input_ln = dec(&dm.input_layernorm)?;
    let post_ln = dec(&dm.post_attention_layernorm)?;
    let q_a_ln = dec(&dm.attn.q_a_layernorm)?;
    let kv_a_ln = dec(&dm.attn.kv_a_layernorm)?;
    let (idx_kn_w, idx_kn_b) = match &dm.attn.indexer {
        Some(ix) => (Some(dec(&ix.k_norm_weight)?), Some(dec(&ix.k_norm_bias)?)),
        None => (None, None),
    };
    let router_bias = match &dm.router_bias {
        Some(rb) => Some(dec(rb)?),
        None => None,
    };
    Ok(CachedLayerVectors {
        input_ln,
        post_ln,
        q_a_ln,
        kv_a_ln,
        idx_kn_w,
        idx_kn_b,
        router_bias,
        shared_layer_suh: None,
    })
}

fn discover_safetensors_entry(model_dir: &Path) -> Result<PathBuf, String> {
    let index = model_dir.join("model.safetensors.index.json");
    if index.is_file() {
        return Ok(index);
    }
    let single = model_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(single);
    }
    let mut found = Vec::new();
    let entries = std::fs::read_dir(model_dir)
        .map_err(|e| format!("read_dir {}: {e}", model_dir.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            found.push(p);
        }
    }
    found.sort();
    found
        .into_iter()
        .next()
        .ok_or_else(|| format!("no safetensors model found under {}", model_dir.display()))
}

fn open_exlr8_v4_backend(
    manifest_path: &Path,
    model_dir: &Path,
    extra_dirs: &[PathBuf],
) -> Result<(Glm53Config, Exlr8V4LoadedBackend), String> {
    let rel = Exlr8V4OpenedRelease::open(model_dir, extra_dirs, manifest_path, None)?;
    let cfg = rel.cfg.clone();

    let mut output_norm = vec![0.0f32; cfg.n_embd];
    rel.decode_vocab_norm_f32(&mut output_norm)?;

    let mut layer_vecs = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
        let dm = rel
            .dense_layer_map(il)
            .ok_or_else(|| format!("exlr8 v4 missing dense layer map {il}"))?;
        layer_vecs.push(cache_v4_layer_vectors(&rel, dm)?);
    }

    let mtp_vecs = if cfg.has_mtp() {
        if let Some(dm) = rel.dense_layer_map(cfg.n_layer) {
            let bid = dm.layer;
            let dec = |spec: &DenseTensorSpec| -> Result<Vec<f32>, String> {
                let mut v = vec![0.0f32; spec.nbytes / spec.dtype.elem_bytes().max(1)];
                rel.decode_dense_norm_f32(bid, spec, &mut v)?;
                Ok(v)
            };
            if let (Some(en_s), Some(hn_s)) = (&dm.mtp_enorm, &dm.mtp_hnorm) {
                let shn = match &dm.mtp_shared_head_norm {
                    Some(sn) => Some(dec(sn)?),
                    None => None,
                };
                Some(CachedMtpVectors {
                    enorm: dec(en_s)?,
                    hnorm: dec(hn_s)?,
                    shared_head_norm: shn,
                    layer: cache_v4_layer_vectors(&rel, dm)?,
                })
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let embedding = match (&rel.vocab_model, &rel.vocab_tensors) {
        (Some(vst), Some(vt)) => match &vt.embed_tokens {
            Glm53MatrixSpec::Dense(ds) => {
                let raw = vst
                    .tensor_bytes(&ds.key)
                    .ok_or_else(|| format!("missing exlr8 v4 embedding tensor {}", ds.key))?;
                Some(HostEmbeddingTable::from_bytes(
                    cfg.vocab_size,
                    cfg.n_embd,
                    ds.dtype,
                    raw.to_vec(),
                )?)
            }
            _ => None,
        },
        _ => None,
    };

    Ok((
        cfg,
        Exlr8V4LoadedBackend {
            rel,
            embedding,
            zone_a_arena: None,
            output_norm,
            layer_vecs,
            mtp_vecs,
        },
    ))
}

fn collect_v4_placement_candidates(
    rel: &Exlr8V4OpenedRelease,
    profile_counts: Option<&[u64]>,
) -> Vec<ExpertPlacementCandidate> {
    let mut out = Vec::new();
    let n_layer = rel.cfg.n_layer;
    let total_layers = if rel.cfg.has_mtp() {
        n_layer.saturating_add(1)
    } else {
        n_layer
    };
    for il in 0..total_layers {
        let is_mtp = il >= n_layer;
        if !is_mtp && rel.cfg.is_dense_layer(il) {
            continue;
        }
        let Some(eidx) = rel.expert_index(il) else {
            continue;
        };
        let unit_elems = eidx.hidden_dim.saturating_mul(EXL3_HADAMARD_DIM);
        let align_pad = eidx.n_units.saturating_mul(3 * 64);
        for eid in 0..eidx.n_experts {
            let ew = rel.manifest.expert_width(il, eid);
            let mut trellis_bytes = 0usize;
            for u in 0..eidx.n_units {
                let g_bits =
                    rel.manifest
                        .unit_width_for(il, false, eid, EXLR8_PROJ_GATE, u) as usize;
                let u_bits =
                    rel.manifest
                        .unit_width_for(il, false, eid, EXLR8_PROJ_UP, u) as usize;
                let d_bits =
                    rel.manifest
                        .unit_width_for(il, false, eid, EXLR8_PROJ_DOWN, u) as usize;
                trellis_bytes = trellis_bytes
                    .saturating_add(unit_elems.saturating_mul(g_bits + u_bits + d_bits) / 8);
            }
            let bytes = trellis_bytes.saturating_add(align_pad);
            let storage_tier = rel.expert_primary_tier(il, eid);
            let heat = if !is_mtp {
                profile_counts
                    .and_then(|pc| pc.get(il * rel.cfg.n_expert + eid))
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            out.push(ExpertPlacementCandidate {
                layer: il,
                expert_id: eid,
                storage_tier,
                manifest_tier: ew.tier,
                bytes,
                heat,
                is_mtp,
            });
        }
    }
    out
}

fn populate_v4_zone_a_arena(
    loaded: &mut Exlr8V4LoadedBackend,
    planned: &[(usize, usize)],
    vram_set: &BTreeSet<(usize, usize)>,
    zone_a_cap_bytes: usize,
) -> Result<(), String> {
    let cap_bytes = zone_a_cap_bytes.min(ZONE_A_DEFAULT_MAX_BYTES);
    if cap_bytes == 0 || planned.is_empty() {
        loaded.zone_a_arena = None;
        return Ok(());
    }
    let rel = &loaded.rel;
    let mut est_total = 0usize;
    let mut filtered = Vec::new();
    for &(il, eid) in planned {
        if vram_set.contains(&(il, eid)) {
            continue;
        }
        let Some(eidx) = rel.expert_index(il) else {
            continue;
        };
        if eid >= eidx.n_experts {
            continue;
        }
        let unit_elems = eidx.hidden_dim.saturating_mul(EXL3_HADAMARD_DIM);
        let mut trellis_bytes = 0usize;
        for u in 0..eidx.n_units {
            let g_bits =
                rel.manifest
                    .unit_width_for(il, false, eid, EXLR8_PROJ_GATE, u) as usize;
            let u_bits =
                rel.manifest
                    .unit_width_for(il, false, eid, EXLR8_PROJ_UP, u) as usize;
            let d_bits =
                rel.manifest
                    .unit_width_for(il, false, eid, EXLR8_PROJ_DOWN, u) as usize;
            trellis_bytes = trellis_bytes
                .saturating_add(unit_elems.saturating_mul(g_bits + u_bits + d_bits) / 8);
        }
        let est = trellis_bytes.saturating_add(eidx.n_units.saturating_mul(3 * 64));
        est_total = est_total.saturating_add(est);
        filtered.push((il, eid));
    }
    if filtered.is_empty() || est_total == 0 {
        loaded.zone_a_arena = None;
        return Ok(());
    }

    let alloc_cap = est_total.min(cap_bytes);
    let mut arena = ZoneASwizzledArena::new(alloc_cap)?;
    let mut g_bind = Vec::new();
    let mut u_bind = Vec::new();
    let mut d_bind = Vec::new();
    let mut g_sl = Vec::new();
    let mut u_sl = Vec::new();
    let mut d_sl = Vec::new();

    for (il, eid) in filtered {
        if arena.contains_expert(il, eid) {
            continue;
        }
        let Some(eidx) = rel.expert_index(il) else {
            continue;
        };
        let n_units = eidx.n_units;
        let n_blocks = eidx.n_blocks_in;
        let is_mtp = il >= rel.cfg.n_layer;
        if rel
            .fill_expert_units(il, false, eid, EXLR8_PROJ_GATE, &mut g_bind)
            .is_err()
            || rel
                .fill_expert_units(il, false, eid, EXLR8_PROJ_UP, &mut u_bind)
                .is_err()
            || rel
                .fill_expert_units(il, false, eid, EXLR8_PROJ_DOWN, &mut d_bind)
                .is_err()
        {
            if is_mtp {
                continue;
            }
            return Err(format!(
                "exlr8 v4 ZoneA fill_expert_units failed for L{il} e{eid}"
            ));
        }
        let need_b: usize = g_bind
            .iter()
            .chain(u_bind.iter())
            .chain(d_bind.iter())
            .map(|b| b.bytes.len().saturating_add(64))
            .sum();
        if arena.remaining_bytes() < need_b {
            continue;
        }
        g_sl.clear();
        u_sl.clear();
        d_sl.clear();
        for &b in &g_bind {
            g_sl.push(Exlr8UnitSlice::from(b));
        }
        for &b in &u_bind {
            u_sl.push(Exlr8UnitSlice::from(b));
        }
        for &b in &d_bind {
            d_sl.push(Exlr8UnitSlice::from(b));
        }

        let mut g_bits_order = Vec::new();
        let mut g_su_blocks = Vec::new();
        let mut g_su_idx = vec![0u8; n_units];
        let mut svh_g = vec![0.0f32; eidx.inter_dim];
        for (u, &b) in g_bind.iter().enumerate() {
            let pos_idx = match g_bits_order.iter().position(|&kb| kb == b.bits) {
                Some(p) => p,
                None => {
                    let p = g_bits_order.len();
                    g_bits_order.push(b.bits);
                    let mut sb = vec![0.0f32; n_blocks];
                    eidx.decode_gate_up_su_block_f32(
                        false,
                        b.bits,
                        false,
                        eid,
                        rel.qheal.as_ref(),
                        &mut sb,
                    )?;
                    g_su_blocks.extend_from_slice(&sb);
                    p
                }
            };
            g_su_idx[u] = pos_idx as u8;
            eidx.decode_gate_up_svh_unit_f32(
                false,
                b.bits,
                false,
                eid,
                u,
                rel.qheal.as_ref(),
                &mut svh_g[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
            )?;
        }

        let mut u_bits_order = Vec::new();
        let mut u_su_blocks = Vec::new();
        let mut u_su_idx = vec![0u8; n_units];
        let mut svh_u = vec![0.0f32; eidx.inter_dim];
        for (u, &b) in u_bind.iter().enumerate() {
            let pos_idx = match u_bits_order.iter().position(|&kb| kb == b.bits) {
                Some(p) => p,
                None => {
                    let p = u_bits_order.len();
                    u_bits_order.push(b.bits);
                    let mut sb = vec![0.0f32; n_blocks];
                    eidx.decode_gate_up_su_block_f32(
                        false,
                        b.bits,
                        true,
                        eid,
                        rel.qheal.as_ref(),
                        &mut sb,
                    )?;
                    u_su_blocks.extend_from_slice(&sb);
                    p
                }
            };
            u_su_idx[u] = pos_idx as u8;
            eidx.decode_gate_up_svh_unit_f32(
                false,
                b.bits,
                true,
                eid,
                u,
                rel.qheal.as_ref(),
                &mut svh_u[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
            )?;
        }

        let ew = rel.manifest.expert_width(il, eid);
        let d_bits = d_bind.first().map(|b| b.bits).unwrap_or(ew.down_bits);
        let mut suh_d = vec![0.0f32; eidx.inter_dim];
        let mut sv_blk_d = vec![0.0f32; n_blocks];
        eidx.decode_down_suh_f32(false, d_bits, eid, rel.qheal.as_ref(), &mut suh_d)?;
        eidx.decode_down_sv_block_f32(false, d_bits, eid, rel.qheal.as_ref(), &mut sv_blk_d)?;
        let _ = arena.insert_unit128_expert_mixed(
            il,
            eid,
            eidx.hidden_dim,
            eidx.inter_dim,
            &g_sl,
            &u_sl,
            &d_sl,
            g_su_blocks,
            g_su_idx,
            u_su_blocks,
            u_su_idx,
            svh_g,
            svh_u,
            suh_d,
            sv_blk_d,
        );
    }

    loaded.zone_a_arena = if arena.total_expert_count() > 0 {
        Some(arena)
    } else {
        None
    };
    Ok(())
}

fn open_exl3_backend(source: &Glm53ModelSource) -> Result<(Glm53Config, Exl3LoadedBackend), String> {
    let (manifest, qheal, model_dir, extra_dirs) = match source {
        Glm53ModelSource::Exlr8 {
            manifest_path,
            model_dir,
            extra_shard_dirs,
        } => {
            let (m, q) = Exlr8Manifest::from_file_with_overlay(manifest_path)?;
            (Some(m), q, model_dir.clone(), extra_shard_dirs.clone())
        }
        Glm53ModelSource::Exl3 {
            model_dir,
            extra_shard_dirs,
        } => (None, None, model_dir.clone(), extra_shard_dirs.clone()),
        Glm53ModelSource::Gguf { .. } => {
            return Err("open_exl3_backend called with Gguf source".to_string());
        }
    };

    let cfg_path = model_dir.join("config.json");
    let cfg = Glm53Config::from_hf_config_file(&cfg_path)?;
    let quant_cfg = Exl3QuantizationConfig::from_hf_config_file(&cfg_path).unwrap_or(None);

    let st = if let Some(ref m) = manifest {
        let shards = m
            .resolve_shard_paths(&model_dir, &extra_dirs)
            .map_err(|e| format!("resolve EXLR8 shard paths: {e}"))?;
        if !shards.is_empty() {
            SafetensorsModel::open_shards(&shards)
                .map_err(|e| format!("open EXLR8 shards: {e}"))?
        } else {
            let entry = discover_safetensors_entry(&model_dir)?;
            SafetensorsModel::open_with_search_dirs(&entry, &extra_dirs)
                .map_err(|e| format!("open safetensors {}: {e}", entry.display()))?
        }
    } else {
        let entry = discover_safetensors_entry(&model_dir)?;
        SafetensorsModel::open_with_search_dirs(&entry, &extra_dirs)
            .map_err(|e| format!("open safetensors {}: {e}", entry.display()))?
    };

    let map = Exl3ModelMap::from_safetensors_with_quant_cfg(
        &st,
        &cfg,
        manifest.as_ref(),
        quant_cfg.as_ref(),
    )?;
    let output_norm = decode_dense_spec_with_qheal(&st, &map.output_norm, None, qheal.as_ref())?;
    let mut layer_vecs = Vec::with_capacity(map.layers.len());
    for l in &map.layers {
        layer_vecs.push(cache_layer_vectors(&st, l, qheal.as_ref())?);
    }
    let mtp_vecs = match &map.mtp {
        Some(m) => Some(CachedMtpVectors {
            enorm: decode_dense_spec_with_qheal(&st, &m.enorm, Some(m.block_id), qheal.as_ref())?,
            hnorm: decode_dense_spec_with_qheal(&st, &m.hnorm, Some(m.block_id), qheal.as_ref())?,
            shared_head_norm: match &m.shared_head_norm {
                Some(sn) => {
                    Some(decode_dense_spec_with_qheal(&st, sn, Some(m.block_id), qheal.as_ref())?)
                }
                None => None,
            },
            layer: cache_layer_vectors(&st, &m.layer, qheal.as_ref())?,
        }),
        None => None,
    };

    let embedding = match &map.token_embd {
        Glm53MatrixSpec::Dense(ds) => {
            let raw = st
                .tensor_bytes(&ds.key)
                .ok_or_else(|| format!("missing embedding tensor {}", ds.key))?;
            Some(HostEmbeddingTable::from_bytes(
                cfg.vocab_size,
                cfg.n_embd,
                ds.dtype,
                raw.to_vec(),
            )?)
        }
        _ => None,
    };

    Ok((
        cfg,
        Exl3LoadedBackend {
            st,
            map,
            manifest,
            qheal,
            embedding,
            zone_a_arena: None,
            output_norm,
            layer_vecs,
            mtp_vecs,
        },
    ))
}

fn collect_exl3_placement_candidates(
    map: &Exl3ModelMap,
    n_expert: usize,
    profile_counts: Option<&[u64]>,
) -> Vec<ExpertPlacementCandidate> {
    let mut out = Vec::new();
    for l in &map.layers {
        let Exl3LayerMlpTensors::SparseMoE { experts, .. } = &l.mlp else {
            continue;
        };
        for e in experts {
            let bytes = e
                .gate_proj
                .total_bytes()
                .saturating_add(e.up_proj.total_bytes())
                .saturating_add(e.down_proj.total_bytes())
                .saturating_add(64 * 1024);
            let heat = profile_counts
                .and_then(|pc| pc.get(l.layer * n_expert + e.expert_id))
                .copied()
                .unwrap_or(0);
            out.push(ExpertPlacementCandidate {
                layer: l.layer,
                expert_id: e.expert_id,
                storage_tier: e.tier,
                manifest_tier: e.tier,
                bytes,
                heat,
                is_mtp: false,
            });
        }
    }
    out
}

fn populate_exl3_zone_a_arena(
    loaded: &mut Exl3LoadedBackend,
    planned: &[(usize, usize)],
    vram_set: &BTreeSet<(usize, usize)>,
    zone_a_cap_bytes: usize,
) -> Result<(), String> {
    let cap_bytes = zone_a_cap_bytes.min(ZONE_A_DEFAULT_MAX_BYTES);
    if cap_bytes == 0 || planned.is_empty() {
        loaded.zone_a_arena = None;
        return Ok(());
    }
    let mut layer_pos: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx_l, l) in loaded.map.layers.iter().enumerate() {
        layer_pos.insert(l.layer, idx_l);
    }
    let mut zone_a_needed = 0usize;
    let mut filtered = Vec::new();
    for &(il, eid) in planned {
        if vram_set.contains(&(il, eid)) {
            continue;
        }
        let Some(&lp) = layer_pos.get(&il) else {
            continue;
        };
        let Exl3LayerMlpTensors::SparseMoE { experts, .. } = &loaded.map.layers[lp].mlp else {
            continue;
        };
        let Some(e) = experts.iter().find(|ex| ex.expert_id == eid) else {
            continue;
        };
        let nb = match (&e.gate_proj, &e.up_proj, &e.down_proj) {
            (
                Glm53MatrixSpec::Trellis16x16(g),
                Glm53MatrixSpec::Trellis16x16(u),
                Glm53MatrixSpec::Trellis16x16(d),
            ) => g.trellis_nbytes + u.trellis_nbytes + d.trellis_nbytes + 192,
            (
                Glm53MatrixSpec::Unit128Trellis(g),
                Glm53MatrixSpec::Unit128Trellis(u),
                Glm53MatrixSpec::Unit128Trellis(d),
            ) => g.trellis_nbytes + u.trellis_nbytes + d.trellis_nbytes + 192,
            _ => continue,
        };
        zone_a_needed = zone_a_needed.saturating_add(nb);
        filtered.push((lp, il, eid));
    }
    if filtered.is_empty() || zone_a_needed == 0 {
        loaded.zone_a_arena = None;
        return Ok(());
    }

    let alloc_cap = zone_a_needed.min(cap_bytes);
    let mut arena = ZoneASwizzledArena::new(alloc_cap)?;
    for (lp, il, eid) in filtered {
        if arena.contains_expert(il, eid) {
            continue;
        }
        let has_shared_suh = loaded.layer_vecs[lp].shared_layer_suh.is_some();
        let Exl3LayerMlpTensors::SparseMoE { experts, .. } = &loaded.map.layers[lp].mlp else {
            continue;
        };
        let Some(e) = experts.iter().find(|ex| ex.expert_id == eid) else {
            continue;
        };
        let (gv, uv, dv) = (
            e.gate_proj.resolve_view(&loaded.st)?,
            e.up_proj.resolve_view(&loaded.st)?,
            e.down_proj.resolve_view(&loaded.st)?,
        );
        let extracted = match (gv, uv, dv) {
            (
                Glm53MatrixView::Trellis16x16 {
                    trellis: g_raw,
                    suh: g_suh_raw,
                    suh_dtype: g_suh_dt,
                    svh: g_svh_raw,
                    svh_dtype: g_svh_dt,
                    codebook: g_cb,
                    bits: g_bits,
                    in_features: hidden_dim,
                    out_features: inter_dim,
                    ..
                },
                Glm53MatrixView::Trellis16x16 {
                    trellis: u_raw,
                    svh: u_svh_raw,
                    svh_dtype: u_svh_dt,
                    codebook: u_cb,
                    bits: u_bits,
                    ..
                },
                Glm53MatrixView::Trellis16x16 {
                    trellis: d_raw,
                    suh: d_suh_raw,
                    suh_dtype: d_suh_dt,
                    svh: d_svh_raw,
                    svh_dtype: d_svh_dt,
                    codebook: d_cb,
                    bits: d_bits,
                    ..
                },
            ) => Some((
                g_raw.to_vec(),
                u_raw.to_vec(),
                d_raw.to_vec(),
                g_suh_raw,
                g_suh_dt,
                g_svh_raw,
                g_svh_dt,
                u_svh_raw,
                u_svh_dt,
                d_suh_raw,
                d_suh_dt,
                d_svh_raw,
                d_svh_dt,
                g_cb,
                u_cb,
                d_cb,
                g_bits,
                u_bits,
                d_bits,
                hidden_dim,
                inter_dim,
            )),
            (
                Glm53MatrixView::Unit128Trellis {
                    trellis: g_u,
                    suh: g_suh_raw,
                    suh_dtype: g_suh_dt,
                    svh: g_svh_raw,
                    svh_dtype: g_svh_dt,
                    codebook: g_cb,
                    bits: g_bits,
                    layout: g_lay,
                    in_features: hidden_dim,
                    out_features: inter_dim,
                    ..
                },
                Glm53MatrixView::Unit128Trellis {
                    trellis: u_u,
                    svh: u_svh_raw,
                    svh_dtype: u_svh_dt,
                    codebook: u_cb,
                    bits: u_bits,
                    layout: u_lay,
                    ..
                },
                Glm53MatrixView::Unit128Trellis {
                    trellis: d_u,
                    suh: d_suh_raw,
                    suh_dtype: d_suh_dt,
                    svh: d_svh_raw,
                    svh_dtype: d_svh_dt,
                    codebook: d_cb,
                    bits: d_bits,
                    layout: d_lay,
                    ..
                },
            ) => Some((
                repack_unit128_to_row_major_tiles(g_u, hidden_dim, inter_dim, g_bits, g_lay)?,
                repack_unit128_to_row_major_tiles(u_u, hidden_dim, inter_dim, u_bits, u_lay)?,
                repack_unit128_to_row_major_tiles(d_u, inter_dim, hidden_dim, d_bits, d_lay)?,
                g_suh_raw,
                g_suh_dt,
                g_svh_raw,
                g_svh_dt,
                u_svh_raw,
                u_svh_dt,
                d_suh_raw,
                d_suh_dt,
                d_svh_raw,
                d_svh_dt,
                g_cb,
                u_cb,
                d_cb,
                g_bits,
                u_bits,
                d_bits,
                hidden_dim,
                inter_dim,
            )),
            _ => None,
        };
        let Some((
            g_raw,
            u_raw,
            d_raw,
            g_suh_raw,
            g_suh_dt,
            g_svh_raw,
            g_svh_dt,
            u_svh_raw,
            u_svh_dt,
            d_suh_raw,
            d_suh_dt,
            d_svh_raw,
            d_svh_dt,
            g_cb,
            u_cb,
            d_cb,
            g_bits,
            u_bits,
            d_bits,
            hidden_dim,
            inter_dim,
        )) = extracted
        else {
            continue;
        };
        if g_cb != u_cb || g_cb != d_cb {
            continue;
        }
        let need_bytes = g_raw.len() + u_raw.len() + d_raw.len() + 192;
        if arena.remaining_bytes() < need_bytes {
            continue;
        }
        let suh_opt = if has_shared_suh {
            None
        } else {
            let mut v = vec![0.0f32; hidden_dim];
            decode_safetensors_vec_f32(g_suh_raw, g_suh_dt, &mut v)?;
            Some(v)
        };
        let mut svh_g = vec![0.0f32; inter_dim];
        let mut svh_u = vec![0.0f32; inter_dim];
        let mut suh_d = vec![0.0f32; inter_dim];
        let mut svh_d = vec![0.0f32; hidden_dim];
        decode_safetensors_vec_f32(g_svh_raw, g_svh_dt, &mut svh_g)?;
        decode_safetensors_vec_f32(u_svh_raw, u_svh_dt, &mut svh_u)?;
        decode_safetensors_vec_f32(d_suh_raw, d_suh_dt, &mut suh_d)?;
        decode_safetensors_vec_f32(d_svh_raw, d_svh_dt, &mut svh_d)?;
        let _ = arena.insert_expert_raw(
            il,
            eid,
            hidden_dim,
            inter_dim,
            g_cb,
            &g_raw,
            g_bits,
            &u_raw,
            u_bits,
            &d_raw,
            d_bits,
            suh_opt,
            svh_g,
            svh_u,
            suh_d,
            svh_d,
        );
    }

    loaded.zone_a_arena = if arena.total_expert_count() > 0 {
        Some(arena)
    } else {
        None
    };
    Ok(())
}

fn lookup_exl3_embedding_row_into(
    loaded: &Exl3LoadedBackend,
    cfg: &Glm53Config,
    tok: usize,
    scale_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if let Some(ref emb) = loaded.embedding {
        return emb.lookup_row_f32(tok, out);
    }
    if tok >= cfg.vocab_size || out.len() != cfg.n_embd {
        return Err(format!(
            "embedding lookup out of bounds tok={tok} vocab={} out={}",
            cfg.vocab_size,
            out.len()
        ));
    }
    let view = loaded.map.token_embd.resolve_view(&loaded.st)?;
    match view {
        Glm53MatrixView::Dense { data, dtype, .. } => {
            let row_b = cfg.n_embd * dtype.elem_bytes();
            let off = tok * row_b;
            decode_safetensors_vec_f32(&data[off..off + row_b], dtype, out)
        }
        Glm53MatrixView::Int8G64 {
            weights,
            scales,
            scale_dtype,
            group_size,
            ..
        } => {
            let groups = cfg.n_embd / group_size;
            let row_q = &weights[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
            let s_row_b = groups * scale_dtype.elem_bytes();
            let s_slice = &mut scale_scratch[..groups];
            decode_safetensors_vec_f32(
                &scales[tok * s_row_b..(tok + 1) * s_row_b],
                scale_dtype,
                s_slice,
            )?;
            for g in 0..groups {
                let s = s_slice[g];
                let base = g * group_size;
                for i in 0..group_size {
                    out[base + i] = (row_q[base + i] as i8 as f32) * s;
                }
            }
            Ok(())
        }
        Glm53MatrixView::MxFp8 {
            weights,
            e8m0,
            group_size,
            ..
        } => {
            let groups = cfg.n_embd / group_size;
            let row_q = &weights[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
            let row_e = &e8m0[tok * groups..(tok + 1) * groups];
            decode_mxfp8_row_scalar(row_q, row_e, out)
        }
        Glm53MatrixView::Fp8E4m3Block128 {
            weights,
            scale_inv,
            scale_dtype,
            ..
        } => {
            let s_rows = cfg.vocab_size.div_ceil(128);
            let s_cols = cfg.n_embd.div_ceil(128);
            let s_len = s_rows * s_cols;
            if scale_scratch.len() < s_len {
                return Err("embedding FP8 scale scratch too small".to_string());
            }
            decode_safetensors_vec_f32(scale_inv, scale_dtype, &mut scale_scratch[..s_len])?;
            let row_q = &weights[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
            decode_fp8_e4m3_block128_row_scalar(
                row_q,
                tok,
                cfg.n_embd,
                &scale_scratch[..s_len],
                out,
            )
        }
        Glm53MatrixView::Trellis16x16 { .. } | Glm53MatrixView::Unit128Trellis { .. } => {
            Err("Trellis token_embd row lookup unsupported".to_string())
        }
    }
}

fn lookup_v4_embedding_row_into(
    loaded: &Exlr8V4LoadedBackend,
    cfg: &Glm53Config,
    tok: usize,
    scale_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    if let Some(ref emb) = loaded.embedding {
        return emb.lookup_row_f32(tok, out);
    }
    if tok >= cfg.vocab_size || out.len() != cfg.n_embd {
        return Err(format!(
            "exlr8 v4 embedding lookup out of bounds tok={tok} vocab={} out={}",
            cfg.vocab_size,
            out.len()
        ));
    }
    let vst = loaded
        .rel
        .vocab_model
        .as_ref()
        .ok_or_else(|| "exlr8 v4 missing vocab model".to_string())?;
    let vt = loaded
        .rel
        .vocab_tensors
        .as_ref()
        .ok_or_else(|| "exlr8 v4 missing vocab tensors".to_string())?;
    let view = vt.embed_tokens.resolve_view(vst)?;
    match view {
        Glm53MatrixView::Dense { data, dtype, .. } => {
            let row_b = cfg.n_embd * dtype.elem_bytes();
            let off = tok * row_b;
            decode_safetensors_vec_f32(&data[off..off + row_b], dtype, out)
        }
        Glm53MatrixView::Int8G64 {
            weights,
            scales,
            scale_dtype,
            group_size,
            ..
        } => {
            let groups = cfg.n_embd / group_size;
            let row_q = &weights[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
            let s_row_b = groups * scale_dtype.elem_bytes();
            let s_slice = &mut scale_scratch[..groups];
            decode_safetensors_vec_f32(
                &scales[tok * s_row_b..(tok + 1) * s_row_b],
                scale_dtype,
                s_slice,
            )?;
            for g in 0..groups {
                let s = s_slice[g];
                let base = g * group_size;
                for i in 0..group_size {
                    out[base + i] = (row_q[base + i] as i8 as f32) * s;
                }
            }
            Ok(())
        }
        Glm53MatrixView::MxFp8 {
            weights,
            e8m0,
            group_size,
            ..
        } => {
            let groups = cfg.n_embd / group_size;
            let row_q = &weights[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
            let row_e = &e8m0[tok * groups..(tok + 1) * groups];
            decode_mxfp8_row_scalar(row_q, row_e, out)
        }
        Glm53MatrixView::Fp8E4m3Block128 {
            weights,
            scale_inv,
            scale_dtype,
            ..
        } => {
            let s_rows = cfg.vocab_size.div_ceil(128);
            let s_cols = cfg.n_embd.div_ceil(128);
            let s_len = s_rows * s_cols;
            if scale_scratch.len() < s_len {
                return Err("exlr8 v4 embedding FP8 scale scratch too small".to_string());
            }
            decode_safetensors_vec_f32(scale_inv, scale_dtype, &mut scale_scratch[..s_len])?;
            let row_q = &weights[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
            decode_fp8_e4m3_block128_row_scalar(
                row_q,
                tok,
                cfg.n_embd,
                &scale_scratch[..s_len],
                out,
            )
        }
        Glm53MatrixView::Trellis16x16 { .. } | Glm53MatrixView::Unit128Trellis { .. } => {
            Err("Trellis token_embd row lookup unsupported".to_string())
        }
    }
}

fn lookup_backend_embedding_row_into(
    backend: CpuMoeBackendRef<'_>,
    cfg: &Glm53Config,
    tok: usize,
    scale_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    match backend {
        CpuMoeBackendRef::Exl3(b) => {
            lookup_exl3_embedding_row_into(b, cfg, tok, scale_scratch, out)
        }
        CpuMoeBackendRef::Exlr8V4(b) => {
            lookup_v4_embedding_row_into(b, cfg, tok, scale_scratch, out)
        }
    }
}

fn eval_spec_matvec_into(
    st: &SafetensorsModel,
    spec: &Glm53MatrixSpec,
    x: &[f32],
    x_rot_scratch: &mut [f32],
    z_scratch: &mut [f32],
    suh_scratch: &mut [f32],
    svh_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    let view = spec.resolve_view(st)?;
    eval_matrix_view_cpu_into(
        &view,
        x,
        x_rot_scratch,
        z_scratch,
        suh_scratch,
        svh_scratch,
        out,
    )
}

fn eval_single_cpu_expert_into(
    loaded: &Exl3LoadedBackend,
    layer_idx: usize,
    expert_id: usize,
    x_norm: &[f32],
    shared_xrot: Option<&[f32]>,
    ws: &mut ExpertWorkerScratch,
) -> Result<(), String> {
    let n_embd = x_norm.len();
    ws.out[..n_embd].fill(0.0);
    if let Some(ref arena) = loaded.zone_a_arena {
        if let Some(zv) = arena.get_expert(layer_idx, expert_id) {
            let inter = zv.inter_dim;
            if let Some(xr) = shared_xrot {
                exl3_fused_gate_up_silu_from_xrot_swizzled(
                    zv.gate_swizzled,
                    zv.up_swizzled,
                    zv.svh_gate,
                    zv.svh_up,
                    zv.hidden_dim,
                    inter,
                    zv.gate_bits,
                    zv.up_bits,
                    zv.codebook,
                    xr,
                    &mut ws.act[..inter],
                )?;
            } else if let Some(suh) = zv.suh {
                exl3_fused_gate_up_silu_swizzled_into(
                    zv.gate_swizzled,
                    zv.up_swizzled,
                    suh,
                    zv.svh_gate,
                    zv.svh_up,
                    zv.hidden_dim,
                    inter,
                    zv.gate_bits,
                    zv.up_bits,
                    zv.codebook,
                    x_norm,
                    &mut ws.x_rot,
                    &mut ws.act[..inter],
                )?;
            } else {
                return Err(format!(
                    "Zone-A expert layer={layer_idx} eid={expert_id} missing suh"
                ));
            }
            return exl3_trellis_matvec_swizzled_into(
                zv.down_swizzled,
                zv.suh_down,
                zv.svh_down,
                inter,
                zv.hidden_dim,
                zv.down_bits,
                zv.codebook,
                &ws.act[..inter],
                &mut ws.down_rot,
                &mut ws.down_z,
                &mut ws.out[..n_embd],
            );
        }
    }

    let layer_spec = loaded
        .map
        .layers
        .get(layer_idx)
        .ok_or_else(|| format!("layer {layer_idx} out of range"))?;
    let Exl3LayerMlpTensors::SparseMoE { experts, .. } = &layer_spec.mlp else {
        return Err(format!("layer {layer_idx} is not SparseMoE"));
    };
    let exp = experts
        .get(expert_id)
        .ok_or_else(|| format!("missing expert spec layer={layer_idx} eid={expert_id}"))?;
    let inter = exp.gate_proj.out_features();
    eval_spec_matvec_into(
        &loaded.st,
        &exp.gate_proj,
        x_norm,
        &mut ws.x_rot,
        &mut ws.gate_z,
        &mut ws.suh_tmp,
        &mut ws.svh_tmp,
        &mut ws.act[..inter],
    )?;
    eval_spec_matvec_into(
        &loaded.st,
        &exp.up_proj,
        x_norm,
        &mut ws.x_rot,
        &mut ws.up_z,
        &mut ws.suh_tmp,
        &mut ws.svh_tmp,
        &mut ws.down_rot[..inter],
    )?;
    for i in 0..inter {
        ws.act[i] = silu_f32(ws.act[i]) * ws.down_rot[i];
    }
    eval_spec_matvec_into(
        &loaded.st,
        &exp.down_proj,
        &ws.act[..inter],
        &mut ws.down_rot,
        &mut ws.down_z,
        &mut ws.suh_tmp,
        &mut ws.svh_tmp,
        &mut ws.out[..n_embd],
    )
}

const MAX_UNIT128_PER_EXPERT: usize = 64;

fn eval_single_v4_cpu_expert_into(
    loaded: &Exlr8V4LoadedBackend,
    layer_idx: usize,
    shared: bool,
    expert_id: usize,
    x_signed_fwht: &[f32],
    ws: &mut ExpertWorkerScratch,
) -> Result<(), String> {
    let eidx = loaded
        .rel
        .expert_index(layer_idx)
        .ok_or_else(|| format!("exlr8 v4 missing expert index for layer {layer_idx}"))?;
    let hidden_dim = eidx.hidden_dim;
    let inter_dim = eidx.inter_dim;
    let n_units = eidx.n_units;
    let n_blocks = eidx.n_blocks_in;
    if n_units == 0 || n_units > MAX_UNIT128_PER_EXPERT {
        return Err(format!(
            "exlr8 v4 L{layer_idx} n_units={n_units} out of range 1..={MAX_UNIT128_PER_EXPERT}"
        ));
    }
    let signs_out = eidx.signs_out_raw()?;
    ws.out[..hidden_dim].fill(0.0);

    let empty_slice = Exlr8UnitSlice {
        bytes: &[],
        bits: 4,
        codebook: TrellisCodebook::Mul1E4m3,
    };
    let mut g_units = [empty_slice; MAX_UNIT128_PER_EXPERT];
    let mut u_units = [empty_slice; MAX_UNIT128_PER_EXPERT];
    let mut d_units = [empty_slice; MAX_UNIT128_PER_EXPERT];

    if !shared {
        if let Some(ref arena) = loaded.zone_a_arena {
            if let Some(zv) = arena.fill_unit128_expert_slices(
                layer_idx,
                expert_id,
                &mut g_units[..n_units],
                &mut u_units[..n_units],
                &mut d_units[..n_units],
            ) {
                let nu = zv.n_units;
                exl3_unit128_fused_gate_up_silu_mixed_into(
                    &g_units[..nu],
                    &u_units[..nu],
                    x_signed_fwht,
                    zv.su_block_gate,
                    zv.gate_unit_su_idx,
                    zv.su_block_up,
                    zv.up_unit_su_idx,
                    zv.svh_gate,
                    zv.svh_up,
                    hidden_dim,
                    inter_dim,
                    &mut ws.x_rot,
                    &mut ws.x_rot_aux,
                    &mut ws.act[..inter_dim],
                )?;
                return exl3_unit128_down_proj_bytes_into(
                    &d_units[..nu],
                    zv.suh_down,
                    zv.sv_block_down,
                    signs_out,
                    inter_dim,
                    hidden_dim,
                    &ws.act[..inter_dim],
                    &mut ws.down_rot,
                    &mut ws.down_z,
                    &mut ws.out[..hidden_dim],
                );
            }
        }
    }

    let mut g_su_idx = [0u8; MAX_UNIT128_PER_EXPERT];
    let mut u_su_idx = [0u8; MAX_UNIT128_PER_EXPERT];
    let mut g_bits_seen = [0u8; 8];
    let mut n_g_bits = 0usize;
    let mut u_bits_seen = [0u8; 8];
    let mut n_u_bits = 0usize;

    for u in 0..n_units {
        let gb = loaded
            .rel
            .resolve_expert_unit(layer_idx, shared, expert_id, EXLR8_PROJ_GATE, u)?;
        g_units[u] = Exlr8UnitSlice::from(gb);
        let g_pos = if let Some(p) = g_bits_seen[..n_g_bits].iter().position(|&b| b == gb.bits) {
            p
        } else {
            let p = n_g_bits;
            if p * n_blocks + n_blocks > ws.su_block_gate.len() || p >= g_bits_seen.len() {
                return Err(format!("exlr8 v4 L{layer_idx} too many distinct gate widths"));
            }
            g_bits_seen[p] = gb.bits;
            n_g_bits += 1;
            eidx.decode_gate_up_su_block_f32(
                shared,
                gb.bits,
                false,
                expert_id,
                loaded.rel.qheal.as_ref(),
                &mut ws.su_block_gate[p * n_blocks..(p + 1) * n_blocks],
            )?;
            p
        };
        g_su_idx[u] = g_pos as u8;
        eidx.decode_gate_up_svh_unit_f32(
            shared,
            gb.bits,
            false,
            expert_id,
            u,
            loaded.rel.qheal.as_ref(),
            &mut ws.svh_tmp[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
        )?;

        let ub = loaded
            .rel
            .resolve_expert_unit(layer_idx, shared, expert_id, EXLR8_PROJ_UP, u)?;
        u_units[u] = Exlr8UnitSlice::from(ub);
        let u_pos = if let Some(p) = u_bits_seen[..n_u_bits].iter().position(|&b| b == ub.bits) {
            p
        } else {
            let p = n_u_bits;
            if p * n_blocks + n_blocks > ws.su_block_up.len() || p >= u_bits_seen.len() {
                return Err(format!("exlr8 v4 L{layer_idx} too many distinct up widths"));
            }
            u_bits_seen[p] = ub.bits;
            n_u_bits += 1;
            eidx.decode_gate_up_su_block_f32(
                shared,
                ub.bits,
                true,
                expert_id,
                loaded.rel.qheal.as_ref(),
                &mut ws.su_block_up[p * n_blocks..(p + 1) * n_blocks],
            )?;
            p
        };
        u_su_idx[u] = u_pos as u8;
        eidx.decode_gate_up_svh_unit_f32(
            shared,
            ub.bits,
            true,
            expert_id,
            u,
            loaded.rel.qheal.as_ref(),
            &mut ws.svh_up_tmp[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
        )?;

        let db = loaded
            .rel
            .resolve_expert_unit(layer_idx, shared, expert_id, EXLR8_PROJ_DOWN, u)?;
        d_units[u] = Exlr8UnitSlice::from(db);
    }

    exl3_unit128_fused_gate_up_silu_mixed_into(
        &g_units[..n_units],
        &u_units[..n_units],
        x_signed_fwht,
        &ws.su_block_gate[..n_g_bits * n_blocks],
        &g_su_idx[..n_units],
        &ws.su_block_up[..n_u_bits * n_blocks],
        &u_su_idx[..n_units],
        &ws.svh_tmp[..inter_dim],
        &ws.svh_up_tmp[..inter_dim],
        hidden_dim,
        inter_dim,
        &mut ws.x_rot,
        &mut ws.x_rot_aux,
        &mut ws.act[..inter_dim],
    )?;

    let down_bits = d_units[0].bits;
    eidx.decode_down_suh_f32(
        shared,
        down_bits,
        expert_id,
        loaded.rel.qheal.as_ref(),
        &mut ws.suh_tmp[..inter_dim],
    )?;
    eidx.decode_down_sv_block_f32(
        shared,
        down_bits,
        expert_id,
        loaded.rel.qheal.as_ref(),
        &mut ws.sv_block_down[..n_blocks],
    )?;
    exl3_unit128_down_proj_bytes_into(
        &d_units[..n_units],
        &ws.suh_tmp[..inter_dim],
        &ws.sv_block_down[..n_blocks],
        signs_out,
        inter_dim,
        hidden_dim,
        &ws.act[..inter_dim],
        &mut ws.down_rot,
        &mut ws.down_z,
        &mut ws.out[..hidden_dim],
    )
}

struct PreparedV4Expert<'a> {
    n_units: usize,
    hidden_dim: usize,
    inter_dim: usize,
    g_units: [Exlr8UnitSlice<'a>; MAX_UNIT128_PER_EXPERT],
    u_units: [Exlr8UnitSlice<'a>; MAX_UNIT128_PER_EXPERT],
    d_units: [Exlr8UnitSlice<'a>; MAX_UNIT128_PER_EXPERT],
    su_block_gate: &'a [f32],
    g_su_idx: [u8; MAX_UNIT128_PER_EXPERT],
    su_block_up: &'a [f32],
    u_su_idx: [u8; MAX_UNIT128_PER_EXPERT],
    svh_gate: &'a [f32],
    svh_up: &'a [f32],
    suh_down: &'a [f32],
    sv_block_down: &'a [f32],
    signs_out: &'a [u8],
}

fn prepare_v4_expert_into<'a>(
    loaded: &'a Exlr8V4LoadedBackend,
    layer_idx: usize,
    expert_id: usize,
    meta: &'a mut V4ExpertMetaSlot,
) -> Result<PreparedV4Expert<'a>, String> {
    let eidx = loaded
        .rel
        .expert_index(layer_idx)
        .ok_or_else(|| format!("exlr8 v4 missing expert index for layer {layer_idx}"))?;
    let hidden_dim = eidx.hidden_dim;
    let inter_dim = eidx.inter_dim;
    let n_units = eidx.n_units;
    let n_blocks = eidx.n_blocks_in;
    if n_units == 0 || n_units > MAX_UNIT128_PER_EXPERT {
        return Err(format!(
            "exlr8 v4 L{layer_idx} n_units={n_units} out of range 1..={MAX_UNIT128_PER_EXPERT}"
        ));
    }
    let signs_out = eidx.signs_out_raw()?;
    let empty_slice = Exlr8UnitSlice {
        bytes: &[],
        bits: 4,
        codebook: TrellisCodebook::Mul1E4m3,
    };
    let mut g_units = [empty_slice; MAX_UNIT128_PER_EXPERT];
    let mut u_units = [empty_slice; MAX_UNIT128_PER_EXPERT];
    let mut d_units = [empty_slice; MAX_UNIT128_PER_EXPERT];
    let mut g_su_idx = [0u8; MAX_UNIT128_PER_EXPERT];
    let mut u_su_idx = [0u8; MAX_UNIT128_PER_EXPERT];

    if let Some(ref arena) = loaded.zone_a_arena {
        if let Some(zv) = arena.fill_unit128_expert_slices(
            layer_idx,
            expert_id,
            &mut g_units[..n_units],
            &mut u_units[..n_units],
            &mut d_units[..n_units],
        ) {
            let nu = zv.n_units;
            g_su_idx[..nu].copy_from_slice(&zv.gate_unit_su_idx[..nu]);
            u_su_idx[..nu].copy_from_slice(&zv.up_unit_su_idx[..nu]);
            return Ok(PreparedV4Expert {
                n_units: nu,
                hidden_dim,
                inter_dim,
                g_units,
                u_units,
                d_units,
                su_block_gate: zv.su_block_gate,
                g_su_idx,
                su_block_up: zv.su_block_up,
                u_su_idx,
                svh_gate: zv.svh_gate,
                svh_up: zv.svh_up,
                suh_down: zv.suh_down,
                sv_block_down: zv.sv_block_down,
                signs_out,
            });
        }
    }

    let mut g_bits_seen = [0u8; 8];
    let mut n_g_bits = 0usize;
    let mut u_bits_seen = [0u8; 8];
    let mut n_u_bits = 0usize;

    for u in 0..n_units {
        let gb = loaded
            .rel
            .resolve_expert_unit(layer_idx, false, expert_id, EXLR8_PROJ_GATE, u)?;
        g_units[u] = Exlr8UnitSlice::from(gb);
        let g_pos = if let Some(p) = g_bits_seen[..n_g_bits].iter().position(|&b| b == gb.bits) {
            p
        } else {
            let p = n_g_bits;
            if p * n_blocks + n_blocks > meta.su_block_gate.len() || p >= g_bits_seen.len() {
                return Err(format!("exlr8 v4 L{layer_idx} too many distinct gate widths"));
            }
            g_bits_seen[p] = gb.bits;
            n_g_bits += 1;
            eidx.decode_gate_up_su_block_f32(
                false,
                gb.bits,
                false,
                expert_id,
                loaded.rel.qheal.as_ref(),
                &mut meta.su_block_gate[p * n_blocks..(p + 1) * n_blocks],
            )?;
            p
        };
        g_su_idx[u] = g_pos as u8;
        eidx.decode_gate_up_svh_unit_f32(
            false,
            gb.bits,
            false,
            expert_id,
            u,
            loaded.rel.qheal.as_ref(),
            &mut meta.svh_gate[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
        )?;

        let ub = loaded
            .rel
            .resolve_expert_unit(layer_idx, false, expert_id, EXLR8_PROJ_UP, u)?;
        u_units[u] = Exlr8UnitSlice::from(ub);
        let u_pos = if let Some(p) = u_bits_seen[..n_u_bits].iter().position(|&b| b == ub.bits) {
            p
        } else {
            let p = n_u_bits;
            if p * n_blocks + n_blocks > meta.su_block_up.len() || p >= u_bits_seen.len() {
                return Err(format!("exlr8 v4 L{layer_idx} too many distinct up widths"));
            }
            u_bits_seen[p] = ub.bits;
            n_u_bits += 1;
            eidx.decode_gate_up_su_block_f32(
                false,
                ub.bits,
                true,
                expert_id,
                loaded.rel.qheal.as_ref(),
                &mut meta.su_block_up[p * n_blocks..(p + 1) * n_blocks],
            )?;
            p
        };
        u_su_idx[u] = u_pos as u8;
        eidx.decode_gate_up_svh_unit_f32(
            false,
            ub.bits,
            true,
            expert_id,
            u,
            loaded.rel.qheal.as_ref(),
            &mut meta.svh_up[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
        )?;

        let db = loaded
            .rel
            .resolve_expert_unit(layer_idx, false, expert_id, EXLR8_PROJ_DOWN, u)?;
        d_units[u] = Exlr8UnitSlice::from(db);
    }

    let down_bits = d_units[0].bits;
    eidx.decode_down_suh_f32(
        false,
        down_bits,
        expert_id,
        loaded.rel.qheal.as_ref(),
        &mut meta.suh_down[..inter_dim],
    )?;
    eidx.decode_down_sv_block_f32(
        false,
        down_bits,
        expert_id,
        loaded.rel.qheal.as_ref(),
        &mut meta.sv_block_down[..n_blocks],
    )?;

    Ok(PreparedV4Expert {
        n_units,
        hidden_dim,
        inter_dim,
        g_units,
        u_units,
        d_units,
        su_block_gate: &meta.su_block_gate[..n_g_bits * n_blocks],
        g_su_idx,
        su_block_up: &meta.su_block_up[..n_u_bits * n_blocks],
        u_su_idx,
        svh_gate: &meta.svh_gate[..inter_dim],
        svh_up: &meta.svh_up[..inter_dim],
        suh_down: &meta.suh_down[..inter_dim],
        sv_block_down: &meta.sv_block_down[..n_blocks],
        signs_out,
    })
}

#[derive(Clone, Copy, Default)]
struct UnitSliceTask {
    expert_idx: usize,
    u_start: usize,
    u_end: usize,
    partial_row_base: usize,
}

#[derive(Clone, Copy, Debug)]
struct CpuMoeTune {
    za_slices: usize,
    opt_split_max: usize,
    prefetch_hint: Exlr8PrefetchHint,
}

impl CpuMoeTune {
    #[inline]
    const fn from_runtime(rt: &Glm53RuntimeConfig) -> Self {
        Self {
            za_slices: rt.za_slices,
            opt_split_max: rt.opt_split_max,
            prefetch_hint: rt.prefetch_hint,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_v4_cpu_expert_group_into_rows(
    loaded: &Exlr8V4LoadedBackend,
    layer_idx: usize,
    expert_id: usize,
    token_indices: &[usize],
    host_xrot: &[f32],
    n_embd: usize,
    ws: &mut ExpertWorkerScratch,
    bslot: &mut PrefillWorkerBatchSlot,
    dst_rows: &mut [f32],
    prefetch_hint: Exlr8PrefetchHint,
) -> Result<(), String> {
    if token_indices.is_empty() {
        return Ok(());
    }
    if dst_rows.len() < token_indices.len().saturating_mul(n_embd) {
        return Err(format!(
            "exlr8 v4 dst_rows len {} < {}x{}",
            dst_rows.len(),
            token_indices.len(),
            n_embd
        ));
    }
    if token_indices.len() == 1 {
        let ti = token_indices[0];
        let xr = &host_xrot[ti * n_embd..(ti + 1) * n_embd];
        eval_single_v4_cpu_expert_into(loaded, layer_idx, false, expert_id, xr, ws)?;
        dst_rows[..n_embd].copy_from_slice(&ws.out[..n_embd]);
        return Ok(());
    }

    let eidx = loaded
        .rel
        .expert_index(layer_idx)
        .ok_or_else(|| format!("exlr8 v4 missing expert index for layer {layer_idx}"))?;
    let hidden_dim = eidx.hidden_dim;
    let inter_dim = eidx.inter_dim;
    let n_units = eidx.n_units;
    let n_blocks = eidx.n_blocks_in;
    if n_units == 0 || n_units > MAX_UNIT128_PER_EXPERT {
        return Err(format!(
            "exlr8 v4 L{layer_idx} n_units={n_units} out of range 1..={MAX_UNIT128_PER_EXPERT}"
        ));
    }
    if hidden_dim != n_embd {
        return Err(format!(
            "exlr8 v4 L{layer_idx} hidden_dim={hidden_dim} != n_embd={n_embd}"
        ));
    }
    let signs_out = eidx.signs_out_raw()?;
    let empty_slice = Exlr8UnitSlice {
        bytes: &[],
        bits: 4,
        codebook: TrellisCodebook::Mul1E4m3,
    };
    let mut g_units = [empty_slice; MAX_UNIT128_PER_EXPERT];
    let mut u_units = [empty_slice; MAX_UNIT128_PER_EXPERT];
    let mut d_units = [empty_slice; MAX_UNIT128_PER_EXPERT];

    if let Some(ref arena) = loaded.zone_a_arena {
        if let Some(zv) = arena.fill_unit128_expert_slices(
            layer_idx,
            expert_id,
            &mut g_units[..n_units],
            &mut u_units[..n_units],
            &mut d_units[..n_units],
        ) {
            let nu = zv.n_units;
            exl3_unit128_expert_prefill_into(
                &g_units[..nu],
                &u_units[..nu],
                &d_units[..nu],
                host_xrot,
                token_indices,
                zv.su_block_gate,
                zv.gate_unit_su_idx,
                zv.su_block_up,
                zv.up_unit_su_idx,
                zv.svh_gate,
                zv.svh_up,
                zv.suh_down,
                zv.sv_block_down,
                signs_out,
                hidden_dim,
                inter_dim,
                &mut bslot.scratch,
                &mut bslot.prefill_scratch,
                dst_rows,
                prefetch_hint,
            )?;
            return Ok(());
        }
    }

    let mut g_su_idx = [0u8; MAX_UNIT128_PER_EXPERT];
    let mut u_su_idx = [0u8; MAX_UNIT128_PER_EXPERT];
    let mut g_bits_seen = [0u8; 8];
    let mut n_g_bits = 0usize;
    let mut u_bits_seen = [0u8; 8];
    let mut n_u_bits = 0usize;

    for u in 0..n_units {
        let gb = loaded
            .rel
            .resolve_expert_unit(layer_idx, false, expert_id, EXLR8_PROJ_GATE, u)?;
        g_units[u] = Exlr8UnitSlice::from(gb);
        let g_pos = if let Some(p) = g_bits_seen[..n_g_bits].iter().position(|&b| b == gb.bits) {
            p
        } else {
            let p = n_g_bits;
            if p * n_blocks + n_blocks > ws.su_block_gate.len() || p >= g_bits_seen.len() {
                return Err(format!("exlr8 v4 L{layer_idx} too many distinct gate widths"));
            }
            g_bits_seen[p] = gb.bits;
            n_g_bits += 1;
            eidx.decode_gate_up_su_block_f32(
                false,
                gb.bits,
                false,
                expert_id,
                loaded.rel.qheal.as_ref(),
                &mut ws.su_block_gate[p * n_blocks..(p + 1) * n_blocks],
            )?;
            p
        };
        g_su_idx[u] = g_pos as u8;
        eidx.decode_gate_up_svh_unit_f32(
            false,
            gb.bits,
            false,
            expert_id,
            u,
            loaded.rel.qheal.as_ref(),
            &mut ws.svh_tmp[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
        )?;

        let ub = loaded
            .rel
            .resolve_expert_unit(layer_idx, false, expert_id, EXLR8_PROJ_UP, u)?;
        u_units[u] = Exlr8UnitSlice::from(ub);
        let u_pos = if let Some(p) = u_bits_seen[..n_u_bits].iter().position(|&b| b == ub.bits) {
            p
        } else {
            let p = n_u_bits;
            if p * n_blocks + n_blocks > ws.su_block_up.len() || p >= u_bits_seen.len() {
                return Err(format!("exlr8 v4 L{layer_idx} too many distinct up widths"));
            }
            u_bits_seen[p] = ub.bits;
            n_u_bits += 1;
            eidx.decode_gate_up_su_block_f32(
                false,
                ub.bits,
                true,
                expert_id,
                loaded.rel.qheal.as_ref(),
                &mut ws.su_block_up[p * n_blocks..(p + 1) * n_blocks],
            )?;
            p
        };
        u_su_idx[u] = u_pos as u8;
        eidx.decode_gate_up_svh_unit_f32(
            false,
            ub.bits,
            true,
            expert_id,
            u,
            loaded.rel.qheal.as_ref(),
            &mut ws.svh_up_tmp[u * EXL3_HADAMARD_DIM..(u + 1) * EXL3_HADAMARD_DIM],
        )?;

        let db = loaded
            .rel
            .resolve_expert_unit(layer_idx, false, expert_id, EXLR8_PROJ_DOWN, u)?;
        d_units[u] = Exlr8UnitSlice::from(db);
    }

    let down_bits = d_units[0].bits;
    eidx.decode_down_suh_f32(
        false,
        down_bits,
        expert_id,
        loaded.rel.qheal.as_ref(),
        &mut ws.suh_tmp[..inter_dim],
    )?;
    eidx.decode_down_sv_block_f32(
        false,
        down_bits,
        expert_id,
        loaded.rel.qheal.as_ref(),
        &mut ws.sv_block_down[..n_blocks],
    )?;

    exl3_unit128_expert_prefill_into(
        &g_units[..n_units],
        &u_units[..n_units],
        &d_units[..n_units],
        host_xrot,
        token_indices,
        &ws.su_block_gate[..n_g_bits * n_blocks],
        &g_su_idx[..n_units],
        &ws.su_block_up[..n_u_bits * n_blocks],
        &u_su_idx[..n_units],
        &ws.svh_tmp[..inter_dim],
        &ws.svh_up_tmp[..inter_dim],
        &ws.suh_tmp[..inter_dim],
        &ws.sv_block_down[..n_blocks],
        signs_out,
        hidden_dim,
        inter_dim,
        &mut bslot.scratch,
        &mut bslot.prefill_scratch,
        dst_rows,
        prefetch_hint,
    )?;
    Ok(())
}

#[inline]
fn try_inc_bounded(counter: &AtomicUsize, cap: usize) -> bool {
    if cap == 0 {
        return false;
    }
    let mut cur = counter.load(Ordering::Relaxed);
    while cur < cap {
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
    false
}

#[inline]
fn try_acquire_optane_slot(
    sub: &AtomicUsize,
    sub_cap: usize,
    tot: &AtomicUsize,
    tot_cap: usize,
) -> bool {
    if !try_inc_bounded(tot, tot_cap) {
        return false;
    }
    if try_inc_bounded(sub, sub_cap) {
        return true;
    }
    tot.fetch_sub(1, Ordering::AcqRel);
    false
}

fn eval_single_backend_cpu_expert_into(
    backend: CpuMoeBackendRef<'_>,
    layer_idx: usize,
    expert_id: usize,
    x_norm: &[f32],
    shared_xrot: Option<&[f32]>,
    ws: &mut ExpertWorkerScratch,
) -> Result<(), String> {
    match backend {
        CpuMoeBackendRef::Exl3(loaded) => {
            eval_single_cpu_expert_into(loaded, layer_idx, expert_id, x_norm, shared_xrot, ws)
        }
        CpuMoeBackendRef::Exlr8V4(loaded) => {
            let xr = shared_xrot.ok_or_else(|| {
                format!("exlr8 v4 layer {layer_idx} missing pre-rotated x_signed_fwht")
            })?;
            eval_single_v4_cpu_expert_into(loaded, layer_idx, false, expert_id, xr, ws)
        }
    }
}

#[inline]
fn ddr_slices_per_expert(n_ddr: usize, n_units: usize, za_slices_override: usize) -> usize {
    if n_ddr == 0 || n_units < 2 {
        return 1;
    }
    let max_s = (64 / n_ddr).clamp(1, n_units);
    if za_slices_override > 0 {
        return za_slices_override.clamp(1, max_s);
    }
    let auto_s = if n_ddr >= 10 {
        1
    } else if n_ddr >= 5 {
        2
    } else if n_ddr >= 3 {
        3
    } else {
        4
    };
    auto_s.clamp(1, max_s)
}

#[inline]
fn optane_slices_per_expert(n_pool: usize, n_units: usize, opt_split_max: usize) -> usize {
    if opt_split_max > 0 && n_pool >= 1 && n_pool <= opt_split_max && n_units >= 8 {
        2
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_cpu_moe_imc_zero_alloc(
    backend: CpuMoeBackendRef<'_>,
    worker_pool: Option<&PinnedWorkerPool>,
    imc: &mut ImcScheduler,
    dax_dec: DaxStepDecision,
    tune: CpuMoeTune,
    layer_idx: usize,
    x_norm: &[f32],
    shared_xrot: Option<&[f32]>,
    jobs: &[CpuExpertJob],
    slots: &mut [ExpertWorkerScratch],
    batch_slots: &mut [PrefillWorkerBatchSlot],
    meta_slots: &mut [V4ExpertMetaSlot],
    unit_partials: &mut Vec<f32>,
    out_accum: &mut [f32],
    add_into_existing: bool,
) -> Result<(u64, u64), String> {
    let n_embd = x_norm.len();
    if !add_into_existing {
        out_accum[..n_embd].fill(0.0);
    }
    if jobs.is_empty() {
        return Ok((0, 0));
    }
    let t_wall = Instant::now();
    let n_ordered = jobs.len().min(MAX_ROUTED_PER_TOKEN);
    let mut ordered_jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
    ordered_jobs[..n_ordered].copy_from_slice(&jobs[..n_ordered]);
    ordered_jobs[..n_ordered].sort_unstable_by_key(|j| j.expert_id);
    let ordered = &ordered_jobs[..n_ordered];

    let mut ddr_jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
    let mut pool_jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
    let mut pmem0_jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
    let mut n_ddr = 0usize;
    let mut n_pool = 0usize;
    let mut n_pmem0 = 0usize;

    for &job in ordered {
        match job.tier {
            Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                if n_ddr < MAX_ROUTED_PER_TOKEN {
                    ddr_jobs[n_ddr] = job;
                    n_ddr += 1;
                }
            }
            Exlr8PlacementTier::OptanePool => {
                if n_pool < MAX_ROUTED_PER_TOKEN {
                    pool_jobs[n_pool] = job;
                    n_pool += 1;
                }
            }
            Exlr8PlacementTier::OptanePmem0 => {
                if n_pmem0 < MAX_ROUTED_PER_TOKEN {
                    pmem0_jobs[n_pmem0] = job;
                    n_pmem0 += 1;
                }
            }
        }
    }

    let plan = imc.plan(n_ddr as u16, n_pool as u16, n_pmem0 as u16, dax_dec);
    if plan.halted_by_thermal && (n_pool > 0 || n_pmem0 > 0) {
        return Err(format!(
            "Optane DAX thermal halt at layer {layer_idx}: {n_pool} pool + {n_pmem0} pmem0 experts blocked"
        ));
    }
    let cfg_imc = imc.config();
    let concurrent_ddr_cap = (cfg_imc.concurrent_ddr_max as usize).max(1);
    let burst_ddr_cap = (cfg_imc.total_workers as usize).max(concurrent_ddr_cap);
    let dax_cold_cap = if plan.halted_by_thermal {
        0
    } else {
        (dax_dec.allowed_cold_experts as usize).max(1)
    };
    let concurrent_pool_cap = if plan.halted_by_thermal {
        0
    } else {
        (cfg_imc.concurrent_pool_max as usize).min(dax_cold_cap)
    };
    let concurrent_pmem0_cap = if plan.halted_by_thermal {
        0
    } else {
        (cfg_imc.concurrent_pmem0_max as usize).min(dax_cold_cap)
    };
    let concurrent_optane_cap = if plan.halted_by_thermal {
        0
    } else {
        (cfg_imc
            .concurrent_pool_max
            .saturating_add(cfg_imc.concurrent_pmem0_max) as usize)
            .min(dax_cold_cap)
    };
    let (burst_pool_cap, burst_pmem0_cap, burst_optane_cap) = match dax_dec.mode {
        DaxThrottleMode::ThermalHalt => (0, 0, 0),
        DaxThrottleMode::BandwidthPaced | DaxThrottleMode::ThermalThrottled => (
            (cfg_imc.burst_pool_max as usize)
                .min(dax_cold_cap)
                .max(1),
            (cfg_imc.burst_pmem0_max as usize)
                .min(dax_cold_cap)
                .clamp(1, 1),
            (cfg_imc
                .burst_pool_max
                .saturating_add(cfg_imc.burst_pmem0_max) as usize)
                .min(dax_cold_cap)
                .max(1),
        ),
        DaxThrottleMode::Nominal => (
            (cfg_imc.burst_pool_max as usize)
                .min(dax_cold_cap)
                .max(1),
            (cfg_imc.burst_pmem0_max as usize)
                .min(dax_cold_cap)
                .max(1),
            (cfg_imc
                .burst_pool_max
                .saturating_add(cfg_imc.burst_pmem0_max) as usize)
                .min(dax_cold_cap)
                .max(1),
        ),
    };

    if let (CpuMoeBackendRef::Exlr8V4(loaded), Some(pool), Some(xr)) =
        (backend, worker_pool, shared_xrot)
    {
        let n_units_opt = loaded.rel.expert_index(layer_idx).map(|e| e.n_units);
        if pool.n_threads() > 1
            && batch_slots.len() >= pool.n_threads()
            && ordered.len() <= meta_slots.len()
            && n_embd % EXL3_HADAMARD_DIM == 0
            && n_units_opt.is_some_and(|nu| nu >= 2)
        {
            const MAX_M1_UNIT_TASKS: usize = 64;
            let mut prepared: [Option<PreparedV4Expert<'_>>; MAX_ROUTED_PER_TOKEN] =
                core::array::from_fn(|_| None);
            let mut ddr_tasks = [UnitSliceTask::default(); MAX_M1_UNIT_TASKS];
            let mut pool_tasks = [UnitSliceTask::default(); MAX_M1_UNIT_TASKS];
            let mut pmem0_tasks = [UnitSliceTask::default(); MAX_M1_UNIT_TASKS];
            let mut n_ddr_t = 0usize;
            let mut n_pool_t = 0usize;
            let mut n_pmem0_t = 0usize;
            let mut exp_partial_base = [0usize; MAX_ROUTED_PER_TOKEN];
            let mut exp_n_chunks = [0usize; MAX_ROUTED_PER_TOKEN];
            let mut exp_weights = [0.0f32; MAX_ROUTED_PER_TOKEN];
            let mut total_partials = 0usize;

            for (ji, (&job, meta)) in ordered.iter().zip(meta_slots.iter_mut()).enumerate() {
                let exp = prepare_v4_expert_into(loaded, layer_idx, job.expert_id, meta)?;
                let nu = exp.n_units;
                let n_slices = match job.tier {
                    Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                        ddr_slices_per_expert(n_ddr, nu, tune.za_slices)
                    }
                    Exlr8PlacementTier::OptanePool => {
                        optane_slices_per_expert(n_pool, nu, tune.opt_split_max)
                    }
                    Exlr8PlacementTier::OptanePmem0 => 1,
                };
                exp_partial_base[ji] = total_partials;
                exp_weights[ji] = job.weight;
                let mut chunks = 0usize;
                for c in 0..n_slices {
                    let u_start = (c * nu) / n_slices;
                    let u_end = ((c + 1) * nu) / n_slices;
                    if u_start >= u_end {
                        continue;
                    }
                    let task = UnitSliceTask {
                        expert_idx: ji,
                        u_start,
                        u_end,
                        partial_row_base: total_partials,
                    };
                    match job.tier {
                        Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                            if n_ddr_t < MAX_M1_UNIT_TASKS {
                                ddr_tasks[n_ddr_t] = task;
                                n_ddr_t += 1;
                            }
                        }
                        Exlr8PlacementTier::OptanePool => {
                            if n_pool_t < MAX_M1_UNIT_TASKS {
                                pool_tasks[n_pool_t] = task;
                                n_pool_t += 1;
                            }
                        }
                        Exlr8PlacementTier::OptanePmem0 => {
                            if n_pmem0_t < MAX_M1_UNIT_TASKS {
                                pmem0_tasks[n_pmem0_t] = task;
                                n_pmem0_t += 1;
                            }
                        }
                    }
                    total_partials += 1;
                    chunks += 1;
                }
                exp_n_chunks[ji] = chunks;
                prepared[ji] = Some(exp);
            }

            let need_partials = total_partials.saturating_mul(n_embd);
            if unit_partials.len() < need_partials {
                unit_partials.resize(need_partials, 0.0);
            }

            struct UnitM1Ctx<'a> {
                prepared: &'a [Option<PreparedV4Expert<'a>>; MAX_ROUTED_PER_TOKEN],
                x_rot: &'a [f32],
                n_embd: usize,
                n_exp: usize,
                prefetch_hint: Exlr8PrefetchHint,
                exp_partial_base: [usize; MAX_ROUTED_PER_TOKEN],
                exp_n_chunks: [usize; MAX_ROUTED_PER_TOKEN],
                exp_weights: [f32; MAX_ROUTED_PER_TOKEN],
                ddr_tasks: &'a [UnitSliceTask],
                pool_tasks: &'a [UnitSliceTask],
                pmem0_tasks: &'a [UnitSliceTask],
                halted_by_thermal: bool,
                concurrent_ddr_cap: usize,
                burst_ddr_cap: usize,
                concurrent_pool_cap: usize,
                concurrent_pmem0_cap: usize,
                concurrent_optane_cap: usize,
                burst_pool_cap: usize,
                burst_pmem0_cap: usize,
                burst_optane_cap: usize,
                ddr_next: AtomicUsize,
                ddr_rem: AtomicUsize,
                pool_next: AtomicUsize,
                pmem0_next: AtomicUsize,
                opt_rem: AtomicUsize,
                active_ddr: AtomicUsize,
                active_pool: AtomicUsize,
                active_pmem0: AtomicUsize,
                active_optane: AtomicUsize,
                zone_a_worker_us: AtomicU64,
                optane_worker_us: AtomicU64,
                err_flag: AtomicUsize,
                batch_slots: DisjointBatchSlots,
                partials: DisjointAccSlices,
                out_accum: DisjointAccSlices,
            }

            let ctx = UnitM1Ctx {
                prepared: &prepared,
                x_rot: xr,
                n_embd,
                n_exp: ordered.len(),
                prefetch_hint: tune.prefetch_hint,
                exp_partial_base,
                exp_n_chunks,
                exp_weights,
                ddr_tasks: &ddr_tasks[..n_ddr_t],
                pool_tasks: &pool_tasks[..n_pool_t],
                pmem0_tasks: &pmem0_tasks[..n_pmem0_t],
                halted_by_thermal: plan.halted_by_thermal,
                concurrent_ddr_cap,
                burst_ddr_cap,
                concurrent_pool_cap,
                concurrent_pmem0_cap,
                concurrent_optane_cap,
                burst_pool_cap,
                burst_pmem0_cap,
                burst_optane_cap,
                ddr_next: AtomicUsize::new(0),
                ddr_rem: AtomicUsize::new(n_ddr_t),
                pool_next: AtomicUsize::new(0),
                pmem0_next: AtomicUsize::new(0),
                opt_rem: AtomicUsize::new(n_pool_t.saturating_add(n_pmem0_t)),
                active_ddr: AtomicUsize::new(0),
                active_pool: AtomicUsize::new(0),
                active_pmem0: AtomicUsize::new(0),
                active_optane: AtomicUsize::new(0),
                zone_a_worker_us: AtomicU64::new(0),
                optane_worker_us: AtomicU64::new(0),
                err_flag: AtomicUsize::new(0),
                batch_slots: DisjointBatchSlots::new(batch_slots),
                partials: DisjointAccSlices::new(&mut unit_partials[..need_partials]),
                out_accum: DisjointAccSlices::new(&mut out_accum[..n_embd]),
            };

            fn run_unit_m1_worker(
                ctx: &UnitM1Ctx<'_>,
                tid: usize,
                team: usize,
                bar: &ti_cpu::worker_pool::SpinBarrier,
            ) {
                if tid < ctx.batch_slots.len {
                    // SAFETY: Each worker tid exclusively owns batch_slots[tid].
                    let bslot = unsafe { ctx.batch_slots.slot_mut(tid) };
                    loop {
                        if !ctx.halted_by_thermal {
                            let ddr_active = ctx.ddr_rem.load(Ordering::Acquire) > 0;
                            let (pool_cap, pmem0_cap, opt_cap) = if ddr_active {
                                (
                                    ctx.concurrent_pool_cap,
                                    ctx.concurrent_pmem0_cap,
                                    ctx.concurrent_optane_cap,
                                )
                            } else {
                                (
                                    ctx.burst_pool_cap,
                                    ctx.burst_pmem0_cap,
                                    ctx.burst_optane_cap,
                                )
                            };

                            if ctx.pool_next.load(Ordering::Relaxed) < ctx.pool_tasks.len()
                                && try_acquire_optane_slot(
                                    &ctx.active_pool,
                                    pool_cap,
                                    &ctx.active_optane,
                                    opt_cap,
                                )
                            {
                                let i = ctx.pool_next.fetch_add(1, Ordering::Relaxed);
                                if i < ctx.pool_tasks.len() {
                                    let task = ctx.pool_tasks[i];
                                    let t0 = Instant::now();
                                    if let Some(ref exp) = ctx.prepared[task.expert_idx] {
                                        // SAFETY: task.partial_row_base is uniquely assigned to this task.
                                        let out_s = unsafe {
                                            ctx.partials.slice_mut(
                                                task.partial_row_base * ctx.n_embd,
                                                ctx.n_embd,
                                            )
                                        };
                                        let mut out_arr = [out_s];
                                        if exl3_unit128_expert_batch_unit_range_raw_z_into(
                                            &exp.g_units[..exp.n_units],
                                            &exp.u_units[..exp.n_units],
                                            &exp.d_units[..exp.n_units],
                                            task.u_start,
                                            task.u_end,
                                            &[ctx.x_rot],
                                            exp.su_block_gate,
                                            &exp.g_su_idx[..exp.n_units],
                                            exp.su_block_up,
                                            &exp.u_su_idx[..exp.n_units],
                                            exp.svh_gate,
                                            exp.svh_up,
                                            exp.suh_down,
                                            exp.hidden_dim,
                                            exp.inter_dim,
                                            &mut bslot.scratch,
                                            &mut out_arr,
                                            false,
                                            ctx.prefetch_hint,
                                        )
                                        .is_err()
                                        {
                                            ctx.err_flag.store(1, Ordering::Release);
                                        }
                                    }
                                    ctx.optane_worker_us.fetch_add(
                                        t0.elapsed().as_micros() as u64,
                                        Ordering::Relaxed,
                                    );
                                    ctx.opt_rem.fetch_sub(1, Ordering::AcqRel);
                                    ctx.active_pool.fetch_sub(1, Ordering::AcqRel);
                                    ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                                    continue;
                                }
                                ctx.active_pool.fetch_sub(1, Ordering::AcqRel);
                                ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                            }

                            if ctx.pmem0_next.load(Ordering::Relaxed) < ctx.pmem0_tasks.len()
                                && try_acquire_optane_slot(
                                    &ctx.active_pmem0,
                                    pmem0_cap,
                                    &ctx.active_optane,
                                    opt_cap,
                                )
                            {
                                let i = ctx.pmem0_next.fetch_add(1, Ordering::Relaxed);
                                if i < ctx.pmem0_tasks.len() {
                                    let task = ctx.pmem0_tasks[i];
                                    let t0 = Instant::now();
                                    if let Some(ref exp) = ctx.prepared[task.expert_idx] {
                                        // SAFETY: task.partial_row_base is uniquely assigned to this task.
                                        let out_s = unsafe {
                                            ctx.partials.slice_mut(
                                                task.partial_row_base * ctx.n_embd,
                                                ctx.n_embd,
                                            )
                                        };
                                        let mut out_arr = [out_s];
                                        if exl3_unit128_expert_batch_unit_range_raw_z_into(
                                            &exp.g_units[..exp.n_units],
                                            &exp.u_units[..exp.n_units],
                                            &exp.d_units[..exp.n_units],
                                            task.u_start,
                                            task.u_end,
                                            &[ctx.x_rot],
                                            exp.su_block_gate,
                                            &exp.g_su_idx[..exp.n_units],
                                            exp.su_block_up,
                                            &exp.u_su_idx[..exp.n_units],
                                            exp.svh_gate,
                                            exp.svh_up,
                                            exp.suh_down,
                                            exp.hidden_dim,
                                            exp.inter_dim,
                                            &mut bslot.scratch,
                                            &mut out_arr,
                                            false,
                                            ctx.prefetch_hint,
                                        )
                                        .is_err()
                                        {
                                            ctx.err_flag.store(1, Ordering::Release);
                                        }
                                    }
                                    ctx.optane_worker_us.fetch_add(
                                        t0.elapsed().as_micros() as u64,
                                        Ordering::Relaxed,
                                    );
                                    ctx.opt_rem.fetch_sub(1, Ordering::AcqRel);
                                    ctx.active_pmem0.fetch_sub(1, Ordering::AcqRel);
                                    ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                                    continue;
                                }
                                ctx.active_pmem0.fetch_sub(1, Ordering::AcqRel);
                                ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                            }
                        }

                        let opt_active =
                            !ctx.halted_by_thermal && ctx.opt_rem.load(Ordering::Acquire) > 0;
                        let ddr_cap = if opt_active {
                            ctx.concurrent_ddr_cap
                        } else {
                            ctx.burst_ddr_cap
                        };
                        if ctx.ddr_next.load(Ordering::Relaxed) < ctx.ddr_tasks.len()
                            && try_inc_bounded(&ctx.active_ddr, ddr_cap)
                        {
                            let i = ctx.ddr_next.fetch_add(1, Ordering::Relaxed);
                            if i < ctx.ddr_tasks.len() {
                                let task = ctx.ddr_tasks[i];
                                let t0 = Instant::now();
                                if let Some(ref exp) = ctx.prepared[task.expert_idx] {
                                    // SAFETY: task.partial_row_base is uniquely assigned to this task.
                                    let out_s = unsafe {
                                        ctx.partials.slice_mut(
                                            task.partial_row_base * ctx.n_embd,
                                            ctx.n_embd,
                                        )
                                    };
                                    let mut out_arr = [out_s];
                                    if exl3_unit128_expert_batch_unit_range_raw_z_into(
                                        &exp.g_units[..exp.n_units],
                                        &exp.u_units[..exp.n_units],
                                        &exp.d_units[..exp.n_units],
                                        task.u_start,
                                        task.u_end,
                                        &[ctx.x_rot],
                                        exp.su_block_gate,
                                        &exp.g_su_idx[..exp.n_units],
                                        exp.su_block_up,
                                        &exp.u_su_idx[..exp.n_units],
                                        exp.svh_gate,
                                        exp.svh_up,
                                        exp.suh_down,
                                        exp.hidden_dim,
                                        exp.inter_dim,
                                        &mut bslot.scratch,
                                        &mut out_arr,
                                        false,
                                        ctx.prefetch_hint,
                                    )
                                    .is_err()
                                    {
                                        ctx.err_flag.store(1, Ordering::Release);
                                    }
                                }
                                ctx.zone_a_worker_us
                                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                                ctx.ddr_rem.fetch_sub(1, Ordering::AcqRel);
                                ctx.active_ddr.fetch_sub(1, Ordering::AcqRel);
                                continue;
                            }
                            ctx.active_ddr.fetch_sub(1, Ordering::AcqRel);
                        }

                        let rem_ddr = ctx.ddr_next.load(Ordering::Relaxed) < ctx.ddr_tasks.len();
                        let rem_pool = !ctx.halted_by_thermal
                            && ctx.pool_next.load(Ordering::Relaxed) < ctx.pool_tasks.len();
                        let rem_pmem0 = !ctx.halted_by_thermal
                            && ctx.pmem0_next.load(Ordering::Relaxed) < ctx.pmem0_tasks.len();
                        if !rem_ddr && !rem_pool && !rem_pmem0 {
                            break;
                        }
                        core::hint::spin_loop();
                    }
                }

                let mut sense = 0usize;
                bar.wait(&mut sense);
                if ctx.err_flag.load(Ordering::Acquire) != 0 || team == 0 || tid >= team {
                    return;
                }
                let n_blocks = ctx.n_embd / EXL3_HADAMARD_DIM;
                let b0 = (tid.saturating_mul(n_blocks)) / team;
                let b1 = ((tid + 1).saturating_mul(n_blocks)) / team;
                if b0 >= b1 {
                    return;
                }
                let d0 = b0 * EXL3_HADAMARD_DIM;
                let count = (b1 - b0) * EXL3_HADAMARD_DIM;
                // SAFETY: Each worker tid in 0..team owns disjoint 128-aligned range d0..d0+count of out_accum.
                let dst = unsafe { ctx.out_accum.slice_mut(d0, count) };
                for ji in 0..ctx.n_exp {
                    let p_base = ctx.exp_partial_base[ji];
                    let n_c = ctx.exp_n_chunks[ji];
                    let Some(ref exp) = ctx.prepared[ji] else {
                        continue;
                    };
                    if n_c == 0 {
                        continue;
                    }
                    // SAFETY: All tasks finished before bar.wait(); worker tid owns disjoint d0..d0+count of partial p_base.
                    let p0 = unsafe { ctx.partials.slice_mut(p_base * ctx.n_embd + d0, count) };
                    for c in 1..n_c {
                        // SAFETY: All tasks finished before bar.wait(); partial p_base + c is read-only.
                        let pc = unsafe { ctx.partials.slice((p_base + c) * ctx.n_embd + d0, count) };
                        for k in 0..count {
                            p0[k] += pc[k];
                        }
                    }
                    if exl3_unit128_apply_down_epilogue_weighted_into(
                        p0,
                        &exp.sv_block_down[b0..b1],
                        &exp.signs_out[d0..d0 + count],
                        ctx.exp_weights[ji],
                        dst,
                        true,
                    )
                    .is_err()
                    {
                        ctx.err_flag.store(1, Ordering::Release);
                    }
                }
            }

            pool.run_team(&ctx, run_unit_m1_worker);
            if ctx.err_flag.load(Ordering::Acquire) != 0 {
                return Err(format!(
                    "unit-split CPU MoE expert evaluation failed at layer {layer_idx}"
                ));
            }
            let wall_us = t_wall.elapsed().as_micros() as u64;
            let za_w = ctx.zone_a_worker_us.load(Ordering::Relaxed);
            let opt_w = ctx.optane_worker_us.load(Ordering::Relaxed);
            let tot_w = za_w.saturating_add(opt_w);
            let (za_us, opt_us) = if tot_w == 0 {
                if n_pool + n_pmem0 > 0 {
                    (0, wall_us)
                } else {
                    (wall_us, 0)
                }
            } else {
                let z = ((wall_us as u128 * za_w as u128) / (tot_w as u128)) as u64;
                (z, wall_us.saturating_sub(z))
            };
            return Ok((za_us, opt_us));
        }
    }

    if let Some(pool) = worker_pool {
        if ordered.len() > 1 {
            struct TeamCtx<'a> {
                backend: CpuMoeBackendRef<'a>,
                layer_idx: usize,
                x_norm: &'a [f32],
                shared_xrot: Option<&'a [f32]>,
                ddr_jobs: &'a [CpuExpertJob],
                pool_jobs: &'a [CpuExpertJob],
                pmem0_jobs: &'a [CpuExpertJob],
                halted_by_thermal: bool,
                concurrent_ddr_cap: usize,
                burst_ddr_cap: usize,
                concurrent_pool_cap: usize,
                concurrent_pmem0_cap: usize,
                concurrent_optane_cap: usize,
                burst_pool_cap: usize,
                burst_pmem0_cap: usize,
                burst_optane_cap: usize,
                ddr_next: AtomicUsize,
                ddr_rem: AtomicUsize,
                pool_next: AtomicUsize,
                pmem0_next: AtomicUsize,
                opt_rem: AtomicUsize,
                active_ddr: AtomicUsize,
                active_pool: AtomicUsize,
                active_pmem0: AtomicUsize,
                active_optane: AtomicUsize,
                zone_a_worker_us: AtomicU64,
                optane_worker_us: AtomicU64,
                err_flag: AtomicUsize,
                slots: DisjointWorkerSlots,
            }

            let ctx = TeamCtx {
                backend,
                layer_idx,
                x_norm,
                shared_xrot,
                ddr_jobs: &ddr_jobs[..n_ddr],
                pool_jobs: &pool_jobs[..n_pool],
                pmem0_jobs: &pmem0_jobs[..n_pmem0],
                halted_by_thermal: plan.halted_by_thermal,
                concurrent_ddr_cap,
                burst_ddr_cap,
                concurrent_pool_cap,
                concurrent_pmem0_cap,
                concurrent_optane_cap,
                burst_pool_cap,
                burst_pmem0_cap,
                burst_optane_cap,
                ddr_next: AtomicUsize::new(0),
                ddr_rem: AtomicUsize::new(n_ddr),
                pool_next: AtomicUsize::new(0),
                pmem0_next: AtomicUsize::new(0),
                opt_rem: AtomicUsize::new(n_pool.saturating_add(n_pmem0)),
                active_ddr: AtomicUsize::new(0),
                active_pool: AtomicUsize::new(0),
                active_pmem0: AtomicUsize::new(0),
                active_optane: AtomicUsize::new(0),
                zone_a_worker_us: AtomicU64::new(0),
                optane_worker_us: AtomicU64::new(0),
                err_flag: AtomicUsize::new(0),
                slots: DisjointWorkerSlots::new(slots),
            };

            fn run_worker(
                ctx: &TeamCtx<'_>,
                _tid: usize,
                _team: usize,
                _bar: &ti_cpu::worker_pool::SpinBarrier,
            ) {
                loop {
                    let opt_active =
                        !ctx.halted_by_thermal && ctx.opt_rem.load(Ordering::Acquire) > 0;
                    let ddr_cap = if opt_active {
                        ctx.concurrent_ddr_cap
                    } else {
                        ctx.burst_ddr_cap
                    };
                    if ctx.ddr_next.load(Ordering::Relaxed) < ctx.ddr_jobs.len()
                        && try_inc_bounded(&ctx.active_ddr, ddr_cap)
                    {
                        let i = ctx.ddr_next.fetch_add(1, Ordering::Relaxed);
                        if i < ctx.ddr_jobs.len() {
                            let job = ctx.ddr_jobs[i];
                            let t0 = Instant::now();
                            // SAFETY: job.slot_idx is uniquely assigned to this job and i < len.
                            let ws = unsafe { ctx.slots.slot_mut(job.slot_idx) };
                            if eval_single_backend_cpu_expert_into(
                                ctx.backend,
                                ctx.layer_idx,
                                job.expert_id,
                                ctx.x_norm,
                                ctx.shared_xrot,
                                ws,
                            )
                            .is_err()
                            {
                                ctx.err_flag.store(1, Ordering::Release);
                            }
                            ctx.zone_a_worker_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                            ctx.ddr_rem.fetch_sub(1, Ordering::AcqRel);
                            ctx.active_ddr.fetch_sub(1, Ordering::AcqRel);
                            continue;
                        }
                        ctx.active_ddr.fetch_sub(1, Ordering::AcqRel);
                    }

                    if ctx.halted_by_thermal {
                        if ctx.ddr_next.load(Ordering::Relaxed) >= ctx.ddr_jobs.len() {
                            break;
                        }
                        core::hint::spin_loop();
                        continue;
                    }

                    let ddr_active = ctx.ddr_rem.load(Ordering::Acquire) > 0;
                    let (pool_cap, pmem0_cap, opt_cap) = if ddr_active {
                        (
                            ctx.concurrent_pool_cap,
                            ctx.concurrent_pmem0_cap,
                            ctx.concurrent_optane_cap,
                        )
                    } else {
                        (
                            ctx.burst_pool_cap,
                            ctx.burst_pmem0_cap,
                            ctx.burst_optane_cap,
                        )
                    };

                    if ctx.pool_next.load(Ordering::Relaxed) < ctx.pool_jobs.len()
                        && try_acquire_optane_slot(
                            &ctx.active_pool,
                            pool_cap,
                            &ctx.active_optane,
                            opt_cap,
                        )
                    {
                        let i = ctx.pool_next.fetch_add(1, Ordering::Relaxed);
                        if i < ctx.pool_jobs.len() {
                            let job = ctx.pool_jobs[i];
                            let t0 = Instant::now();
                            // SAFETY: job.slot_idx is uniquely assigned to this job.
                            let ws = unsafe { ctx.slots.slot_mut(job.slot_idx) };
                            if eval_single_backend_cpu_expert_into(
                                ctx.backend,
                                ctx.layer_idx,
                                job.expert_id,
                                ctx.x_norm,
                                ctx.shared_xrot,
                                ws,
                            )
                            .is_err()
                            {
                                ctx.err_flag.store(1, Ordering::Release);
                            }
                            ctx.optane_worker_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                            ctx.opt_rem.fetch_sub(1, Ordering::AcqRel);
                            ctx.active_pool.fetch_sub(1, Ordering::AcqRel);
                            ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                            continue;
                        }
                        ctx.active_pool.fetch_sub(1, Ordering::AcqRel);
                        ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                    }

                    if ctx.pmem0_next.load(Ordering::Relaxed) < ctx.pmem0_jobs.len()
                        && try_acquire_optane_slot(
                            &ctx.active_pmem0,
                            pmem0_cap,
                            &ctx.active_optane,
                            opt_cap,
                        )
                    {
                        let i = ctx.pmem0_next.fetch_add(1, Ordering::Relaxed);
                        if i < ctx.pmem0_jobs.len() {
                            let job = ctx.pmem0_jobs[i];
                            let t0 = Instant::now();
                            // SAFETY: job.slot_idx is uniquely assigned to this job.
                            let ws = unsafe { ctx.slots.slot_mut(job.slot_idx) };
                            if eval_single_backend_cpu_expert_into(
                                ctx.backend,
                                ctx.layer_idx,
                                job.expert_id,
                                ctx.x_norm,
                                ctx.shared_xrot,
                                ws,
                            )
                            .is_err()
                            {
                                ctx.err_flag.store(1, Ordering::Release);
                            }
                            ctx.optane_worker_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                            ctx.opt_rem.fetch_sub(1, Ordering::AcqRel);
                            ctx.active_pmem0.fetch_sub(1, Ordering::AcqRel);
                            ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                            continue;
                        }
                        ctx.active_pmem0.fetch_sub(1, Ordering::AcqRel);
                        ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                    }

                    let rem_ddr = ctx.ddr_next.load(Ordering::Relaxed) < ctx.ddr_jobs.len();
                    let rem_pool = ctx.pool_next.load(Ordering::Relaxed) < ctx.pool_jobs.len();
                    let rem_pmem0 = ctx.pmem0_next.load(Ordering::Relaxed) < ctx.pmem0_jobs.len();
                    if !rem_ddr && !rem_pool && !rem_pmem0 {
                        break;
                    }
                    core::hint::spin_loop();
                }
            }

            pool.run_team(&ctx, run_worker);
            if ctx.err_flag.load(Ordering::Acquire) != 0 {
                return Err(format!(
                    "parallel CPU MoE expert evaluation failed at layer {layer_idx}"
                ));
            }
            for &job in ordered {
                let eo = &slots[job.slot_idx].out[..n_embd];
                for i in 0..n_embd {
                    out_accum[i] += job.weight * eo[i];
                }
            }
            let wall_us = t_wall.elapsed().as_micros() as u64;
            let za_w = ctx.zone_a_worker_us.load(Ordering::Relaxed);
            let opt_w = ctx.optane_worker_us.load(Ordering::Relaxed);
            let tot_w = za_w.saturating_add(opt_w);
            let (za_us, opt_us) = if tot_w == 0 {
                if n_pool + n_pmem0 > 0 {
                    (0, wall_us)
                } else {
                    (wall_us, 0)
                }
            } else {
                let z = ((wall_us as u128 * za_w as u128) / (tot_w as u128)) as u64;
                (z, wall_us.saturating_sub(z))
            };
            return Ok((za_us, opt_us));
        }
    }

    let mut za_us = 0u64;
    let mut opt_us = 0u64;
    for &job in ordered {
        let t0 = Instant::now();
        eval_single_backend_cpu_expert_into(
            backend,
            layer_idx,
            job.expert_id,
            x_norm,
            shared_xrot,
            &mut slots[job.slot_idx],
        )?;
        let us = t0.elapsed().as_micros() as u64;
        match job.tier {
            Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                za_us = za_us.saturating_add(us);
            }
            Exlr8PlacementTier::OptanePool | Exlr8PlacementTier::OptanePmem0 => {
                opt_us = opt_us.saturating_add(us);
            }
        }
        let eo = &slots[job.slot_idx].out[..n_embd];
        for i in 0..n_embd {
            out_accum[i] += job.weight * eo[i];
        }
    }
    Ok((za_us, opt_us))
}

#[allow(clippy::too_many_arguments)]
fn eval_exl3_mla_dsa_layer_cpu_zero_alloc(
    st: &SafetensorsModel,
    cfg: &Glm53Config,
    layer_idx: usize,
    attn: &crate::exl3_loader::Exl3MlaAttnTensors,
    vecs: &CachedLayerVectors,
    kv_cache: &mut crate::mla_dsa::MlaLatentKvCache,
    idx_cache: &mut LayerIndexerCache,
    handoff: &mut crate::mla_dsa::IndexerHandoff,
    scratch: &mut DecodeScratch,
    pos: usize,
    is_mtp: bool,
) -> Result<usize, String> {
    let q_lora = cfg.q_lora_rank;
    let kv_lora = cfg.kv_lora_rank;
    let qk_nope = cfg.qk_nope_head_dim;
    let rope_dim = cfg.qk_rope_head_dim;
    let v_dim = cfg.v_head_dim;
    let qk_head_dim = qk_nope + rope_dim;
    let q_all_len = cfg.n_head * qk_head_dim;
    let kv_raw_len = kv_lora + rope_dim;

    eval_spec_matvec_into(
        st,
        &attn.q_a_proj,
        &scratch.norm[..cfg.n_embd],
        &mut scratch.mat_x_rot,
        &mut scratch.mat_z,
        &mut scratch.mat_suh,
        &mut scratch.mat_svh_or_scale,
        &mut scratch.qr_raw[..q_lora],
    )?;
    rmsnorm_f32(
        &scratch.qr_raw[..q_lora],
        &vecs.q_a_ln,
        cfg.rms_eps,
        &mut scratch.qr[..q_lora],
    );

    eval_spec_matvec_into(
        st,
        &attn.q_b_proj,
        &scratch.qr[..q_lora],
        &mut scratch.mat_x_rot,
        &mut scratch.mat_z,
        &mut scratch.mat_suh,
        &mut scratch.mat_svh_or_scale,
        &mut scratch.q_all[..q_all_len],
    )?;

    eval_spec_matvec_into(
        st,
        &attn.kv_a_proj_with_mqa,
        &scratch.norm[..cfg.n_embd],
        &mut scratch.mat_x_rot,
        &mut scratch.mat_z,
        &mut scratch.mat_suh,
        &mut scratch.mat_svh_or_scale,
        &mut scratch.kv_raw[..kv_raw_len],
    )?;
    rmsnorm_f32(
        &scratch.kv_raw[..kv_lora],
        &vecs.kv_a_ln,
        cfg.rms_eps,
        &mut scratch.kv_cmpr[..kv_lora],
    );
    if rope_dim > 0 {
        scratch.k_pe[..rope_dim].copy_from_slice(&scratch.kv_raw[kv_lora..kv_lora + rope_dim]);
        for h in 0..cfg.n_head {
            let src = &scratch.q_all[h * qk_head_dim + qk_nope..(h + 1) * qk_head_dim];
            scratch.q_pe[h * rope_dim..(h + 1) * rope_dim].copy_from_slice(src);
        }
        apply_rope_interleaved_heads_f32(
            &mut scratch.q_pe[..cfg.n_head * rope_dim],
            cfg.n_head,
            rope_dim,
            rope_dim,
            pos,
            cfg.rope_freq_base,
        );
        apply_rope_interleaved_heads_f32(
            &mut scratch.k_pe[..rope_dim],
            1,
            rope_dim,
            rope_dim,
            pos,
            cfg.rope_freq_base,
        );
    }

    kv_cache.push(&scratch.kv_cmpr[..kv_lora], &scratch.k_pe[..rope_dim])?;

    scratch.selected_pos.clear();
    if is_mtp {
        let sel = handoff.reuse_mtp_or_dense(layer_idx, kv_cache.seq_len);
        scratch.selected_pos.extend_from_slice(&sel);
    } else {
        match (&attn.indexer, idx_cache) {
            (Some(iw), LayerIndexerCache::Full(fc)) => {
                let iq_len = cfg.indexer_n_head * cfg.indexer_head_dim;
                eval_spec_matvec_into(
                    st,
                    &iw.attn_q_b,
                    &scratch.qr[..q_lora],
                    &mut scratch.mat_x_rot,
                    &mut scratch.mat_z,
                    &mut scratch.mat_suh,
                    &mut scratch.mat_svh_or_scale,
                    &mut scratch.idx_q[..iq_len],
                )?;
                apply_rope_interleaved_heads_f32(
                    &mut scratch.idx_q[..iq_len],
                    cfg.indexer_n_head,
                    cfg.indexer_head_dim,
                    rope_dim,
                    pos,
                    cfg.rope_freq_base,
                );
                eval_spec_matvec_into(
                    st,
                    &iw.attn_k,
                    &scratch.norm[..cfg.n_embd],
                    &mut scratch.mat_x_rot,
                    &mut scratch.mat_z,
                    &mut scratch.mat_suh,
                    &mut scratch.mat_svh_or_scale,
                    &mut scratch.idx_k_raw[..cfg.indexer_head_dim],
                )?;
                let kn_w = vecs
                    .idx_kn_w
                    .as_deref()
                    .ok_or_else(|| "missing cached k_norm_weight".to_string())?;
                let kn_b = vecs
                    .idx_kn_b
                    .as_deref()
                    .ok_or_else(|| "missing cached k_norm_bias".to_string())?;
                layernorm_f32(
                    &scratch.idx_k_raw[..cfg.indexer_head_dim],
                    kn_w,
                    kn_b,
                    cfg.ln_eps,
                    &mut scratch.idx_k[..cfg.indexer_head_dim],
                );
                apply_rope_interleaved_heads_f32(
                    &mut scratch.idx_k[..cfg.indexer_head_dim],
                    1,
                    cfg.indexer_head_dim,
                    rope_dim,
                    pos,
                    cfg.rope_freq_base,
                );
                fc.push_token(&scratch.idx_k[..cfg.indexer_head_dim])?;
                eval_spec_matvec_into(
                    st,
                    &iw.proj,
                    &scratch.norm[..cfg.n_embd],
                    &mut scratch.mat_x_rot,
                    &mut scratch.mat_z,
                    &mut scratch.mat_suh,
                    &mut scratch.mat_svh_or_scale,
                    &mut scratch.idx_wp[..cfg.indexer_n_head],
                )?;
                let sel = fc.select_positions(
                    &scratch.idx_q[..iq_len],
                    &scratch.idx_wp[..cfg.indexer_n_head],
                    cfg.indexer_n_head,
                    cfg.indexer_top_k,
                )?;
                scratch.selected_pos.extend_from_slice(&sel);
                handoff.record_full(layer_idx, sel);
            }
            (None, LayerIndexerCache::None) => {
                let reused = handoff.reuse_shared(layer_idx)?;
                scratch.selected_pos.extend_from_slice(reused);
            }
            _ => {
                for t in 0..kv_cache.seq_len {
                    scratch.selected_pos.push(t);
                }
            }
        }
    }

    let n_sel = scratch.selected_pos.len();
    let kq_scale = 1.0f64 / (qk_head_dim as f64).sqrt();
    let kv_b_head_stride = qk_nope + v_dim;
    let concat_len = cfg.n_head * v_dim;
    scratch.attn_concat[..concat_len].fill(0.0);
    scratch.attn_head_max[..cfg.n_head].fill(f64::NEG_INFINITY);
    scratch.attn_head_sum[..cfg.n_head].fill(0.0);

    for si in 0..n_sel {
        let t = scratch.selected_pos[si];
        let entry = kv_cache.entry_at(t);
        match &attn.kv_b_proj {
            Exl3KvBProj::Unified(u_spec) => {
                eval_spec_matvec_into(
                    st,
                    u_spec,
                    &entry[..kv_lora],
                    &mut scratch.mat_x_rot,
                    &mut scratch.mat_z,
                    &mut scratch.mat_suh,
                    &mut scratch.mat_svh_or_scale,
                    &mut scratch.kv_exp[..cfg.n_head * kv_b_head_stride],
                )?;
            }
            Exl3KvBProj::Split { k_b, v_b } => {
                eval_spec_matvec_into(
                    st,
                    k_b,
                    &entry[..kv_lora],
                    &mut scratch.mat_x_rot,
                    &mut scratch.mat_z,
                    &mut scratch.mat_suh,
                    &mut scratch.mat_svh_or_scale,
                    &mut scratch.k_nope_tmp[..cfg.n_head * qk_nope],
                )?;
                eval_spec_matvec_into(
                    st,
                    v_b,
                    &entry[..kv_lora],
                    &mut scratch.mat_x_rot,
                    &mut scratch.mat_z,
                    &mut scratch.mat_suh,
                    &mut scratch.mat_svh_or_scale,
                    &mut scratch.v_tmp[..cfg.n_head * v_dim],
                )?;
                for h in 0..cfg.n_head {
                    let dst_base = h * kv_b_head_stride;
                    scratch.kv_exp[dst_base..dst_base + qk_nope]
                        .copy_from_slice(&scratch.k_nope_tmp[h * qk_nope..(h + 1) * qk_nope]);
                    scratch.kv_exp[dst_base + qk_nope..dst_base + kv_b_head_stride]
                        .copy_from_slice(&scratch.v_tmp[h * v_dim..(h + 1) * v_dim]);
                }
            }
        }
        for h in 0..cfg.n_head {
            let q_nope = &scratch.q_all[h * qk_head_dim..h * qk_head_dim + qk_nope];
            let kn_base = h * kv_b_head_stride;
            let kn = &scratch.kv_exp[kn_base..kn_base + qk_nope];
            let vv = &scratch.kv_exp[kn_base + qk_nope..kn_base + kv_b_head_stride];
            let mut dot = 0.0f64;
            for r in 0..qk_nope {
                dot += (q_nope[r] as f64) * (kn[r] as f64);
            }
            if rope_dim > 0 {
                let qp = &scratch.q_pe[h * rope_dim..(h + 1) * rope_dim];
                for r in 0..rope_dim {
                    dot += (qp[r] as f64) * (entry[kv_lora + r] as f64);
                }
            }
            let sc = dot * kq_scale;
            let prev_max = scratch.attn_head_max[h];
            let dst = &mut scratch.attn_concat[h * v_dim..(h + 1) * v_dim];
            if sc > prev_max {
                let corr = if prev_max.is_finite() {
                    (prev_max - sc).exp()
                } else {
                    0.0
                };
                let corr_f = corr as f32;
                for d in 0..v_dim {
                    dst[d] = dst[d] * corr_f + vv[d];
                }
                scratch.attn_head_sum[h] = scratch.attn_head_sum[h] * corr + 1.0;
                scratch.attn_head_max[h] = sc;
            } else {
                let wt = (sc - prev_max).exp();
                let wt_f = wt as f32;
                for d in 0..v_dim {
                    dst[d] += wt_f * vv[d];
                }
                scratch.attn_head_sum[h] += wt;
            }
        }
    }

    for h in 0..cfg.n_head {
        let sum = scratch.attn_head_sum[h];
        let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
        let dst = &mut scratch.attn_concat[h * v_dim..(h + 1) * v_dim];
        for v in dst.iter_mut() {
            *v *= inv;
        }
    }

    eval_spec_matvec_into(
        st,
        &attn.o_proj,
        &scratch.attn_concat[..concat_len],
        &mut scratch.mat_x_rot,
        &mut scratch.mat_z,
        &mut scratch.mat_suh,
        &mut scratch.mat_svh_or_scale,
        &mut scratch.attn_out[..cfg.n_embd],
    )?;
    Ok(n_sel)
}

struct DisjointAccSlices {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: Each worker tid writes exclusively to its disjoint slice tid*stride..(tid+1)*stride.
unsafe impl Sync for DisjointAccSlices {}

impl DisjointAccSlices {
    fn new(buf: &mut [f32]) -> Self {
        Self {
            ptr: buf.as_mut_ptr(),
            len: buf.len(),
        }
    }

    // SAFETY: Caller must guarantee offset + count <= self.len and disjoint access across threads.
    unsafe fn slice_mut(&self, offset: usize, count: usize) -> &mut [f32] {
        debug_assert!(offset.saturating_add(count) <= self.len);
        // SAFETY: Bounds checked above and caller guarantees disjoint access per worker.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(offset), count) }
    }

    // SAFETY: Caller must guarantee offset + count <= self.len and no concurrent writers.
    unsafe fn slice(&self, offset: usize, count: usize) -> &[f32] {
        debug_assert!(offset.saturating_add(count) <= self.len);
        // SAFETY: Bounds checked above and caller guarantees immutable read-only access.
        unsafe { core::slice::from_raw_parts(self.ptr.add(offset), count) }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_prefill_cpu_moe_parallel(
    backend: CpuMoeBackendRef<'_>,
    worker_pool: Option<&PinnedWorkerPool>,
    imc: &mut ImcScheduler,
    dax_dec: DaxStepDecision,
    tune: CpuMoeTune,
    layer_idx: usize,
    m_tokens: usize,
    n_embd: usize,
    host_norm: &[f32],
    cpu_groups: &[(&BatchedExpertRouting, Exlr8PlacementTier)],
    slots: &mut [ExpertWorkerScratch],
    batch_slots: &mut [PrefillWorkerBatchSlot],
    meta_slots: &mut [V4ExpertMetaSlot],
    unit_partials: &mut Vec<f32>,
    host_xrot: &mut Vec<f32>,
    worker_acc: &mut Vec<f32>,
    host_cpu_moe: &mut [f32],
) -> Result<(u64, u64), String> {
    if cpu_groups.is_empty() || m_tokens == 0 {
        return Ok((0, 0));
    }
    let t_wall = Instant::now();
    let need_xrot = m_tokens.saturating_mul(n_embd);
    if host_xrot.len() < need_xrot {
        host_xrot.resize(need_xrot, 0.0);
    }
    let mut has_shared_xrot = false;
    if m_tokens >= 32 {
        if let (CpuMoeBackendRef::Exlr8V4(loaded), Some(pool)) = (backend, worker_pool) {
            if pool.n_threads() > 1 {
                let eidx = loaded
                    .rel
                    .expert_index(layer_idx)
                    .ok_or_else(|| format!("exlr8 v4 missing expert index for layer {layer_idx}"))?;
                let signs_in = eidx.signs_in_raw()?;
                struct XrotCtx<'a> {
                    host_norm: &'a [f32],
                    signs_in: &'a [u8],
                    m_tokens: usize,
                    n_embd: usize,
                    xrot_out: DisjointAccSlices,
                    err_flag: AtomicUsize,
                }
                let xctx = XrotCtx {
                    host_norm,
                    signs_in,
                    m_tokens,
                    n_embd,
                    xrot_out: DisjointAccSlices::new(&mut host_xrot[..need_xrot]),
                    err_flag: AtomicUsize::new(0),
                };
                fn run_xrot_worker(
                    ctx: &XrotCtx<'_>,
                    tid: usize,
                    team: usize,
                    _bar: &ti_cpu::worker_pool::SpinBarrier,
                ) {
                    if team == 0 || tid >= team {
                        return;
                    }
                    let t0 = (tid.saturating_mul(ctx.m_tokens)) / team;
                    let t1 = ((tid + 1).saturating_mul(ctx.m_tokens)) / team;
                    for ti in t0..t1 {
                        let src = &ctx.host_norm[ti * ctx.n_embd..(ti + 1) * ctx.n_embd];
                        // SAFETY: Each worker tid owns disjoint token rows [t0..t1) in xrot_out.
                        let dst = unsafe { ctx.xrot_out.slice_mut(ti * ctx.n_embd, ctx.n_embd) };
                        if apply_signs_bytes_fwht128_into(src, ctx.signs_in, dst).is_err() {
                            ctx.err_flag.store(1, Ordering::Release);
                            break;
                        }
                    }
                }
                pool.run_team(&xctx, run_xrot_worker);
                if xctx.err_flag.load(Ordering::Acquire) != 0 {
                    return Err(format!("parallel prefill xrot failed at layer {layer_idx}"));
                }
                has_shared_xrot = true;
            }
        }
    }
    if !has_shared_xrot {
        for ti in 0..m_tokens {
            let x_row = &host_norm[ti * n_embd..(ti + 1) * n_embd];
            let xr_opt = prepare_backend_shared_xrot(
                backend,
                layer_idx,
                x_row,
                &mut host_xrot[ti * n_embd..(ti + 1) * n_embd],
            )?;
            if xr_opt.is_some() {
                has_shared_xrot = true;
            }
        }
    }

    let mut n_ddr_groups = 0usize;
    let mut n_pool_groups = 0usize;
    let mut n_pmem0_groups = 0usize;
    for &(_, tier) in cpu_groups {
        match tier {
            Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                n_ddr_groups = n_ddr_groups.saturating_add(1);
            }
            Exlr8PlacementTier::OptanePool => {
                n_pool_groups = n_pool_groups.saturating_add(1);
            }
            Exlr8PlacementTier::OptanePmem0 => {
                n_pmem0_groups = n_pmem0_groups.saturating_add(1);
            }
        }
    }
    let plan = imc.plan(
        n_ddr_groups.min(u16::MAX as usize) as u16,
        n_pool_groups.min(u16::MAX as usize) as u16,
        n_pmem0_groups.min(u16::MAX as usize) as u16,
        dax_dec,
    );
    if plan.halted_by_thermal && (n_pool_groups > 0 || n_pmem0_groups > 0) {
        return Err(format!(
            "Optane DAX thermal halt at prefill layer {layer_idx}: {n_pool_groups} pool + {n_pmem0_groups} pmem0 groups blocked"
        ));
    }

    let cfg_imc = imc.config();
    let concurrent_ddr_cap = (cfg_imc.concurrent_ddr_max as usize).max(1);
    let burst_ddr_cap = (cfg_imc.total_workers as usize).max(concurrent_ddr_cap);
    let dax_cold_cap = if plan.halted_by_thermal {
        0
    } else {
        (dax_dec.allowed_cold_experts as usize).max(1)
    };
    let mut concurrent_pool_cap = if plan.halted_by_thermal {
        0
    } else {
        (cfg_imc.concurrent_pool_max as usize).min(dax_cold_cap)
    };
    let concurrent_pmem0_cap = if plan.halted_by_thermal {
        0
    } else {
        (cfg_imc.concurrent_pmem0_max as usize).min(dax_cold_cap)
    };
    let mut concurrent_optane_cap = if plan.halted_by_thermal {
        0
    } else {
        (cfg_imc
            .concurrent_pool_max
            .saturating_add(cfg_imc.concurrent_pmem0_max) as usize)
            .min(dax_cold_cap)
    };
    let (mut burst_pool_cap, burst_pmem0_cap, mut burst_optane_cap) = match dax_dec.mode {
        DaxThrottleMode::ThermalHalt => (0, 0, 0),
        DaxThrottleMode::BandwidthPaced | DaxThrottleMode::ThermalThrottled => (
            (cfg_imc.burst_pool_max as usize)
                .min(dax_cold_cap)
                .max(1),
            (cfg_imc.burst_pmem0_max as usize)
                .min(dax_cold_cap)
                .clamp(1, 1),
            (cfg_imc
                .burst_pool_max
                .saturating_add(cfg_imc.burst_pmem0_max) as usize)
                .min(dax_cold_cap)
                .max(1),
        ),
        DaxThrottleMode::Nominal => (
            (cfg_imc.burst_pool_max as usize)
                .min(dax_cold_cap)
                .max(1),
            (cfg_imc.burst_pmem0_max as usize)
                .min(dax_cold_cap)
                .max(1),
            (cfg_imc
                .burst_pool_max
                .saturating_add(cfg_imc.burst_pmem0_max) as usize)
                .min(dax_cold_cap)
                .max(1),
        ),
    };
    if m_tokens >= 32
        && dax_dec.mode == DaxThrottleMode::Nominal
        && !plan.halted_by_thermal
        && n_pmem0_groups == 0
    {
        let full_w = worker_pool
            .map(|p| p.n_threads().min(slots.len()).min(batch_slots.len()))
            .unwrap_or(1)
            .max(1);
        concurrent_pool_cap = full_w
            .saturating_sub(concurrent_ddr_cap)
            .max(concurrent_pool_cap);
        concurrent_optane_cap = concurrent_pool_cap.max(concurrent_optane_cap);
        burst_pool_cap = full_w.max(burst_pool_cap);
        burst_optane_cap = full_w.max(burst_optane_cap);
    }

    if let (CpuMoeBackendRef::Exlr8V4(loaded), Some(pool)) = (backend, worker_pool) {
        let n_units_opt = loaded.rel.expert_index(layer_idx).map(|e| e.n_units);
        if m_tokens <= UNIT_SPLIT_MAX_TOKENS
            && m_tokens <= EXL3_UNIT128_MAX_BATCH
            && pool.n_threads() > 1
            && batch_slots.len() >= pool.n_threads()
            && cpu_groups.len() <= meta_slots.len()
            && n_embd % EXL3_HADAMARD_DIM == 0
            && n_units_opt.is_some_and(|nu| nu >= 2)
        {
            let n_grp = cpu_groups.len();
            let mut prepared: Vec<PreparedV4Expert<'_>> = Vec::with_capacity(n_grp);
            let mut ddr_tasks: Vec<UnitSliceTask> = Vec::with_capacity(n_grp * 4);
            let mut pool_tasks: Vec<UnitSliceTask> = Vec::with_capacity(n_grp);
            let mut pmem0_tasks: Vec<UnitSliceTask> = Vec::with_capacity(n_grp);
            let mut grp_row_base: Vec<usize> = Vec::with_capacity(n_grp);
            let mut grp_n_chunks: Vec<usize> = Vec::with_capacity(n_grp);
            let mut total_partial_rows = 0usize;

            for (gi, (&(grp, tier), meta)) in
                cpu_groups.iter().zip(meta_slots.iter_mut()).enumerate()
            {
                let exp = prepare_v4_expert_into(loaded, layer_idx, grp.expert_id, meta)?;
                let nu = exp.n_units;
                let n_slices = match tier {
                    Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                        ddr_slices_per_expert(n_ddr_groups, nu, tune.za_slices)
                    }
                    Exlr8PlacementTier::OptanePool => {
                        optane_slices_per_expert(n_pool_groups, nu, tune.opt_split_max)
                    }
                    Exlr8PlacementTier::OptanePmem0 => 1,
                };
                let m_g = grp.token_indices.len();
                grp_row_base.push(total_partial_rows);
                let mut chunks = 0usize;
                for c in 0..n_slices {
                    let u_start = (c * nu) / n_slices;
                    let u_end = ((c + 1) * nu) / n_slices;
                    if u_start >= u_end {
                        continue;
                    }
                    let task = UnitSliceTask {
                        expert_idx: gi,
                        u_start,
                        u_end,
                        partial_row_base: total_partial_rows,
                    };
                    match tier {
                        Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                            ddr_tasks.push(task);
                        }
                        Exlr8PlacementTier::OptanePool => {
                            pool_tasks.push(task);
                        }
                        Exlr8PlacementTier::OptanePmem0 => {
                            pmem0_tasks.push(task);
                        }
                    }
                    total_partial_rows = total_partial_rows.saturating_add(m_g);
                    chunks += 1;
                }
                grp_n_chunks.push(chunks);
                prepared.push(exp);
            }

            let need_partials = total_partial_rows.saturating_mul(n_embd);
            if unit_partials.len() < need_partials {
                unit_partials.resize(need_partials, 0.0);
            }

            struct UnitBatchCtx<'a> {
                prepared: &'a [PreparedV4Expert<'a>],
                cpu_groups: &'a [(&'a BatchedExpertRouting, Exlr8PlacementTier)],
                host_xrot: &'a [f32],
                n_embd: usize,
                prefetch_hint: Exlr8PrefetchHint,
                ddr_tasks: &'a [UnitSliceTask],
                pool_tasks: &'a [UnitSliceTask],
                pmem0_tasks: &'a [UnitSliceTask],
                halted_by_thermal: bool,
                concurrent_ddr_cap: usize,
                burst_ddr_cap: usize,
                concurrent_pool_cap: usize,
                concurrent_pmem0_cap: usize,
                concurrent_optane_cap: usize,
                burst_pool_cap: usize,
                burst_pmem0_cap: usize,
                burst_optane_cap: usize,
                ddr_next: AtomicUsize,
                ddr_rem: AtomicUsize,
                pool_next: AtomicUsize,
                pmem0_next: AtomicUsize,
                opt_rem: AtomicUsize,
                active_ddr: AtomicUsize,
                active_pool: AtomicUsize,
                active_pmem0: AtomicUsize,
                active_optane: AtomicUsize,
                zone_a_worker_us: AtomicU64,
                optane_worker_us: AtomicU64,
                err_flag: AtomicUsize,
                batch_slots: DisjointBatchSlots,
                partials: DisjointAccSlices,
            }

            let ctx = UnitBatchCtx {
                prepared: &prepared,
                cpu_groups,
                host_xrot: &host_xrot[..need_xrot],
                n_embd,
                prefetch_hint: tune.prefetch_hint,
                ddr_tasks: &ddr_tasks,
                pool_tasks: &pool_tasks,
                pmem0_tasks: &pmem0_tasks,
                halted_by_thermal: plan.halted_by_thermal,
                concurrent_ddr_cap,
                burst_ddr_cap,
                concurrent_pool_cap,
                concurrent_pmem0_cap,
                concurrent_optane_cap,
                burst_pool_cap,
                burst_pmem0_cap,
                burst_optane_cap,
                ddr_next: AtomicUsize::new(0),
                ddr_rem: AtomicUsize::new(ddr_tasks.len()),
                pool_next: AtomicUsize::new(0),
                pmem0_next: AtomicUsize::new(0),
                opt_rem: AtomicUsize::new(pool_tasks.len().saturating_add(pmem0_tasks.len())),
                active_ddr: AtomicUsize::new(0),
                active_pool: AtomicUsize::new(0),
                active_pmem0: AtomicUsize::new(0),
                active_optane: AtomicUsize::new(0),
                zone_a_worker_us: AtomicU64::new(0),
                optane_worker_us: AtomicU64::new(0),
                err_flag: AtomicUsize::new(0),
                batch_slots: DisjointBatchSlots::new(batch_slots),
                partials: DisjointAccSlices::new(&mut unit_partials[..need_partials]),
            };

            fn eval_unit_batch_task(
                ctx: &UnitBatchCtx<'_>,
                task: UnitSliceTask,
                bslot: &mut PrefillWorkerBatchSlot,
                hint: Exlr8PrefetchHint,
            ) -> bool {
                let exp = &ctx.prepared[task.expert_idx];
                let grp = ctx.cpu_groups[task.expert_idx].0;
                let m_g = grp.token_indices.len();
                if m_g == 0 || m_g > EXL3_UNIT128_MAX_BATCH {
                    return false;
                }
                let mut x_arr: [&[f32]; EXL3_UNIT128_MAX_BATCH] = [&[]; EXL3_UNIT128_MAX_BATCH];
                for k in 0..m_g {
                    let ti = grp.token_indices[k];
                    x_arr[k] = &ctx.host_xrot[ti * ctx.n_embd..(ti + 1) * ctx.n_embd];
                }
                // SAFETY: [partial_row_base .. partial_row_base + m_g] is exclusive to this task.
                let mut rem = unsafe {
                    ctx.partials.slice_mut(
                        task.partial_row_base * ctx.n_embd,
                        m_g * ctx.n_embd,
                    )
                };
                let mut out_arr: [&mut [f32]; EXL3_UNIT128_MAX_BATCH] =
                    core::array::from_fn(|k| {
                        if k < m_g {
                            let (head, tail) =
                                core::mem::take(&mut rem).split_at_mut(ctx.n_embd);
                            rem = tail;
                            head
                        } else {
                            &mut []
                        }
                    });
                exl3_unit128_expert_batch_unit_range_raw_z_into(
                    &exp.g_units[..exp.n_units],
                    &exp.u_units[..exp.n_units],
                    &exp.d_units[..exp.n_units],
                    task.u_start,
                    task.u_end,
                    &x_arr[..m_g],
                    exp.su_block_gate,
                    &exp.g_su_idx[..exp.n_units],
                    exp.su_block_up,
                    &exp.u_su_idx[..exp.n_units],
                    exp.svh_gate,
                    exp.svh_up,
                    exp.suh_down,
                    exp.hidden_dim,
                    exp.inter_dim,
                    &mut bslot.scratch,
                    &mut out_arr[..m_g],
                    false,
                    hint,
                )
                .is_ok()
            }

            fn run_unit_batch_worker(
                ctx: &UnitBatchCtx<'_>,
                tid: usize,
                _team: usize,
                _bar: &ti_cpu::worker_pool::SpinBarrier,
            ) {
                if tid >= ctx.batch_slots.len {
                    return;
                }
                // SAFETY: Each worker tid exclusively owns batch_slots[tid].
                let bslot = unsafe { ctx.batch_slots.slot_mut(tid) };
                loop {
                    if !ctx.halted_by_thermal {
                        let ddr_active = ctx.ddr_rem.load(Ordering::Acquire) > 0;
                        let (pool_cap, pmem0_cap, opt_cap) = if ddr_active {
                            (
                                ctx.concurrent_pool_cap,
                                ctx.concurrent_pmem0_cap,
                                ctx.concurrent_optane_cap,
                            )
                        } else {
                            (
                                ctx.burst_pool_cap,
                                ctx.burst_pmem0_cap,
                                ctx.burst_optane_cap,
                            )
                        };

                        if ctx.pool_next.load(Ordering::Relaxed) < ctx.pool_tasks.len()
                            && try_acquire_optane_slot(
                                &ctx.active_pool,
                                pool_cap,
                                &ctx.active_optane,
                                opt_cap,
                            )
                        {
                            let i = ctx.pool_next.fetch_add(1, Ordering::Relaxed);
                            if i < ctx.pool_tasks.len() {
                                let t0 = Instant::now();
                                if !eval_unit_batch_task(
                                    ctx,
                                    ctx.pool_tasks[i],
                                    bslot,
                                    ctx.prefetch_hint,
                                ) {
                                    ctx.err_flag.store(1, Ordering::Release);
                                }
                                ctx.optane_worker_us
                                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                                ctx.opt_rem.fetch_sub(1, Ordering::AcqRel);
                                ctx.active_pool.fetch_sub(1, Ordering::AcqRel);
                                ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                                continue;
                            }
                            ctx.active_pool.fetch_sub(1, Ordering::AcqRel);
                            ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                        }

                        if ctx.pmem0_next.load(Ordering::Relaxed) < ctx.pmem0_tasks.len()
                            && try_acquire_optane_slot(
                                &ctx.active_pmem0,
                                pmem0_cap,
                                &ctx.active_optane,
                                opt_cap,
                            )
                        {
                            let i = ctx.pmem0_next.fetch_add(1, Ordering::Relaxed);
                            if i < ctx.pmem0_tasks.len() {
                                let t0 = Instant::now();
                                if !eval_unit_batch_task(
                                    ctx,
                                    ctx.pmem0_tasks[i],
                                    bslot,
                                    ctx.prefetch_hint,
                                ) {
                                    ctx.err_flag.store(1, Ordering::Release);
                                }
                                ctx.optane_worker_us
                                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                                ctx.opt_rem.fetch_sub(1, Ordering::AcqRel);
                                ctx.active_pmem0.fetch_sub(1, Ordering::AcqRel);
                                ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                                continue;
                            }
                            ctx.active_pmem0.fetch_sub(1, Ordering::AcqRel);
                            ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                        }
                    }

                    let opt_active =
                        !ctx.halted_by_thermal && ctx.opt_rem.load(Ordering::Acquire) > 0;
                    let ddr_cap = if opt_active {
                        ctx.concurrent_ddr_cap
                    } else {
                        ctx.burst_ddr_cap
                    };
                    if ctx.ddr_next.load(Ordering::Relaxed) < ctx.ddr_tasks.len()
                        && try_inc_bounded(&ctx.active_ddr, ddr_cap)
                    {
                        let i = ctx.ddr_next.fetch_add(1, Ordering::Relaxed);
                        if i < ctx.ddr_tasks.len() {
                            let t0 = Instant::now();
                            if !eval_unit_batch_task(
                                ctx,
                                ctx.ddr_tasks[i],
                                bslot,
                                ctx.prefetch_hint,
                            ) {
                                ctx.err_flag.store(1, Ordering::Release);
                            }
                            ctx.zone_a_worker_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                            ctx.ddr_rem.fetch_sub(1, Ordering::AcqRel);
                            ctx.active_ddr.fetch_sub(1, Ordering::AcqRel);
                            continue;
                        }
                        ctx.active_ddr.fetch_sub(1, Ordering::AcqRel);
                    }

                    let rem_ddr = ctx.ddr_next.load(Ordering::Relaxed) < ctx.ddr_tasks.len();
                    let rem_pool = !ctx.halted_by_thermal
                        && ctx.pool_next.load(Ordering::Relaxed) < ctx.pool_tasks.len();
                    let rem_pmem0 = !ctx.halted_by_thermal
                        && ctx.pmem0_next.load(Ordering::Relaxed) < ctx.pmem0_tasks.len();
                    if !rem_ddr && !rem_pool && !rem_pmem0 {
                        break;
                    }
                    core::hint::spin_loop();
                }
            }

            pool.run_team(&ctx, run_unit_batch_worker);
            if ctx.err_flag.load(Ordering::Acquire) != 0 {
                return Err(format!(
                    "unit-split prefill CPU MoE failed at layer {layer_idx}"
                ));
            }
            let e_sum = &mut slots[0].out[..n_embd];
            for (gi, &(grp, _)) in cpu_groups.iter().enumerate() {
                let m_g = grp.token_indices.len();
                let n_c = grp_n_chunks[gi];
                let r_base = grp_row_base[gi];
                if m_g == 0 || n_c == 0 {
                    continue;
                }
                let exp = &prepared[gi];
                for (k, (&ti, &wt)) in grp.token_indices.iter().zip(grp.weights.iter()).enumerate() {
                    let row0 = r_base + k;
                    e_sum.copy_from_slice(&unit_partials[row0 * n_embd..(row0 + 1) * n_embd]);
                    for c in 1..n_c {
                        let r = r_base + c * m_g + k;
                        let p = &unit_partials[r * n_embd..(r + 1) * n_embd];
                        for j in 0..n_embd {
                            e_sum[j] += p[j];
                        }
                    }
                    let dst = &mut host_cpu_moe[ti * n_embd..(ti + 1) * n_embd];
                    exl3_unit128_apply_down_epilogue_weighted_into(
                        e_sum,
                        exp.sv_block_down,
                        exp.signs_out,
                        wt,
                        dst,
                        true,
                    )?;
                }
            }
            let wall_us = t_wall.elapsed().as_micros() as u64;
            let za_w = ctx.zone_a_worker_us.load(Ordering::Relaxed);
            let opt_w = ctx.optane_worker_us.load(Ordering::Relaxed);
            let tot_w = za_w.saturating_add(opt_w);
            let (za_us, opt_us) = if tot_w == 0 {
                if n_pool_groups + n_pmem0_groups > 0 {
                    (0, wall_us)
                } else {
                    (wall_us, 0)
                }
            } else {
                let z = ((wall_us as u128 * za_w as u128) / (tot_w as u128)) as u64;
                (z, wall_us.saturating_sub(z))
            };
            return Ok((za_us, opt_us));
        }
    }

    let mut pair_base: Vec<usize> = Vec::with_capacity(cpu_groups.len());
    let mut total_pairs = 0usize;
    for &(grp, _) in cpu_groups {
        pair_base.push(total_pairs);
        total_pairs = total_pairs.saturating_add(grp.token_indices.len());
    }
    let need_pair_buf = total_pairs.saturating_mul(n_embd);
    if worker_acc.len() < need_pair_buf {
        worker_acc.resize(need_pair_buf, 0.0);
    }

    let n_workers = worker_pool
        .map(|p| {
            p.n_threads()
                .min(slots.len())
                .min(batch_slots.len())
                .min(cpu_groups.len())
        })
        .unwrap_or(1)
        .max(1);

    if n_workers <= 1 || worker_pool.is_none() {
        let ws = &mut slots[0];
        let bslot = &mut batch_slots[0];
        let mut za_us = 0u64;
        let mut opt_us = 0u64;
        for (gi, &(grp, tier)) in cpu_groups.iter().enumerate() {
            let t0 = Instant::now();
            let pb = pair_base[gi];
            let m_g = grp.token_indices.len();
            let dst_rows = &mut worker_acc[pb * n_embd..(pb + m_g) * n_embd];
            match backend {
                CpuMoeBackendRef::Exlr8V4(loaded) => {
                    eval_v4_cpu_expert_group_into_rows(
                        loaded,
                        layer_idx,
                        grp.expert_id,
                        &grp.token_indices,
                        &host_xrot[..need_xrot],
                        n_embd,
                        ws,
                        bslot,
                        dst_rows,
                        tune.prefetch_hint,
                    )?;
                }
                CpuMoeBackendRef::Exl3(_) => {
                    for (k, &ti) in grp.token_indices.iter().enumerate() {
                        let x_row = &host_norm[ti * n_embd..(ti + 1) * n_embd];
                        let xr_opt = if has_shared_xrot {
                            Some(&host_xrot[ti * n_embd..(ti + 1) * n_embd])
                        } else {
                            None
                        };
                        eval_single_backend_cpu_expert_into(
                            backend,
                            layer_idx,
                            grp.expert_id,
                            x_row,
                            xr_opt,
                            ws,
                        )?;
                        dst_rows[k * n_embd..(k + 1) * n_embd]
                            .copy_from_slice(&ws.out[..n_embd]);
                    }
                }
            }
            for (k, (&ti, &wt)) in grp.token_indices.iter().zip(grp.weights.iter()).enumerate() {
                let eo = &dst_rows[k * n_embd..(k + 1) * n_embd];
                let dst = &mut host_cpu_moe[ti * n_embd..(ti + 1) * n_embd];
                for j in 0..n_embd {
                    dst[j] += wt * eo[j];
                }
            }
            let us = t0.elapsed().as_micros() as u64;
            match tier {
                Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                    za_us = za_us.saturating_add(us);
                }
                Exlr8PlacementTier::OptanePool | Exlr8PlacementTier::OptanePmem0 => {
                    opt_us = opt_us.saturating_add(us);
                }
            }
        }
        return Ok((za_us, opt_us));
    }

    let mut ddr_indices: Vec<usize> = Vec::with_capacity(n_ddr_groups);
    let mut pool_indices: Vec<usize> = Vec::with_capacity(n_pool_groups);
    let mut pmem0_indices: Vec<usize> = Vec::with_capacity(n_pmem0_groups);
    for (gi, &(_, tier)) in cpu_groups.iter().enumerate() {
        match tier {
            Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => ddr_indices.push(gi),
            Exlr8PlacementTier::OptanePool => pool_indices.push(gi),
            Exlr8PlacementTier::OptanePmem0 => pmem0_indices.push(gi),
        }
    }
    let sort_desc = |v: &mut Vec<usize>| {
        v.sort_by(|&a, &b| {
            cpu_groups[b]
                .0
                .token_indices
                .len()
                .cmp(&cpu_groups[a].0.token_indices.len())
                .then_with(|| a.cmp(&b))
        });
    };
    sort_desc(&mut ddr_indices);
    sort_desc(&mut pool_indices);
    sort_desc(&mut pmem0_indices);

    struct PrefillStealCtx<'a> {
        backend: CpuMoeBackendRef<'a>,
        layer_idx: usize,
        n_embd: usize,
        prefetch_hint: Exlr8PrefetchHint,
        host_norm: &'a [f32],
        host_xrot: &'a [f32],
        has_shared_xrot: bool,
        cpu_groups: &'a [(&'a BatchedExpertRouting, Exlr8PlacementTier)],
        pair_base: &'a [usize],
        ddr_indices: &'a [usize],
        pool_indices: &'a [usize],
        pmem0_indices: &'a [usize],
        halted_by_thermal: bool,
        concurrent_ddr_cap: usize,
        burst_ddr_cap: usize,
        concurrent_pool_cap: usize,
        concurrent_pmem0_cap: usize,
        concurrent_optane_cap: usize,
        burst_pool_cap: usize,
        burst_pmem0_cap: usize,
        burst_optane_cap: usize,
        ddr_next: AtomicUsize,
        ddr_rem: AtomicUsize,
        pool_next: AtomicUsize,
        pmem0_next: AtomicUsize,
        opt_rem: AtomicUsize,
        active_ddr: AtomicUsize,
        active_pool: AtomicUsize,
        active_pmem0: AtomicUsize,
        active_optane: AtomicUsize,
        zone_a_worker_us: AtomicU64,
        optane_worker_us: AtomicU64,
        slots: DisjointWorkerSlots,
        batch_slots: DisjointBatchSlots,
        pair_outs: DisjointAccSlices,
        err_flag: AtomicUsize,
    }

    let ctx = PrefillStealCtx {
        backend,
        layer_idx,
        n_embd,
        prefetch_hint: tune.prefetch_hint,
        host_norm,
        host_xrot: &host_xrot[..need_xrot],
        has_shared_xrot,
        cpu_groups,
        pair_base: &pair_base,
        ddr_indices: &ddr_indices,
        pool_indices: &pool_indices,
        pmem0_indices: &pmem0_indices,
        halted_by_thermal: plan.halted_by_thermal,
        concurrent_ddr_cap,
        burst_ddr_cap: burst_ddr_cap.min(n_workers),
        concurrent_pool_cap,
        concurrent_pmem0_cap,
        concurrent_optane_cap,
        burst_pool_cap,
        burst_pmem0_cap,
        burst_optane_cap,
        ddr_next: AtomicUsize::new(0),
        ddr_rem: AtomicUsize::new(ddr_indices.len()),
        pool_next: AtomicUsize::new(0),
        pmem0_next: AtomicUsize::new(0),
        opt_rem: AtomicUsize::new(pool_indices.len().saturating_add(pmem0_indices.len())),
        active_ddr: AtomicUsize::new(0),
        active_pool: AtomicUsize::new(0),
        active_pmem0: AtomicUsize::new(0),
        active_optane: AtomicUsize::new(0),
        zone_a_worker_us: AtomicU64::new(0),
        optane_worker_us: AtomicU64::new(0),
        slots: DisjointWorkerSlots::new(slots),
        batch_slots: DisjointBatchSlots::new(batch_slots),
        pair_outs: DisjointAccSlices::new(&mut worker_acc[..need_pair_buf]),
        err_flag: AtomicUsize::new(0),
    };

    fn eval_prefill_group(
        ctx: &PrefillStealCtx<'_>,
        gi: usize,
        ws: &mut ExpertWorkerScratch,
        bslot: &mut PrefillWorkerBatchSlot,
    ) -> bool {
        let grp = ctx.cpu_groups[gi].0;
        let m_g = grp.token_indices.len();
        let pb = ctx.pair_base[gi];
        // SAFETY: [pb .. pb + m_g] is exclusive to group gi.
        let dst_rows = unsafe { ctx.pair_outs.slice_mut(pb * ctx.n_embd, m_g * ctx.n_embd) };
        match ctx.backend {
            CpuMoeBackendRef::Exlr8V4(loaded) => eval_v4_cpu_expert_group_into_rows(
                loaded,
                ctx.layer_idx,
                grp.expert_id,
                &grp.token_indices,
                ctx.host_xrot,
                ctx.n_embd,
                ws,
                bslot,
                dst_rows,
                ctx.prefetch_hint,
            )
            .is_ok(),
            CpuMoeBackendRef::Exl3(_) => {
                for (k, &ti) in grp.token_indices.iter().enumerate() {
                    let x_row = &ctx.host_norm[ti * ctx.n_embd..(ti + 1) * ctx.n_embd];
                    let xr_opt = if ctx.has_shared_xrot {
                        Some(&ctx.host_xrot[ti * ctx.n_embd..(ti + 1) * ctx.n_embd])
                    } else {
                        None
                    };
                    if eval_single_backend_cpu_expert_into(
                        ctx.backend,
                        ctx.layer_idx,
                        grp.expert_id,
                        x_row,
                        xr_opt,
                        ws,
                    )
                    .is_err()
                    {
                        return false;
                    }
                    dst_rows[k * ctx.n_embd..(k + 1) * ctx.n_embd]
                        .copy_from_slice(&ws.out[..ctx.n_embd]);
                }
                true
            }
        }
    }

    fn run_prefill_steal_worker(
        ctx: &PrefillStealCtx<'_>,
        tid: usize,
        _team: usize,
        _bar: &ti_cpu::worker_pool::SpinBarrier,
    ) {
        if tid >= ctx.slots.len || tid >= ctx.batch_slots.len {
            return;
        }
        // SAFETY: tid < slots.len and each worker exclusively owns slot tid.
        let ws = unsafe { ctx.slots.slot_mut(tid) };
        // SAFETY: tid < batch_slots.len and each worker exclusively owns batch slot tid.
        let bslot = unsafe { ctx.batch_slots.slot_mut(tid) };
        loop {
            if !ctx.halted_by_thermal {
                let ddr_active = ctx.ddr_rem.load(Ordering::Acquire) > 0;
                let (pool_cap, pmem0_cap, opt_cap) = if ddr_active {
                    (
                        ctx.concurrent_pool_cap,
                        ctx.concurrent_pmem0_cap,
                        ctx.concurrent_optane_cap,
                    )
                } else {
                    (
                        ctx.burst_pool_cap,
                        ctx.burst_pmem0_cap,
                        ctx.burst_optane_cap,
                    )
                };

                if ctx.pool_next.load(Ordering::Relaxed) < ctx.pool_indices.len()
                    && try_acquire_optane_slot(
                        &ctx.active_pool,
                        pool_cap,
                        &ctx.active_optane,
                        opt_cap,
                    )
                {
                    let i = ctx.pool_next.fetch_add(1, Ordering::Relaxed);
                    if i < ctx.pool_indices.len() {
                        let t0 = Instant::now();
                        if !eval_prefill_group(ctx, ctx.pool_indices[i], ws, bslot) {
                            ctx.err_flag.store(1, Ordering::Release);
                        }
                        ctx.optane_worker_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        ctx.opt_rem.fetch_sub(1, Ordering::AcqRel);
                        ctx.active_pool.fetch_sub(1, Ordering::AcqRel);
                        ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    ctx.active_pool.fetch_sub(1, Ordering::AcqRel);
                    ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                }

                if ctx.pmem0_next.load(Ordering::Relaxed) < ctx.pmem0_indices.len()
                    && try_acquire_optane_slot(
                        &ctx.active_pmem0,
                        pmem0_cap,
                        &ctx.active_optane,
                        opt_cap,
                    )
                {
                    let i = ctx.pmem0_next.fetch_add(1, Ordering::Relaxed);
                    if i < ctx.pmem0_indices.len() {
                        let t0 = Instant::now();
                        if !eval_prefill_group(ctx, ctx.pmem0_indices[i], ws, bslot) {
                            ctx.err_flag.store(1, Ordering::Release);
                        }
                        ctx.optane_worker_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        ctx.opt_rem.fetch_sub(1, Ordering::AcqRel);
                        ctx.active_pmem0.fetch_sub(1, Ordering::AcqRel);
                        ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    ctx.active_pmem0.fetch_sub(1, Ordering::AcqRel);
                    ctx.active_optane.fetch_sub(1, Ordering::AcqRel);
                }
            }

            let opt_active = !ctx.halted_by_thermal && ctx.opt_rem.load(Ordering::Acquire) > 0;
            let ddr_cap = if opt_active {
                ctx.concurrent_ddr_cap
            } else {
                ctx.burst_ddr_cap
            };
            if ctx.ddr_next.load(Ordering::Relaxed) < ctx.ddr_indices.len()
                && try_inc_bounded(&ctx.active_ddr, ddr_cap)
            {
                let i = ctx.ddr_next.fetch_add(1, Ordering::Relaxed);
                if i < ctx.ddr_indices.len() {
                    let t0 = Instant::now();
                    if !eval_prefill_group(ctx, ctx.ddr_indices[i], ws, bslot) {
                        ctx.err_flag.store(1, Ordering::Release);
                    }
                    ctx.zone_a_worker_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    ctx.ddr_rem.fetch_sub(1, Ordering::AcqRel);
                    ctx.active_ddr.fetch_sub(1, Ordering::AcqRel);
                    continue;
                }
                ctx.active_ddr.fetch_sub(1, Ordering::AcqRel);
            }

            let rem_ddr = ctx.ddr_next.load(Ordering::Relaxed) < ctx.ddr_indices.len();
            let rem_pool = !ctx.halted_by_thermal
                && ctx.pool_next.load(Ordering::Relaxed) < ctx.pool_indices.len();
            let rem_pmem0 = !ctx.halted_by_thermal
                && ctx.pmem0_next.load(Ordering::Relaxed) < ctx.pmem0_indices.len();
            if !rem_ddr && !rem_pool && !rem_pmem0 {
                break;
            }
            core::hint::spin_loop();
        }
    }

    if let Some(pool) = worker_pool {
        pool.run_team(&ctx, run_prefill_steal_worker);
    }
    if ctx.err_flag.load(Ordering::Acquire) != 0 {
        return Err(format!(
            "parallel prefill CPU MoE failed at layer {layer_idx}"
        ));
    }
    if m_tokens >= 32 {
        if let Some(pool) = worker_pool {
            if pool.n_threads() > 1 {
                let mut tok_counts = vec![0usize; m_tokens];
                for &(grp, _) in cpu_groups {
                    for &ti in &grp.token_indices {
                        if ti < m_tokens {
                            tok_counts[ti] = tok_counts[ti].saturating_add(1);
                        }
                    }
                }
                let mut tok_off = vec![0usize; m_tokens + 1];
                for ti in 0..m_tokens {
                    tok_off[ti + 1] = tok_off[ti].saturating_add(tok_counts[ti]);
                }
                let total_entries = tok_off[m_tokens];
                let mut tok_cursor = tok_off[..m_tokens].to_vec();
                let mut tok_pair_idx = vec![0usize; total_entries];
                let mut tok_pair_wt = vec![0.0f32; total_entries];
                for (gi, &(grp, _)) in cpu_groups.iter().enumerate() {
                    let pb = pair_base[gi];
                    for (k, (&ti, &wt)) in grp.token_indices.iter().zip(grp.weights.iter()).enumerate() {
                        if ti < m_tokens {
                            let pos = tok_cursor[ti];
                            tok_cursor[ti] = pos + 1;
                            tok_pair_idx[pos] = pb + k;
                            tok_pair_wt[pos] = wt;
                        }
                    }
                }
                struct ScatterCtx<'a> {
                    worker_acc: &'a [f32],
                    tok_off: &'a [usize],
                    tok_pair_idx: &'a [usize],
                    tok_pair_wt: &'a [f32],
                    m_tokens: usize,
                    n_embd: usize,
                    out_moe: DisjointAccSlices,
                }
                let sctx = ScatterCtx {
                    worker_acc: &worker_acc[..need_pair_buf],
                    tok_off: &tok_off,
                    tok_pair_idx: &tok_pair_idx,
                    tok_pair_wt: &tok_pair_wt,
                    m_tokens,
                    n_embd,
                    out_moe: DisjointAccSlices::new(&mut host_cpu_moe[..m_tokens * n_embd]),
                };
                fn run_scatter_worker(
                    ctx: &ScatterCtx<'_>,
                    tid: usize,
                    team: usize,
                    _bar: &ti_cpu::worker_pool::SpinBarrier,
                ) {
                    if team == 0 || tid >= team {
                        return;
                    }
                    let t0 = (tid.saturating_mul(ctx.m_tokens)) / team;
                    let t1 = ((tid + 1).saturating_mul(ctx.m_tokens)) / team;
                    for ti in t0..t1 {
                        let p0 = ctx.tok_off[ti];
                        let p1 = ctx.tok_off[ti + 1];
                        if p0 == p1 {
                            continue;
                        }
                        // SAFETY: Each worker tid owns disjoint token rows [t0..t1) in out_moe.
                        let dst = unsafe { ctx.out_moe.slice_mut(ti * ctx.n_embd, ctx.n_embd) };
                        for p in p0..p1 {
                            let pi = ctx.tok_pair_idx[p];
                            let wt = ctx.tok_pair_wt[p];
                            let eo = &ctx.worker_acc[pi * ctx.n_embd..(pi + 1) * ctx.n_embd];
                            for j in 0..ctx.n_embd {
                                dst[j] += wt * eo[j];
                            }
                        }
                    }
                }
                pool.run_team(&sctx, run_scatter_worker);
            } else {
                for (gi, &(grp, _)) in cpu_groups.iter().enumerate() {
                    let pb = pair_base[gi];
                    for (k, (&ti, &wt)) in grp.token_indices.iter().zip(grp.weights.iter()).enumerate() {
                        let eo = &worker_acc[(pb + k) * n_embd..(pb + k + 1) * n_embd];
                        let dst = &mut host_cpu_moe[ti * n_embd..(ti + 1) * n_embd];
                        for j in 0..n_embd {
                            dst[j] += wt * eo[j];
                        }
                    }
                }
            }
        } else {
            for (gi, &(grp, _)) in cpu_groups.iter().enumerate() {
                let pb = pair_base[gi];
                for (k, (&ti, &wt)) in grp.token_indices.iter().zip(grp.weights.iter()).enumerate() {
                    let eo = &worker_acc[(pb + k) * n_embd..(pb + k + 1) * n_embd];
                    let dst = &mut host_cpu_moe[ti * n_embd..(ti + 1) * n_embd];
                    for j in 0..n_embd {
                        dst[j] += wt * eo[j];
                    }
                }
            }
        }
    } else {
        for (gi, &(grp, _)) in cpu_groups.iter().enumerate() {
            let pb = pair_base[gi];
            for (k, (&ti, &wt)) in grp.token_indices.iter().zip(grp.weights.iter()).enumerate() {
                let eo = &worker_acc[(pb + k) * n_embd..(pb + k + 1) * n_embd];
                let dst = &mut host_cpu_moe[ti * n_embd..(ti + 1) * n_embd];
                for j in 0..n_embd {
                    dst[j] += wt * eo[j];
                }
            }
        }
    }
    let wall_us = t_wall.elapsed().as_micros() as u64;
    let za_w = ctx.zone_a_worker_us.load(Ordering::Relaxed);
    let opt_w = ctx.optane_worker_us.load(Ordering::Relaxed);
    let tot_w = za_w.saturating_add(opt_w);
    let (za_us, opt_us) = if tot_w == 0 {
        if n_pool_groups + n_pmem0_groups > 0 {
            (0, wall_us)
        } else {
            (wall_us, 0)
        }
    } else {
        let z = ((wall_us as u128 * za_w as u128) / (tot_w as u128)) as u64;
        (z, wall_us.saturating_sub(z))
    };
    Ok((za_us, opt_us))
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_mla_attention_one_token(
    kernels: &Glm53CudaKernels,
    prefill: &Glm53PrefillPipeline,
    attn: &GpuMlaAttnWeights,
    ws: &Glm53GpuWorkspace,
    kv_q8_ptr: CUdeviceptr,
    kv_sc_ptr: CUdeviceptr,
    k_pe_cache_ptr: CUdeviceptr,
    kv_f32_opt: Option<CUdeviceptr>,
    compact_q8: bool,
    q_all_dptr: CUdeviceptr,
    q_pe_dptr: CUdeviceptr,
    sel_pos_dptr: CUdeviceptr,
    sel_pos_host: &[i32],
    n_sel: usize,
    out_concat_dptr: CUdeviceptr,
    cfg: &Glm53Config,
    kq_scale: f32,
    kv_b_f16_cached: Option<CUdeviceptr>,
) -> Result<(), String> {
    let kv_lora = cfg.kv_lora_rank;
    let qk_nope = cfg.qk_nope_head_dim;
    let rope_dim = cfg.qk_rope_head_dim;
    let v_dim = cfg.v_head_dim;
    let kv_exp_tok = cfg.n_head * (qk_nope + v_dim);
    let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
    let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();

    if compact_q8 {
        let (recon_ptr, recon_cap) = kernels.scratch().device_range("recon_w_f16")?;
        match &attn.kv_b_proj {
            GpuKvBProj::Unified(u_mat) => {
                let head_stride = qk_nope + v_dim;
                if let Some(w_ptr) = kv_b_f16_cached {
                    kernels.launch_mla_absorb_q_f16(
                        q_all_dptr,
                        w_ptr,
                        ws.q_abs_f32.as_device_ptr(),
                        cfg.n_head,
                        qk_nope,
                        rope_dim,
                        head_stride,
                        kv_lora,
                    )?;
                } else if !u_mat.mla_absorb_q_batch(
                    kernels,
                    q_all_dptr,
                    ws.q_abs_f32.as_device_ptr(),
                    1,
                    cfg.n_head,
                    qk_nope,
                    rope_dim,
                    head_stride,
                    kv_lora,
                    recon_ptr,
                    recon_cap,
                )? {
                    return Err(
                        "absorbed MLA Q8_0 requires linear Unified kv_b_proj".to_string(),
                    );
                }
                kernels.launch_mla_q8_f16kpe_attn_decode(
                    ws.q_abs_f32.as_device_ptr(),
                    q_pe_dptr,
                    kv_q8_ptr,
                    kv_sc_ptr,
                    k_pe_cache_ptr,
                    sel_pos_dptr,
                    n_sel,
                    ws.out_latent_f32.as_device_ptr(),
                    cfg.n_head,
                    kv_lora,
                    rope_dim,
                    kq_scale,
                )?;
                if let Some(w_ptr) = kv_b_f16_cached {
                    kernels.launch_mla_project_v_f16(
                        w_ptr,
                        ws.out_latent_f32.as_device_ptr(),
                        out_concat_dptr,
                        cfg.n_head,
                        v_dim,
                        head_stride,
                        qk_nope,
                        kv_lora,
                    )
                } else if u_mat.mla_project_v_batch(
                    kernels,
                    ws.out_latent_f32.as_device_ptr(),
                    out_concat_dptr,
                    1,
                    cfg.n_head,
                    v_dim,
                    head_stride,
                    qk_nope,
                    kv_lora,
                    recon_ptr,
                    recon_cap,
                )? {
                    Ok(())
                } else {
                    Err("absorbed MLA Q8_0 requires linear Unified kv_b_proj".to_string())
                }
            }
            GpuKvBProj::Split { k_b, v_b } => {
                if !k_b.mla_absorb_q_batch(
                    kernels,
                    q_all_dptr,
                    ws.q_abs_f32.as_device_ptr(),
                    1,
                    cfg.n_head,
                    qk_nope,
                    rope_dim,
                    qk_nope,
                    kv_lora,
                    recon_ptr,
                    recon_cap,
                )? {
                    return Err("absorbed MLA Q8_0 requires linear k_b_proj".to_string());
                }
                kernels.launch_mla_q8_f16kpe_attn_decode(
                    ws.q_abs_f32.as_device_ptr(),
                    q_pe_dptr,
                    kv_q8_ptr,
                    kv_sc_ptr,
                    k_pe_cache_ptr,
                    sel_pos_dptr,
                    n_sel,
                    ws.out_latent_f32.as_device_ptr(),
                    cfg.n_head,
                    kv_lora,
                    rope_dim,
                    kq_scale,
                )?;
                if v_b.mla_project_v_batch(
                    kernels,
                    ws.out_latent_f32.as_device_ptr(),
                    out_concat_dptr,
                    1,
                    cfg.n_head,
                    v_dim,
                    v_dim,
                    0,
                    kv_lora,
                    recon_ptr,
                    recon_cap,
                )? {
                    Ok(())
                } else {
                    Err("absorbed MLA Q8_0 requires linear v_b_proj".to_string())
                }
            }
        }
    } else {
        let sel_lat = ws
            .sel_latent_f32
            .as_ref()
            .ok_or_else(|| "expanded MLA requires sel_latent_f32 workspace".to_string())?;
        let sel_kv = ws
            .sel_kv_exp_f32
            .as_ref()
            .ok_or_else(|| "expanded MLA requires sel_kv_exp_f32 workspace".to_string())?;
        if kv_f32_opt.is_none() {
            kernels.launch_mla_kv_q8_dequant_batch(
                kv_q8_ptr,
                kv_sc_ptr,
                sel_pos_dptr,
                n_sel,
                sel_lat.as_device_ptr(),
                kv_lora,
            )?;
        }
        let mut used_batched_kv_b = false;
        if kv_f32_opt.is_none() && n_sel >= 8 {
            if let GpuKvBProj::Unified(ref u_mat) = attn.kv_b_proj {
                used_batched_kv_b = prefill.dense_matrix_gemm_f32(
                    kernels,
                    u_mat,
                    sel_lat.as_device_ptr(),
                    sel_kv.as_device_ptr(),
                    n_sel,
                )?;
            }
        }
        if !used_batched_kv_b {
            for si in 0..n_sel {
                let lat_ptr = match kv_f32_opt {
                    Some(base) => {
                        let t = sel_pos_host[si] as usize;
                        base + (t * kv_lora * 4) as u64
                    }
                    None => sel_lat.as_device_ptr() + (si * kv_lora * 4) as u64,
                };
                let dst_ptr = sel_kv.as_device_ptr() + (si * kv_exp_tok * 4) as u64;
                match &attn.kv_b_proj {
                    GpuKvBProj::Unified(u_mat) => {
                        u_mat.matvec_f32(kernels, lat_ptr, dst_ptr, x_rot_ptr, z_tmp_ptr)?;
                    }
                    GpuKvBProj::Split { k_b, v_b } => {
                        let k_ptr = ws.split_k_nope_f32.as_device_ptr();
                        let v_ptr = ws.concat_out_f32.as_device_ptr();
                        k_b.matvec_f32(kernels, lat_ptr, k_ptr, x_rot_ptr, z_tmp_ptr)?;
                        v_b.matvec_f32(kernels, lat_ptr, v_ptr, x_rot_ptr, z_tmp_ptr)?;
                        kernels.launch_interleave_kv_split_f32(
                            k_ptr,
                            v_ptr,
                            dst_ptr,
                            cfg.n_head,
                            qk_nope,
                            v_dim,
                        )?;
                    }
                }
            }
        }
        kernels.launch_mla_expanded_attn_decode(
            q_all_dptr,
            q_pe_dptr,
            sel_kv.as_device_ptr(),
            k_pe_cache_ptr,
            sel_pos_dptr,
            n_sel,
            out_concat_dptr,
            cfg.n_head,
            qk_nope,
            rope_dim,
            v_dim,
            kq_scale,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn enqueue_m1_pre_idx(
    kernels: &Glm53CudaKernels,
    gl: &GpuLayerWeights,
    gpu_kv: &Glm53GpuKvCache,
    ws: &Glm53GpuWorkspace,
    cfg: &Glm53Config,
    il: usize,
) -> Result<(), String> {
    let n_embd = cfg.n_embd;
    let q_lora = cfg.q_lora_rank;
    let kv_lora = cfg.kv_lora_rank;
    let qk_nope = cfg.qk_nope_head_dim;
    let rope_dim = cfg.qk_rope_head_dim;
    let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
    let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();

    kernels.launch_rmsnorm_f32(
        ws.x_f32.as_device_ptr(),
        gl.input_layernorm.as_device_ptr(),
        ws.x_norm_f32.as_device_ptr(),
        n_embd,
        cfg.rms_eps,
    )?;
    gl.attn.q_a_proj.matvec_f32(
        kernels,
        ws.x_norm_f32.as_device_ptr(),
        ws.qr_raw_f32.as_device_ptr(),
        x_rot_ptr,
        z_tmp_ptr,
    )?;
    kernels.launch_rmsnorm_f32(
        ws.qr_raw_f32.as_device_ptr(),
        gl.attn.q_a_layernorm.as_device_ptr(),
        ws.qr_f32.as_device_ptr(),
        q_lora,
        cfg.rms_eps,
    )?;
    gl.attn.q_b_proj.matvec_f32(
        kernels,
        ws.qr_f32.as_device_ptr(),
        ws.q_all_f32.as_device_ptr(),
        x_rot_ptr,
        z_tmp_ptr,
    )?;
    gl.attn.kv_a_proj_with_mqa.matvec_f32(
        kernels,
        ws.x_norm_f32.as_device_ptr(),
        ws.kv_raw_f32.as_device_ptr(),
        x_rot_ptr,
        z_tmp_ptr,
    )?;

    let kv_q8_ptr = gpu_kv.kv_q8_base_dptr(il)?;
    let kv_sc_ptr = gpu_kv.kv_scales_base_dptr(il)?;
    let k_pe_cache_ptr = gpu_kv.k_pe_base_dptr(il)?;
    kernels.launch_mla_prep_kv_store_q8_batch(
        ws.kv_raw_f32.as_device_ptr(),
        gl.attn.kv_a_layernorm.as_device_ptr(),
        ws.d_step_pos.as_device_ptr(),
        ws.d_step_phys.as_device_ptr(),
        kv_q8_ptr,
        kv_sc_ptr,
        k_pe_cache_ptr,
        1,
        kv_lora,
        rope_dim,
        cfg.rms_eps,
        cfg.rope_freq_base,
    )?;
    if rope_dim > 0 {
        kernels.launch_mla_extract_rope_q_pe_batch(
            ws.q_all_f32.as_device_ptr(),
            ws.d_step_pos.as_device_ptr(),
            ws.q_pe_f32.as_device_ptr(),
            1,
            cfg.n_head,
            qk_nope,
            rope_dim,
            cfg.rope_freq_base,
        )?;
    }

    if let (Some(ref ix), Some(idx_k_base)) = (&gl.attn.indexer, gpu_kv.idx_k_base_dptr(il)?) {
        let idx_sc_base = gpu_kv
            .idx_k_scales_base_dptr(il)?
            .ok_or_else(|| format!("compact Q8 indexer layer {il} missing idx_k_scales"))?;
        ix.attn_q_b.matvec_f32(
            kernels,
            ws.qr_f32.as_device_ptr(),
            ws.iq_f32.as_device_ptr(),
            x_rot_ptr,
            z_tmp_ptr,
        )?;
        ix.attn_k.matvec_f32(
            kernels,
            ws.x_norm_f32.as_device_ptr(),
            ws.ik_raw_f32.as_device_ptr(),
            x_rot_ptr,
            z_tmp_ptr,
        )?;
        kernels.launch_layernorm_f32(
            ws.ik_raw_f32.as_device_ptr(),
            ix.k_norm_weight.as_device_ptr(),
            ix.k_norm_bias.as_device_ptr(),
            ws.ik_f32.as_device_ptr(),
            cfg.indexer_head_dim,
            cfg.ln_eps,
        )?;
        kernels.launch_idx_rope_store_q8_batch(
            ws.iq_f32.as_device_ptr(),
            ws.ik_f32.as_device_ptr(),
            ws.d_step_pos.as_device_ptr(),
            ws.d_step_phys.as_device_ptr(),
            idx_k_base,
            idx_sc_base,
            1,
            cfg.indexer_n_head,
            cfg.indexer_head_dim,
            rope_dim,
            cfg.rope_freq_base,
        )?;
        ix.proj.matvec_f32(
            kernels,
            ws.x_norm_f32.as_device_ptr(),
            ws.idx_wp_f32.as_device_ptr(),
            x_rot_ptr,
            z_tmp_ptr,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn enqueue_m1_post_idx(
    kernels: &Glm53CudaKernels,
    gl: &GpuLayerWeights,
    gpu_kv: &Glm53GpuKvCache,
    ws: &Glm53GpuWorkspace,
    cfg: &Glm53Config,
    il: usize,
    kq_scale: f32,
) -> Result<(), String> {
    let n_embd = cfg.n_embd;
    let kv_lora = cfg.kv_lora_rank;
    let qk_nope = cfg.qk_nope_head_dim;
    let rope_dim = cfg.qk_rope_head_dim;
    let v_dim = cfg.v_head_dim;
    let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
    let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();
    let kv_q8_ptr = gpu_kv.kv_q8_base_dptr(il)?;
    let kv_sc_ptr = gpu_kv.kv_scales_base_dptr(il)?;
    let k_pe_cache_ptr = gpu_kv.k_pe_base_dptr(il)?;
    let (recon_ptr, recon_cap) = kernels.scratch().device_range("recon_w_f16")?;

    match &gl.attn.kv_b_proj {
        GpuKvBProj::Unified(u_mat) => {
            let head_stride = qk_nope + v_dim;
            if !u_mat.mla_absorb_q_batch(
                kernels,
                ws.q_all_f32.as_device_ptr(),
                ws.q_abs_f32.as_device_ptr(),
                1,
                cfg.n_head,
                qk_nope,
                rope_dim,
                head_stride,
                kv_lora,
                recon_ptr,
                recon_cap,
            )? {
                return Err("M1 MLA Q8_0 requires linear Unified kv_b_proj".to_string());
            }
            kernels.launch_mla_q8_splitk_f32(
                ws.q_abs_f32.as_device_ptr(),
                ws.q_pe_f32.as_device_ptr(),
                kv_q8_ptr,
                kv_sc_ptr,
                k_pe_cache_ptr,
                ws.block_table_i32.as_device_ptr(),
                ws.d_step_pos.as_device_ptr(),
                ws.sel_pos_i32.as_device_ptr(),
                ws.d_step_sel_len.as_device_ptr(),
                ws.mla_split_out_f32.as_device_ptr(),
                ws.mla_split_lse_f32.as_device_ptr(),
                ws.out_latent_f32.as_device_ptr(),
                cfg.n_head,
                ws.mla_split_k,
                kv_lora,
                rope_dim,
                kq_scale,
            )?;
            kernels.launch_mla_q8_splitk_combine_f32(
                ws.mla_split_out_f32.as_device_ptr(),
                ws.mla_split_lse_f32.as_device_ptr(),
                ws.out_latent_f32.as_device_ptr(),
                cfg.n_head,
                ws.mla_split_k,
                kv_lora,
            )?;
            if !u_mat.mla_project_v_batch(
                kernels,
                ws.out_latent_f32.as_device_ptr(),
                ws.concat_out_f32.as_device_ptr(),
                1,
                cfg.n_head,
                v_dim,
                head_stride,
                qk_nope,
                kv_lora,
                recon_ptr,
                recon_cap,
            )? {
                return Err("M1 MLA Q8_0 requires linear Unified kv_b_proj".to_string());
            }
        }
        GpuKvBProj::Split { k_b, v_b } => {
            if !k_b.mla_absorb_q_batch(
                kernels,
                ws.q_all_f32.as_device_ptr(),
                ws.q_abs_f32.as_device_ptr(),
                1,
                cfg.n_head,
                qk_nope,
                rope_dim,
                qk_nope,
                kv_lora,
                recon_ptr,
                recon_cap,
            )? {
                return Err("M1 MLA Q8_0 requires linear k_b_proj".to_string());
            }
            kernels.launch_mla_q8_splitk_f32(
                ws.q_abs_f32.as_device_ptr(),
                ws.q_pe_f32.as_device_ptr(),
                kv_q8_ptr,
                kv_sc_ptr,
                k_pe_cache_ptr,
                ws.block_table_i32.as_device_ptr(),
                ws.d_step_pos.as_device_ptr(),
                ws.sel_pos_i32.as_device_ptr(),
                ws.d_step_sel_len.as_device_ptr(),
                ws.mla_split_out_f32.as_device_ptr(),
                ws.mla_split_lse_f32.as_device_ptr(),
                ws.out_latent_f32.as_device_ptr(),
                cfg.n_head,
                ws.mla_split_k,
                kv_lora,
                rope_dim,
                kq_scale,
            )?;
            kernels.launch_mla_q8_splitk_combine_f32(
                ws.mla_split_out_f32.as_device_ptr(),
                ws.mla_split_lse_f32.as_device_ptr(),
                ws.out_latent_f32.as_device_ptr(),
                cfg.n_head,
                ws.mla_split_k,
                kv_lora,
            )?;
            if !v_b.mla_project_v_batch(
                kernels,
                ws.out_latent_f32.as_device_ptr(),
                ws.concat_out_f32.as_device_ptr(),
                1,
                cfg.n_head,
                v_dim,
                v_dim,
                0,
                kv_lora,
                recon_ptr,
                recon_cap,
            )? {
                return Err("M1 MLA Q8_0 requires linear v_b_proj".to_string());
            }
        }
    }

    gl.attn.o_proj.matvec_add_f32(
        kernels,
        ws.concat_out_f32.as_device_ptr(),
        ws.x_f32.as_device_ptr(),
        x_rot_ptr,
        z_tmp_ptr,
        ws.attn_out_f32.as_device_ptr(),
    )?;
    kernels.launch_rmsnorm_f32(
        ws.x_f32.as_device_ptr(),
        gl.post_attention_layernorm.as_device_ptr(),
        ws.x_norm_f32.as_device_ptr(),
        n_embd,
        cfg.rms_eps,
    )?;

    match &gl.mlp {
        GpuLayerMlp::Dense {
            gate_proj,
            up_proj,
            down_proj,
            ..
        } => {
            let inter = gate_proj.out_features();
            gate_proj.matvec_f32(
                kernels,
                ws.x_norm_f32.as_device_ptr(),
                ws.expert_g_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            up_proj.matvec_f32(
                kernels,
                ws.x_norm_f32.as_device_ptr(),
                ws.expert_u_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            kernels.launch_swiglu_clamp_f32(
                ws.expert_g_f32.as_device_ptr(),
                ws.expert_u_f32.as_device_ptr(),
                ws.expert_mid_f32.as_device_ptr(),
                inter,
                0.0,
            )?;
            down_proj.matvec_add_f32(
                kernels,
                ws.expert_mid_f32.as_device_ptr(),
                ws.x_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
                ws.moe_out_f32.as_device_ptr(),
            )
        }
        GpuLayerMlp::SparseMoE {
            router,
            router_bias,
            ..
        } => {
            let top_k = cfg.n_expert_used.min(MAX_ROUTED_PER_TOKEN);
            router.matvec_f32(
                kernels,
                ws.x_norm_f32.as_device_ptr(),
                ws.router_logits_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            kernels.launch_router_sigmoid_bias_topk(
                ws.router_logits_f32.as_device_ptr(),
                router_bias.as_ref().map(|b| b.as_device_ptr()).unwrap_or(0),
                cfg.n_expert,
                top_k,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                ws.topk_ids_i32.as_device_ptr(),
                ws.topk_weights_f32.as_device_ptr(),
            )
        }
    }
}

fn enqueue_m1_shexp(
    kernels: &Glm53CudaKernels,
    gl: &GpuLayerWeights,
    ws: &Glm53GpuWorkspace,
) -> Result<(), String> {
    let GpuLayerMlp::SparseMoE {
        shared_gate,
        shared_up,
        shared_down,
        lowrank_a_t,
        lowrank_b_t,
        ..
    } = &gl.mlp
    else {
        return Ok(());
    };
    let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
    let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();
    let s_inter = shared_gate.out_features();
    shared_gate.matvec_f32(
        kernels,
        ws.x_norm_f32.as_device_ptr(),
        ws.expert_g_f32.as_device_ptr(),
        x_rot_ptr,
        z_tmp_ptr,
    )?;
    shared_up.matvec_f32(
        kernels,
        ws.x_norm_f32.as_device_ptr(),
        ws.expert_u_f32.as_device_ptr(),
        x_rot_ptr,
        z_tmp_ptr,
    )?;
    kernels.launch_swiglu_clamp_f32(
        ws.expert_g_f32.as_device_ptr(),
        ws.expert_u_f32.as_device_ptr(),
        ws.expert_mid_f32.as_device_ptr(),
        s_inter,
        0.0,
    )?;
    shared_down.matvec_f32(
        kernels,
        ws.expert_mid_f32.as_device_ptr(),
        ws.moe_out_f32.as_device_ptr(),
        x_rot_ptr,
        z_tmp_ptr,
    )?;
    if let (Some((ref la_t, rank, dim)), Some((ref lb_t, _, _))) = (lowrank_a_t, lowrank_b_t) {
        kernels.launch_bf16_gemv_m1(
            la_t.as_device_ptr(),
            ws.x_norm_f32.as_device_ptr(),
            ws.lowrank_mid_f32.as_device_ptr(),
            *rank,
            *dim,
        )?;
        kernels.launch_bf16_gemv_m1(
            lb_t.as_device_ptr(),
            ws.lowrank_mid_f32.as_device_ptr(),
            ws.lowrank_tmp_f32.as_device_ptr(),
            *dim,
            *rank,
        )?;
        kernels.launch_vec_add_f32(
            ws.moe_out_f32.as_device_ptr(),
            ws.lowrank_tmp_f32.as_device_ptr(),
            *dim,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn enqueue_batch_layer_causal(
    kernels: &Glm53CudaKernels,
    prefill: &Glm53PrefillPipeline,
    gl: &GpuLayerWeights,
    gpu_kv: &Glm53GpuKvCache,
    ws: &Glm53GpuWorkspace,
    pfb: &Glm53PrefillBatchBuffers,
    cfg: &Glm53Config,
    il: usize,
    m: usize,
    kq_scale: f32,
) -> Result<(), String> {
    let n_embd = cfg.n_embd;
    let q_lora = cfg.q_lora_rank;
    let kv_lora = cfg.kv_lora_rank;
    let qk_nope = cfg.qk_nope_head_dim;
    let rope_dim = cfg.qk_rope_head_dim;
    let v_dim = cfg.v_head_dim;
    let top_k = cfg.n_expert_used.min(MAX_ROUTED_PER_TOKEN);
    let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
    let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();

    let batch_mm = |mat: &GpuMatrix, x_ptr: CUdeviceptr, out_ptr: CUdeviceptr| -> Result<(), String> {
        if prefill.dense_matrix_batched_f32_mode(kernels, mat, x_ptr, out_ptr, m, false)? {
            return Ok(());
        }
        let k_dim = mat.in_features();
        let n_dim = mat.out_features();
        for ti in 0..m {
            mat.matvec_f32(
                kernels,
                x_ptr + (ti * k_dim * 4) as u64,
                out_ptr + (ti * n_dim * 4) as u64,
                x_rot_ptr,
                z_tmp_ptr,
            )?;
        }
        Ok(())
    };
    let batch_mm_add = |mat: &GpuMatrix,
                        x_ptr: CUdeviceptr,
                        out_acc_ptr: CUdeviceptr,
                        tmp_ptr: CUdeviceptr|
     -> Result<(), String> {
        if prefill.dense_matrix_batched_add_f32_mode(
            kernels,
            mat,
            x_ptr,
            out_acc_ptr,
            tmp_ptr,
            m,
            false,
        )? {
            return Ok(());
        }
        let k_dim = mat.in_features();
        let n_dim = mat.out_features();
        for ti in 0..m {
            mat.matvec_add_f32(
                kernels,
                x_ptr + (ti * k_dim * 4) as u64,
                out_acc_ptr + (ti * n_dim * 4) as u64,
                x_rot_ptr,
                z_tmp_ptr,
                tmp_ptr + (ti * n_dim * 4) as u64,
            )?;
        }
        Ok(())
    };

    kernels.launch_rmsnorm_batch_f32(
        pfb.d_x.as_device_ptr(),
        gl.input_layernorm.as_device_ptr(),
        pfb.d_norm.as_device_ptr(),
        m,
        n_embd,
        cfg.rms_eps,
    )?;
    batch_mm(&gl.attn.q_a_proj, pfb.d_norm.as_device_ptr(), pfb.d_qr_raw.as_device_ptr())?;
    kernels.launch_rmsnorm_batch_f32(
        pfb.d_qr_raw.as_device_ptr(),
        gl.attn.q_a_layernorm.as_device_ptr(),
        pfb.d_qr.as_device_ptr(),
        m,
        q_lora,
        cfg.rms_eps,
    )?;
    batch_mm(&gl.attn.q_b_proj, pfb.d_qr.as_device_ptr(), pfb.d_q_all.as_device_ptr())?;
    batch_mm(
        &gl.attn.kv_a_proj_with_mqa,
        pfb.d_norm.as_device_ptr(),
        pfb.d_kv_raw.as_device_ptr(),
    )?;

    if let (Some(ref ix), Some(idx_k_base)) = (&gl.attn.indexer, gpu_kv.idx_k_base_dptr(il)?) {
        let idx_sc_base = gpu_kv
            .idx_k_scales_base_dptr(il)?
            .ok_or_else(|| format!("compact Q8 indexer layer {il} missing idx_k_scales"))?;
        batch_mm(&ix.attn_q_b, pfb.d_qr.as_device_ptr(), pfb.d_idx_q.as_device_ptr())?;
        batch_mm(&ix.attn_k, pfb.d_norm.as_device_ptr(), pfb.d_idx_k_raw.as_device_ptr())?;
        kernels.launch_layernorm_batch_f32(
            pfb.d_idx_k_raw.as_device_ptr(),
            ix.k_norm_weight.as_device_ptr(),
            ix.k_norm_bias.as_device_ptr(),
            pfb.d_idx_k.as_device_ptr(),
            m,
            cfg.indexer_head_dim,
            cfg.ln_eps,
        )?;
        batch_mm(&ix.proj, pfb.d_norm.as_device_ptr(), pfb.d_idx_wp.as_device_ptr())?;
        kernels.launch_idx_rope_store_q8_batch(
            pfb.d_idx_q.as_device_ptr(),
            pfb.d_idx_k.as_device_ptr(),
            pfb.d_batch_pos.as_device_ptr(),
            pfb.d_batch_phys.as_device_ptr(),
            idx_k_base,
            idx_sc_base,
            m,
            cfg.indexer_n_head,
            cfg.indexer_head_dim,
            rope_dim,
            cfg.rope_freq_base,
        )?;
    }

    let kv_q8_ptr = gpu_kv.kv_q8_base_dptr(il)?;
    let kv_sc_ptr = gpu_kv.kv_scales_base_dptr(il)?;
    let k_pe_cache_ptr = gpu_kv.k_pe_base_dptr(il)?;
    kernels.launch_mla_prep_kv_store_q8_batch(
        pfb.d_kv_raw.as_device_ptr(),
        gl.attn.kv_a_layernorm.as_device_ptr(),
        pfb.d_batch_pos.as_device_ptr(),
        pfb.d_batch_phys.as_device_ptr(),
        kv_q8_ptr,
        kv_sc_ptr,
        k_pe_cache_ptr,
        m,
        kv_lora,
        rope_dim,
        cfg.rms_eps,
        cfg.rope_freq_base,
    )?;
    if rope_dim > 0 {
        kernels.launch_mla_extract_rope_q_pe_batch(
            pfb.d_q_all.as_device_ptr(),
            pfb.d_batch_pos.as_device_ptr(),
            pfb.d_q_pe.as_device_ptr(),
            m,
            cfg.n_head,
            qk_nope,
            rope_dim,
            cfg.rope_freq_base,
        )?;
    }

    let q_abs_ptr = pfb.d_moe_out.as_device_ptr();
    let out_lat_ptr = pfb.d_cpu_moe.as_device_ptr();
    let (recon_ptr, recon_cap) = kernels.scratch().device_range("recon_w_f16")?;
    match &gl.attn.kv_b_proj {
        GpuKvBProj::Unified(u_mat) => {
            let head_stride = qk_nope + v_dim;
            if !u_mat.mla_absorb_q_batch(
                kernels,
                pfb.d_q_all.as_device_ptr(),
                q_abs_ptr,
                m,
                cfg.n_head,
                qk_nope,
                rope_dim,
                head_stride,
                kv_lora,
                recon_ptr,
                recon_cap,
            )? {
                return Err("batched MLA Q8_0 requires linear Unified kv_b_proj".to_string());
            }
            kernels.launch_mla_prefill_batch_f32(
                q_abs_ptr,
                pfb.d_q_pe.as_device_ptr(),
                kv_q8_ptr,
                kv_sc_ptr,
                k_pe_cache_ptr,
                ws.block_table_i32.as_device_ptr(),
                pfb.d_batch_pos.as_device_ptr(),
                pfb.d_batch_sel_pos.as_device_ptr(),
                pfb.d_batch_sel_len.as_device_ptr(),
                pfb.batch_sel_stride,
                out_lat_ptr,
                m,
                cfg.n_head,
                kv_lora,
                rope_dim,
                kq_scale,
            )?;
            if !u_mat.mla_project_v_batch(
                kernels,
                out_lat_ptr,
                pfb.d_concat.as_device_ptr(),
                m,
                cfg.n_head,
                v_dim,
                head_stride,
                qk_nope,
                kv_lora,
                recon_ptr,
                recon_cap,
            )? {
                return Err("batched MLA Q8_0 requires linear Unified kv_b_proj".to_string());
            }
        }
        GpuKvBProj::Split { k_b, v_b } => {
            if !k_b.mla_absorb_q_batch(
                kernels,
                pfb.d_q_all.as_device_ptr(),
                q_abs_ptr,
                m,
                cfg.n_head,
                qk_nope,
                rope_dim,
                qk_nope,
                kv_lora,
                recon_ptr,
                recon_cap,
            )? {
                return Err("batched MLA Q8_0 requires linear k_b_proj".to_string());
            }
            kernels.launch_mla_prefill_batch_f32(
                q_abs_ptr,
                pfb.d_q_pe.as_device_ptr(),
                kv_q8_ptr,
                kv_sc_ptr,
                k_pe_cache_ptr,
                ws.block_table_i32.as_device_ptr(),
                pfb.d_batch_pos.as_device_ptr(),
                pfb.d_batch_sel_pos.as_device_ptr(),
                pfb.d_batch_sel_len.as_device_ptr(),
                pfb.batch_sel_stride,
                out_lat_ptr,
                m,
                cfg.n_head,
                kv_lora,
                rope_dim,
                kq_scale,
            )?;
            if !v_b.mla_project_v_batch(
                kernels,
                out_lat_ptr,
                pfb.d_concat.as_device_ptr(),
                m,
                cfg.n_head,
                v_dim,
                v_dim,
                0,
                kv_lora,
                recon_ptr,
                recon_cap,
            )? {
                return Err("batched MLA Q8_0 requires linear v_b_proj".to_string());
            }
        }
    }

    batch_mm_add(
        &gl.attn.o_proj,
        pfb.d_concat.as_device_ptr(),
        pfb.d_x.as_device_ptr(),
        pfb.d_attn_out.as_device_ptr(),
    )?;
    kernels.launch_rmsnorm_batch_f32(
        pfb.d_x.as_device_ptr(),
        gl.post_attention_layernorm.as_device_ptr(),
        pfb.d_norm.as_device_ptr(),
        m,
        n_embd,
        cfg.rms_eps,
    )?;

    match &gl.mlp {
        GpuLayerMlp::Dense {
            gate_proj,
            up_proj,
            down_proj,
            ..
        } => {
            let inter = gate_proj.out_features();
            batch_mm(gate_proj, pfb.d_norm.as_device_ptr(), pfb.d_g.as_device_ptr())?;
            batch_mm(up_proj, pfb.d_norm.as_device_ptr(), pfb.d_u.as_device_ptr())?;
            kernels.launch_swiglu_clamp_f32(
                pfb.d_g.as_device_ptr(),
                pfb.d_u.as_device_ptr(),
                pfb.d_mid.as_device_ptr(),
                m * inter,
                0.0,
            )?;
            batch_mm_add(
                down_proj,
                pfb.d_mid.as_device_ptr(),
                pfb.d_x.as_device_ptr(),
                pfb.d_moe_out.as_device_ptr(),
            )
        }
        GpuLayerMlp::SparseMoE {
            router,
            router_bias,
            ..
        } => {
            batch_mm(router, pfb.d_norm.as_device_ptr(), pfb.d_router.as_device_ptr())?;
            kernels.launch_router_sigmoid_bias_topk_batch(
                pfb.d_router.as_device_ptr(),
                router_bias.as_ref().map(|b| b.as_device_ptr()).unwrap_or(0),
                m,
                cfg.n_expert,
                top_k,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                pfb.d_topk_ids.as_device_ptr(),
                pfb.d_topk_weights.as_device_ptr(),
            )
        }
    }
}

fn enqueue_batch_shexp(
    kernels: &Glm53CudaKernels,
    prefill: &Glm53PrefillPipeline,
    gl: &GpuLayerWeights,
    ws: &Glm53GpuWorkspace,
    pfb: &Glm53PrefillBatchBuffers,
    n_embd: usize,
    m: usize,
) -> Result<(), String> {
    let GpuLayerMlp::SparseMoE {
        shared_gate,
        shared_up,
        shared_down,
        lowrank_a_t,
        lowrank_b_t,
        ..
    } = &gl.mlp
    else {
        return Ok(());
    };
    let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
    let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();
    let batch_mm = |mat: &GpuMatrix, x_ptr: CUdeviceptr, out_ptr: CUdeviceptr| -> Result<(), String> {
        if prefill.dense_matrix_batched_f32_mode(kernels, mat, x_ptr, out_ptr, m, false)? {
            return Ok(());
        }
        let k_dim = mat.in_features();
        let n_dim = mat.out_features();
        for ti in 0..m {
            mat.matvec_f32(
                kernels,
                x_ptr + (ti * k_dim * 4) as u64,
                out_ptr + (ti * n_dim * 4) as u64,
                x_rot_ptr,
                z_tmp_ptr,
            )?;
        }
        Ok(())
    };
    let s_inter = shared_gate.out_features();
    batch_mm(shared_gate, pfb.d_norm.as_device_ptr(), pfb.d_g.as_device_ptr())?;
    batch_mm(shared_up, pfb.d_norm.as_device_ptr(), pfb.d_u.as_device_ptr())?;
    kernels.launch_swiglu_clamp_f32(
        pfb.d_g.as_device_ptr(),
        pfb.d_u.as_device_ptr(),
        pfb.d_mid.as_device_ptr(),
        m * s_inter,
        0.0,
    )?;
    batch_mm(shared_down, pfb.d_mid.as_device_ptr(), pfb.d_moe_out.as_device_ptr())?;
    if let (Some((ref la_t, rank, dim)), Some((ref lb_t, _, _))) = (lowrank_a_t, lowrank_b_t) {
        for ti in 0..m {
            kernels.launch_bf16_gemv_m1(
                la_t.as_device_ptr(),
                pfb.d_norm.as_device_ptr() + (ti * n_embd * 4) as u64,
                ws.lowrank_mid_f32.as_device_ptr(),
                *rank,
                *dim,
            )?;
            kernels.launch_bf16_gemv_m1(
                lb_t.as_device_ptr(),
                ws.lowrank_mid_f32.as_device_ptr(),
                ws.lowrank_tmp_f32.as_device_ptr(),
                *dim,
                *rank,
            )?;
            kernels.launch_vec_add_f32(
                pfb.d_moe_out.as_device_ptr() + (ti * n_embd * 4) as u64,
                ws.lowrank_tmp_f32.as_device_ptr(),
                *dim,
            )?;
        }
    }
    Ok(())
}

impl Glm53GpuRuntime {
    pub fn open(cfg: Glm53GpuConfig) -> Result<Self, String> {
        Self::open_internal(cfg, true)
    }

    pub fn open_cpu_fallback(cfg: Glm53GpuConfig) -> Result<Self, String> {
        Self::open_internal(cfg, false)
    }

    fn open_internal(gpu_cfg: Glm53GpuConfig, use_gpu: bool) -> Result<Self, String> {
        gpu_cfg.validate()?;

        let (cfg, mut backend) = match &gpu_cfg.source {
            Glm53ModelSource::Gguf { path } => {
                let gm = GgufModel::open(path)
                    .map_err(|e| format!("open GLM-5.3 GGUF {}: {e}", path.display()))?;
                let model = Glm53CpuModel::from_gguf(&gm)?;
                let c = model.cfg.clone();
                (c, Glm53Backend::GgufCpu { model })
            }
            Glm53ModelSource::Exlr8 {
                manifest_path,
                model_dir,
                extra_shard_dirs,
            } => {
                let is_v4_release = Exlr8Manifest::from_file_with_overlay(manifest_path)
                    .map(|(m, _)| m.shards.is_empty())
                    .unwrap_or(false)
                    && Exlr8V4ReleaseLayout::discover(model_dir, extra_shard_dirs).is_ok();
                if is_v4_release {
                    let (c, loaded) =
                        open_exlr8_v4_backend(manifest_path, model_dir, extra_shard_dirs)?;
                    (c, Glm53Backend::Exlr8V4(Box::new(loaded)))
                } else {
                    let (c, loaded) = open_exl3_backend(&gpu_cfg.source)?;
                    (c, Glm53Backend::Exl3Safetensors(Box::new(loaded)))
                }
            }
            Glm53ModelSource::Exl3 { .. } => {
                let (c, loaded) = open_exl3_backend(&gpu_cfg.source)?;
                (c, Glm53Backend::Exl3Safetensors(Box::new(loaded)))
            }
        };

        let profile_counts = gpu_cfg
            .runtime
            .expert_profile_path
            .as_deref()
            .and_then(|p| load_glm53_expert_profile(p, cfg.n_layer, cfg.n_expert));
        let candidates = match &backend {
            Glm53Backend::Exlr8V4(loaded) => {
                collect_v4_placement_candidates(&loaded.rel, profile_counts.as_deref())
            }
            Glm53Backend::Exl3Safetensors(loaded) => {
                collect_exl3_placement_candidates(&loaded.map, cfg.n_expert, profile_counts.as_deref())
            }
            Glm53Backend::GgufCpu { .. } => Vec::new(),
        };

        let effective_zone_a_cap = gpu_cfg.zone_a_arena_bytes.min(ZONE_A_DEFAULT_MAX_BYTES);
        let kv_pool = Glm53KvPool::new(
            &cfg,
            gpu_cfg.runtime.kv_quant,
            gpu_cfg.runtime.max_context,
            gpu_cfg.runtime.max_slots,
        )?;
        let mut decode_scratch = DecodeScratch::new(&cfg)?;
        let need_slots = gpu_cfg
            .runtime
            .n_threads
            .clamp(1, 32)
            .max(cfg.n_expert_used.max(1));
        while decode_scratch.expert_slots.len() < need_slots {
            decode_scratch.expert_slots.push(ExpertWorkerScratch::new(
                cfg.n_embd.max(64),
                cfg.n_ff_exp.max(cfg.dense_intermediate_size).max(64),
            ));
        }
        let mut prefill_batch_slots = Vec::with_capacity(need_slots);
        let batch_h = cfg.n_embd.max(64);
        let batch_inter = if cfg.n_ff_exp > 0 {
            cfg.n_ff_exp
        } else {
            cfg.dense_intermediate_size
        }
        .max(64);
        for _ in 0..need_slots {
            prefill_batch_slots.push(PrefillWorkerBatchSlot {
                scratch: Unit128BatchScratch::new(batch_h, batch_inter, EXL3_UNIT128_MAX_BATCH),
                prefill_scratch: Unit128PrefillScratch::new(batch_h, EXL3_PREFILL_DEFAULT_PANEL),
            });
        }
        let prefill_idx_worker_pairs = vec![Vec::new(); need_slots];

        let (gpu, vram_used_bytes, vram_set, zone_a_plan) = if use_gpu {
            let kernels = Glm53CudaKernels::new(
                gpu_cfg.runtime.device_id,
                &cfg,
                gpu_cfg.runtime.max_slots.max(1).min(8),
                gpu_cfg.prefill_chunk_tokens,
                gpu_cfg.graph_cache_capacity,
                gpu_cfg.h2d_stage_bytes,
            )?;
            let pf = Glm53PrefillPipeline::new(
                &kernels,
                gpu_cfg.prefill_chunk_tokens,
                gpu_cfg.attn_sub_chunk_tokens,
                DEFAULT_PREFILL_STAGE_BYTES,
            )?;
            let alloc_cap_bytes = effective_vram_alloc_cap_bytes(gpu_cfg.runtime.vram_cap_mib);
            let mut vram = kernels
                .vram_allocated_bytes()
                .saturating_add(pf.stage_bytes());

            let (trunk, vcache, gpu_kv, gpu_ws, prefill_batch, uploaded_set, za_list) =
                match &backend {
                    Glm53Backend::Exl3Safetensors(loaded) => {
                        let kv_c = Glm53GpuKvCache::new(
                            kernels.context(),
                            &cfg,
                            gpu_cfg.runtime.kv_quant,
                            gpu_cfg.runtime.max_slots,
                            gpu_cfg.runtime.max_context,
                            kv_pool.budget().total_blocks(),
                        )?;
                        let ws_c = Glm53GpuWorkspace::new(
                            kernels.context(),
                            &cfg,
                            gpu_cfg.runtime.max_context,
                            gpu_cfg.runtime.kv_quant,
                        )?;
                        vram = vram
                            .saturating_add(kv_c.total_bytes())
                            .saturating_add(ws_c.total_bytes);
                        if vram > alloc_cap_bytes {
                            return Err(format!(
                                "GLM-5.3 GPU KV+workspace {} MiB exceeds safe alloc cap {} MiB (vram_cap={} MiB minus {} MiB CUDA overhead)",
                                vram >> 20,
                                alloc_cap_bytes >> 20,
                                gpu_cfg.runtime.vram_cap_mib,
                                GLM53_DEFAULT_CUDA_OVERHEAD_MIB
                            ));
                        }
                        let trunk_budget = alloc_cap_bytes.saturating_sub(vram);
                        let tr = GpuDenseTrunk::upload(
                            kernels.context(),
                            kernels.compute_stream(),
                            &loaded.st,
                            &loaded.map,
                            loaded.qheal.as_ref(),
                            trunk_budget,
                        )?;
                        vram = vram.saturating_add(tr.total_bytes);
                        let pf_budget = alloc_cap_bytes
                            .saturating_sub(vram)
                            .min(256 * 1024 * 1024);
                        let pfb = Glm53PrefillBatchBuffers::new(
                            kernels.context(),
                            &cfg,
                            gpu_cfg.prefill_chunk_tokens,
                            gpu_cfg.runtime.max_context,
                            pf_budget,
                        )?;
                        if let Some(ref b) = pfb {
                            vram = vram.saturating_add(b.total_bytes);
                        }
                        let rem_for_vcache = alloc_cap_bytes
                            .saturating_sub(vram)
                            .min(gpu_cfg.vram_vcache_bytes);
                        let plan = rank_experts_for_placement_with_waterfill(
                            &candidates,
                            rem_for_vcache,
                            effective_zone_a_cap,
                            gpu_cfg.runtime.pmem0_waterfill,
                        );
                        let vc = Glm53VramExpertPool::upload_planned_experts(
                            kernels.context(),
                            kernels.compute_stream(),
                            &loaded.st,
                            &loaded.map,
                            &plan.vram_experts,
                            rem_for_vcache,
                        )?;
                        vram = vram.saturating_add(vc.used_bytes());
                        let mut up_set = BTreeSet::new();
                        let mut za_list = Vec::with_capacity(plan.zone_a_experts.len());
                        for &key in &plan.vram_experts {
                            if vc.contains(key.0, key.1) {
                                up_set.insert(key);
                            } else {
                                za_list.push(key);
                            }
                        }
                        za_list.extend_from_slice(&plan.zone_a_experts);
                        (Some(tr), Some(vc), Some(kv_c), Some(ws_c), pfb, up_set, za_list)
                    }
                    Glm53Backend::Exlr8V4(loaded) => {
                        let kv_c = Glm53GpuKvCache::new(
                            kernels.context(),
                            &cfg,
                            gpu_cfg.runtime.kv_quant,
                            gpu_cfg.runtime.max_slots,
                            gpu_cfg.runtime.max_context,
                            kv_pool.budget().total_blocks(),
                        )?;
                        let ws_c = Glm53GpuWorkspace::new(
                            kernels.context(),
                            &cfg,
                            gpu_cfg.runtime.max_context,
                            gpu_cfg.runtime.kv_quant,
                        )?;
                        vram = vram
                            .saturating_add(kv_c.total_bytes())
                            .saturating_add(ws_c.total_bytes);
                        if vram > alloc_cap_bytes {
                            return Err(format!(
                                "GLM-5.3 GPU KV+workspace {} MiB exceeds safe alloc cap {} MiB (vram_cap={} MiB minus {} MiB CUDA overhead)",
                                vram >> 20,
                                alloc_cap_bytes >> 20,
                                gpu_cfg.runtime.vram_cap_mib,
                                GLM53_DEFAULT_CUDA_OVERHEAD_MIB
                            ));
                        }
                        let trunk_budget = alloc_cap_bytes.saturating_sub(vram);
                        let tr = GpuDenseTrunk::upload_exlr8_v4(
                            kernels.context(),
                            kernels.compute_stream(),
                            &loaded.rel,
                            trunk_budget,
                        )?;
                        vram = vram.saturating_add(tr.total_bytes);
                        let pf_budget = alloc_cap_bytes
                            .saturating_sub(vram)
                            .min(256 * 1024 * 1024);
                        let pfb = Glm53PrefillBatchBuffers::new(
                            kernels.context(),
                            &cfg,
                            gpu_cfg.prefill_chunk_tokens,
                            gpu_cfg.runtime.max_context,
                            pf_budget,
                        )?;
                        if let Some(ref b) = pfb {
                            vram = vram.saturating_add(b.total_bytes);
                        }
                        let rem_for_vcache = alloc_cap_bytes
                            .saturating_sub(vram)
                            .min(gpu_cfg.vram_vcache_bytes);
                        let plan = rank_experts_for_placement_with_waterfill(
                            &candidates,
                            rem_for_vcache,
                            effective_zone_a_cap,
                            gpu_cfg.runtime.pmem0_waterfill,
                        );
                        let vc = Glm53VramExpertPool::upload_planned_experts_exlr8_v4(
                            kernels.context(),
                            kernels.compute_stream(),
                            &loaded.rel,
                            &plan.vram_experts,
                            rem_for_vcache,
                        )?;
                        vram = vram.saturating_add(vc.used_bytes());
                        let mut up_set = BTreeSet::new();
                        let mut za_list = Vec::with_capacity(plan.zone_a_experts.len());
                        for &key in &plan.vram_experts {
                            if vc.contains(key.0, key.1) {
                                up_set.insert(key);
                            } else {
                                za_list.push(key);
                            }
                        }
                        za_list.extend_from_slice(&plan.zone_a_experts);
                        (Some(tr), Some(vc), Some(kv_c), Some(ws_c), pfb, up_set, za_list)
                    }
                    Glm53Backend::GgufCpu { .. } => {
                        (None, None, None, None, None, BTreeSet::new(), Vec::new())
                    }
                };
            if vram > alloc_cap_bytes {
                return Err(format!(
                    "GLM-5.3 GPU allocation {} MiB exceeds safe alloc cap {} MiB",
                    vram >> 20,
                    alloc_cap_bytes >> 20
                ));
            }
            (
                Some(GpuLiveState {
                    kernels,
                    prefill: pf,
                    prefill_batch,
                    trunk,
                    vcache,
                    kv: gpu_kv,
                    ws: gpu_ws,
                    decode_graphs: Glm53DecodeGraphs::new(cfg.n_layer),
                }),
                vram,
                uploaded_set,
                za_list,
            )
        } else {
            let plan = rank_experts_for_placement_with_waterfill(
                &candidates,
                0,
                effective_zone_a_cap,
                gpu_cfg.runtime.pmem0_waterfill,
            );
            (None, 0usize, BTreeSet::new(), plan.zone_a_experts)
        };

        let (zone_a_used, numa_bound) = match &mut backend {
            Glm53Backend::Exlr8V4(loaded) => {
                populate_v4_zone_a_arena(loaded, &zone_a_plan, &vram_set, effective_zone_a_cap)?;
                let za_used = loaded
                    .zone_a_arena
                    .as_ref()
                    .map(ZoneASwizzledArena::used_bytes)
                    .unwrap_or(0);
                let bound = loaded
                    .zone_a_arena
                    .as_ref()
                    .map(ZoneASwizzledArena::numa_node0_bound)
                    .unwrap_or(false);
                (za_used, bound)
            }
            Glm53Backend::Exl3Safetensors(loaded) => {
                populate_exl3_zone_a_arena(loaded, &zone_a_plan, &vram_set, effective_zone_a_cap)?;
                let za_used = loaded
                    .zone_a_arena
                    .as_ref()
                    .map(ZoneASwizzledArena::used_bytes)
                    .unwrap_or(0);
                let bound = loaded
                    .zone_a_arena
                    .as_ref()
                    .map(ZoneASwizzledArena::numa_node0_bound)
                    .unwrap_or(false);
                (za_used, bound)
            }
            Glm53Backend::GgufCpu { .. } => (0usize, false),
        };

        let mut pmem0_total = 0usize;
        let mut pmem0_absorbed = 0usize;
        for c in &candidates {
            if !c.is_mtp && c.storage_tier == Exlr8PlacementTier::OptanePmem0 {
                pmem0_total = pmem0_total.saturating_add(1);
                let in_vram = vram_set.contains(&(c.layer, c.expert_id));
                let in_za = match &backend {
                    Glm53Backend::Exlr8V4(b) => b
                        .zone_a_arena
                        .as_ref()
                        .map(|a| a.contains_expert(c.layer, c.expert_id))
                        .unwrap_or(false),
                    Glm53Backend::Exl3Safetensors(b) => b
                        .zone_a_arena
                        .as_ref()
                        .map(|a| a.contains_expert(c.layer, c.expert_id))
                        .unwrap_or(false),
                    Glm53Backend::GgufCpu { .. } => false,
                };
                if in_vram || in_za {
                    pmem0_absorbed = pmem0_absorbed.saturating_add(1);
                }
            }
        }

        let imc = ImcScheduler::new(gpu_cfg.imc)?;
        let promoe = ProMoEPrefetcher::new(gpu_cfg.promoe_prefetch_slots)?;
        let spec = Glm53SpecGovernor::new(gpu_cfg.spec, SuffixDraftConfig::default())?;
        let dax = DaxThermalThrottle::new(gpu_cfg.runtime.dax_throttle_config()?)?;

        let worker_pool = if gpu_cfg.runtime.n_threads > 1 {
            Some(PinnedWorkerPool::new(gpu_cfg.runtime.n_threads))
        } else {
            None
        };

        let profile_len = cfg.n_layer.saturating_mul(cfg.n_expert);
        let expert_profile_counts = match profile_counts {
            Some(c) if c.len() == profile_len => c,
            _ => vec![0u64; profile_len],
        };
        let optane_snap = read_optane_telemetry();
        let telemetry = Glm53Telemetry {
            active_isa: exl3_cpu_isa_label(),
            gpu_active: gpu.is_some(),
            vram_used_bytes,
            zone_a_used_bytes: zone_a_used,
            zone_b_spill_bytes: 0,
            last_optane_temp_c: optane_snap.max_temp_c,
            dax_mode: dax.decide_now().mode,
            numa_node0_bound: numa_bound,
            ..Glm53Telemetry::default()
        };

        let max_ctx = gpu_cfg.runtime.max_context.max(64);
        let sel_cap = cfg.indexer_top_k.max(2048);
        let n_meta_slots = (UNIT_SPLIT_MAX_TOKENS.saturating_mul(cfg.n_expert_used.max(8)))
            .clamp(16, 128);
        let mut v4_meta_slots = Vec::with_capacity(n_meta_slots);
        for _ in 0..n_meta_slots {
            v4_meta_slots.push(V4ExpertMetaSlot::new(batch_h, batch_inter));
        }
        let unit_split_partials = vec![0.0f32; 128usize.saturating_mul(batch_h)];

        Ok(Self {
            cfg,
            gpu_cfg,
            backend,
            gpu,
            kv_pool,
            decode_scratch,
            idx_scores_host: vec![0.0f32; max_ctx],
            idx_scored_pairs: Vec::with_capacity(max_ctx),
            sel_pos_i32_host: vec![0i32; sel_cap],
            prefill_worker_acc: Vec::new(),
            prefill_batch_slots,
            v4_meta_slots,
            unit_split_partials,
            prefill_host_emb: Vec::new(),
            prefill_host_norm: Vec::new(),
            prefill_host_cpu_moe: Vec::new(),
            prefill_host_xrot: Vec::new(),
            prefill_topk_ids_host: Vec::new(),
            prefill_topk_wts_host: Vec::new(),
            prefill_vcache_ids_host: Vec::new(),
            prefill_vcache_wts_host: Vec::new(),
            prefill_idx_scores_host: Vec::new(),
            prefill_idx_worker_pairs,
            prefill_idx_topk_flat: Vec::new(),
            prefill_batch_pos_host: Vec::with_capacity(64),
            prefill_batch_phys_host: Vec::with_capacity(64),
            prefill_batch_sel_len_host: Vec::with_capacity(64),
            prefill_batch_sel_pos_host: Vec::new(),
            seq_states: BTreeMap::new(),
            seq_snapshots: BTreeMap::new(),
            seq_last_hidden: BTreeMap::new(),
            seq_verify_hiddens: BTreeMap::new(),
            seq_verify_tokens: BTreeMap::new(),
            imc,
            promoe,
            spec,
            dax,
            dax_halt_latched: telemetry.dax_mode == DaxThrottleMode::ThermalHalt,
            worker_pool,
            main_pinned: false,
            pending_step_metrics: RunnerStepMetrics::default(),
            telemetry,
            expert_profile_counts,
            last_draft_p_hats: Vec::new(),
            pmem0_total,
            pmem0_absorbed,
        })
    }

    #[inline]
    pub fn model_config(&self) -> &Glm53Config {
        &self.cfg
    }

    pub fn set_cuda_graphs_enabled(&mut self, enabled: bool) {
        if let Some(ref mut gpu) = self.gpu {
            let _ = gpu.kernels.sync_all();
            gpu.decode_graphs.enabled = enabled;
            if !enabled {
                gpu.decode_graphs.clear();
            }
        }
    }

    #[inline]
    pub fn cuda_graphs_enabled(&self) -> bool {
        self.gpu
            .as_ref()
            .map(|g| g.decode_graphs.enabled)
            .unwrap_or(false)
    }

    pub fn set_cuda_ctx_current(&self) -> Result<(), String> {
        if let Some(ref g) = self.gpu {
            g.kernels.context().set_current()?;
        }
        Ok(())
    }

    pub fn profile_gpu_trunk_m1(
        &mut self,
        seq: &SeqKvState,
        tok: usize,
        pos: usize,
    ) -> Result<GpuTrunkProfileUs, String> {
        self.set_cuda_ctx_current()?;
        let backend_ref = match &self.backend {
            Glm53Backend::Exl3Safetensors(b) => CpuMoeBackendRef::Exl3(b),
            Glm53Backend::Exlr8V4(b) => CpuMoeBackendRef::Exlr8V4(b),
            Glm53Backend::GgufCpu { .. } => {
                return Err("profile_gpu_trunk_m1 requires EXL3/EXLR8 GPU backend".to_string());
            }
        };
        let Some(ref mut gpu) = self.gpu else {
            return Err("profile_gpu_trunk_m1 called without live GPU".to_string());
        };
        let GpuLiveState {
            ref kernels,
            ref trunk,
            ref mut kv,
            ref mut ws,
            ..
        } = *gpu;
        let (Some(ref trunk), Some(ref mut gpu_kv), Some(ref mut ws)) = (trunk, kv, ws) else {
            return Err("profile_gpu_trunk_m1 missing GPU trunk/kv/ws".to_string());
        };
        if !gpu_kv.is_compact_q8() {
            return Err("profile_gpu_trunk_m1 requires compact Q8_0 KV".to_string());
        }
        let stream = kernels.compute_stream();
        let n_embd = self.cfg.n_embd;
        let q_lora = self.cfg.q_lora_rank;
        let kv_lora = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let v_dim = self.cfg.v_head_dim;
        let kq_scale = 1.0f32 / ((qk_nope + rope_dim) as f32).sqrt();
        let phys_pos = phys_token_slot(seq, pos)?;
        let n_blks = seq.block_table.len();
        if n_blks > 0 {
            {
                let bt_pin = pinned_as_i32_mut(&mut ws.block_table_pinned, n_blks)?;
                for (dst, &pb) in bt_pin.iter_mut().zip(seq.block_table.iter()) {
                    *dst = pb as i32;
                }
            }
            ws.block_table_i32.upload_at_async(
                0,
                pinned_as_i32_slice(&ws.block_table_pinned, n_blks)?,
                stream,
            )?;
        }
        {
            let emb_pin = pinned_as_f32_mut(&mut ws.emb_pinned, n_embd)?;
            lookup_backend_embedding_row_into(
                backend_ref,
                &self.cfg,
                tok,
                &mut self.decode_scratch.mat_svh_or_scale,
                emb_pin,
            )?;
        }
        ws.x_f32
            .upload_at_async(0, pinned_as_f32_slice(&ws.emb_pinned, n_embd)?, stream)?;
        {
            let meta = pinned_as_i32_mut(&mut ws.step_meta_pinned, 4)?;
            meta[0] = pos as i32;
            meta[1] = (pos + 1) as i32;
            meta[2] = phys_pos as i32;
            meta[3] = 0;
        }
        let meta_ro = pinned_as_i32_slice(&ws.step_meta_pinned, 4)?;
        ws.d_step_pos.upload_at_async(0, &meta_ro[0..2], stream)?;
        ws.d_step_phys.upload_at_async(0, &meta_ro[2..3], stream)?;
        ws.d_step_sel_len.upload_at_async(0, &meta_ro[3..4], stream)?;
        stream.synchronize()?;

        let mut prof = GpuTrunkProfileUs {
            n_layers: trunk.layers.len(),
            ..GpuTrunkProfileUs::default()
        };
        let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
        let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();
        let (recon_ptr, recon_cap) = kernels.scratch().device_range("recon_w_f16")?;

        for (il, gl) in trunk.layers.iter().enumerate() {
            let t0 = Instant::now();
            kernels.launch_rmsnorm_f32(
                ws.x_f32.as_device_ptr(),
                gl.input_layernorm.as_device_ptr(),
                ws.x_norm_f32.as_device_ptr(),
                n_embd,
                self.cfg.rms_eps,
            )?;
            stream.synchronize()?;
            prof.norm_rope_us += t0.elapsed().as_micros() as u64;

            let t0 = Instant::now();
            gl.attn.q_a_proj.matvec_f32(
                kernels,
                ws.x_norm_f32.as_device_ptr(),
                ws.qr_raw_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            stream.synchronize()?;
            prof.q_a_us += t0.elapsed().as_micros() as u64;

            let t0 = Instant::now();
            kernels.launch_rmsnorm_f32(
                ws.qr_raw_f32.as_device_ptr(),
                gl.attn.q_a_layernorm.as_device_ptr(),
                ws.qr_f32.as_device_ptr(),
                q_lora,
                self.cfg.rms_eps,
            )?;
            stream.synchronize()?;
            prof.norm_rope_us += t0.elapsed().as_micros() as u64;

            let t0 = Instant::now();
            gl.attn.q_b_proj.matvec_f32(
                kernels,
                ws.qr_f32.as_device_ptr(),
                ws.q_all_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            stream.synchronize()?;
            prof.q_b_us += t0.elapsed().as_micros() as u64;

            let t0 = Instant::now();
            gl.attn.kv_a_proj_with_mqa.matvec_f32(
                kernels,
                ws.x_norm_f32.as_device_ptr(),
                ws.kv_raw_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            stream.synchronize()?;
            prof.kv_a_us += t0.elapsed().as_micros() as u64;

            let kv_q8_ptr = gpu_kv.kv_q8_base_dptr(il)?;
            let kv_sc_ptr = gpu_kv.kv_scales_base_dptr(il)?;
            let k_pe_cache_ptr = gpu_kv.k_pe_base_dptr(il)?;
            let t0 = Instant::now();
            kernels.launch_mla_prep_kv_store_q8_batch(
                ws.kv_raw_f32.as_device_ptr(),
                gl.attn.kv_a_layernorm.as_device_ptr(),
                ws.d_step_pos.as_device_ptr(),
                ws.d_step_phys.as_device_ptr(),
                kv_q8_ptr,
                kv_sc_ptr,
                k_pe_cache_ptr,
                1,
                kv_lora,
                rope_dim,
                self.cfg.rms_eps,
                self.cfg.rope_freq_base,
            )?;
            if rope_dim > 0 {
                kernels.launch_mla_extract_rope_q_pe_batch(
                    ws.q_all_f32.as_device_ptr(),
                    ws.d_step_pos.as_device_ptr(),
                    ws.q_pe_f32.as_device_ptr(),
                    1,
                    self.cfg.n_head,
                    qk_nope,
                    rope_dim,
                    self.cfg.rope_freq_base,
                )?;
            }
            stream.synchronize()?;
            prof.norm_rope_us += t0.elapsed().as_micros() as u64;

            if let (Some(ref ix), Some(idx_k_base)) = (&gl.attn.indexer, gpu_kv.idx_k_base_dptr(il)?)
            {
                let idx_sc_base = gpu_kv
                    .idx_k_scales_base_dptr(il)?
                    .ok_or_else(|| format!("profile layer {il} missing idx_k_scales"))?;
                let t0 = Instant::now();
                ix.attn_q_b.matvec_f32(
                    kernels,
                    ws.qr_f32.as_device_ptr(),
                    ws.iq_f32.as_device_ptr(),
                    x_rot_ptr,
                    z_tmp_ptr,
                )?;
                ix.attn_k.matvec_f32(
                    kernels,
                    ws.x_norm_f32.as_device_ptr(),
                    ws.ik_raw_f32.as_device_ptr(),
                    x_rot_ptr,
                    z_tmp_ptr,
                )?;
                kernels.launch_layernorm_f32(
                    ws.ik_raw_f32.as_device_ptr(),
                    ix.k_norm_weight.as_device_ptr(),
                    ix.k_norm_bias.as_device_ptr(),
                    ws.ik_f32.as_device_ptr(),
                    self.cfg.indexer_head_dim,
                    self.cfg.ln_eps,
                )?;
                kernels.launch_idx_rope_store_q8_batch(
                    ws.iq_f32.as_device_ptr(),
                    ws.ik_f32.as_device_ptr(),
                    ws.d_step_pos.as_device_ptr(),
                    ws.d_step_phys.as_device_ptr(),
                    idx_k_base,
                    idx_sc_base,
                    1,
                    self.cfg.indexer_n_head,
                    self.cfg.indexer_head_dim,
                    rope_dim,
                    self.cfg.rope_freq_base,
                )?;
                ix.proj.matvec_f32(
                    kernels,
                    ws.x_norm_f32.as_device_ptr(),
                    ws.idx_wp_f32.as_device_ptr(),
                    x_rot_ptr,
                    z_tmp_ptr,
                )?;
                stream.synchronize()?;
                prof.idx_us += t0.elapsed().as_micros() as u64;
            }

            let t0 = Instant::now();
            match &gl.attn.kv_b_proj {
                GpuKvBProj::Unified(u_mat) => {
                    let _ = u_mat.mla_absorb_q_batch(
                        kernels,
                        ws.q_all_f32.as_device_ptr(),
                        ws.q_abs_f32.as_device_ptr(),
                        1,
                        self.cfg.n_head,
                        qk_nope,
                        rope_dim,
                        qk_nope + v_dim,
                        kv_lora,
                        recon_ptr,
                        recon_cap,
                    )?;
                }
                GpuKvBProj::Split { k_b, .. } => {
                    let _ = k_b.mla_absorb_q_batch(
                        kernels,
                        ws.q_all_f32.as_device_ptr(),
                        ws.q_abs_f32.as_device_ptr(),
                        1,
                        self.cfg.n_head,
                        qk_nope,
                        rope_dim,
                        qk_nope,
                        kv_lora,
                        recon_ptr,
                        recon_cap,
                    )?;
                }
            }
            stream.synchronize()?;
            prof.absorb_q_us += t0.elapsed().as_micros() as u64;

            let t0 = Instant::now();
            kernels.launch_mla_q8_splitk_f32(
                ws.q_abs_f32.as_device_ptr(),
                ws.q_pe_f32.as_device_ptr(),
                kv_q8_ptr,
                kv_sc_ptr,
                k_pe_cache_ptr,
                ws.block_table_i32.as_device_ptr(),
                ws.d_step_pos.as_device_ptr(),
                ws.sel_pos_i32.as_device_ptr(),
                ws.d_step_sel_len.as_device_ptr(),
                ws.mla_split_out_f32.as_device_ptr(),
                ws.mla_split_lse_f32.as_device_ptr(),
                ws.out_latent_f32.as_device_ptr(),
                self.cfg.n_head,
                ws.mla_split_k,
                kv_lora,
                rope_dim,
                kq_scale,
            )?;
            kernels.launch_mla_q8_splitk_combine_f32(
                ws.mla_split_out_f32.as_device_ptr(),
                ws.mla_split_lse_f32.as_device_ptr(),
                ws.out_latent_f32.as_device_ptr(),
                self.cfg.n_head,
                ws.mla_split_k,
                kv_lora,
            )?;
            stream.synchronize()?;
            prof.splitk_us += t0.elapsed().as_micros() as u64;

            let t0 = Instant::now();
            match &gl.attn.kv_b_proj {
                GpuKvBProj::Unified(u_mat) => {
                    let _ = u_mat.mla_project_v_batch(
                        kernels,
                        ws.out_latent_f32.as_device_ptr(),
                        ws.concat_out_f32.as_device_ptr(),
                        1,
                        self.cfg.n_head,
                        v_dim,
                        qk_nope + v_dim,
                        qk_nope,
                        kv_lora,
                        recon_ptr,
                        recon_cap,
                    )?;
                }
                GpuKvBProj::Split { v_b, .. } => {
                    let _ = v_b.mla_project_v_batch(
                        kernels,
                        ws.out_latent_f32.as_device_ptr(),
                        ws.concat_out_f32.as_device_ptr(),
                        1,
                        self.cfg.n_head,
                        v_dim,
                        v_dim,
                        0,
                        kv_lora,
                        recon_ptr,
                        recon_cap,
                    )?;
                }
            }
            stream.synchronize()?;
            prof.proj_v_us += t0.elapsed().as_micros() as u64;

            let t0 = Instant::now();
            gl.attn.o_proj.matvec_add_f32(
                kernels,
                ws.concat_out_f32.as_device_ptr(),
                ws.x_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
                ws.attn_out_f32.as_device_ptr(),
            )?;
            stream.synchronize()?;
            prof.o_proj_us += t0.elapsed().as_micros() as u64;

            let t0 = Instant::now();
            kernels.launch_rmsnorm_f32(
                ws.x_f32.as_device_ptr(),
                gl.post_attention_layernorm.as_device_ptr(),
                ws.x_norm_f32.as_device_ptr(),
                n_embd,
                self.cfg.rms_eps,
            )?;
            stream.synchronize()?;
            prof.norm_rope_us += t0.elapsed().as_micros() as u64;

            match &gl.mlp {
                GpuLayerMlp::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                    ..
                } => {
                    prof.n_dense_layers += 1;
                    let t0 = Instant::now();
                    let inter = gate_proj.out_features();
                    gate_proj.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.expert_g_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    up_proj.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.expert_u_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    kernels.launch_swiglu_clamp_f32(
                        ws.expert_g_f32.as_device_ptr(),
                        ws.expert_u_f32.as_device_ptr(),
                        ws.expert_mid_f32.as_device_ptr(),
                        inter,
                        0.0,
                    )?;
                    down_proj.matvec_add_f32(
                        kernels,
                        ws.expert_mid_f32.as_device_ptr(),
                        ws.x_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                        ws.moe_out_f32.as_device_ptr(),
                    )?;
                    stream.synchronize()?;
                    prof.dense_mlp_us += t0.elapsed().as_micros() as u64;
                }
                GpuLayerMlp::SparseMoE {
                    router,
                    router_bias,
                    ..
                } => {
                    prof.n_moe_layers += 1;
                    let top_k = self.cfg.n_expert_used.min(MAX_ROUTED_PER_TOKEN);
                    let t0 = Instant::now();
                    router.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.router_logits_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    kernels.launch_router_sigmoid_bias_topk(
                        ws.router_logits_f32.as_device_ptr(),
                        router_bias.as_ref().map(|b| b.as_device_ptr()).unwrap_or(0),
                        self.cfg.n_expert,
                        top_k,
                        self.cfg.norm_topk_prob,
                        self.cfg.routed_scaling_factor,
                        ws.topk_ids_i32.as_device_ptr(),
                        ws.topk_weights_f32.as_device_ptr(),
                    )?;
                    stream.synchronize()?;
                    prof.router_us += t0.elapsed().as_micros() as u64;

                    let t0 = Instant::now();
                    enqueue_m1_shexp(kernels, gl, ws)?;
                    stream.synchronize()?;
                    prof.shexp_us += t0.elapsed().as_micros() as u64;
                }
            }
        }

        let t0 = Instant::now();
        kernels.launch_rmsnorm_f32(
            ws.x_f32.as_device_ptr(),
            trunk.output_norm.as_device_ptr(),
            ws.x_norm_f32.as_device_ptr(),
            n_embd,
            self.cfg.rms_eps,
        )?;
        trunk.output.matvec_f32(
            kernels,
            ws.x_norm_f32.as_device_ptr(),
            ws.logits_f32.as_device_ptr(),
            x_rot_ptr,
            z_tmp_ptr,
        )?;
        stream.synchronize()?;
        prof.head_us = t0.elapsed().as_micros() as u64;
        Ok(prof)
    }

    #[inline]
    pub fn gpu_config(&self) -> &Glm53GpuConfig {
        &self.gpu_cfg
    }

    #[inline]
    pub fn track(&self) -> Glm53Track {
        self.gpu_cfg.runtime.track
    }

    #[inline]
    pub fn telemetry(&self) -> &Glm53Telemetry {
        &self.telemetry
    }

    #[inline]
    pub fn kv_window(&self) -> usize {
        self.kv_pool.max_context()
    }

    #[inline]
    pub fn kv_budget_blocks(&self) -> usize {
        self.kv_pool.budget().total_blocks()
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    #[inline]
    pub fn cuda_kernels(&self) -> Option<&Glm53CudaKernels> {
        self.gpu.as_ref().map(|g| &g.kernels)
    }

    #[inline]
    pub fn prefill_pipeline(&self) -> Option<&Glm53PrefillPipeline> {
        self.gpu.as_ref().map(|g| &g.prefill)
    }

    #[inline]
    pub fn vcache_slot_count(&self) -> usize {
        self.gpu
            .as_ref()
            .and_then(|g| g.vcache.as_ref())
            .map(Glm53VramExpertPool::slot_count)
            .unwrap_or(0)
    }

    #[inline]
    pub fn vram_expert_count(&self) -> usize {
        self.vcache_slot_count()
    }

    #[inline]
    pub fn zone_a_expert_count(&self) -> usize {
        match &self.backend {
            Glm53Backend::Exlr8V4(b) => b
                .zone_a_arena
                .as_ref()
                .map(ZoneASwizzledArena::total_expert_count)
                .unwrap_or(0),
            Glm53Backend::Exl3Safetensors(b) => b
                .zone_a_arena
                .as_ref()
                .map(ZoneASwizzledArena::total_expert_count)
                .unwrap_or(0),
            Glm53Backend::GgufCpu { .. } => 0,
        }
    }

    #[inline]
    pub fn pmem0_coverage_counts(&self) -> (usize, usize) {
        (self.pmem0_absorbed, self.pmem0_total)
    }

    #[inline]
    pub fn decode_scratch_bytes(&self) -> usize {
        self.decode_scratch.allocated_bytes()
    }

    #[inline]
    pub fn imc_scheduler(&self) -> &ImcScheduler {
        &self.imc
    }

    #[inline]
    pub fn promoe_prefetcher(&self) -> &ProMoEPrefetcher {
        &self.promoe
    }

    #[inline]
    pub fn spec_governor(&self) -> &Glm53SpecGovernor {
        &self.spec
    }

    #[inline]
    pub fn has_qheal_overlay(&self) -> bool {
        match &self.backend {
            Glm53Backend::Exl3Safetensors(b) => b.qheal.is_some(),
            Glm53Backend::Exlr8V4(b) => b.rel.qheal.is_some(),
            Glm53Backend::GgufCpu { .. } => false,
        }
    }

    #[inline]
    pub fn manifest(&self) -> Option<&Exlr8Manifest> {
        match &self.backend {
            Glm53Backend::Exl3Safetensors(b) => b.manifest.as_ref(),
            Glm53Backend::Exlr8V4(b) => Some(&b.rel.manifest),
            Glm53Backend::GgufCpu { .. } => None,
        }
    }

    #[inline]
    pub fn worker_count(&self) -> usize {
        self.worker_pool
            .as_ref()
            .map(|_| self.gpu_cfg.runtime.n_threads)
            .unwrap_or(1)
    }

    pub fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        let seq = self.kv_pool.allocate_seq(prompt_tokens)?;
        let mut st = Glm53CpuState::new(&self.cfg)?;
        st.seq_len = seq.seq_len;
        self.seq_states.insert(seq.swa_ring_id, st);
        self.seq_snapshots.remove(&seq.swa_ring_id);
        self.seq_verify_hiddens.remove(&seq.swa_ring_id);
        self.seq_verify_tokens.remove(&seq.swa_ring_id);
        self.seq_last_hidden
            .insert(seq.swa_ring_id, vec![0.0f32; self.cfg.n_embd]);
        if let Some(ref mut g) = self.gpu {
            if let Some(ref mut kv) = g.kv {
                kv.set_seq_len(seq.swa_ring_id, seq.seq_len);
            }
        }
        self.spec.begin_sequence();
        let cached_end = seq.seq_len.min(prompt_tokens.len());
        for &t in &prompt_tokens[..cached_end] {
            self.spec.push_context_token(t);
        }
        Ok(seq)
    }

    pub fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    pub fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_reserved_positions(seq, orig_len);
        if let Some(ref mut g) = self.gpu {
            if let Some(ref mut kv) = g.kv {
                kv.set_seq_len(seq.swa_ring_id, orig_len);
            }
        }
        if let Some(st) = self.seq_states.get_mut(&seq.swa_ring_id) {
            let snap = Glm53CpuStateSnapshot {
                seq_len: orig_len.min(st.seq_len),
                mtp_seq_len: orig_len.min(st.mtp_seq_len),
                kda: self
                    .seq_snapshots
                    .get(&seq.swa_ring_id)
                    .and_then(|s| s.kda.clone()),
            };
            let _ = st.rollback(&snap);
        }
    }

    pub fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens);
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        let id = seq.swa_ring_id;
        self.seq_states.remove(&id);
        self.seq_snapshots.remove(&id);
        self.seq_verify_hiddens.remove(&id);
        self.seq_verify_tokens.remove(&id);
        self.seq_last_hidden.remove(&id);
        if let Some(ref mut g) = self.gpu {
            if let Some(ref mut kv) = g.kv {
                kv.set_seq_len(id, 0);
            }
        }
        self.kv_pool.free_seq(seq);
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_gpu_mtp_chain(
        &mut self,
        seq_id: usize,
        anchor_tok: i32,
        anchor_pos: usize,
        max_k: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        out_tokens: &mut Vec<i32>,
        out_confs: &mut Vec<f32>,
        out_q_dists: &mut Vec<Vec<(i32, f32)>>,
    ) -> bool {
        let backend_ref = match &self.backend {
            Glm53Backend::Exl3Safetensors(b) => CpuMoeBackendRef::Exl3(b),
            Glm53Backend::Exlr8V4(b) => CpuMoeBackendRef::Exlr8V4(b),
            Glm53Backend::GgufCpu { .. } => return false,
        };
        let Some(ref mut gpu) = self.gpu else {
            return false;
        };
        let (Some(ref trunk), Some(ref gpu_kv), Some(ref ws)) = (&gpu.trunk, &gpu.kv, &gpu.ws)
        else {
            return false;
        };
        let Some(ref mtp) = trunk.mtp else {
            return false;
        };
        let (Ok(Some(kv_q8_ptr)), Ok(Some(kv_sc_ptr)), Ok(Some(k_pe_cache_ptr))) = (
            gpu_kv.mtp_kv_q8_dptr(seq_id),
            gpu_kv.mtp_kv_scales_dptr(seq_id),
            gpu_kv.mtp_k_pe_dptr(seq_id),
        ) else {
            return false;
        };
        let kv_f32_opt = gpu_kv.mtp_kv_f32_dptr(seq_id).ok().flatten();
        let Some(mut cur_h) = self.seq_last_hidden.get(&seq_id).cloned() else {
            return false;
        };

        let kernels = &gpu.kernels;
        let prefill = &gpu.prefill;
        let stream = kernels.compute_stream();
        let compact_q8 = gpu_kv.is_compact_q8();
        let n_embd = self.cfg.n_embd;
        let q_lora = self.cfg.q_lora_rank;
        let kv_lora = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let qk_head_dim = qk_nope + rope_dim;
        let kq_scale = 1.0f32 / (qk_head_dim as f32).sqrt();
        let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
        let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();
        let dax_dec = effective_dax_decision_for_temp(
            self.dax.decide_now(),
            self.telemetry.last_optane_temp_c,
        );
        let mut cur_tok = anchor_tok;
        let mut cur_pos = anchor_pos;

        for step in 0..max_k {
            let Ok(tok_u) = usize::try_from(cur_tok) else {
                break;
            };
            if tok_u >= self.cfg.vocab_size
                || cur_pos >= self.gpu_cfg.runtime.max_context
                || step >= self.gpu_cfg.runtime.max_context
                || step >= 16
                || step >= ws.sel_kv_cap
            {
                break;
            }
            let t0 = Instant::now();
            if lookup_backend_embedding_row_into(
                backend_ref,
                &self.cfg,
                tok_u,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.mtp_embd[..n_embd],
            )
            .is_err()
            {
                break;
            }
            if ws
                .x_f32
                .upload_async(&self.decode_scratch.mtp_embd[..n_embd], stream)
                .is_err()
                || ws.mtp_h_norm_f32.upload_async(&cur_h[..n_embd], stream).is_err()
            {
                break;
            }
            let concat_lo = ws.mtp_concat_f32.as_device_ptr();
            let concat_hi = concat_lo + (n_embd * 4) as u64;
            if kernels
                .launch_rmsnorm_f32(
                    ws.x_f32.as_device_ptr(),
                    mtp.enorm.as_device_ptr(),
                    concat_lo,
                    n_embd,
                    self.cfg.rms_eps,
                )
                .is_err()
                || kernels
                    .launch_rmsnorm_f32(
                        ws.mtp_h_norm_f32.as_device_ptr(),
                        mtp.hnorm.as_device_ptr(),
                        concat_hi,
                        n_embd,
                        self.cfg.rms_eps,
                    )
                    .is_err()
                || mtp
                    .eh_proj
                    .matvec_f32(kernels, concat_lo, ws.x_f32.as_device_ptr(), x_rot_ptr, z_tmp_ptr)
                    .is_err()
            {
                break;
            }

            let gl = &mtp.layer;
            let attn_ok = kernels
                .launch_rmsnorm_f32(
                    ws.x_f32.as_device_ptr(),
                    gl.input_layernorm.as_device_ptr(),
                    ws.x_norm_f32.as_device_ptr(),
                    n_embd,
                    self.cfg.rms_eps,
                )
                .and_then(|_| {
                    gl.attn.q_a_proj.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.qr_raw_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )
                })
                .and_then(|_| {
                    kernels.launch_rmsnorm_f32(
                        ws.qr_raw_f32.as_device_ptr(),
                        gl.attn.q_a_layernorm.as_device_ptr(),
                        ws.qr_f32.as_device_ptr(),
                        q_lora,
                        self.cfg.rms_eps,
                    )
                })
                .and_then(|_| {
                    gl.attn.q_b_proj.matvec_f32(
                        kernels,
                        ws.qr_f32.as_device_ptr(),
                        ws.q_all_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )
                })
                .and_then(|_| {
                    gl.attn.kv_a_proj_with_mqa.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.kv_raw_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )
                })
                .and_then(|_| {
                    kernels.launch_rmsnorm_f32(
                        ws.kv_raw_f32.as_device_ptr(),
                        gl.attn.kv_a_layernorm.as_device_ptr(),
                        ws.kv_cmpr_f32.as_device_ptr(),
                        kv_lora,
                        self.cfg.rms_eps,
                    )
                })
                .and_then(|_| {
                    let k_pe_dptr = ws.kv_raw_f32.as_device_ptr() + (kv_lora * 4) as u64;
                    if rope_dim > 0 {
                        kernels.launch_extract_q_pe_f32(
                            ws.q_all_f32.as_device_ptr(),
                            ws.q_pe_f32.as_device_ptr(),
                            self.cfg.n_head,
                            qk_nope,
                            rope_dim,
                        )?;
                        kernels.launch_mla_rope_interleaved_f32(
                            ws.q_pe_f32.as_device_ptr(),
                            self.cfg.n_head,
                            rope_dim,
                            rope_dim,
                            cur_pos,
                            self.cfg.rope_freq_base,
                        )?;
                        kernels.launch_mla_rope_interleaved_f32(
                            k_pe_dptr,
                            1,
                            rope_dim,
                            rope_dim,
                            cur_pos,
                            self.cfg.rope_freq_base,
                        )?;
                    }
                    if compact_q8 {
                        kernels.launch_mla_kv_q8_f16kpe_store(
                            ws.kv_cmpr_f32.as_device_ptr(),
                            k_pe_dptr,
                            kv_q8_ptr,
                            kv_sc_ptr,
                            k_pe_cache_ptr,
                            step,
                            kv_lora,
                            rope_dim,
                        )?;
                    } else {
                        kernels.launch_mla_kv_q8_store(
                            ws.kv_cmpr_f32.as_device_ptr(),
                            k_pe_dptr,
                            kv_q8_ptr,
                            kv_sc_ptr,
                            k_pe_cache_ptr,
                            step,
                            kv_lora,
                            rope_dim,
                        )?;
                        if let Some(mtp_buf) = gpu_kv.mtp_layer() {
                            if let Some(ref kv_f32_buf) = mtp_buf.kv_f32 {
                                let base_tok = gpu_kv.mtp_slot_base_token(seq_id)?;
                                let dst_off = (base_tok + step) * kv_lora * 4;
                                kv_f32_buf.copy_from_dev_async(
                                    dst_off,
                                    ws.kv_cmpr_f32.as_device_ptr(),
                                    kv_lora * 4,
                                    stream,
                                )?;
                            }
                        }
                    }
                    let n_sel = step + 1;
                    for si in 0..n_sel {
                        self.sel_pos_i32_host[si] = si as i32;
                    }
                    ws.sel_pos_i32
                        .upload_at_async(0, &self.sel_pos_i32_host[..n_sel], stream)?;
                    run_gpu_mla_attention_one_token(
                        kernels,
                        prefill,
                        &gl.attn,
                        ws,
                        kv_q8_ptr,
                        kv_sc_ptr,
                        k_pe_cache_ptr,
                        kv_f32_opt,
                        compact_q8,
                        ws.q_all_f32.as_device_ptr(),
                        ws.q_pe_f32.as_device_ptr(),
                        ws.sel_pos_i32.as_device_ptr(),
                        &self.sel_pos_i32_host[..n_sel],
                        n_sel,
                        ws.concat_out_f32.as_device_ptr(),
                        &self.cfg,
                        kq_scale,
                        None,
                    )?;
                    gl.attn.o_proj.matvec_f32(
                        kernels,
                        ws.concat_out_f32.as_device_ptr(),
                        ws.attn_out_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    kernels.launch_vec_add_f32(
                        ws.x_f32.as_device_ptr(),
                        ws.attn_out_f32.as_device_ptr(),
                        n_embd,
                    )
                })
                .is_ok();
            if !attn_ok {
                break;
            }

            let mlp_ok = kernels
                .launch_rmsnorm_f32(
                    ws.x_f32.as_device_ptr(),
                    gl.post_attention_layernorm.as_device_ptr(),
                    ws.x_norm_f32.as_device_ptr(),
                    n_embd,
                    self.cfg.rms_eps,
                )
                .and_then(|_| match &gl.mlp {
                    GpuLayerMlp::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                        ..
                    } => {
                        let inter = gate_proj.out_features();
                        gate_proj.matvec_f32(
                            kernels,
                            ws.x_norm_f32.as_device_ptr(),
                            ws.expert_g_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;
                        up_proj.matvec_f32(
                            kernels,
                            ws.x_norm_f32.as_device_ptr(),
                            ws.expert_u_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;
                        kernels.launch_swiglu_clamp_f32(
                            ws.expert_g_f32.as_device_ptr(),
                            ws.expert_u_f32.as_device_ptr(),
                            ws.expert_mid_f32.as_device_ptr(),
                            inter,
                            0.0,
                        )?;
                        down_proj.matvec_f32(
                            kernels,
                            ws.expert_mid_f32.as_device_ptr(),
                            ws.moe_out_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )
                    }
                    GpuLayerMlp::SparseMoE {
                        router,
                        router_bias,
                        shared_gate,
                        shared_up,
                        shared_down,
                        ..
                    } => {
                        let mtp_layer_idx = gl.layer;
                        let has_v4_routed = matches!(
                            backend_ref,
                            CpuMoeBackendRef::Exlr8V4(b) if b.rel.expert_index(mtp_layer_idx).is_some()
                        );
                        let mut topk_ids_h = [0i32; MAX_ROUTED_PER_TOKEN];
                        let mut topk_wts_h = [0.0f32; MAX_ROUTED_PER_TOKEN];
                        let top_k = self.cfg.n_expert_used.min(MAX_ROUTED_PER_TOKEN);
                        if has_v4_routed && top_k > 0 {
                            router.matvec_f32(
                                kernels,
                                ws.x_norm_f32.as_device_ptr(),
                                ws.router_logits_f32.as_device_ptr(),
                                x_rot_ptr,
                                z_tmp_ptr,
                            )?;
                            kernels.launch_router_sigmoid_bias_topk(
                                ws.router_logits_f32.as_device_ptr(),
                                router_bias.as_ref().map(|b| b.as_device_ptr()).unwrap_or(0),
                                self.cfg.n_expert,
                                top_k,
                                self.cfg.norm_topk_prob,
                                self.cfg.routed_scaling_factor,
                                ws.topk_ids_i32.as_device_ptr(),
                                ws.topk_weights_f32.as_device_ptr(),
                            )?;
                            ws.topk_ids_i32
                                .download_at_async(0, &mut topk_ids_h[..top_k], stream)?;
                            ws.topk_weights_f32
                                .download_at_async(0, &mut topk_wts_h[..top_k], stream)?;
                            ws.x_norm_f32.download_at_async(
                                0,
                                &mut self.decode_scratch.norm[..n_embd],
                                stream,
                            )?;
                            stream.synchronize()?;
                        }

                        let inter = shared_gate.out_features();
                        shared_gate.matvec_f32(
                            kernels,
                            ws.x_norm_f32.as_device_ptr(),
                            ws.expert_g_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;
                        shared_up.matvec_f32(
                            kernels,
                            ws.x_norm_f32.as_device_ptr(),
                            ws.expert_u_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;
                        kernels.launch_swiglu_clamp_f32(
                            ws.expert_g_f32.as_device_ptr(),
                            ws.expert_u_f32.as_device_ptr(),
                            ws.expert_mid_f32.as_device_ptr(),
                            inter,
                            0.0,
                        )?;
                        shared_down.matvec_f32(
                            kernels,
                            ws.expert_mid_f32.as_device_ptr(),
                            ws.moe_out_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;

                        if has_v4_routed && top_k > 0 {
                            let mut jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
                            let mut n_jobs = 0usize;
                            for k_i in 0..top_k {
                                let eid = topk_ids_h[k_i] as usize;
                                let wt = topk_wts_h[k_i];
                                let (tier, _) =
                                    classify_backend_expert_tier(backend_ref, mtp_layer_idx, eid);
                                if n_jobs < self.decode_scratch.expert_slots.len()
                                    && n_jobs < MAX_ROUTED_PER_TOKEN
                                {
                                    jobs[n_jobs] = CpuExpertJob {
                                        slot_idx: n_jobs,
                                        expert_id: eid,
                                        weight: wt,
                                        tier,
                                    };
                                    n_jobs += 1;
                                }
                            }
                            if n_jobs > 0 {
                                let xr_opt = prepare_backend_shared_xrot(
                                    backend_ref,
                                    mtp_layer_idx,
                                    &self.decode_scratch.norm[..n_embd],
                                    &mut self.decode_scratch.x_rot_shared[..n_embd],
                                )?;
                                let tune = CpuMoeTune::from_runtime(&self.gpu_cfg.runtime);
                                let _ = dispatch_cpu_moe_imc_zero_alloc(
                                    backend_ref,
                                    self.worker_pool.as_ref(),
                                    &mut self.imc,
                                    dax_dec,
                                    tune,
                                    mtp_layer_idx,
                                    &self.decode_scratch.norm[..n_embd],
                                    xr_opt,
                                    &jobs[..n_jobs],
                                    &mut self.decode_scratch.expert_slots,
                                    &mut self.prefill_batch_slots,
                                    &mut self.v4_meta_slots,
                                    &mut self.unit_split_partials,
                                    &mut self.decode_scratch.moe_out[..n_embd],
                                    false,
                                )?;
                                ws.cpu_moe_in_f32.upload_async(
                                    &self.decode_scratch.moe_out[..n_embd],
                                    stream,
                                )?;
                                kernels.launch_vec_add_f32(
                                    ws.moe_out_f32.as_device_ptr(),
                                    ws.cpu_moe_in_f32.as_device_ptr(),
                                    n_embd,
                                )?;
                            }
                        }
                        Ok(())
                    }
                })
                .and_then(|_| {
                    kernels.launch_vec_add_f32(
                        ws.x_f32.as_device_ptr(),
                        ws.moe_out_f32.as_device_ptr(),
                        n_embd,
                    )
                })
                .is_ok();
            if !mlp_ok {
                break;
            }

            let head_norm_ptr = mtp
                .shared_head_norm
                .as_ref()
                .map(|b| b.as_device_ptr())
                .unwrap_or_else(|| trunk.output_norm.as_device_ptr());
            let head_mat = mtp.shared_head_head.as_ref().unwrap_or(&trunk.output);
            if kernels
                .launch_rmsnorm_f32(
                    ws.x_f32.as_device_ptr(),
                    head_norm_ptr,
                    ws.x_norm_f32.as_device_ptr(),
                    n_embd,
                    self.cfg.rms_eps,
                )
                .and_then(|_| {
                    ws.x_norm_f32
                        .download_at_async(0, &mut cur_h[..n_embd], stream)
                })
                .and_then(|_| {
                    head_mat.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.logits_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )
                })
                .and_then(|_| {
                    ws.logits_f32.download_at_async(
                        0,
                        &mut self.decode_scratch.mtp_logits[..self.cfg.vocab_size],
                        stream,
                    )
                })
                .and_then(|_| stream.synchronize())
                .is_err()
            {
                break;
            }
            let draft_us = t0.elapsed().as_micros() as u64;
            self.telemetry.mtp_draft_us_total = self
                .telemetry
                .mtp_draft_us_total
                .saturating_add(draft_us);
            let draft_ms = (draft_us as f32) / 1000.0;
            self.spec.observe_draft_ms(draft_ms);
            let (chosen_tok, conf, q_dist) = sample_mtp_step(
                &self.decode_scratch.mtp_logits[..self.cfg.vocab_size],
                sampling,
                rng_state,
                step,
            );
            out_tokens.push(chosen_tok);
            out_confs.push(conf);
            out_q_dists.push(q_dist);
            cur_tok = chosen_tok;
            cur_pos = cur_pos.saturating_add(1);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_exlr8_v4_cpu_mtp_chain(
        &mut self,
        seq_id: usize,
        anchor_tok: i32,
        anchor_pos: usize,
        max_k: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        out_tokens: &mut Vec<i32>,
        out_confs: &mut Vec<f32>,
        out_q_dists: &mut Vec<Vec<(i32, f32)>>,
    ) {
        let Glm53Backend::Exlr8V4(ref loaded) = self.backend else {
            return;
        };
        let bid = self.cfg.n_layer;
        let (
            Some(dm),
            Some(dense_st),
            Some(ref mtp_vecs),
            Some(vst),
            Some(vt),
        ) = (
            loaded.rel.dense_layer_map(bid),
            loaded.rel.dense_layer_model(bid),
            &loaded.mtp_vecs,
            loaded.rel.vocab_model.as_ref(),
            loaded.rel.vocab_tensors.as_ref(),
        )
        else {
            return;
        };
        let Some(ref eh_proj) = dm.mtp_eh_proj else {
            return;
        };
        let Some(mut cur_h) = self.seq_last_hidden.get(&seq_id).cloned() else {
            return;
        };
        let Some(mut st) = self.seq_states.remove(&seq_id) else {
            return;
        };
        let snap = st.snapshot();
        let n_embd = self.cfg.n_embd;
        let mut cur_tok = anchor_tok;
        let mut cur_pos = anchor_pos;

        for step in 0..max_k {
            let Ok(tok_u) = usize::try_from(cur_tok) else {
                break;
            };
            if tok_u >= self.cfg.vocab_size {
                break;
            }
            let t0 = Instant::now();
            if lookup_v4_embedding_row_into(
                loaded,
                &self.cfg,
                tok_u,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.mtp_embd[..n_embd],
            )
            .is_err()
            {
                break;
            }
            rmsnorm_f32(
                &self.decode_scratch.mtp_embd[..n_embd],
                &mtp_vecs.enorm,
                self.cfg.rms_eps,
                &mut self.decode_scratch.mtp_eh_in[..n_embd],
            );
            rmsnorm_f32(
                &cur_h[..n_embd],
                &mtp_vecs.hnorm,
                self.cfg.rms_eps,
                &mut self.decode_scratch.mtp_eh_in[n_embd..2 * n_embd],
            );
            if eval_spec_matvec_into(
                dense_st,
                eh_proj,
                &self.decode_scratch.mtp_eh_in[..2 * n_embd],
                &mut self.decode_scratch.mat_x_rot,
                &mut self.decode_scratch.mat_z,
                &mut self.decode_scratch.mat_suh,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.mtp_hidden[..n_embd],
            )
            .is_err()
            {
                break;
            }
            rmsnorm_f32(
                &self.decode_scratch.mtp_hidden[..n_embd],
                &mtp_vecs.layer.input_ln,
                self.cfg.rms_eps,
                &mut self.decode_scratch.norm[..n_embd],
            );
            if let Some(ref mut mtp_kv) = st.mtp_kv {
                if eval_exl3_mla_dsa_layer_cpu_zero_alloc(
                    dense_st,
                    &self.cfg,
                    bid,
                    &dm.attn,
                    &mtp_vecs.layer,
                    mtp_kv,
                    &mut st.mtp_idx,
                    &mut st.handoff,
                    &mut self.decode_scratch,
                    cur_pos,
                    self.gpu_cfg.spec.mtp_index_share,
                )
                .is_err()
                {
                    break;
                }
                for i in 0..n_embd {
                    self.decode_scratch.mtp_hidden[i] += self.decode_scratch.attn_out[i];
                }
            }
            rmsnorm_f32(
                &self.decode_scratch.mtp_hidden[..n_embd],
                &mtp_vecs.layer.post_ln,
                self.cfg.rms_eps,
                &mut self.decode_scratch.norm[..n_embd],
            );
            let mlp_ok = if let Some((ref gate_proj, ref up_proj, ref down_proj)) = dm.dense_mlp {
                let inter = gate_proj.out_features();
                eval_spec_matvec_into(
                    dense_st,
                    gate_proj,
                    &self.decode_scratch.norm[..n_embd],
                    &mut self.decode_scratch.mat_x_rot,
                    &mut self.decode_scratch.mat_z,
                    &mut self.decode_scratch.mat_suh,
                    &mut self.decode_scratch.mat_svh_or_scale,
                    &mut self.decode_scratch.dense_gate[..inter],
                )
                .and_then(|_| {
                    eval_spec_matvec_into(
                        dense_st,
                        up_proj,
                        &self.decode_scratch.norm[..n_embd],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.dense_up[..inter],
                    )
                })
                .and_then(|_| {
                    for i in 0..inter {
                        self.decode_scratch.dense_gate[i] =
                            silu_f32(self.decode_scratch.dense_gate[i])
                                * self.decode_scratch.dense_up[i];
                    }
                    eval_spec_matvec_into(
                        dense_st,
                        down_proj,
                        &self.decode_scratch.dense_gate[..inter],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.moe_out[..n_embd],
                    )
                })
                .is_ok()
            } else if let Some(eidx) = loaded.rel.expert_index(bid) {
                eidx.signs_in_raw()
                    .and_then(|s_in| {
                        apply_signs_bytes_fwht128_into(
                            &self.decode_scratch.norm[..n_embd],
                            s_in,
                            &mut self.decode_scratch.x_rot_shared[..n_embd],
                        )
                    })
                    .and_then(|_| {
                        eval_single_v4_cpu_expert_into(
                            loaded,
                            bid,
                            true,
                            0,
                            &self.decode_scratch.x_rot_shared[..n_embd],
                            &mut self.decode_scratch.expert_slots[0],
                        )
                    })
                    .map(|_| {
                        self.decode_scratch.moe_out[..n_embd]
                            .copy_from_slice(&self.decode_scratch.expert_slots[0].out[..n_embd]);
                    })
                    .is_ok()
            } else {
                false
            };
            if !mlp_ok {
                break;
            }
            for i in 0..n_embd {
                self.decode_scratch.mtp_hidden[i] += self.decode_scratch.moe_out[i];
            }
            let head_norm = mtp_vecs
                .shared_head_norm
                .as_deref()
                .unwrap_or(loaded.output_norm.as_slice());
            rmsnorm_f32(
                &self.decode_scratch.mtp_hidden[..n_embd],
                head_norm,
                self.cfg.rms_eps,
                &mut cur_h[..n_embd],
            );
            if eval_spec_matvec_into(
                vst,
                &vt.lm_head,
                &cur_h[..n_embd],
                &mut self.decode_scratch.mat_x_rot,
                &mut self.decode_scratch.mat_z,
                &mut self.decode_scratch.mat_suh,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.mtp_logits[..self.cfg.vocab_size],
            )
            .is_err()
            {
                break;
            }
            let draft_us = t0.elapsed().as_micros() as u64;
            self.telemetry.mtp_draft_us_total = self
                .telemetry
                .mtp_draft_us_total
                .saturating_add(draft_us);
            let draft_ms = (draft_us as f32) / 1000.0;
            self.spec.observe_draft_ms(draft_ms);
            let (chosen_tok, conf, q_dist) = sample_mtp_step(
                &self.decode_scratch.mtp_logits[..self.cfg.vocab_size],
                sampling,
                rng_state,
                step,
            );
            out_tokens.push(chosen_tok);
            out_confs.push(conf);
            out_q_dists.push(q_dist);
            cur_tok = chosen_tok;
            cur_pos = cur_pos.saturating_add(1);
        }

        let _ = st.rollback(&snap);
        self.seq_states.insert(seq_id, st);
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_exl3_mtp_chain(
        &mut self,
        seq_id: usize,
        anchor_tok: i32,
        anchor_pos: usize,
        max_k: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        out_tokens: &mut Vec<i32>,
        out_confs: &mut Vec<f32>,
        out_q_dists: &mut Vec<Vec<(i32, f32)>>,
    ) {
        if self.draft_gpu_mtp_chain(
            seq_id,
            anchor_tok,
            anchor_pos,
            max_k,
            sampling,
            rng_state,
            out_tokens,
            out_confs,
            out_q_dists,
        ) {
            return;
        }
        if matches!(self.backend, Glm53Backend::Exlr8V4(_)) {
            self.draft_exlr8_v4_cpu_mtp_chain(
                seq_id,
                anchor_tok,
                anchor_pos,
                max_k,
                sampling,
                rng_state,
                out_tokens,
                out_confs,
                out_q_dists,
            );
            return;
        }
        let Glm53Backend::Exl3Safetensors(ref loaded) = self.backend else {
            return;
        };
        let (Some(ref mtp_spec), Some(ref mtp_vecs)) = (&loaded.map.mtp, &loaded.mtp_vecs) else {
            return;
        };
        let Some(mut cur_h) = self.seq_last_hidden.get(&seq_id).cloned() else {
            return;
        };
        let Some(mut st) = self.seq_states.remove(&seq_id) else {
            return;
        };
        let snap = st.snapshot();
        let n_embd = self.cfg.n_embd;
        let mut cur_tok = anchor_tok;
        let mut cur_pos = anchor_pos;

        for step in 0..max_k {
            let Ok(tok_u) = usize::try_from(cur_tok) else {
                break;
            };
            if tok_u >= self.cfg.vocab_size {
                break;
            }
            let t0 = Instant::now();
            if lookup_exl3_embedding_row_into(
                loaded,
                &self.cfg,
                tok_u,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.mtp_embd[..n_embd],
            )
            .is_err()
            {
                break;
            }
            rmsnorm_f32(
                &self.decode_scratch.mtp_embd[..n_embd],
                &mtp_vecs.enorm,
                self.cfg.rms_eps,
                &mut self.decode_scratch.mtp_eh_in[..n_embd],
            );
            rmsnorm_f32(
                &cur_h[..n_embd],
                &mtp_vecs.hnorm,
                self.cfg.rms_eps,
                &mut self.decode_scratch.mtp_eh_in[n_embd..2 * n_embd],
            );
            if eval_spec_matvec_into(
                &loaded.st,
                &mtp_spec.eh_proj,
                &self.decode_scratch.mtp_eh_in[..2 * n_embd],
                &mut self.decode_scratch.mat_x_rot,
                &mut self.decode_scratch.mat_z,
                &mut self.decode_scratch.mat_suh,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.mtp_hidden[..n_embd],
            )
            .is_err()
            {
                break;
            }

            rmsnorm_f32(
                &self.decode_scratch.mtp_hidden[..n_embd],
                &mtp_vecs.layer.input_ln,
                self.cfg.rms_eps,
                &mut self.decode_scratch.norm[..n_embd],
            );
            if let Some(ref mut mtp_kv) = st.mtp_kv {
                if eval_exl3_mla_dsa_layer_cpu_zero_alloc(
                    &loaded.st,
                    &self.cfg,
                    mtp_spec.layer.layer,
                    &mtp_spec.layer.attn,
                    &mtp_vecs.layer,
                    mtp_kv,
                    &mut st.mtp_idx,
                    &mut st.handoff,
                    &mut self.decode_scratch,
                    cur_pos,
                    self.gpu_cfg.spec.mtp_index_share,
                )
                .is_err()
                {
                    break;
                }
                for i in 0..n_embd {
                    self.decode_scratch.mtp_hidden[i] += self.decode_scratch.attn_out[i];
                }
            }

            rmsnorm_f32(
                &self.decode_scratch.mtp_hidden[..n_embd],
                &mtp_vecs.layer.post_ln,
                self.cfg.rms_eps,
                &mut self.decode_scratch.norm[..n_embd],
            );
            let mlp_ok = match &mtp_spec.layer.mlp {
                Exl3LayerMlpTensors::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    let inter = gate_proj.out_features();
                    eval_spec_matvec_into(
                        &loaded.st,
                        gate_proj,
                        &self.decode_scratch.norm[..n_embd],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.dense_gate[..inter],
                    )
                    .and_then(|_| {
                        eval_spec_matvec_into(
                            &loaded.st,
                            up_proj,
                            &self.decode_scratch.norm[..n_embd],
                            &mut self.decode_scratch.mat_x_rot,
                            &mut self.decode_scratch.mat_z,
                            &mut self.decode_scratch.mat_suh,
                            &mut self.decode_scratch.mat_svh_or_scale,
                            &mut self.decode_scratch.dense_up[..inter],
                        )
                    })
                    .and_then(|_| {
                        for i in 0..inter {
                            self.decode_scratch.dense_gate[i] =
                                silu_f32(self.decode_scratch.dense_gate[i])
                                    * self.decode_scratch.dense_up[i];
                        }
                        eval_spec_matvec_into(
                            &loaded.st,
                            down_proj,
                            &self.decode_scratch.dense_gate[..inter],
                            &mut self.decode_scratch.mat_x_rot,
                            &mut self.decode_scratch.mat_z,
                            &mut self.decode_scratch.mat_suh,
                            &mut self.decode_scratch.mat_svh_or_scale,
                            &mut self.decode_scratch.moe_out[..n_embd],
                        )
                    })
                    .is_ok()
                }
                Exl3LayerMlpTensors::SparseMoE {
                    shared_gate,
                    shared_up,
                    shared_down,
                    ..
                } => {
                    let inter = shared_gate.out_features();
                    eval_spec_matvec_into(
                        &loaded.st,
                        shared_gate,
                        &self.decode_scratch.norm[..n_embd],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.dense_gate[..inter],
                    )
                    .and_then(|_| {
                        eval_spec_matvec_into(
                            &loaded.st,
                            shared_up,
                            &self.decode_scratch.norm[..n_embd],
                            &mut self.decode_scratch.mat_x_rot,
                            &mut self.decode_scratch.mat_z,
                            &mut self.decode_scratch.mat_suh,
                            &mut self.decode_scratch.mat_svh_or_scale,
                            &mut self.decode_scratch.dense_up[..inter],
                        )
                    })
                    .and_then(|_| {
                        for i in 0..inter {
                            self.decode_scratch.dense_gate[i] =
                                silu_f32(self.decode_scratch.dense_gate[i])
                                    * self.decode_scratch.dense_up[i];
                        }
                        eval_spec_matvec_into(
                            &loaded.st,
                            shared_down,
                            &self.decode_scratch.dense_gate[..inter],
                            &mut self.decode_scratch.mat_x_rot,
                            &mut self.decode_scratch.mat_z,
                            &mut self.decode_scratch.mat_suh,
                            &mut self.decode_scratch.mat_svh_or_scale,
                            &mut self.decode_scratch.moe_out[..n_embd],
                        )
                    })
                    .is_ok()
                }
            };
            if !mlp_ok {
                break;
            }
            for i in 0..n_embd {
                self.decode_scratch.mtp_hidden[i] += self.decode_scratch.moe_out[i];
            }

            let head_norm = mtp_vecs
                .shared_head_norm
                .as_deref()
                .unwrap_or(loaded.output_norm.as_slice());
            rmsnorm_f32(
                &self.decode_scratch.mtp_hidden[..n_embd],
                head_norm,
                self.cfg.rms_eps,
                &mut cur_h[..n_embd],
            );
            let head_spec = mtp_spec
                .shared_head_head
                .as_ref()
                .unwrap_or(&loaded.map.output);
            if eval_spec_matvec_into(
                &loaded.st,
                head_spec,
                &cur_h[..n_embd],
                &mut self.decode_scratch.mat_x_rot,
                &mut self.decode_scratch.mat_z,
                &mut self.decode_scratch.mat_suh,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.mtp_logits[..self.cfg.vocab_size],
            )
            .is_err()
            {
                break;
            }
            let draft_us = t0.elapsed().as_micros() as u64;
            self.telemetry.mtp_draft_us_total = self
                .telemetry
                .mtp_draft_us_total
                .saturating_add(draft_us);
            let draft_ms = (draft_us as f32) / 1000.0;
            self.spec.observe_draft_ms(draft_ms);
            let (chosen_tok, conf, q_dist) = sample_mtp_step(
                &self.decode_scratch.mtp_logits[..self.cfg.vocab_size],
                sampling,
                rng_state,
                step,
            );
            out_tokens.push(chosen_tok);
            out_confs.push(conf);
            out_q_dists.push(q_dist);
            cur_tok = chosen_tok;
            cur_pos = cur_pos.saturating_add(1);
        }

        let _ = st.rollback(&snap);
        self.seq_states.insert(seq_id, st);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        self.set_cuda_ctx_current()?;
        if !matches!(self.spec.phase(), SpecVerifyPhase::Idle) {
            let _ = self.spec.abort_verify();
        }
        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let dax_dec = effective_dax_decision_for_temp(
            self.dax.decide_now(),
            self.telemetry.last_optane_temp_c,
        );
        if self.dax_halt_latched
            || dax_dec.mode == DaxThrottleMode::ThermalHalt
            || (is_greedy && self.spec.should_skip_greedy_draft_live(dax_dec))
        {
            return Ok(Vec::new());
        }
        let suffix_plan = if is_greedy {
            None
        } else {
            Some(self.spec.draft_suffix(
                history,
                anchor_tok,
                sampling.temperature,
                sampling.top_k,
            ))
        };

        let mut mtp_tokens = Vec::new();
        let mut mtp_confs = Vec::new();
        let mut mtp_q_dists: Vec<Vec<(i32, f32)>> = Vec::new();
        if self.gpu_cfg.spec.enable_mtp && self.gpu_cfg.spec.max_mtp_k > 0 {
            let k_lim = self.gpu_cfg.spec.max_mtp_k.min(max_draft);
            match &self.backend {
                Glm53Backend::GgufCpu { model } => {
                    if model.mtp.is_some() {
                        if let (Some(h_norm), Some(st)) = (
                            self.seq_last_hidden.get(&seq.swa_ring_id).cloned(),
                            self.seq_states.get_mut(&seq.swa_ring_id),
                        ) {
                            if let Ok(tok_u) = usize::try_from(anchor_tok) {
                                if tok_u < self.cfg.vocab_size {
                                    let snap = st.snapshot();
                                    let t0 = Instant::now();
                                    if let Ok((mtp_logits, _)) =
                                        model.forward_mtp_token(tok_u, &h_norm, anchor_pos, st, None)
                                    {
                                        let draft_us = t0.elapsed().as_micros() as u64;
                                        self.telemetry.mtp_draft_us_total = self
                                            .telemetry
                                            .mtp_draft_us_total
                                            .saturating_add(draft_us);
                                        let draft_ms = (draft_us as f32) / 1000.0;
                                        self.spec.observe_draft_ms(draft_ms);
                                        let (chosen_tok, conf, q_dist) =
                                            sample_mtp_step(&mtp_logits, sampling, rng_state, 0);
                                        mtp_tokens.push(chosen_tok);
                                        mtp_confs.push(conf);
                                        mtp_q_dists.push(q_dist);
                                    }
                                    let _ = st.rollback(&snap);
                                }
                            }
                        }
                    }
                }
                Glm53Backend::Exl3Safetensors(_) | Glm53Backend::Exlr8V4(_) => {
                    self.draft_exl3_mtp_chain(
                        seq.swa_ring_id,
                        anchor_tok,
                        anchor_pos,
                        k_lim,
                        sampling,
                        rng_state,
                        &mut mtp_tokens,
                        &mut mtp_confs,
                        &mut mtp_q_dists,
                    );
                }
            }
        }

        let mut decision = if let Some(ref sp) = suffix_plan {
            let est_cold = [0usize; 8];
            self.spec
                .plan_draft(sp, &mtp_tokens, &mtp_confs, &est_cold, dax_dec)
        } else {
            self.spec
                .plan_draft_greedy_live(&mtp_tokens, &mtp_confs, dax_dec)
        };
        if decision.draft_tokens.len() > max_draft {
            decision.draft_tokens.truncate(max_draft);
            decision.draft_confs.truncate(max_draft);
        }
        if decision.draft_tokens.is_empty() {
            return Ok(Vec::new());
        }

        if let Some(st) = self.seq_states.get(&seq.swa_ring_id) {
            self.seq_snapshots.insert(seq.swa_ring_id, st.snapshot());
        }
        self.spec
            .begin_verify(anchor_pos, decision.draft_tokens.len(), decision.source)?;
        self.last_draft_p_hats = decision.draft_confs.clone();
        self.telemetry.spec_proposals = self.spec.proposals();
        self.telemetry.spec_drafted = self.spec.drafted_tokens();

        let mut out = Vec::with_capacity(decision.draft_tokens.len());
        let use_mtp_dists = matches!(
            decision.source,
            Glm53DraftSource::Mtp | Glm53DraftSource::HybridSuffixMtp
        );
        for (i, &tok) in decision.draft_tokens.iter().enumerate() {
            let q_dist = if use_mtp_dists && mtp_tokens.get(i) == Some(&tok) {
                mtp_q_dists
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| vec![(tok, 1.0)])
            } else {
                vec![(tok, 1.0)]
            };
            out.push(DraftCandidate {
                token_id: tok,
                q_dist,
            });
        }
        Ok(out)
    }

    pub fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _rollback_from: usize,
    ) -> Result<(), String> {
        let target_len = new_len;
        if seq.seq_len > target_len {
            self.kv_pool.rollback_reserved_positions(seq, target_len);
        }
        if let Some(ref mut g) = self.gpu {
            if let Some(ref mut kv) = g.kv {
                kv.set_seq_len(seq.swa_ring_id, target_len);
            }
        }
        if let Some(st) = self.seq_states.get_mut(&seq.swa_ring_id) {
            if st.seq_len > target_len {
                let snap = Glm53CpuStateSnapshot {
                    seq_len: target_len,
                    mtp_seq_len: target_len.min(st.mtp_seq_len),
                    kda: None,
                };
                st.rollback(&snap)?;
            }
        }
        if let Some(vtoks) = self.seq_verify_tokens.remove(&seq.swa_ring_id) {
            if !vtoks.is_empty() {
                let take = accepted_row.min(vtoks.len().saturating_sub(1));
                for &tok in &vtoks[..=take] {
                    self.spec.push_context_token(tok);
                }
            }
        }
        if let Some(hiddens) = self.seq_verify_hiddens.remove(&seq.swa_ring_id) {
            if let Some(Some(h)) = hiddens.get(accepted_row) {
                store_last_hidden(&mut self.seq_last_hidden, seq.swa_ring_id, h);
            }
        }
        self.seq_snapshots.remove(&seq.swa_ring_id);
        Ok(())
    }

    pub fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize, elapsed_ms: f32) {
        if matches!(self.spec.phase(), SpecVerifyPhase::PendingVerify { .. }) {
            let acc_clamped = accepted.min(drafted);
            let _ = self
                .spec
                .commit_verify(acc_clamped, elapsed_ms.max(0.1), &self.last_draft_p_hats);
        }
        self.last_draft_p_hats.clear();
        self.telemetry.spec_proposals = self.spec.proposals();
        self.telemetry.spec_drafted = self.spec.drafted_tokens();
        self.telemetry.spec_accepted = self.spec.accepted_tokens();
        self.telemetry.spec_rollbacks = self.spec.rollbacks();
    }

    pub fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        core::mem::take(&mut self.pending_step_metrics)
    }

    pub fn flush_profile(&self) {
        if let Some(ref path) = self.gpu_cfg.runtime.expert_profile_path {
            if !self.expert_profile_counts.is_empty() && self.cfg.n_expert > 0 {
                let _ = save_expert_profile(
                    path,
                    self.cfg.n_layer,
                    self.cfg.n_expert,
                    &self.expert_profile_counts,
                );
            }
        }
    }

    pub fn save_profile_to(&self, path: &Path) -> Result<(), String> {
        if self.expert_profile_counts.is_empty() || self.cfg.n_expert == 0 {
            return Err("expert profile counts unavailable for this model".to_string());
        }
        save_expert_profile(
            path,
            self.cfg.n_layer,
            self.cfg.n_expert,
            &self.expert_profile_counts,
        )
    }

    fn poll_dax_thermal_recovery(&mut self) -> Result<DaxStepDecision, String> {
        let cur = self.dax.decide_now();
        if cur.mode == DaxThrottleMode::ThermalHalt {
            self.dax_halt_latched = true;
        }
        if !self.dax_halt_latched {
            return Ok(effective_dax_decision_for_temp(
                cur,
                self.telemetry.last_optane_temp_c,
            ));
        }
        let sleep_us = if cur.mode == DaxThrottleMode::ThermalHalt {
            dax_thermal_halt_cooldown_us(cur)
        } else {
            GLM53_DAX_HALT_POLL_DEFAULT_US
        };
        if sleep_us > 0 {
            std::thread::sleep(std::time::Duration::from_micros(sleep_us));
        }
        let elapsed_ms = ((sleep_us / 1000).max(1)).min(u32::MAX as u64) as u32;
        let optane_snap = read_optane_telemetry();
        let next = self.dax.observe_epoch(
            0,
            elapsed_ms,
            optane_snap.max_temp_c,
            optane_snap.media_all_ok,
        );
        self.dax_halt_latched = step_dax_halt_latch(
            true,
            next,
            optane_snap.max_temp_c,
            optane_snap.media_all_ok,
        );
        self.telemetry.last_optane_temp_c = optane_snap.max_temp_c;
        self.telemetry.last_optane_read_mb_s = self.dax.window_read_mb_per_s();
        if self.dax_halt_latched {
            self.telemetry.dax_mode = DaxThrottleMode::ThermalHalt;
            return Err(format!(
                "Optane DAX thermal halt active (temp={}C, resume<={}C, media_ok={}); cooling before retry",
                optane_snap.max_temp_c,
                GLM53_DAX_HALT_RESUME_MAX_TEMP_C,
                optane_snap.media_all_ok
            ));
        }
        self.telemetry.dax_mode = next.mode;
        Ok(effective_dax_decision_for_temp(
            next,
            optane_snap.max_temp_c,
        ))
    }

    pub fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.set_cuda_ctx_current()?;
        if tokens.len() != positions.len() || tokens.len() != seq_states.len() {
            return Err(format!(
                "Glm53GpuRuntime::step_batch len mismatch tokens={} positions={} seqs={}",
                tokens.len(),
                positions.len(),
                seq_states.len()
            ));
        }
        if self.worker_pool.is_some() && !self.main_pinned {
            pin_to_core(0);
            self.main_pinned = true;
        }
        let _ = self.poll_dax_thermal_recovery()?;

        let is_prefill = tokens.len() > 1 && logit_rows.len() <= 1;
        let t_step = Instant::now();
        let mut step_optane_bytes = 0u64;
        let mut step_vram_hits = 0u64;
        let mut step_cpu_misses = 0u64;
        let mut step_gpu_us = 0u64;
        let mut step_cpu_us = 0u64;
        let mut step_attn_us = 0u64;
        let mut step_head_us = 0u64;

        if tokens.len() == 1 {
            let tok_i32 = tokens[0];
            let pos_i32 = positions[0];
            let tok = usize::try_from(tok_i32)
                .map_err(|_| format!("negative token id {tok_i32} in step_batch"))?;
            let pos = usize::try_from(pos_i32)
                .map_err(|_| format!("negative position {pos_i32} in step_batch"))?;
            if tok >= self.cfg.vocab_size {
                return Err(format!("token {tok} >= vocab_size {}", self.cfg.vocab_size));
            }
            let seq_id = seq_states[0].swa_ring_id;
            if !self.seq_states.contains_key(&seq_id) {
                self.seq_states
                    .insert(seq_id, Glm53CpuState::new(&self.cfg)?);
            }
            let need_logits = logit_rows.contains(&0);
            let (vh, cm, ob, gu, cu, au, hu) =
                self.forward_single_token_into_scratch(seq_states[0], tok, pos, need_logits)?;
            step_vram_hits = vh;
            step_cpu_misses = cm;
            step_optane_bytes = ob;
            step_gpu_us = gu;
            step_cpu_us = cu;
            step_attn_us = au;
            step_head_us = hu;
            self.spec.push_context_token(tok_i32);

            let elapsed_us = t_step.elapsed().as_micros() as u64;
            let elapsed_ms = (elapsed_us as f32 / 1000.0).max(0.05);
            self.spec.observe_t1_ms(elapsed_ms);
            let elapsed_ms_u32 = ((elapsed_us / 1000).max(1)).min(u32::MAX as u64) as u32;
            let optane_snap = read_optane_telemetry();
            let dax_dec = self.dax.observe_epoch(
                step_optane_bytes,
                elapsed_ms_u32,
                optane_snap.max_temp_c,
                optane_snap.media_all_ok,
            );
            self.dax_halt_latched = step_dax_halt_latch(
                self.dax_halt_latched,
                dax_dec,
                optane_snap.max_temp_c,
                optane_snap.media_all_ok,
            );
            self.telemetry.last_optane_temp_c = optane_snap.max_temp_c;
            self.telemetry.last_optane_read_mb_s = self.dax.window_read_mb_per_s();
            self.telemetry.dax_mode = if self.dax_halt_latched {
                DaxThrottleMode::ThermalHalt
            } else {
                dax_dec.mode
            };
            self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(1);
            self.telemetry.attn_router_us_total = self
                .telemetry
                .attn_router_us_total
                .saturating_add(step_attn_us);
            self.telemetry.gpu_moe_us_total = self
                .telemetry
                .gpu_moe_us_total
                .saturating_add(step_gpu_us);
            self.telemetry.head_us_total = self
                .telemetry
                .head_us_total
                .saturating_add(step_head_us);
            self.telemetry.imc_concurrent_dispatches = self.imc.concurrent_dispatches();
            self.telemetry.imc_burst_dispatches = self.imc.burst_dispatches();
            self.telemetry.promoe_hits = self.promoe.hits();
            self.telemetry.promoe_preempts = self.promoe.preempted();
            self.pending_step_metrics = RunnerStepMetrics {
                vram_hits: step_vram_hits,
                cpu_misses: step_cpu_misses,
                engram_us: 0,
                attn_router_us: step_attn_us,
                cpu_moe_us: step_cpu_us,
                gpu_moe_us: step_gpu_us,
                up_post_us: 0,
                head_us: step_head_us,
                vcache_slots: self.vcache_slot_count() as u64,
                vcache_promotes_total: 0,
            };
            if logit_rows.is_empty() {
                return Ok(Vec::new());
            }
            for &row in logit_rows {
                if row != 0 {
                    return Err(format!("logit_row {row} out of range (batch=1)"));
                }
            }
            let mut out = Vec::with_capacity(logit_rows.len().saturating_mul(self.cfg.vocab_size));
            for _ in logit_rows {
                out.extend_from_slice(&self.decode_scratch.logits[..self.cfg.vocab_size]);
            }
            return Ok(out);
        }

        let mut all_logits: Vec<Option<Vec<f32>>> = vec![None; tokens.len()];

        let single_seq_id = seq_states[0].swa_ring_id;
        let same_seq = seq_states.iter().all(|s| s.swa_ring_id == single_seq_id);
        let capture_verify_hiddens = same_seq && logit_rows.len() > 1;
        let mut verify_hiddens: Vec<Option<Vec<f32>>> = if capture_verify_hiddens {
            vec![None; tokens.len()]
        } else {
            Vec::new()
        };
        let can_batched_gpu = same_seq
            && tokens.len() >= 2
            && !matches!(self.backend, Glm53Backend::GgufCpu { .. })
            && self.gpu.as_ref().is_some_and(|g| {
                g.trunk.is_some()
                    && g.ws.is_some()
                    && g.prefill_batch.is_some()
                    && g.kv
                        .as_ref()
                        .is_some_and(|kv| kv.kv_quant() == Glm53KvQuant::Q8_0)
            });

        let chunk_runs: Vec<(usize, usize, bool)> = if is_prefill {
            let recon_b = self
                .gpu
                .as_ref()
                .and_then(|g| g.kernels.scratch().device_range("recon_w_f16").ok())
                .map(|(_, c)| c)
                .unwrap_or(64 * 1024);
            let end_pos = usize::try_from(positions[tokens.len() - 1])
                .unwrap_or(tokens.len() - 1)
                .saturating_add(1);
            let rem = end_pos % KV_BLOCK_SIZE;
            let tail_len = if rem == 0 { KV_BLOCK_SIZE } else { rem };
            let mut runs = Vec::new();
            if tokens.len() > 64 && tokens.len() > tail_len {
                let tc_len = tokens.len() - tail_len;
                for c in plan_prefill_chunks(
                    tc_len,
                    self.gpu_cfg.prefill_chunk_tokens,
                    self.gpu_cfg.attn_sub_chunk_tokens,
                    recon_b,
                )? {
                    runs.push((c.token_start, c.token_start + c.token_len, true));
                }
                runs.push((tc_len, tokens.len(), false));
            } else {
                let mut idx = 0usize;
                while idx < tokens.len() {
                    let p0 = usize::try_from(positions[idx]).unwrap_or(idx);
                    let next_blk_pos = (p0 / KV_BLOCK_SIZE + 1) * KV_BLOCK_SIZE;
                    let take = next_blk_pos
                        .saturating_sub(p0)
                        .max(1)
                        .min(tokens.len() - idx);
                    runs.push((idx, idx + take, false));
                    idx += take;
                }
            }
            runs
        } else {
            vec![(0, tokens.len(), false)]
        };

        for (c_start, c_end, allow_tensor_core) in chunk_runs {
            let c_len = c_end.saturating_sub(c_start);
            if can_batched_gpu && c_len >= 2 {
                if !self.seq_states.contains_key(&single_seq_id) {
                    self.seq_states
                        .insert(single_seq_id, Glm53CpuState::new(&self.cfg)?);
                }
                let vh_opt = if capture_verify_hiddens {
                    Some(verify_hiddens.as_mut_slice())
                } else {
                    None
                };
                if let Some((vh, cm, ob, gu, cu, au, hu)) = self.prefill_chunk_gpu_batched(
                    seq_states[0],
                    &tokens[c_start..c_end],
                    &positions[c_start..c_end],
                    c_start,
                    allow_tensor_core,
                    logit_rows,
                    &mut all_logits,
                    vh_opt,
                )? {
                    step_vram_hits = step_vram_hits.saturating_add(vh);
                    step_cpu_misses = step_cpu_misses.saturating_add(cm);
                    step_optane_bytes = step_optane_bytes.saturating_add(ob);
                    step_gpu_us = step_gpu_us.saturating_add(gu);
                    step_cpu_us = step_cpu_us.saturating_add(cu);
                    step_attn_us = step_attn_us.saturating_add(au);
                    step_head_us = step_head_us.saturating_add(hu);
                    if !capture_verify_hiddens {
                        for &tok_i32 in &tokens[c_start..c_end] {
                            self.spec.push_context_token(tok_i32);
                        }
                    }
                    continue;
                }
            }
            for idx in c_start..c_end {
                let tok_i32 = tokens[idx];
                let pos_i32 = positions[idx];
                let tok = usize::try_from(tok_i32)
                    .map_err(|_| format!("negative token id {tok_i32} in step_batch"))?;
                let pos = usize::try_from(pos_i32)
                    .map_err(|_| format!("negative position {pos_i32} in step_batch"))?;
                if tok >= self.cfg.vocab_size {
                    return Err(format!("token {tok} >= vocab_size {}", self.cfg.vocab_size));
                }
                let seq_id = seq_states[idx].swa_ring_id;
                if !self.seq_states.contains_key(&seq_id) {
                    self.seq_states
                        .insert(seq_id, Glm53CpuState::new(&self.cfg)?);
                }
                let need_logits = logit_rows.contains(&idx);
                let (vh, cm, ob, gu, cu, au, hu) = self.forward_single_token_into_scratch(
                    seq_states[idx],
                    tok,
                    pos,
                    need_logits,
                )?;
                step_vram_hits = step_vram_hits.saturating_add(vh);
                step_cpu_misses = step_cpu_misses.saturating_add(cm);
                step_optane_bytes = step_optane_bytes.saturating_add(ob);
                step_gpu_us = step_gpu_us.saturating_add(gu);
                step_cpu_us = step_cpu_us.saturating_add(cu);
                step_attn_us = step_attn_us.saturating_add(au);
                step_head_us = step_head_us.saturating_add(hu);
                if !capture_verify_hiddens {
                    self.spec.push_context_token(tok_i32);
                }
                if need_logits {
                    all_logits[idx] = Some(self.decode_scratch.logits[..self.cfg.vocab_size].to_vec());
                    if capture_verify_hiddens {
                        if let Some(h) = self.seq_last_hidden.get(&seq_id) {
                            verify_hiddens[idx] = Some(h.clone());
                        }
                    }
                }
            }
        }

        if capture_verify_hiddens {
            self.seq_verify_hiddens
                .insert(single_seq_id, verify_hiddens);
            self.seq_verify_tokens
                .insert(single_seq_id, tokens.to_vec());
        }

        let elapsed_us = t_step.elapsed().as_micros() as u64;
        let elapsed_ms_u32 = ((elapsed_us / 1000).max(1)).min(u32::MAX as u64) as u32;
        let optane_snap = read_optane_telemetry();
        let dax_dec = self.dax.observe_epoch(
            step_optane_bytes,
            elapsed_ms_u32,
            optane_snap.max_temp_c,
            optane_snap.media_all_ok,
        );
        self.dax_halt_latched = step_dax_halt_latch(
            self.dax_halt_latched,
            dax_dec,
            optane_snap.max_temp_c,
            optane_snap.media_all_ok,
        );
        self.telemetry.last_optane_temp_c = optane_snap.max_temp_c;
        self.telemetry.last_optane_read_mb_s = self.dax.window_read_mb_per_s();
        self.telemetry.dax_mode = if self.dax_halt_latched {
            DaxThrottleMode::ThermalHalt
        } else {
            dax_dec.mode
        };
        if is_prefill {
            self.telemetry.prefill_tokens = self
                .telemetry
                .prefill_tokens
                .saturating_add(tokens.len() as u64);
        } else {
            self.telemetry.decode_tokens = self
                .telemetry
                .decode_tokens
                .saturating_add(tokens.len() as u64);
        }
        self.telemetry.attn_router_us_total = self
            .telemetry
            .attn_router_us_total
            .saturating_add(step_attn_us);
        self.telemetry.gpu_moe_us_total = self
            .telemetry
            .gpu_moe_us_total
            .saturating_add(step_gpu_us);
        self.telemetry.head_us_total = self
            .telemetry
            .head_us_total
            .saturating_add(step_head_us);
        self.telemetry.imc_concurrent_dispatches = self.imc.concurrent_dispatches();
        self.telemetry.imc_burst_dispatches = self.imc.burst_dispatches();
        self.telemetry.promoe_hits = self.promoe.hits();
        self.telemetry.promoe_preempts = self.promoe.preempted();

        self.pending_step_metrics = RunnerStepMetrics {
            vram_hits: step_vram_hits,
            cpu_misses: step_cpu_misses,
            engram_us: 0,
            attn_router_us: step_attn_us,
            cpu_moe_us: step_cpu_us,
            gpu_moe_us: step_gpu_us,
            up_post_us: 0,
            head_us: step_head_us,
            vcache_slots: self.vcache_slot_count() as u64,
            vcache_promotes_total: 0,
        };

        let mut out = Vec::with_capacity(logit_rows.len().saturating_mul(self.cfg.vocab_size));
        for &row in logit_rows {
            let logits = all_logits
                .get_mut(row)
                .and_then(Option::take)
                .ok_or_else(|| format!("logit_row {row} out of range (batch={})", tokens.len()))?;
            out.extend_from_slice(&logits);
        }
        Ok(out)
    }

    fn forward_single_token_into_scratch(
        &mut self,
        seq: &SeqKvState,
        tok: usize,
        pos: usize,
        compute_logits: bool,
    ) -> Result<(u64, u64, u64, u64, u64, u64, u64), String> {
        let seq_id = seq.swa_ring_id;
        let mut st = self
            .seq_states
            .remove(&seq_id)
            .ok_or_else(|| format!("missing sequence state for seq_id={seq_id}"))?;
        let res = match &self.backend {
            Glm53Backend::GgufCpu { model } => {
                let t0 = Instant::now();
                let (logits, h_normed, tel) = model.forward_token(tok, pos, &mut st, None)?;
                let us = t0.elapsed().as_micros() as u64;
                self.decode_scratch.logits[..logits.len()].copy_from_slice(&logits);
                self.seq_last_hidden.insert(seq_id, h_normed);
                let vram_hits = tel.moe.vram_hits as u64;
                let zone_a_hits = tel.moe.zone_a_hits as u64;
                let optane_hits = tel.moe.optane_hits as u64;
                let optane_bytes = tel.moe.optane_bytes_read as u64;
                self.telemetry.vram_hits = self.telemetry.vram_hits.saturating_add(vram_hits);
                self.telemetry.zone_a_hits = self.telemetry.zone_a_hits.saturating_add(zone_a_hits);
                self.telemetry.optane_pool_hits =
                    self.telemetry.optane_pool_hits.saturating_add(optane_hits);
                self.telemetry.optane_bytes_read =
                    self.telemetry.optane_bytes_read.saturating_add(optane_bytes);
                Ok((
                    vram_hits,
                    zone_a_hits.saturating_add(optane_hits),
                    optane_bytes,
                    0,
                    us,
                    0,
                    0,
                ))
            }
            Glm53Backend::Exl3Safetensors(_) | Glm53Backend::Exlr8V4(_) => {
                let use_gpu_trunk = self
                    .gpu
                    .as_ref()
                    .map(|g| g.trunk.is_some() && g.kv.is_some() && g.ws.is_some())
                    .unwrap_or(false);
                if use_gpu_trunk {
                    self.forward_exl3_token_gpu(seq, tok, pos, compute_logits, &mut st)
                } else if matches!(self.backend, Glm53Backend::Exlr8V4(_)) {
                    self.forward_exlr8_v4_token_cpu_ref(seq_id, tok, pos, compute_logits, &mut st)
                } else {
                    self.forward_exl3_token_cpu_ref(seq_id, tok, pos, compute_logits, &mut st)
                }
            }
        };
        self.seq_states.insert(seq_id, st);
        res
    }

    pub fn forward_exl3_token_cpu_ref(
        &mut self,
        seq_id: usize,
        tok: usize,
        pos: usize,
        compute_logits: bool,
        st: &mut Glm53CpuState,
    ) -> Result<(u64, u64, u64, u64, u64, u64, u64), String> {
        let Glm53Backend::Exl3Safetensors(ref loaded) = self.backend else {
            return Err("forward_exl3_token_cpu_ref called on non-EXL3 backend".to_string());
        };
        self.decode_scratch.clear_step();
        let n_embd = self.cfg.n_embd;
        lookup_exl3_embedding_row_into(
            loaded,
            &self.cfg,
            tok,
            &mut self.decode_scratch.mat_svh_or_scale,
            &mut self.decode_scratch.hidden[..n_embd],
        )?;

        let mut vram_hits = 0u64;
        let mut cpu_misses = 0u64;
        let mut optane_bytes = 0u64;
        let mut attn_us = 0u64;
        let mut cpu_moe_us = 0u64;
        let dax_dec = effective_dax_decision_for_temp(
            self.dax.decide_now(),
            self.telemetry.last_optane_temp_c,
        );

        for (il, layer) in loaded.map.layers.iter().enumerate() {
            let _ = self.promoe.begin_layer(il, dax_dec);
            let vecs = &loaded.layer_vecs[il];

            let t_attn = Instant::now();
            rmsnorm_f32(
                &self.decode_scratch.hidden[..n_embd],
                &vecs.input_ln,
                self.cfg.rms_eps,
                &mut self.decode_scratch.norm[..n_embd],
            );
            self.decode_scratch.attn_out[..n_embd].fill(0.0);
            if let Some(ref mut kv_cache) = st.mla_kv[il] {
                let _ = eval_exl3_mla_dsa_layer_cpu_zero_alloc(
                    &loaded.st,
                    &self.cfg,
                    layer.layer,
                    &layer.attn,
                    vecs,
                    kv_cache,
                    &mut st.idx_cache[il],
                    &mut st.handoff,
                    &mut self.decode_scratch,
                    pos,
                    false,
                )?;
            }
            for i in 0..n_embd {
                self.decode_scratch.hidden[i] += self.decode_scratch.attn_out[i];
            }
            attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);

            let t_mlp = Instant::now();
            rmsnorm_f32(
                &self.decode_scratch.hidden[..n_embd],
                &vecs.post_ln,
                self.cfg.rms_eps,
                &mut self.decode_scratch.norm[..n_embd],
            );
            self.decode_scratch.moe_out[..n_embd].fill(0.0);
            match &layer.mlp {
                Exl3LayerMlpTensors::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    let inter = gate_proj.out_features();
                    eval_spec_matvec_into(
                        &loaded.st,
                        gate_proj,
                        &self.decode_scratch.norm[..n_embd],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.dense_gate[..inter],
                    )?;
                    eval_spec_matvec_into(
                        &loaded.st,
                        up_proj,
                        &self.decode_scratch.norm[..n_embd],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.dense_up[..inter],
                    )?;
                    for i in 0..inter {
                        self.decode_scratch.dense_gate[i] =
                            silu_f32(self.decode_scratch.dense_gate[i])
                                * self.decode_scratch.dense_up[i];
                    }
                    eval_spec_matvec_into(
                        &loaded.st,
                        down_proj,
                        &self.decode_scratch.dense_gate[..inter],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.moe_out[..n_embd],
                    )?;
                }
                Exl3LayerMlpTensors::SparseMoE {
                    router,
                    shared_gate,
                    shared_up,
                    shared_down,
                    lowrank_a,
                    lowrank_b,
                    experts,
                    ..
                } => {
                    let s_inter = shared_gate.out_features();
                    eval_spec_matvec_into(
                        &loaded.st,
                        shared_gate,
                        &self.decode_scratch.norm[..n_embd],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.dense_gate[..s_inter],
                    )?;
                    eval_spec_matvec_into(
                        &loaded.st,
                        shared_up,
                        &self.decode_scratch.norm[..n_embd],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.dense_up[..s_inter],
                    )?;
                    for i in 0..s_inter {
                        self.decode_scratch.dense_gate[i] =
                            silu_f32(self.decode_scratch.dense_gate[i])
                                * self.decode_scratch.dense_up[i];
                    }
                    eval_spec_matvec_into(
                        &loaded.st,
                        shared_down,
                        &self.decode_scratch.dense_gate[..s_inter],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.moe_out[..n_embd],
                    )?;

                    eval_spec_matvec_into(
                        &loaded.st,
                        router,
                        &self.decode_scratch.norm[..n_embd],
                        &mut self.decode_scratch.mat_x_rot,
                        &mut self.decode_scratch.mat_z,
                        &mut self.decode_scratch.mat_suh,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut self.decode_scratch.router_logits[..self.cfg.n_expert],
                    )?;
                    let topk = route_sigmoid_bias(
                        &self.decode_scratch.router_logits[..self.cfg.n_expert],
                        vecs.router_bias.as_deref(),
                        self.cfg.n_expert_used,
                        self.cfg.norm_topk_prob,
                        self.cfg.routed_scaling_factor,
                    )?;

                    let shared_xrot = if let Some(ref suh) = vecs.shared_layer_suh {
                        apply_suh_fwht128(
                            &self.decode_scratch.norm[..n_embd],
                            suh,
                            &mut self.decode_scratch.x_rot_shared[..n_embd],
                        )?;
                        true
                    } else {
                        false
                    };

                    let mut jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
                    let mut n_jobs = 0usize;
                    for &(eid, weight) in &topk {
                        let p_idx = il * self.cfg.n_expert + eid;
                        if let Some(slot) = self.expert_profile_counts.get_mut(p_idx) {
                            *slot = slot.saturating_add(1);
                        }
                        let _ = self.promoe.consume_ready(il, eid);
                        let exp = experts
                            .get(eid)
                            .ok_or_else(|| format!("missing expert spec layer={il} eid={eid}"))?;
                        let exp_bytes = (exp.gate_proj.total_bytes()
                            + exp.up_proj.total_bytes()
                            + exp.down_proj.total_bytes())
                            as u64;
                        let in_zone_a = loaded
                            .zone_a_arena
                            .as_ref()
                            .map(|a| a.contains_expert(il, eid))
                            .unwrap_or(false);
                        let tier = if in_zone_a {
                            self.telemetry.zone_a_hits =
                                self.telemetry.zone_a_hits.saturating_add(1);
                            self.telemetry.zone_a_bytes_read =
                                self.telemetry.zone_a_bytes_read.saturating_add(exp_bytes);
                            cpu_misses = cpu_misses.saturating_add(1);
                            Exlr8PlacementTier::ZoneA
                        } else {
                            match exp.tier {
                                Exlr8PlacementTier::Vram => {
                                    self.telemetry.vram_hits =
                                        self.telemetry.vram_hits.saturating_add(1);
                                    vram_hits = vram_hits.saturating_add(1);
                                    Exlr8PlacementTier::Vram
                                }
                                Exlr8PlacementTier::ZoneA => {
                                    self.telemetry.zone_a_hits =
                                        self.telemetry.zone_a_hits.saturating_add(1);
                                    self.telemetry.zone_a_bytes_read =
                                        self.telemetry.zone_a_bytes_read.saturating_add(exp_bytes);
                                    cpu_misses = cpu_misses.saturating_add(1);
                                    Exlr8PlacementTier::ZoneA
                                }
                                Exlr8PlacementTier::OptanePool => {
                                    self.telemetry.optane_pool_hits =
                                        self.telemetry.optane_pool_hits.saturating_add(1);
                                    self.telemetry.optane_bytes_read =
                                        self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                    cpu_misses = cpu_misses.saturating_add(1);
                                    optane_bytes = optane_bytes.saturating_add(exp_bytes);
                                    Exlr8PlacementTier::OptanePool
                                }
                                Exlr8PlacementTier::OptanePmem0 => {
                                    self.telemetry.optane_pmem0_hits =
                                        self.telemetry.optane_pmem0_hits.saturating_add(1);
                                    self.telemetry.optane_bytes_read =
                                        self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                    cpu_misses = cpu_misses.saturating_add(1);
                                    optane_bytes = optane_bytes.saturating_add(exp_bytes);
                                    Exlr8PlacementTier::OptanePmem0
                                }
                            }
                        };
                        if n_jobs < self.decode_scratch.expert_slots.len()
                            && n_jobs < MAX_ROUTED_PER_TOKEN
                        {
                            jobs[n_jobs] = CpuExpertJob {
                                slot_idx: n_jobs,
                                expert_id: eid,
                                weight,
                                tier,
                            };
                            n_jobs += 1;
                        }
                    }

                    let xr_opt = if shared_xrot {
                        Some(&self.decode_scratch.x_rot_shared[..n_embd])
                    } else {
                        None
                    };
                    let tune = CpuMoeTune::from_runtime(&self.gpu_cfg.runtime);
                    let (za_us, opt_us) = dispatch_cpu_moe_imc_zero_alloc(
                        CpuMoeBackendRef::Exl3(loaded),
                        self.worker_pool.as_ref(),
                        &mut self.imc,
                        dax_dec,
                        tune,
                        il,
                        &self.decode_scratch.norm[..n_embd],
                        xr_opt,
                        &jobs[..n_jobs],
                        &mut self.decode_scratch.expert_slots,
                        &mut self.prefill_batch_slots,
                        &mut self.v4_meta_slots,
                        &mut self.unit_split_partials,
                        &mut self.decode_scratch.moe_out[..n_embd],
                        true,
                    )?;
                    self.telemetry.cpu_zone_a_us_total = self
                        .telemetry
                        .cpu_zone_a_us_total
                        .saturating_add(za_us);
                    self.telemetry.cpu_optane_us_total = self
                        .telemetry
                        .cpu_optane_us_total
                        .saturating_add(opt_us);

                    if let (Some(la), Some(lb)) = (lowrank_a, lowrank_b) {
                        if la.dtype == SafetensorsDtype::BF16
                            && lb.dtype == SafetensorsDtype::BF16
                            && la.shape.len() == 2
                        {
                            let rank = la.shape[1] as usize;
                            let a_bytes = loaded
                                .st
                                .tensor_bytes(&la.key)
                                .ok_or_else(|| format!("missing lowrank_a {}", la.key))?;
                            let b_bytes = loaded
                                .st
                                .tensor_bytes(&lb.key)
                                .ok_or_else(|| format!("missing lowrank_b {}", lb.key))?;
                            apply_lowrank_residual_bf16_into(
                                &self.decode_scratch.norm[..n_embd],
                                a_bytes,
                                b_bytes,
                                n_embd,
                                rank,
                                &mut self.decode_scratch.lowrank_mid,
                                &mut self.decode_scratch.moe_out[..n_embd],
                            )?;
                        }
                    }
                }
            }
            for i in 0..n_embd {
                self.decode_scratch.hidden[i] += self.decode_scratch.moe_out[i];
            }
            cpu_moe_us = cpu_moe_us.saturating_add(t_mlp.elapsed().as_micros() as u64);
        }

        let t_head = Instant::now();
        rmsnorm_f32(
            &self.decode_scratch.hidden[..n_embd],
            &loaded.output_norm,
            self.cfg.rms_eps,
            &mut self.decode_scratch.norm[..n_embd],
        );
        store_last_hidden(
            &mut self.seq_last_hidden,
            seq_id,
            &self.decode_scratch.norm[..n_embd],
        );
        if compute_logits {
            eval_spec_matvec_into(
                &loaded.st,
                &loaded.map.output,
                &self.decode_scratch.norm[..n_embd],
                &mut self.decode_scratch.mat_x_rot,
                &mut self.decode_scratch.mat_z,
                &mut self.decode_scratch.mat_suh,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.logits[..self.cfg.vocab_size],
            )?;
        }
        let head_us = t_head.elapsed().as_micros() as u64;
        st.seq_len = pos + 1;
        Ok((
            vram_hits,
            cpu_misses,
            optane_bytes,
            0,
            cpu_moe_us,
            attn_us,
            head_us,
        ))
    }

    pub fn forward_exlr8_v4_token_cpu_ref(
        &mut self,
        seq_id: usize,
        tok: usize,
        pos: usize,
        compute_logits: bool,
        st: &mut Glm53CpuState,
    ) -> Result<(u64, u64, u64, u64, u64, u64, u64), String> {
        let Glm53Backend::Exlr8V4(ref loaded) = self.backend else {
            return Err("forward_exlr8_v4_token_cpu_ref called on non-Exlr8V4 backend".to_string());
        };
        self.decode_scratch.clear_step();
        let n_embd = self.cfg.n_embd;
        lookup_v4_embedding_row_into(
            loaded,
            &self.cfg,
            tok,
            &mut self.decode_scratch.mat_svh_or_scale,
            &mut self.decode_scratch.hidden[..n_embd],
        )?;

        let mut vram_hits = 0u64;
        let mut cpu_misses = 0u64;
        let mut optane_bytes = 0u64;
        let mut attn_us = 0u64;
        let mut cpu_moe_us = 0u64;
        let dax_dec = effective_dax_decision_for_temp(
            self.dax.decide_now(),
            self.telemetry.last_optane_temp_c,
        );

        for il in 0..self.cfg.n_layer {
            let _ = self.promoe.begin_layer(il, dax_dec);
            let dm = loaded
                .rel
                .dense_layer_map(il)
                .ok_or_else(|| format!("exlr8 v4 missing dense layer map {il}"))?;
            let dense_st = loaded
                .rel
                .dense_layer_model(il)
                .ok_or_else(|| format!("exlr8 v4 missing dense model {il}"))?;
            let vecs = &loaded.layer_vecs[il];

            let t_attn = Instant::now();
            rmsnorm_f32(
                &self.decode_scratch.hidden[..n_embd],
                &vecs.input_ln,
                self.cfg.rms_eps,
                &mut self.decode_scratch.norm[..n_embd],
            );
            self.decode_scratch.attn_out[..n_embd].fill(0.0);
            if let Some(ref mut kv_cache) = st.mla_kv[il] {
                let _ = eval_exl3_mla_dsa_layer_cpu_zero_alloc(
                    dense_st,
                    &self.cfg,
                    il,
                    &dm.attn,
                    vecs,
                    kv_cache,
                    &mut st.idx_cache[il],
                    &mut st.handoff,
                    &mut self.decode_scratch,
                    pos,
                    false,
                )?;
            }
            for i in 0..n_embd {
                self.decode_scratch.hidden[i] += self.decode_scratch.attn_out[i];
            }
            attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);

            let t_mlp = Instant::now();
            rmsnorm_f32(
                &self.decode_scratch.hidden[..n_embd],
                &vecs.post_ln,
                self.cfg.rms_eps,
                &mut self.decode_scratch.norm[..n_embd],
            );
            self.decode_scratch.moe_out[..n_embd].fill(0.0);
            if let Some((ref gate_proj, ref up_proj, ref down_proj)) = dm.dense_mlp {
                let inter = gate_proj.out_features();
                eval_spec_matvec_into(
                    dense_st,
                    gate_proj,
                    &self.decode_scratch.norm[..n_embd],
                    &mut self.decode_scratch.mat_x_rot,
                    &mut self.decode_scratch.mat_z,
                    &mut self.decode_scratch.mat_suh,
                    &mut self.decode_scratch.mat_svh_or_scale,
                    &mut self.decode_scratch.dense_gate[..inter],
                )?;
                eval_spec_matvec_into(
                    dense_st,
                    up_proj,
                    &self.decode_scratch.norm[..n_embd],
                    &mut self.decode_scratch.mat_x_rot,
                    &mut self.decode_scratch.mat_z,
                    &mut self.decode_scratch.mat_suh,
                    &mut self.decode_scratch.mat_svh_or_scale,
                    &mut self.decode_scratch.dense_up[..inter],
                )?;
                for i in 0..inter {
                    self.decode_scratch.dense_gate[i] =
                        silu_f32(self.decode_scratch.dense_gate[i])
                            * self.decode_scratch.dense_up[i];
                }
                eval_spec_matvec_into(
                    dense_st,
                    down_proj,
                    &self.decode_scratch.dense_gate[..inter],
                    &mut self.decode_scratch.mat_x_rot,
                    &mut self.decode_scratch.mat_z,
                    &mut self.decode_scratch.mat_suh,
                    &mut self.decode_scratch.mat_svh_or_scale,
                    &mut self.decode_scratch.moe_out[..n_embd],
                )?;
            } else {
                let eidx = loaded
                    .rel
                    .expert_index(il)
                    .ok_or_else(|| format!("exlr8 v4 missing expert index {il}"))?;
                let signs_in = eidx.signs_in_raw()?;
                apply_signs_bytes_fwht128_into(
                    &self.decode_scratch.norm[..n_embd],
                    signs_in,
                    &mut self.decode_scratch.x_rot_shared[..n_embd],
                )?;
                eval_single_v4_cpu_expert_into(
                    loaded,
                    il,
                    true,
                    0,
                    &self.decode_scratch.x_rot_shared[..n_embd],
                    &mut self.decode_scratch.expert_slots[0],
                )?;
                self.decode_scratch.moe_out[..n_embd]
                    .copy_from_slice(&self.decode_scratch.expert_slots[0].out[..n_embd]);

                let router = dm
                    .router
                    .as_ref()
                    .ok_or_else(|| format!("exlr8 v4 MoE layer {il} missing router"))?;
                eval_spec_matvec_into(
                    dense_st,
                    router,
                    &self.decode_scratch.norm[..n_embd],
                    &mut self.decode_scratch.mat_x_rot,
                    &mut self.decode_scratch.mat_z,
                    &mut self.decode_scratch.mat_suh,
                    &mut self.decode_scratch.mat_svh_or_scale,
                    &mut self.decode_scratch.router_logits[..self.cfg.n_expert],
                )?;
                let topk = route_sigmoid_bias(
                    &self.decode_scratch.router_logits[..self.cfg.n_expert],
                    vecs.router_bias.as_deref(),
                    self.cfg.n_expert_used,
                    self.cfg.norm_topk_prob,
                    self.cfg.routed_scaling_factor,
                )?;

                let mut jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
                let mut n_jobs = 0usize;
                for &(eid, weight) in &topk {
                    let p_idx = il * self.cfg.n_expert + eid;
                    if let Some(slot) = self.expert_profile_counts.get_mut(p_idx) {
                        *slot = slot.saturating_add(1);
                    }
                    let _ = self.promoe.consume_ready(il, eid);
                    let ew = loaded.rel.manifest.expert_width(il, eid);
                    let elems = eidx.hidden_dim.saturating_mul(eidx.inter_dim);
                    let exp_bytes = (elems
                        .saturating_mul(
                            ew.gate_bits as usize + ew.up_bits as usize + ew.down_bits as usize,
                        )
                        / 8) as u64;
                    let in_zone_a = loaded
                        .zone_a_arena
                        .as_ref()
                        .map(|a| a.contains_expert(il, eid))
                        .unwrap_or(false);
                    let tier = if in_zone_a {
                        self.telemetry.zone_a_hits = self.telemetry.zone_a_hits.saturating_add(1);
                        self.telemetry.zone_a_bytes_read =
                            self.telemetry.zone_a_bytes_read.saturating_add(exp_bytes);
                        cpu_misses = cpu_misses.saturating_add(1);
                        Exlr8PlacementTier::ZoneA
                    } else {
                        match loaded.rel.expert_primary_tier(il, eid) {
                            Exlr8PlacementTier::Vram => {
                                self.telemetry.vram_hits =
                                    self.telemetry.vram_hits.saturating_add(1);
                                vram_hits = vram_hits.saturating_add(1);
                                Exlr8PlacementTier::Vram
                            }
                            Exlr8PlacementTier::ZoneA => {
                                self.telemetry.zone_a_hits =
                                    self.telemetry.zone_a_hits.saturating_add(1);
                                self.telemetry.zone_a_bytes_read =
                                    self.telemetry.zone_a_bytes_read.saturating_add(exp_bytes);
                                cpu_misses = cpu_misses.saturating_add(1);
                                Exlr8PlacementTier::ZoneA
                            }
                            Exlr8PlacementTier::OptanePool => {
                                self.telemetry.optane_pool_hits =
                                    self.telemetry.optane_pool_hits.saturating_add(1);
                                self.telemetry.optane_bytes_read =
                                    self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                cpu_misses = cpu_misses.saturating_add(1);
                                optane_bytes = optane_bytes.saturating_add(exp_bytes);
                                Exlr8PlacementTier::OptanePool
                            }
                            Exlr8PlacementTier::OptanePmem0 => {
                                self.telemetry.optane_pmem0_hits =
                                    self.telemetry.optane_pmem0_hits.saturating_add(1);
                                self.telemetry.optane_bytes_read =
                                    self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                cpu_misses = cpu_misses.saturating_add(1);
                                optane_bytes = optane_bytes.saturating_add(exp_bytes);
                                Exlr8PlacementTier::OptanePmem0
                            }
                        }
                    };
                    if n_jobs < self.decode_scratch.expert_slots.len()
                        && n_jobs < MAX_ROUTED_PER_TOKEN
                    {
                        jobs[n_jobs] = CpuExpertJob {
                            slot_idx: n_jobs,
                            expert_id: eid,
                            weight,
                            tier,
                        };
                        n_jobs += 1;
                    }
                }
                let tune = CpuMoeTune::from_runtime(&self.gpu_cfg.runtime);
                let (za_us, opt_us) = dispatch_cpu_moe_imc_zero_alloc(
                    CpuMoeBackendRef::Exlr8V4(loaded),
                    self.worker_pool.as_ref(),
                    &mut self.imc,
                    dax_dec,
                    tune,
                    il,
                    &self.decode_scratch.norm[..n_embd],
                    Some(&self.decode_scratch.x_rot_shared[..n_embd]),
                    &jobs[..n_jobs],
                    &mut self.decode_scratch.expert_slots,
                    &mut self.prefill_batch_slots,
                    &mut self.v4_meta_slots,
                    &mut self.unit_split_partials,
                    &mut self.decode_scratch.moe_out[..n_embd],
                    true,
                )?;
                self.telemetry.cpu_zone_a_us_total = self
                    .telemetry
                    .cpu_zone_a_us_total
                    .saturating_add(za_us);
                self.telemetry.cpu_optane_us_total = self
                    .telemetry
                    .cpu_optane_us_total
                    .saturating_add(opt_us);
            }
            for i in 0..n_embd {
                self.decode_scratch.hidden[i] += self.decode_scratch.moe_out[i];
            }
            cpu_moe_us = cpu_moe_us.saturating_add(t_mlp.elapsed().as_micros() as u64);
        }

        let t_head = Instant::now();
        rmsnorm_f32(
            &self.decode_scratch.hidden[..n_embd],
            &loaded.output_norm,
            self.cfg.rms_eps,
            &mut self.decode_scratch.norm[..n_embd],
        );
        store_last_hidden(
            &mut self.seq_last_hidden,
            seq_id,
            &self.decode_scratch.norm[..n_embd],
        );
        if compute_logits {
            let vst = loaded
                .rel
                .vocab_model
                .as_ref()
                .ok_or_else(|| "exlr8 v4 missing vocab model".to_string())?;
            let vt = loaded
                .rel
                .vocab_tensors
                .as_ref()
                .ok_or_else(|| "exlr8 v4 missing vocab tensors".to_string())?;
            eval_spec_matvec_into(
                vst,
                &vt.lm_head,
                &self.decode_scratch.norm[..n_embd],
                &mut self.decode_scratch.mat_x_rot,
                &mut self.decode_scratch.mat_z,
                &mut self.decode_scratch.mat_suh,
                &mut self.decode_scratch.mat_svh_or_scale,
                &mut self.decode_scratch.logits[..self.cfg.vocab_size],
            )?;
        }
        let head_us = t_head.elapsed().as_micros() as u64;
        st.seq_len = pos + 1;
        Ok((
            vram_hits,
            cpu_misses,
            optane_bytes,
            0,
            cpu_moe_us,
            attn_us,
            head_us,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk_gpu_batched(
        &mut self,
        seq: &SeqKvState,
        tokens: &[i32],
        positions: &[i32],
        row_offset: usize,
        allow_tensor_core: bool,
        logit_rows: &[usize],
        all_logits: &mut [Option<Vec<f32>>],
        mut verify_hiddens: Option<&mut [Option<Vec<f32>>]>,
    ) -> Result<Option<(u64, u64, u64, u64, u64, u64, u64)>, String> {
        let seq_id = seq.swa_ring_id;
        let backend_ref = match &self.backend {
            Glm53Backend::Exl3Safetensors(b) => CpuMoeBackendRef::Exl3(b),
            Glm53Backend::Exlr8V4(b) => CpuMoeBackendRef::Exlr8V4(b),
            Glm53Backend::GgufCpu { .. } => return Ok(None),
        };
        let Some(ref mut gpu) = self.gpu else {
            return Ok(None);
        };
        let GpuLiveState {
            ref kernels,
            ref prefill,
            ref prefill_batch,
            ref trunk,
            ref vcache,
            ref mut kv,
            ref mut ws,
            ref mut decode_graphs,
        } = *gpu;
        let (Some(ref trunk), Some(ref mut gpu_kv), Some(ref mut ws), Some(ref pfb)) =
            (trunk, kv, ws, prefill_batch)
        else {
            return Ok(None);
        };
        let vcache = vcache.as_ref();
        let stream = kernels.compute_stream();
        let d2h_stream = kernels.d2h_stream();
        let compact_q8 = gpu_kv.is_compact_q8();

        let n_embd = self.cfg.n_embd;
        let q_lora = self.cfg.q_lora_rank;
        let kv_lora = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let v_dim = self.cfg.v_head_dim;
        let qk_head_dim = qk_nope + rope_dim;
        let q_all_dim = self.cfg.n_head * qk_head_dim;
        let kv_raw_dim = kv_lora + rope_dim;
        let concat_dim = self.cfg.n_head * v_dim;
        let kq_scale = 1.0f32 / (qk_head_dim as f32).sqrt();
        let top_k = self.cfg.n_expert_used.min(MAX_ROUTED_PER_TOKEN);
        let idx_n_head = self.cfg.indexer_n_head;
        let idx_head_dim = self.cfg.indexer_head_dim;
        let idx_q_dim = idx_n_head.saturating_mul(idx_head_dim);

        let m_macro_max = pfb.m_macro_max.min(tokens.len());
        let m_attn_max = pfb.m_attn_max.min(m_macro_max);
        if m_macro_max < 2 || m_attn_max < 1 {
            return Ok(None);
        }

        let n_blks = seq.block_table.len();
        if n_blks.saturating_mul(4) > ws.block_table_i32.bytes() {
            return Err(format!(
                "prefill block_table len {} exceeds workspace capacity {}",
                n_blks,
                ws.block_table_i32.bytes() / 4
            ));
        }
        if n_blks > 0 {
            {
                let bt_pin = pinned_as_i32_mut(&mut ws.block_table_pinned, n_blks)?;
                for (dst, &pb) in bt_pin.iter_mut().zip(seq.block_table.iter()) {
                    *dst = pb as i32;
                }
            }
            ws.block_table_i32.upload_at_async(
                0,
                pinned_as_i32_slice(&ws.block_table_pinned, n_blks)?,
                stream,
            )?;
        }

        let d_x = &pfb.d_x;
        let d_norm = &pfb.d_norm;
        let d_qr_raw = &pfb.d_qr_raw;
        let d_qr = &pfb.d_qr;
        let d_q_all = &pfb.d_q_all;
        let d_kv_raw = &pfb.d_kv_raw;
        let d_concat = &pfb.d_concat;
        let d_attn_out = &pfb.d_attn_out;
        let d_g = &pfb.d_g;
        let d_u = &pfb.d_u;
        let d_mid = &pfb.d_mid;
        let d_moe_out = &pfb.d_moe_out;
        let d_cpu_moe = &pfb.d_cpu_moe;
        let d_router = &pfb.d_router;

        let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
        let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();

        let batched_or_matvec = |mat: &GpuMatrix,
                                 x_ptr: ti_cuda::ffi::CUdeviceptr,
                                 out_ptr: ti_cuda::ffi::CUdeviceptr,
                                 m: usize|
         -> Result<(), String> {
            if prefill.dense_matrix_batched_f32_mode(
                kernels,
                mat,
                x_ptr,
                out_ptr,
                m,
                allow_tensor_core,
            )? {
                return Ok(());
            }
            let k_dim = mat.in_features();
            let n_dim = mat.out_features();
            for ti in 0..m {
                mat.matvec_f32(
                    kernels,
                    x_ptr + (ti * k_dim * 4) as u64,
                    out_ptr + (ti * n_dim * 4) as u64,
                    x_rot_ptr,
                    z_tmp_ptr,
                )?;
            }
            Ok(())
        };

        let batched_or_matvec_add = |mat: &GpuMatrix,
                                     x_ptr: ti_cuda::ffi::CUdeviceptr,
                                     out_acc_ptr: ti_cuda::ffi::CUdeviceptr,
                                     tmp_ptr: ti_cuda::ffi::CUdeviceptr,
                                     m: usize|
         -> Result<(), String> {
            if prefill.dense_matrix_batched_add_f32_mode(
                kernels,
                mat,
                x_ptr,
                out_acc_ptr,
                tmp_ptr,
                m,
                allow_tensor_core,
            )? {
                return Ok(());
            }
            let k_dim = mat.in_features();
            let n_dim = mat.out_features();
            for ti in 0..m {
                mat.matvec_add_f32(
                    kernels,
                    x_ptr + (ti * k_dim * 4) as u64,
                    out_acc_ptr + (ti * n_dim * 4) as u64,
                    x_rot_ptr,
                    z_tmp_ptr,
                    tmp_ptr + (ti * n_dim * 4) as u64,
                )?;
            }
            Ok(())
        };

        let mut leading_dense_end = 0usize;
        for gl in &trunk.layers {
            if matches!(gl.mlp, GpuLayerMlp::Dense { .. }) {
                leading_dense_end += 1;
            } else {
                break;
            }
        }

        let mut vram_hits = 0u64;
        let mut cpu_misses = 0u64;
        let mut optane_bytes = 0u64;
        let mut obs_optane_bytes = 0u64;
        let mut t_dax_epoch = Instant::now();
        let mut gpu_moe_us = 0u64;
        let mut cpu_moe_us = 0u64;
        let mut attn_us = 0u64;
        let mut head_us = 0u64;
        let mut dax_dec = effective_dax_decision_for_temp(
            self.dax.decide_now(),
            self.telemetry.last_optane_temp_c,
        );

        let need_host = m_macro_max.saturating_mul(n_embd);
        if self.prefill_host_emb.len() < need_host {
            self.prefill_host_emb.resize(need_host, 0.0);
        }
        if self.prefill_host_norm.len() < need_host {
            self.prefill_host_norm.resize(need_host, 0.0);
        }
        if self.prefill_host_cpu_moe.len() < need_host {
            self.prefill_host_cpu_moe.resize(need_host, 0.0);
        }
        let need_topk = m_macro_max.saturating_mul(top_k.max(1));
        if self.prefill_topk_ids_host.len() < need_topk {
            self.prefill_topk_ids_host.resize(need_topk, 0);
        }
        if self.prefill_topk_wts_host.len() < need_topk {
            self.prefill_topk_wts_host.resize(need_topk, 0.0);
        }
        let host_emb = &mut self.prefill_host_emb[..need_host];
        let host_norm = &mut self.prefill_host_norm[..need_host];
        let host_cpu_moe = &mut self.prefill_host_cpu_moe[..need_host];
        let mut per_tok_sel: Vec<Vec<i32>> = vec![Vec::new(); m_macro_max];
        let mut idx_seq_lens_host: Vec<i32> = Vec::with_capacity(m_attn_max);

        let mut sub_start = 0usize;
        while sub_start < tokens.len() {
            let m = (tokens.len() - sub_start).min(m_macro_max);
            let sel_lim_chunk = self
                .cfg
                .indexer_top_k
                .min(ws.sel_kv_cap)
                .min(pfb.batch_sel_stride);
            let mut all_causal = true;
            for k in 0..m {
                let pos_i32 = positions[sub_start + k];
                if pos_i32 < 0 || (pos_i32 as usize + 1) > sel_lim_chunk {
                    all_causal = false;
                    break;
                }
            }
            let use_fast_causal_batch = compact_q8
                && !allow_tensor_core
                && all_causal
                && (m == 2 || m == 3)
                && m <= m_attn_max;

            if m.saturating_mul(n_embd).saturating_mul(4) <= ws.emb_pinned.bytes() {
                {
                    let emb_pin = pinned_as_f32_mut(&mut ws.emb_pinned, m * n_embd)?;
                    for ti in 0..m {
                        let tok_i32 = tokens[sub_start + ti];
                        let tok = usize::try_from(tok_i32)
                            .map_err(|_| format!("negative token id {tok_i32} in prefill"))?;
                        if tok >= self.cfg.vocab_size {
                            return Err(format!("token {tok} >= vocab_size {}", self.cfg.vocab_size));
                        }
                        lookup_backend_embedding_row_into(
                            backend_ref,
                            &self.cfg,
                            tok,
                            &mut self.decode_scratch.mat_svh_or_scale,
                            &mut emb_pin[ti * n_embd..(ti + 1) * n_embd],
                        )?;
                        per_tok_sel[ti].clear();
                    }
                }
                d_x.upload_at_async(
                    0,
                    pinned_as_f32_slice(&ws.emb_pinned, m * n_embd)?,
                    stream,
                )?;
            } else {
                for ti in 0..m {
                    let tok_i32 = tokens[sub_start + ti];
                    let tok = usize::try_from(tok_i32)
                        .map_err(|_| format!("negative token id {tok_i32} in prefill"))?;
                    if tok >= self.cfg.vocab_size {
                        return Err(format!("token {tok} >= vocab_size {}", self.cfg.vocab_size));
                    }
                    lookup_backend_embedding_row_into(
                        backend_ref,
                        &self.cfg,
                        tok,
                        &mut self.decode_scratch.mat_svh_or_scale,
                        &mut host_emb[ti * n_embd..(ti + 1) * n_embd],
                    )?;
                    per_tok_sel[ti].clear();
                }
                d_x.upload_at_async(0, &host_emb[..m * n_embd], stream)?;
            }

            if use_fast_causal_batch {
                {
                    let meta = pinned_as_i32_mut(&mut ws.step_meta_pinned, m * 3)?;
                    for k in 0..m {
                        let pos_i32 = positions[sub_start + k];
                        let pos_u = usize::try_from(pos_i32)
                            .map_err(|_| format!("negative position {pos_i32} in prefill"))?;
                        let phys_u = phys_token_slot(seq, pos_u)?;
                        meta[k] = pos_i32;
                        meta[m + k] = phys_u as i32;
                        meta[2 * m + k] = 0;
                    }
                }
                let meta_ro = pinned_as_i32_slice(&ws.step_meta_pinned, m * 3)?;
                pfb.d_batch_pos.upload_at_async(0, &meta_ro[0..m], stream)?;
                pfb.d_batch_phys
                    .upload_at_async(0, &meta_ro[m..2 * m], stream)?;
                pfb.d_batch_sel_len
                    .upload_at_async(0, &meta_ro[2 * m..3 * m], stream)?;

                let graphs_on = decode_graphs.enabled;
                let bg = if m == 2 {
                    &mut decode_graphs.m2
                } else {
                    &mut decode_graphs.m3
                };

                if leading_dense_end > 0 {
                    for il in 0..leading_dense_end {
                        let _ = self.promoe.begin_layer(il, dax_dec);
                    }
                    let t_dense = Instant::now();
                    if graphs_on {
                        if bg.dense_mega_causal.is_none() {
                            let g = stream.capture_graph(|_| {
                                for (il, gl) in trunk.layers[..leading_dense_end].iter().enumerate() {
                                    enqueue_batch_layer_causal(
                                        kernels,
                                        prefill,
                                        gl,
                                        gpu_kv,
                                        ws,
                                        pfb,
                                        &self.cfg,
                                        il,
                                        m,
                                        kq_scale,
                                    )?;
                                }
                                Ok(())
                            })?;
                            bg.dense_mega_causal = Some(g);
                        }
                        if let Some(ref g) = bg.dense_mega_causal {
                            g.launch(stream)?;
                        }
                    } else {
                        for (il, gl) in trunk.layers[..leading_dense_end].iter().enumerate() {
                            enqueue_batch_layer_causal(
                                kernels,
                                prefill,
                                gl,
                                gpu_kv,
                                ws,
                                pfb,
                                &self.cfg,
                                il,
                                m,
                                kq_scale,
                            )?;
                        }
                    }
                    attn_us = attn_us.saturating_add(t_dense.elapsed().as_micros() as u64);
                }

                for il in leading_dense_end..trunk.layers.len() {
                    if il > 0 && il % GLM53_DAX_LAYER_POLL_STRIDE == 0 {
                        dax_dec = refresh_mid_step_dax_and_pace(
                            &mut self.dax,
                            &mut self.telemetry,
                            &mut self.dax_halt_latched,
                            &mut obs_optane_bytes,
                            optane_bytes,
                            &mut t_dax_epoch,
                        )?;
                    }
                    let gl = &trunk.layers[il];
                    let _ = self.promoe.begin_layer(il, dax_dec);
                    let t_attn = Instant::now();
                    if graphs_on {
                        if bg.pre_moe_causal[il].is_none() {
                            let g = stream.capture_graph(|_| {
                                enqueue_batch_layer_causal(
                                    kernels,
                                    prefill,
                                    gl,
                                    gpu_kv,
                                    ws,
                                    pfb,
                                    &self.cfg,
                                    il,
                                    m,
                                    kq_scale,
                                )
                            })?;
                            bg.pre_moe_causal[il] = Some(g);
                        }
                        if let Some(ref g) = bg.pre_moe_causal[il] {
                            g.launch(stream)?;
                        }
                    } else {
                        enqueue_batch_layer_causal(
                            kernels,
                            prefill,
                            gl,
                            gpu_kv,
                            ws,
                            pfb,
                            &self.cfg,
                            il,
                            m,
                            kq_scale,
                        )?;
                    }
                    if matches!(gl.mlp, GpuLayerMlp::Dense { .. }) {
                        attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);
                        continue;
                    }

                    kernels.ev_router_ready().record(stream)?;
                    d2h_stream.wait_event(kernels.ev_router_ready())?;
                    d_norm.download_at_async(
                        0,
                        pinned_as_f32_mut(&mut ws.router_norm_pinned, m * n_embd)?,
                        d2h_stream,
                    )?;
                    pfb.d_topk_ids.download_at_async(
                        0,
                        pinned_as_i32_mut(&mut ws.router_ids_pinned, m * top_k)?,
                        d2h_stream,
                    )?;
                    pfb.d_topk_weights.download_at_async(
                        0,
                        pinned_as_f32_mut(&mut ws.router_wts_pinned, m * top_k)?,
                        d2h_stream,
                    )?;
                    kernels.ev_d2h_done().record(d2h_stream)?;

                    if graphs_on {
                        if bg.shexp[il].is_none() {
                            kernels.ev_d2h_done().synchronize()?;
                            let g = stream.capture_graph(|_| {
                                enqueue_batch_shexp(kernels, prefill, gl, ws, pfb, n_embd, m)
                            })?;
                            bg.shexp[il] = Some(g);
                        }
                        if let Some(ref g) = bg.shexp[il] {
                            g.launch(stream)?;
                        }
                    } else {
                        enqueue_batch_shexp(kernels, prefill, gl, ws, pfb, n_embd, m)?;
                    }
                    kernels.ev_d2h_done().synchronize()?;

                    let mut per_tok_topk: Vec<Vec<(usize, f32)>> = Vec::with_capacity(m);
                    {
                        let ids_pin = pinned_as_i32_slice(&ws.router_ids_pinned, m * top_k)?;
                        let wts_pin = pinned_as_f32_slice(&ws.router_wts_pinned, m * top_k)?;
                        for ti in 0..m {
                            let mut row = Vec::with_capacity(top_k);
                            for k_i in 0..top_k {
                                let eid = ids_pin[ti * top_k + k_i] as usize;
                                let wt = wts_pin[ti * top_k + k_i];
                                let p_idx = il * self.cfg.n_expert + eid;
                                if let Some(slot) = self.expert_profile_counts.get_mut(p_idx) {
                                    *slot = slot.saturating_add(1);
                                }
                                row.push((eid, wt));
                            }
                            per_tok_topk.push(row);
                        }
                    }
                    attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);

                    let t_g = Instant::now();
                    let grouped = group_routed_tokens_by_expert(&per_tok_topk);
                    let mut vcache_groups: Vec<(&BatchedExpertRouting, &GpuExpertWeights, usize)> =
                        Vec::new();
                    let mut cpu_groups: Vec<(&BatchedExpertRouting, Exlr8PlacementTier)> =
                        Vec::new();
                    self.prefill_vcache_ids_host.clear();
                    self.prefill_vcache_wts_host.clear();

                    for grp in &grouped {
                        let eid = grp.expert_id;
                        if let Some(ve) = vcache.and_then(|vc| vc.get(il, eid)) {
                            let v_off = self.prefill_vcache_ids_host.len();
                            for (&ti, &wt) in grp.token_indices.iter().zip(grp.weights.iter()) {
                                self.prefill_vcache_ids_host.push(ti as i32);
                                self.prefill_vcache_wts_host.push(wt);
                            }
                            let hits = grp.token_indices.len() as u64;
                            self.telemetry.vram_hits =
                                self.telemetry.vram_hits.saturating_add(hits);
                            vram_hits = vram_hits.saturating_add(hits);
                            vcache_groups.push((grp, ve, v_off));
                        } else {
                            let (tier, exp_bytes) =
                                classify_backend_expert_tier(backend_ref, il, eid);
                            let n_reads = match backend_ref {
                                CpuMoeBackendRef::Exlr8V4(_) => 1u64,
                                CpuMoeBackendRef::Exl3(_) => grp.token_indices.len() as u64,
                            };
                            let read_bytes = exp_bytes.saturating_mul(n_reads);
                            match tier {
                                Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                                    self.telemetry.zone_a_hits = self
                                        .telemetry
                                        .zone_a_hits
                                        .saturating_add(grp.token_indices.len() as u64);
                                    self.telemetry.zone_a_bytes_read = self
                                        .telemetry
                                        .zone_a_bytes_read
                                        .saturating_add(read_bytes);
                                }
                                Exlr8PlacementTier::OptanePool => {
                                    self.telemetry.optane_pool_hits = self
                                        .telemetry
                                        .optane_pool_hits
                                        .saturating_add(grp.token_indices.len() as u64);
                                    self.telemetry.optane_bytes_read = self
                                        .telemetry
                                        .optane_bytes_read
                                        .saturating_add(read_bytes);
                                    optane_bytes = optane_bytes.saturating_add(read_bytes);
                                }
                                Exlr8PlacementTier::OptanePmem0 => {
                                    self.telemetry.optane_pmem0_hits = self
                                        .telemetry
                                        .optane_pmem0_hits
                                        .saturating_add(grp.token_indices.len() as u64);
                                    self.telemetry.optane_bytes_read = self
                                        .telemetry
                                        .optane_bytes_read
                                        .saturating_add(read_bytes);
                                    optane_bytes = optane_bytes.saturating_add(read_bytes);
                                }
                            }
                            cpu_misses =
                                cpu_misses.saturating_add(grp.token_indices.len() as u64);
                            cpu_groups.push((grp, tier));
                        }
                    }

                    let v_total = self.prefill_vcache_ids_host.len();
                    if v_total > 0 {
                        pfb.d_vcache_ids.upload_at_async(
                            0,
                            &self.prefill_vcache_ids_host[..v_total],
                            stream,
                        )?;
                        pfb.d_vcache_weights.upload_at_async(
                            0,
                            &self.prefill_vcache_wts_host[..v_total],
                            stream,
                        )?;
                        for &(grp, ve, v_off) in &vcache_groups {
                            let e_inter = ve.gate.out_features();
                            let m_g = grp.token_indices.len();
                            let e_tile = (pfb.g_buf_elems / e_inter.max(1))
                                .min(pfb.m_attn_max)
                                .clamp(1, m_g);
                            let mut k0 = 0usize;
                            while k0 < m_g {
                                let km = (m_g - k0).min(e_tile);
                                let ids_ptr = pfb.d_vcache_ids.as_device_ptr()
                                    + ((v_off + k0) * 4) as u64;
                                let wts_ptr = pfb.d_vcache_weights.as_device_ptr()
                                    + ((v_off + k0) * 4) as u64;
                                kernels.launch_gather_rows_f32(
                                    d_norm.as_device_ptr(),
                                    ids_ptr,
                                    pfb.d_vcache_in.as_device_ptr(),
                                    km,
                                    n_embd,
                                )?;
                                batched_or_matvec(
                                    &ve.gate,
                                    pfb.d_vcache_in.as_device_ptr(),
                                    d_g.as_device_ptr(),
                                    km,
                                )?;
                                batched_or_matvec(
                                    &ve.up,
                                    pfb.d_vcache_in.as_device_ptr(),
                                    d_u.as_device_ptr(),
                                    km,
                                )?;
                                kernels.launch_swiglu_clamp_f32(
                                    d_g.as_device_ptr(),
                                    d_u.as_device_ptr(),
                                    d_mid.as_device_ptr(),
                                    km * e_inter,
                                    0.0,
                                )?;
                                batched_or_matvec(
                                    &ve.down,
                                    d_mid.as_device_ptr(),
                                    pfb.d_vcache_out.as_device_ptr(),
                                    km,
                                )?;
                                kernels.launch_scatter_weighted_add_f32(
                                    pfb.d_vcache_out.as_device_ptr(),
                                    ids_ptr,
                                    wts_ptr,
                                    d_moe_out.as_device_ptr(),
                                    km,
                                    n_embd,
                                )?;
                                k0 += km;
                            }
                        }
                    }
                    gpu_moe_us = gpu_moe_us.saturating_add(t_g.elapsed().as_micros() as u64);

                    if !cpu_groups.is_empty() {
                        let t_c = Instant::now();
                        {
                            let cpu_out_pin =
                                pinned_as_f32_mut(&mut ws.cpu_moe_pinned, m * n_embd)?;
                            cpu_out_pin.fill(0.0);
                        }
                        let tune = CpuMoeTune::from_runtime(&self.gpu_cfg.runtime);
                        let (za_us, opt_us) = dispatch_prefill_cpu_moe_parallel(
                            backend_ref,
                            self.worker_pool.as_ref(),
                            &mut self.imc,
                            dax_dec,
                            tune,
                            il,
                            m,
                            n_embd,
                            pinned_as_f32_slice(&ws.router_norm_pinned, m * n_embd)?,
                            &cpu_groups,
                            &mut self.decode_scratch.expert_slots,
                            &mut self.prefill_batch_slots,
                            &mut self.v4_meta_slots,
                            &mut self.unit_split_partials,
                            &mut self.prefill_host_xrot,
                            &mut self.prefill_worker_acc,
                            pinned_as_f32_mut(&mut ws.cpu_moe_pinned, m * n_embd)?,
                        )?;
                        self.telemetry.cpu_zone_a_us_total = self
                            .telemetry
                            .cpu_zone_a_us_total
                            .saturating_add(za_us);
                        self.telemetry.cpu_optane_us_total = self
                            .telemetry
                            .cpu_optane_us_total
                            .saturating_add(opt_us);
                        d_cpu_moe.upload_at_async(
                            0,
                            pinned_as_f32_slice(&ws.cpu_moe_pinned, m * n_embd)?,
                            stream,
                        )?;
                        kernels.launch_vec_add2_f32(
                            d_x.as_device_ptr(),
                            d_moe_out.as_device_ptr(),
                            d_cpu_moe.as_device_ptr(),
                            m * n_embd,
                        )?;
                        cpu_moe_us = cpu_moe_us.saturating_add(t_c.elapsed().as_micros() as u64);
                    } else {
                        kernels.launch_vec_add_f32(
                            d_x.as_device_ptr(),
                            d_moe_out.as_device_ptr(),
                            m * n_embd,
                        )?;
                    }
                }
            } else {
            for (il, gl) in trunk.layers.iter().enumerate() {
                if il > 0 && il % GLM53_DAX_LAYER_POLL_STRIDE == 0 {
                    dax_dec = refresh_mid_step_dax_and_pace(
                        &mut self.dax,
                        &mut self.telemetry,
                        &mut self.dax_halt_latched,
                        &mut obs_optane_bytes,
                        optane_bytes,
                        &mut t_dax_epoch,
                    )?;
                }
                let _ = self.promoe.begin_layer(il, dax_dec);
                let t_attn = Instant::now();
                let next_layer_shares_idx = trunk
                    .layers
                    .get(il + 1)
                    .is_some_and(|nl| nl.attn.indexer.is_none());
                kernels.launch_rmsnorm_batch_f32(
                    d_x.as_device_ptr(),
                    gl.input_layernorm.as_device_ptr(),
                    d_norm.as_device_ptr(),
                    m,
                    n_embd,
                    self.cfg.rms_eps,
                )?;

                let kv_q8_ptr = gpu_kv.kv_q8_base_dptr(il)?;
                let kv_sc_ptr = gpu_kv.kv_scales_base_dptr(il)?;
                let k_pe_cache_ptr = gpu_kv.k_pe_base_dptr(il)?;
                let kv_f32_opt = gpu_kv.kv_f32_base_dptr(il)?;
                let idx_k_base_opt = gpu_kv.idx_k_base_dptr(il)?;
                let idx_k_sc_opt = gpu_kv.idx_k_scales_base_dptr(il)?;

                let (pf_y_ptr, pf_y_cap) = kernels.scratch().device_range("prefill_y_f32")?;
                let max_hoist_by_pfy = pf_y_cap / concat_dim.saturating_mul(4).max(1);
                let m_hoist_max = pfb.m_hoist_max.min(max_hoist_by_pfy);
                let can_hoist_prefill_attn = compact_q8
                    && allow_tensor_core
                    && m > m_attn_max
                    && m_hoist_max >= m_attn_max
                    && !gl.attn.kv_b_proj.uses_recon_for_mla(kv_lora)
                    && m_hoist_max.saturating_mul(q_lora).saturating_mul(4) <= d_moe_out.bytes()
                    && m_hoist_max.saturating_mul(idx_head_dim).saturating_mul(4)
                        <= d_moe_out.bytes()
                    && m_attn_max
                        .saturating_mul(self.cfg.n_head)
                        .saturating_mul(kv_lora)
                        .saturating_mul(4)
                        <= d_moe_out.bytes().min(d_cpu_moe.bytes());

                if can_hoist_prefill_attn {
                    let sel_lim = self
                        .cfg
                        .indexer_top_k
                        .min(ws.sel_kv_cap)
                        .min(pfb.batch_sel_stride);
                    let sel_stride = pfb.batch_sel_stride;
                    let mut h_start = 0usize;
                    while h_start < m {
                        let hm = (m - h_start).min(m_hoist_max);
                        let pf_y_mla_bytes =
                            (hm.saturating_mul(concat_dim).saturating_mul(4).saturating_add(255))
                                & !255;
                        let pf_y_tail_cap = pf_y_cap.saturating_sub(pf_y_mla_bytes);
                        let need_hoist_sel_bytes =
                            hm.saturating_mul(sel_stride).saturating_mul(4);
                        let gpu_hoist_sel_active = gl.attn.indexer.is_some()
                            && idx_k_base_opt.is_some()
                            && !next_layer_shares_idx
                            && pf_y_tail_cap >= need_hoist_sel_bytes;
                        let hoist_sel_pos_dptr = pf_y_ptr + pf_y_mla_bytes as u64;
                        let d_norm_h = d_norm.as_device_ptr() + (h_start * n_embd * 4) as u64;
                        let d_x_h = d_x.as_device_ptr() + (h_start * n_embd * 4) as u64;
                        batched_or_matvec(
                            &gl.attn.q_a_proj,
                            d_norm_h,
                            d_moe_out.as_device_ptr(),
                            hm,
                        )?;
                        kernels.launch_rmsnorm_batch_f32(
                            d_moe_out.as_device_ptr(),
                            gl.attn.q_a_layernorm.as_device_ptr(),
                            d_qr.as_device_ptr(),
                            hm,
                            q_lora,
                            self.cfg.rms_eps,
                        )?;
                        batched_or_matvec(
                            &gl.attn.kv_a_proj_with_mqa,
                            d_norm_h,
                            d_kv_raw.as_device_ptr(),
                            hm,
                        )?;

                        self.prefill_batch_pos_host.clear();
                        self.prefill_batch_phys_host.clear();
                        for k in 0..hm {
                            let pos_i32 = positions[sub_start + h_start + k];
                            let pos = usize::try_from(pos_i32)
                                .map_err(|_| format!("negative position {pos_i32} in prefill"))?;
                            let phys_pos = phys_token_slot(seq, pos)?;
                            self.prefill_batch_pos_host.push(pos_i32);
                            self.prefill_batch_phys_host.push(phys_pos as i32);
                        }
                        pfb.d_batch_pos
                            .upload_at_async(0, &self.prefill_batch_pos_host[..hm], stream)?;
                        pfb.d_batch_phys
                            .upload_at_async(0, &self.prefill_batch_phys_host[..hm], stream)?;

                        kernels.launch_mla_prep_kv_store_q8_batch(
                            d_kv_raw.as_device_ptr(),
                            gl.attn.kv_a_layernorm.as_device_ptr(),
                            pfb.d_batch_pos.as_device_ptr(),
                            pfb.d_batch_phys.as_device_ptr(),
                            kv_q8_ptr,
                            kv_sc_ptr,
                            k_pe_cache_ptr,
                            hm,
                            kv_lora,
                            rope_dim,
                            self.cfg.rms_eps,
                            self.cfg.rope_freq_base,
                        )?;

                        if let (Some(ref ix), Some(idx_k_base)) = (&gl.attn.indexer, idx_k_base_opt)
                        {
                            let idx_sc_base = idx_k_sc_opt.ok_or_else(|| {
                                format!("compact Q8 indexer layer {il} missing idx_k_scales")
                            })?;
                            batched_or_matvec(
                                &ix.attn_k,
                                d_norm_h,
                                d_moe_out.as_device_ptr(),
                                hm,
                            )?;
                            kernels.launch_layernorm_batch_f32(
                                d_moe_out.as_device_ptr(),
                                ix.k_norm_weight.as_device_ptr(),
                                ix.k_norm_bias.as_device_ptr(),
                                pfb.d_idx_k.as_device_ptr(),
                                hm,
                                idx_head_dim,
                                self.cfg.ln_eps,
                            )?;
                            batched_or_matvec(
                                &ix.proj,
                                d_norm_h,
                                pfb.d_idx_wp.as_device_ptr(),
                                hm,
                            )?;
                            let ix_qb_pre =
                                prefill.reconstruct_matrix_for_gemm(kernels, &ix.attn_q_b)?;
                            let (recon_ptr_ix, recon_cap_ix) =
                                kernels.scratch().device_range("recon_w_f16")?;
                            let ix_qb_used_bytes = if !ix_qb_pre
                                || matches!(ix.attn_q_b, GpuMatrix::DenseF16 { .. })
                            {
                                0usize
                            } else {
                                let raw = ix
                                    .attn_q_b
                                    .in_features()
                                    .saturating_mul(ix.attn_q_b.out_features())
                                    .saturating_mul(2);
                                (raw.saturating_add(255)) & !255
                            };
                            let recon_sc_ptr = recon_ptr_ix + ix_qb_used_bytes as u64;
                            let recon_sc_cap = recon_cap_ix.saturating_sub(ix_qb_used_bytes);
                            let (idx_sc_dptr, max_score_elems, max_idx_rows) =
                                if ix_qb_pre && recon_sc_cap > pfb.d_idx_scores.bytes() {
                                    (recon_sc_ptr, recon_sc_cap / 4, m_attn_max)
                                } else {
                                    (
                                        pfb.d_idx_scores.as_device_ptr(),
                                        pfb.d_idx_scores.bytes() / 4,
                                        pfb.m_idx_score_max,
                                    )
                                };
                            let mut a_start = 0usize;
                            while a_start < hm {
                                let am = (hm - a_start).min(m_attn_max);
                                let d_qr_a =
                                    d_qr.as_device_ptr() + (a_start * q_lora * 4) as u64;
                                if !(ix_qb_pre
                                    && prefill.dense_matrix_gemm_f32_with_recon(
                                        kernels,
                                        &ix.attn_q_b,
                                        d_qr_a,
                                        pfb.d_idx_q.as_device_ptr(),
                                        am,
                                    )?)
                                {
                                    batched_or_matvec(
                                        &ix.attn_q_b,
                                        d_qr_a,
                                        pfb.d_idx_q.as_device_ptr(),
                                        am,
                                    )?;
                                }
                                kernels.launch_idx_rope_store_q8_batch(
                                    pfb.d_idx_q.as_device_ptr(),
                                    pfb.d_idx_k.as_device_ptr()
                                        + (a_start * idx_head_dim * 4) as u64,
                                    pfb.d_batch_pos.as_device_ptr() + (a_start * 4) as u64,
                                    pfb.d_batch_phys.as_device_ptr() + (a_start * 4) as u64,
                                    idx_k_base,
                                    idx_sc_base,
                                    am,
                                    idx_n_head,
                                    idx_head_dim,
                                    rope_dim,
                                    self.cfg.rope_freq_base,
                                )?;
                                let mut k = 0usize;
                                while k < am {
                                    let pos_k =
                                        self.prefill_batch_pos_host[a_start + k] as usize;
                                    let sl_k = pos_k + 1;
                                    if sl_k <= sel_lim {
                                        if !gpu_hoist_sel_active {
                                            per_tok_sel[h_start + a_start + k].clear();
                                        }
                                        k += 1;
                                        continue;
                                    }
                                    idx_seq_lens_host.clear();
                                    let mut k_end = k;
                                    let mut max_sl = 0usize;
                                    while k_end < am
                                        && idx_seq_lens_host.len() < max_idx_rows
                                    {
                                        let pj = self.prefill_batch_pos_host[a_start + k_end]
                                            as usize;
                                        let sl_j = pj + 1;
                                        if sl_j <= sel_lim {
                                            break;
                                        }
                                        let next_max = max_sl.max(sl_j);
                                        let next_cnt = idx_seq_lens_host.len() + 1;
                                        if next_cnt.saturating_mul(next_max) > max_score_elems
                                            && !idx_seq_lens_host.is_empty()
                                        {
                                            break;
                                        }
                                        max_sl = next_max;
                                        idx_seq_lens_host.push(sl_j as i32);
                                        k_end += 1;
                                    }
                                    let cnt = idx_seq_lens_host.len();
                                    pfb.d_idx_seq_lens
                                        .upload_at_async(0, &idx_seq_lens_host[..cnt], stream)?;
                                    let iq_win = pfb.d_idx_q.as_device_ptr()
                                        + (k * idx_q_dim * 4) as u64;
                                    let wp_win = pfb.d_idx_wp.as_device_ptr()
                                        + ((a_start + k) * idx_n_head * 4) as u64;
                                    if !(allow_tensor_core
                                        && kernels.try_indexer_score_q8_paged_batch_tc(
                                            iq_win,
                                            idx_k_base,
                                            idx_sc_base,
                                            wp_win,
                                            ws.block_table_i32.as_device_ptr(),
                                            pfb.d_idx_seq_lens.as_device_ptr(),
                                            idx_sc_dptr,
                                            cnt,
                                            max_sl,
                                            idx_n_head,
                                            idx_head_dim,
                                            d_cpu_moe.as_device_ptr(),
                                            d_cpu_moe.bytes(),
                                            d_moe_out.as_device_ptr(),
                                            d_moe_out.bytes(),
                                        )?)
                                    {
                                        kernels.launch_indexer_score_q8_paged_batch(
                                            iq_win,
                                            idx_k_base,
                                            idx_sc_base,
                                            wp_win,
                                            ws.block_table_i32.as_device_ptr(),
                                            pfb.d_idx_seq_lens.as_device_ptr(),
                                            idx_sc_dptr,
                                            cnt,
                                            max_sl,
                                            idx_n_head,
                                            idx_head_dim,
                                        )?;
                                    }
                                    if gpu_hoist_sel_active {
                                        let dst_sel_dptr = hoist_sel_pos_dptr
                                            + ((a_start + k)
                                                .saturating_mul(sel_stride)
                                                .saturating_mul(4))
                                                as u64;
                                        kernels.launch_idx_topk_radix_i32(
                                            idx_sc_dptr,
                                            pfb.d_idx_seq_lens.as_device_ptr(),
                                            ws.block_table_i32.as_device_ptr(),
                                            dst_sel_dptr,
                                            cnt,
                                            max_sl,
                                            sel_lim,
                                            sel_stride,
                                        )?;
                                    } else {
                                        kernels.launch_idx_topk_radix_i32(
                                            idx_sc_dptr,
                                            pfb.d_idx_seq_lens.as_device_ptr(),
                                            ws.block_table_i32.as_device_ptr(),
                                            pfb.d_batch_sel_pos.as_device_ptr(),
                                            cnt,
                                            max_sl,
                                            sel_lim,
                                            sel_stride,
                                        )?;
                                        let need_sel = cnt.saturating_mul(sel_stride);
                                        if self.prefill_idx_topk_flat.len() < need_sel {
                                            self.prefill_idx_topk_flat.resize(need_sel, 0);
                                        }
                                        pfb.d_batch_sel_pos.download_at_async(
                                            0,
                                            &mut self.prefill_idx_topk_flat[..need_sel],
                                            stream,
                                        )?;
                                        stream.synchronize()?;
                                        for r in 0..cnt {
                                            let sl_r = idx_seq_lens_host[r].max(0) as usize;
                                            let take = sl_r.min(sel_lim);
                                            let dst = &mut per_tok_sel[h_start + a_start + k + r];
                                            dst.clear();
                                            dst.extend_from_slice(
                                                &self.prefill_idx_topk_flat
                                                    [r * sel_stride..r * sel_stride + take],
                                            );
                                        }
                                    }
                                    k = k_end;
                                }
                                a_start += am;
                            }
                        }

                        let qb_pre =
                            prefill.reconstruct_matrix_for_gemm(kernels, &gl.attn.q_b_proj)?;
                        let q_abs_ptr = d_moe_out.as_device_ptr();
                        let out_lat_ptr = d_cpu_moe.as_device_ptr();
                        let (recon_ptr, recon_cap) =
                            kernels.scratch().device_range("recon_w_f16")?;
                        let (x_f16_ptr, x_f16_cap) =
                            kernels.scratch().device_range("prefill_x_f16")?;
                        let qb_used_bytes =
                            if !qb_pre || matches!(gl.attn.q_b_proj, GpuMatrix::DenseF16 { .. }) {
                                0usize
                            } else {
                                let raw = gl
                                    .attn
                                    .q_b_proj
                                    .in_features()
                                    .saturating_mul(gl.attn.q_b_proj.out_features())
                                    .saturating_mul(2);
                                (raw.saturating_add(255)) & !255
                            };
                        let mla_tc_kv_ptr = recon_ptr + qb_used_bytes as u64;
                        let mla_tc_kv_cap = recon_cap.saturating_sub(qb_used_bytes);
                        let mut a_start = 0usize;
                        while a_start < hm {
                            let am = (hm - a_start).min(m_attn_max);
                            let d_qr_a = d_qr.as_device_ptr() + (a_start * q_lora * 4) as u64;
                            let pos_a = pfb.d_batch_pos.as_device_ptr() + (a_start * 4) as u64;
                            if !(qb_pre
                                && prefill.dense_matrix_gemm_f32_with_recon(
                                    kernels,
                                    &gl.attn.q_b_proj,
                                    d_qr_a,
                                    d_q_all.as_device_ptr(),
                                    am,
                                )?)
                            {
                                batched_or_matvec(
                                    &gl.attn.q_b_proj,
                                    d_qr_a,
                                    d_q_all.as_device_ptr(),
                                    am,
                                )?;
                            }
                            if rope_dim > 0 {
                                kernels.launch_mla_extract_rope_q_pe_batch(
                                    d_q_all.as_device_ptr(),
                                    pos_a,
                                    pfb.d_q_pe.as_device_ptr(),
                                    am,
                                    self.cfg.n_head,
                                    qk_nope,
                                    rope_dim,
                                    self.cfg.rope_freq_base,
                                )?;
                            }
                            self.prefill_batch_sel_len_host.clear();
                            let mut any_indexed = false;
                            for k in 0..am {
                                let sl = if gpu_hoist_sel_active {
                                    let pos_k = self.prefill_batch_pos_host[a_start + k].max(0)
                                        as usize;
                                    if pos_k + 1 <= sel_lim {
                                        0usize
                                    } else {
                                        sel_lim.min(sel_stride)
                                    }
                                } else {
                                    let ti = h_start + a_start + k;
                                    per_tok_sel[ti].len().min(sel_stride)
                                };
                                if sl > 0 {
                                    any_indexed = true;
                                }
                                self.prefill_batch_sel_len_host.push(sl as i32);
                            }
                            pfb.d_batch_sel_len.upload_at_async(
                                0,
                                &self.prefill_batch_sel_len_host[..am],
                                stream,
                            )?;
                            let batch_sel_pos_dptr = if gpu_hoist_sel_active {
                                hoist_sel_pos_dptr
                                    + (a_start.saturating_mul(sel_stride).saturating_mul(4)) as u64
                            } else {
                                if any_indexed {
                                    let need_sp = am.saturating_mul(sel_stride);
                                    if self.prefill_batch_sel_pos_host.len() < need_sp {
                                        self.prefill_batch_sel_pos_host.resize(need_sp, 0);
                                    }
                                    for k in 0..am {
                                        let ti = h_start + a_start + k;
                                        let sl = self.prefill_batch_sel_len_host[k] as usize;
                                        if sl > 0 {
                                            let row = &mut self.prefill_batch_sel_pos_host
                                                [k * sel_stride..k * sel_stride + sl];
                                            row.copy_from_slice(&per_tok_sel[ti][..sl]);
                                        }
                                    }
                                    pfb.d_batch_sel_pos.upload_at_async(
                                        0,
                                        &self.prefill_batch_sel_pos_host[..need_sp],
                                        stream,
                                    )?;
                                }
                                pfb.d_batch_sel_pos.as_device_ptr()
                            };
                            let all_indexed = any_indexed
                                && self.prefill_batch_sel_len_host[..am]
                                    .iter()
                                    .all(|&s| s > 0);
                            let tc_mla_eligible = allow_tensor_core && (!any_indexed || all_indexed);
                            let max_kv_len = if !any_indexed {
                                self.prefill_batch_pos_host[a_start..a_start + am]
                                    .iter()
                                    .map(|&p| (p.max(0) as usize).saturating_add(1))
                                    .max()
                                    .unwrap_or(0)
                            } else {
                                self.prefill_batch_sel_len_host[..am]
                                    .iter()
                                    .map(|&s| s.max(0) as usize)
                                    .max()
                                    .unwrap_or(0)
                            };
                            let concat_dst = pf_y_ptr + (a_start * concat_dim * 4) as u64;
                            match &gl.attn.kv_b_proj {
                                GpuKvBProj::Unified(u_mat) => {
                                    let head_stride = qk_nope + v_dim;
                                    if !u_mat.mla_absorb_q_batch(
                                        kernels,
                                        d_q_all.as_device_ptr(),
                                        q_abs_ptr,
                                        am,
                                        self.cfg.n_head,
                                        qk_nope,
                                        rope_dim,
                                        head_stride,
                                        kv_lora,
                                        recon_ptr,
                                        recon_cap,
                                    )? {
                                        return Err(
                                            "hoisted prefill MLA Q8_0 requires linear Unified kv_b_proj"
                                                .to_string(),
                                        );
                                    }
                                    if !(tc_mla_eligible
                                        && kernels.try_mla_prefill_batch_tc(
                                            q_abs_ptr,
                                            pfb.d_q_pe.as_device_ptr(),
                                            kv_q8_ptr,
                                            kv_sc_ptr,
                                            k_pe_cache_ptr,
                                            ws.block_table_i32.as_device_ptr(),
                                            pos_a,
                                            batch_sel_pos_dptr,
                                            pfb.d_batch_sel_len.as_device_ptr(),
                                            sel_stride,
                                            out_lat_ptr,
                                            am,
                                            self.cfg.n_head,
                                            kv_lora,
                                            rope_dim,
                                            kq_scale,
                                            any_indexed,
                                            max_kv_len,
                                            x_f16_ptr,
                                            x_f16_cap,
                                            mla_tc_kv_ptr,
                                            mla_tc_kv_cap,
                                        )?)
                                    {
                                        kernels.launch_mla_prefill_batch_f32(
                                            q_abs_ptr,
                                            pfb.d_q_pe.as_device_ptr(),
                                            kv_q8_ptr,
                                            kv_sc_ptr,
                                            k_pe_cache_ptr,
                                            ws.block_table_i32.as_device_ptr(),
                                            pos_a,
                                            batch_sel_pos_dptr,
                                            pfb.d_batch_sel_len.as_device_ptr(),
                                            sel_stride,
                                            out_lat_ptr,
                                            am,
                                            self.cfg.n_head,
                                            kv_lora,
                                            rope_dim,
                                            kq_scale,
                                        )?;
                                    }
                                    if !u_mat.mla_project_v_batch(
                                        kernels,
                                        out_lat_ptr,
                                        concat_dst,
                                        am,
                                        self.cfg.n_head,
                                        v_dim,
                                        head_stride,
                                        qk_nope,
                                        kv_lora,
                                        recon_ptr,
                                        recon_cap,
                                    )? {
                                        return Err(
                                            "hoisted prefill MLA Q8_0 requires linear Unified kv_b_proj"
                                                .to_string(),
                                        );
                                    }
                                }
                                GpuKvBProj::Split { k_b, v_b } => {
                                    if !k_b.mla_absorb_q_batch(
                                        kernels,
                                        d_q_all.as_device_ptr(),
                                        q_abs_ptr,
                                        am,
                                        self.cfg.n_head,
                                        qk_nope,
                                        rope_dim,
                                        qk_nope,
                                        kv_lora,
                                        recon_ptr,
                                        recon_cap,
                                    )? {
                                        return Err(
                                            "hoisted prefill MLA Q8_0 requires linear k_b_proj"
                                                .to_string(),
                                        );
                                    }
                                    if !(tc_mla_eligible
                                        && kernels.try_mla_prefill_batch_tc(
                                            q_abs_ptr,
                                            pfb.d_q_pe.as_device_ptr(),
                                            kv_q8_ptr,
                                            kv_sc_ptr,
                                            k_pe_cache_ptr,
                                            ws.block_table_i32.as_device_ptr(),
                                            pos_a,
                                            batch_sel_pos_dptr,
                                            pfb.d_batch_sel_len.as_device_ptr(),
                                            sel_stride,
                                            out_lat_ptr,
                                            am,
                                            self.cfg.n_head,
                                            kv_lora,
                                            rope_dim,
                                            kq_scale,
                                            any_indexed,
                                            max_kv_len,
                                            x_f16_ptr,
                                            x_f16_cap,
                                            mla_tc_kv_ptr,
                                            mla_tc_kv_cap,
                                        )?)
                                    {
                                        kernels.launch_mla_prefill_batch_f32(
                                            q_abs_ptr,
                                            pfb.d_q_pe.as_device_ptr(),
                                            kv_q8_ptr,
                                            kv_sc_ptr,
                                            k_pe_cache_ptr,
                                            ws.block_table_i32.as_device_ptr(),
                                            pos_a,
                                            batch_sel_pos_dptr,
                                            pfb.d_batch_sel_len.as_device_ptr(),
                                            sel_stride,
                                            out_lat_ptr,
                                            am,
                                            self.cfg.n_head,
                                            kv_lora,
                                            rope_dim,
                                            kq_scale,
                                        )?;
                                    }
                                    if !v_b.mla_project_v_batch(
                                        kernels,
                                        out_lat_ptr,
                                        concat_dst,
                                        am,
                                        self.cfg.n_head,
                                        v_dim,
                                        v_dim,
                                        0,
                                        kv_lora,
                                        recon_ptr,
                                        recon_cap,
                                    )? {
                                        return Err(
                                            "hoisted prefill MLA Q8_0 requires linear v_b_proj"
                                                .to_string(),
                                        );
                                    }
                                }
                            }
                            a_start += am;
                        }

                        batched_or_matvec_add(
                            &gl.attn.o_proj,
                            pf_y_ptr,
                            d_x_h,
                            d_moe_out.as_device_ptr(),
                            hm,
                        )?;
                        h_start += hm;
                    }
                } else {
                let mut a_start = 0usize;
                while a_start < m {
                    let am = (m - a_start).min(m_attn_max);
                    let d_norm_a = d_norm.as_device_ptr() + (a_start * n_embd * 4) as u64;
                    let d_x_a = d_x.as_device_ptr() + (a_start * n_embd * 4) as u64;

                    batched_or_matvec(
                        &gl.attn.q_a_proj,
                        d_norm_a,
                        d_qr_raw.as_device_ptr(),
                        am,
                    )?;
                    kernels.launch_rmsnorm_batch_f32(
                        d_qr_raw.as_device_ptr(),
                        gl.attn.q_a_layernorm.as_device_ptr(),
                        d_qr.as_device_ptr(),
                        am,
                        q_lora,
                        self.cfg.rms_eps,
                    )?;
                    batched_or_matvec(
                        &gl.attn.q_b_proj,
                        d_qr.as_device_ptr(),
                        d_q_all.as_device_ptr(),
                        am,
                    )?;
                    batched_or_matvec(
                        &gl.attn.kv_a_proj_with_mqa,
                        d_norm_a,
                        d_kv_raw.as_device_ptr(),
                        am,
                    )?;

                    let sel_lim = self.cfg.indexer_top_k.min(ws.sel_kv_cap).min(pfb.batch_sel_stride);
                    self.prefill_batch_pos_host.clear();
                    self.prefill_batch_phys_host.clear();
                    for k in 0..am {
                        let pos_i32 = positions[sub_start + a_start + k];
                        let pos = usize::try_from(pos_i32)
                            .map_err(|_| format!("negative position {pos_i32} in prefill"))?;
                        let phys_pos = phys_token_slot(seq, pos)?;
                        self.prefill_batch_pos_host.push(pos_i32);
                        self.prefill_batch_phys_host.push(phys_pos as i32);
                    }
                    pfb.d_batch_pos
                        .upload_at_async(0, &self.prefill_batch_pos_host[..am], stream)?;
                    pfb.d_batch_phys
                        .upload_at_async(0, &self.prefill_batch_phys_host[..am], stream)?;

                    if let (Some(ref ix), Some(idx_k_base)) = (&gl.attn.indexer, idx_k_base_opt) {
                        batched_or_matvec(
                            &ix.attn_q_b,
                            d_qr.as_device_ptr(),
                            pfb.d_idx_q.as_device_ptr(),
                            am,
                        )?;
                        batched_or_matvec(
                            &ix.attn_k,
                            d_norm_a,
                            pfb.d_idx_k_raw.as_device_ptr(),
                            am,
                        )?;
                        kernels.launch_layernorm_batch_f32(
                            pfb.d_idx_k_raw.as_device_ptr(),
                            ix.k_norm_weight.as_device_ptr(),
                            ix.k_norm_bias.as_device_ptr(),
                            pfb.d_idx_k.as_device_ptr(),
                            am,
                            idx_head_dim,
                            self.cfg.ln_eps,
                        )?;
                        batched_or_matvec(
                            &ix.proj,
                            d_norm_a,
                            pfb.d_idx_wp.as_device_ptr(),
                            am,
                        )?;
                        if compact_q8 {
                            let idx_sc_base = idx_k_sc_opt.ok_or_else(|| {
                                format!("compact Q8 indexer layer {il} missing idx_k_scales")
                            })?;
                            kernels.launch_idx_rope_store_q8_batch(
                                pfb.d_idx_q.as_device_ptr(),
                                pfb.d_idx_k.as_device_ptr(),
                                pfb.d_batch_pos.as_device_ptr(),
                                pfb.d_batch_phys.as_device_ptr(),
                                idx_k_base,
                                idx_sc_base,
                                am,
                                idx_n_head,
                                idx_head_dim,
                                rope_dim,
                                self.cfg.rope_freq_base,
                            )?;
                        } else {
                            for k in 0..am {
                                let pos = self.prefill_batch_pos_host[k] as usize;
                                let phys_pos = self.prefill_batch_phys_host[k] as usize;
                                let iq_k =
                                    pfb.d_idx_q.as_device_ptr() + (k * idx_q_dim * 4) as u64;
                                let ik_k =
                                    pfb.d_idx_k.as_device_ptr() + (k * idx_head_dim * 4) as u64;
                                if rope_dim > 0 {
                                    kernels.launch_mla_rope_interleaved_f32(
                                        iq_k,
                                        idx_n_head,
                                        idx_head_dim,
                                        rope_dim,
                                        pos,
                                        self.cfg.rope_freq_base,
                                    )?;
                                    kernels.launch_mla_rope_interleaved_f32(
                                        ik_k,
                                        1,
                                        idx_head_dim,
                                        rope_dim,
                                        pos,
                                        self.cfg.rope_freq_base,
                                    )?;
                                }
                                if let Some(layer_kv) = gpu_kv.layer(il) {
                                    if let Some(ref idx_k_buf) = layer_kv.idx_k {
                                        idx_k_buf.copy_from_dev_async(
                                            phys_pos * idx_head_dim * 4,
                                            ik_k,
                                            idx_head_dim * 4,
                                            stream,
                                        )?;
                                    }
                                }
                            }
                        }

                        let sel_stride_nh = pfb.batch_sel_stride;
                        let max_score_elems = pfb.d_idx_scores.bytes() / 4;
                        let mut k = 0usize;
                        while k < am {
                            let pos_k = self.prefill_batch_pos_host[k] as usize;
                            let sl_k = pos_k + 1;
                            if sl_k <= sel_lim {
                                if !compact_q8 || next_layer_shares_idx {
                                    per_tok_sel[a_start + k].clear();
                                }
                                k += 1;
                                continue;
                            }
                            idx_seq_lens_host.clear();
                            let mut k_end = k;
                            let mut max_sl = 0usize;
                            while k_end < am && idx_seq_lens_host.len() < pfb.m_idx_score_max {
                                let pj = self.prefill_batch_pos_host[k_end] as usize;
                                let sl_j = pj + 1;
                                if sl_j <= sel_lim {
                                    break;
                                }
                                let next_max = max_sl.max(sl_j);
                                let next_cnt = idx_seq_lens_host.len() + 1;
                                if next_cnt.saturating_mul(next_max) > max_score_elems
                                    && !idx_seq_lens_host.is_empty()
                                {
                                    break;
                                }
                                max_sl = next_max;
                                idx_seq_lens_host.push(sl_j as i32);
                                k_end += 1;
                            }
                            let cnt = idx_seq_lens_host.len();
                            pfb.d_idx_seq_lens
                                .upload_at_async(0, &idx_seq_lens_host[..cnt], stream)?;
                            let iq_win =
                                pfb.d_idx_q.as_device_ptr() + (k * idx_q_dim * 4) as u64;
                            let wp_win =
                                pfb.d_idx_wp.as_device_ptr() + (k * idx_n_head * 4) as u64;
                            if compact_q8 {
                                let idx_sc_base = idx_k_sc_opt.ok_or_else(|| {
                                    format!("compact Q8 indexer layer {il} missing idx_k_scales")
                                })?;
                                if !(allow_tensor_core
                                    && kernels.try_indexer_score_q8_paged_batch_tc(
                                        iq_win,
                                        idx_k_base,
                                        idx_sc_base,
                                        wp_win,
                                        ws.block_table_i32.as_device_ptr(),
                                        pfb.d_idx_seq_lens.as_device_ptr(),
                                        pfb.d_idx_scores.as_device_ptr(),
                                        cnt,
                                        max_sl,
                                        idx_n_head,
                                        idx_head_dim,
                                        d_cpu_moe.as_device_ptr(),
                                        d_cpu_moe.bytes(),
                                        d_moe_out.as_device_ptr(),
                                        d_moe_out.bytes(),
                                    )?)
                                {
                                    kernels.launch_indexer_score_q8_paged_batch(
                                        iq_win,
                                        idx_k_base,
                                        idx_sc_base,
                                        wp_win,
                                        ws.block_table_i32.as_device_ptr(),
                                        pfb.d_idx_seq_lens.as_device_ptr(),
                                        pfb.d_idx_scores.as_device_ptr(),
                                        cnt,
                                        max_sl,
                                        idx_n_head,
                                        idx_head_dim,
                                    )?;
                                }
                                let dst_pfb_off =
                                    k.saturating_mul(sel_stride_nh).saturating_mul(4);
                                kernels.launch_idx_topk_radix_i32(
                                    pfb.d_idx_scores.as_device_ptr(),
                                    pfb.d_idx_seq_lens.as_device_ptr(),
                                    ws.block_table_i32.as_device_ptr(),
                                    pfb.d_batch_sel_pos.as_device_ptr() + dst_pfb_off as u64,
                                    cnt,
                                    max_sl,
                                    sel_lim,
                                    sel_stride_nh,
                                )?;
                                if next_layer_shares_idx {
                                    let need_sel = cnt.saturating_mul(sel_stride_nh);
                                    if self.prefill_idx_topk_flat.len() < need_sel {
                                        self.prefill_idx_topk_flat.resize(need_sel, 0);
                                    }
                                    pfb.d_batch_sel_pos.download_at_async(
                                        dst_pfb_off,
                                        &mut self.prefill_idx_topk_flat[..need_sel],
                                        stream,
                                    )?;
                                    stream.synchronize()?;
                                    for r in 0..cnt {
                                        let sl_r = idx_seq_lens_host[r].max(0) as usize;
                                        let take = sl_r.min(sel_lim);
                                        let dst = &mut per_tok_sel[a_start + k + r];
                                        dst.clear();
                                        dst.extend_from_slice(
                                            &self.prefill_idx_topk_flat
                                                [r * sel_stride_nh..r * sel_stride_nh + take],
                                        );
                                    }
                                }
                            } else {
                                kernels.launch_indexer_score_f32_paged_batch(
                                    iq_win,
                                    idx_k_base,
                                    wp_win,
                                    ws.block_table_i32.as_device_ptr(),
                                    pfb.d_idx_seq_lens.as_device_ptr(),
                                    pfb.d_idx_scores.as_device_ptr(),
                                    cnt,
                                    max_sl,
                                    idx_n_head,
                                    idx_head_dim,
                                )?;
                                let need_sc = cnt.saturating_mul(max_sl);
                                if self.prefill_idx_scores_host.len() < need_sc {
                                    self.prefill_idx_scores_host.resize(need_sc, 0.0);
                                }
                                pfb.d_idx_scores.download_at_async(
                                    0,
                                    &mut self.prefill_idx_scores_host[..need_sc],
                                    stream,
                                )?;
                                stream.synchronize()?;
                                select_indexer_topk_rows_into(
                                    &self.prefill_idx_scores_host[..need_sc],
                                    &idx_seq_lens_host[..cnt],
                                    max_sl,
                                    sel_lim,
                                    &seq.block_table,
                                    self.worker_pool.as_ref(),
                                    &mut self.prefill_idx_worker_pairs,
                                    &mut self.idx_scored_pairs,
                                    &mut self.prefill_idx_topk_flat,
                                    &mut per_tok_sel[a_start + k..a_start + k + cnt],
                                )?;
                            }
                            k = k_end;
                        }
                    }

                    if compact_q8 {
                        kernels.launch_mla_prep_kv_store_q8_batch(
                            d_kv_raw.as_device_ptr(),
                            gl.attn.kv_a_layernorm.as_device_ptr(),
                            pfb.d_batch_pos.as_device_ptr(),
                            pfb.d_batch_phys.as_device_ptr(),
                            kv_q8_ptr,
                            kv_sc_ptr,
                            k_pe_cache_ptr,
                            am,
                            kv_lora,
                            rope_dim,
                            self.cfg.rms_eps,
                            self.cfg.rope_freq_base,
                        )?;
                        if rope_dim > 0 {
                            kernels.launch_mla_extract_rope_q_pe_batch(
                                d_q_all.as_device_ptr(),
                                pfb.d_batch_pos.as_device_ptr(),
                                pfb.d_q_pe.as_device_ptr(),
                                am,
                                self.cfg.n_head,
                                qk_nope,
                                rope_dim,
                                self.cfg.rope_freq_base,
                            )?;
                        }
                        let sel_stride = pfb.batch_sel_stride;
                        let gpu_sel_ready_in_pfb =
                            gl.attn.indexer.is_some() && idx_k_base_opt.is_some();
                        self.prefill_batch_sel_len_host.clear();
                        let mut any_indexed = false;
                        for k in 0..am {
                            let sl = if gpu_sel_ready_in_pfb {
                                let pos_k = self.prefill_batch_pos_host[k].max(0) as usize;
                                if pos_k + 1 <= sel_lim {
                                    0usize
                                } else {
                                    sel_lim.min(sel_stride)
                                }
                            } else {
                                let ti = a_start + k;
                                per_tok_sel[ti].len().min(sel_stride)
                            };
                            if sl > 0 {
                                any_indexed = true;
                            }
                            self.prefill_batch_sel_len_host.push(sl as i32);
                        }
                        pfb.d_batch_sel_len.upload_at_async(
                            0,
                            &self.prefill_batch_sel_len_host[..am],
                            stream,
                        )?;
                        if any_indexed && !gpu_sel_ready_in_pfb {
                            let need_sp = am.saturating_mul(sel_stride);
                            if self.prefill_batch_sel_pos_host.len() < need_sp {
                                self.prefill_batch_sel_pos_host.resize(need_sp, 0);
                            }
                            for k in 0..am {
                                let ti = a_start + k;
                                let sl = self.prefill_batch_sel_len_host[k] as usize;
                                if sl > 0 {
                                    let row = &mut self.prefill_batch_sel_pos_host
                                        [k * sel_stride..k * sel_stride + sl];
                                    row.copy_from_slice(&per_tok_sel[ti][..sl]);
                                }
                            }
                            pfb.d_batch_sel_pos.upload_at_async(
                                0,
                                &self.prefill_batch_sel_pos_host[..need_sp],
                                stream,
                            )?;
                        }
                        let q_abs_ptr = d_moe_out.as_device_ptr();
                        let out_lat_ptr = d_cpu_moe.as_device_ptr();
                        let (recon_ptr, recon_cap) =
                            kernels.scratch().device_range("recon_w_f16")?;
                        let (x_f16_ptr, x_f16_cap) =
                            kernels.scratch().device_range("prefill_x_f16")?;
                        let all_indexed = any_indexed
                            && self.prefill_batch_sel_len_host[..am]
                                .iter()
                                .all(|&s| s > 0);
                        let tc_mla_eligible = allow_tensor_core && (!any_indexed || all_indexed);
                        let max_kv_len = if !any_indexed {
                            self.prefill_batch_pos_host[..am]
                                .iter()
                                .map(|&p| (p.max(0) as usize).saturating_add(1))
                                .max()
                                .unwrap_or(0)
                        } else {
                            self.prefill_batch_sel_len_host[..am]
                                .iter()
                                .map(|&s| s.max(0) as usize)
                                .max()
                                .unwrap_or(0)
                        };
                        match &gl.attn.kv_b_proj {
                            GpuKvBProj::Unified(u_mat) => {
                                let head_stride = qk_nope + v_dim;
                                if !u_mat.mla_absorb_q_batch(
                                    kernels,
                                    d_q_all.as_device_ptr(),
                                    q_abs_ptr,
                                    am,
                                    self.cfg.n_head,
                                    qk_nope,
                                    rope_dim,
                                    head_stride,
                                    kv_lora,
                                    recon_ptr,
                                    recon_cap,
                                )? {
                                    return Err(
                                        "batched MLA Q8_0 requires linear Unified kv_b_proj"
                                            .to_string(),
                                    );
                                }
                                if !(tc_mla_eligible
                                    && kernels.try_mla_prefill_batch_tc(
                                        q_abs_ptr,
                                        pfb.d_q_pe.as_device_ptr(),
                                        kv_q8_ptr,
                                        kv_sc_ptr,
                                        k_pe_cache_ptr,
                                        ws.block_table_i32.as_device_ptr(),
                                        pfb.d_batch_pos.as_device_ptr(),
                                        pfb.d_batch_sel_pos.as_device_ptr(),
                                        pfb.d_batch_sel_len.as_device_ptr(),
                                        sel_stride,
                                        out_lat_ptr,
                                        am,
                                        self.cfg.n_head,
                                        kv_lora,
                                        rope_dim,
                                        kq_scale,
                                        any_indexed,
                                        max_kv_len,
                                        x_f16_ptr,
                                        x_f16_cap,
                                        recon_ptr,
                                        recon_cap,
                                    )?)
                                {
                                    kernels.launch_mla_prefill_batch_f32(
                                        q_abs_ptr,
                                        pfb.d_q_pe.as_device_ptr(),
                                        kv_q8_ptr,
                                        kv_sc_ptr,
                                        k_pe_cache_ptr,
                                        ws.block_table_i32.as_device_ptr(),
                                        pfb.d_batch_pos.as_device_ptr(),
                                        pfb.d_batch_sel_pos.as_device_ptr(),
                                        pfb.d_batch_sel_len.as_device_ptr(),
                                        sel_stride,
                                        out_lat_ptr,
                                        am,
                                        self.cfg.n_head,
                                        kv_lora,
                                        rope_dim,
                                        kq_scale,
                                    )?;
                                }
                                if !u_mat.mla_project_v_batch(
                                    kernels,
                                    out_lat_ptr,
                                    d_concat.as_device_ptr(),
                                    am,
                                    self.cfg.n_head,
                                    v_dim,
                                    head_stride,
                                    qk_nope,
                                    kv_lora,
                                    recon_ptr,
                                    recon_cap,
                                )? {
                                    return Err(
                                        "batched MLA Q8_0 requires linear Unified kv_b_proj"
                                            .to_string(),
                                    );
                                }
                            }
                            GpuKvBProj::Split { k_b, v_b } => {
                                if !k_b.mla_absorb_q_batch(
                                    kernels,
                                    d_q_all.as_device_ptr(),
                                    q_abs_ptr,
                                    am,
                                    self.cfg.n_head,
                                    qk_nope,
                                    rope_dim,
                                    qk_nope,
                                    kv_lora,
                                    recon_ptr,
                                    recon_cap,
                                )? {
                                    return Err(
                                        "batched MLA Q8_0 requires linear k_b_proj".to_string(),
                                    );
                                }
                                if !(tc_mla_eligible
                                    && kernels.try_mla_prefill_batch_tc(
                                        q_abs_ptr,
                                        pfb.d_q_pe.as_device_ptr(),
                                        kv_q8_ptr,
                                        kv_sc_ptr,
                                        k_pe_cache_ptr,
                                        ws.block_table_i32.as_device_ptr(),
                                        pfb.d_batch_pos.as_device_ptr(),
                                        pfb.d_batch_sel_pos.as_device_ptr(),
                                        pfb.d_batch_sel_len.as_device_ptr(),
                                        sel_stride,
                                        out_lat_ptr,
                                        am,
                                        self.cfg.n_head,
                                        kv_lora,
                                        rope_dim,
                                        kq_scale,
                                        any_indexed,
                                        max_kv_len,
                                        x_f16_ptr,
                                        x_f16_cap,
                                        recon_ptr,
                                        recon_cap,
                                    )?)
                                {
                                    kernels.launch_mla_prefill_batch_f32(
                                        q_abs_ptr,
                                        pfb.d_q_pe.as_device_ptr(),
                                        kv_q8_ptr,
                                        kv_sc_ptr,
                                        k_pe_cache_ptr,
                                        ws.block_table_i32.as_device_ptr(),
                                        pfb.d_batch_pos.as_device_ptr(),
                                        pfb.d_batch_sel_pos.as_device_ptr(),
                                        pfb.d_batch_sel_len.as_device_ptr(),
                                        sel_stride,
                                        out_lat_ptr,
                                        am,
                                        self.cfg.n_head,
                                        kv_lora,
                                        rope_dim,
                                        kq_scale,
                                    )?;
                                }
                                if !v_b.mla_project_v_batch(
                                    kernels,
                                    out_lat_ptr,
                                    d_concat.as_device_ptr(),
                                    am,
                                    self.cfg.n_head,
                                    v_dim,
                                    v_dim,
                                    0,
                                    kv_lora,
                                    recon_ptr,
                                    recon_cap,
                                )? {
                                    return Err(
                                        "batched MLA Q8_0 requires linear v_b_proj".to_string(),
                                    );
                                }
                            }
                        }
                    } else {
                        for k in 0..am {
                            let ti = a_start + k;
                            let pos = self.prefill_batch_pos_host[k] as usize;
                            let phys_pos = self.prefill_batch_phys_host[k] as usize;
                            let q_all_t = d_q_all.as_device_ptr() + (k * q_all_dim * 4) as u64;
                            let kv_raw_t = d_kv_raw.as_device_ptr() + (k * kv_raw_dim * 4) as u64;
                            let k_pe_t = kv_raw_t + (kv_lora * 4) as u64;
                            let concat_t = d_concat.as_device_ptr() + (k * concat_dim * 4) as u64;

                            kernels.launch_rmsnorm_f32(
                                kv_raw_t,
                                gl.attn.kv_a_layernorm.as_device_ptr(),
                                ws.kv_cmpr_f32.as_device_ptr(),
                                kv_lora,
                                self.cfg.rms_eps,
                            )?;
                            if rope_dim > 0 {
                                kernels.launch_extract_q_pe_f32(
                                    q_all_t,
                                    ws.q_pe_f32.as_device_ptr(),
                                    self.cfg.n_head,
                                    qk_nope,
                                    rope_dim,
                                )?;
                                kernels.launch_mla_rope_interleaved_f32(
                                    ws.q_pe_f32.as_device_ptr(),
                                    self.cfg.n_head,
                                    rope_dim,
                                    rope_dim,
                                    pos,
                                    self.cfg.rope_freq_base,
                                )?;
                                kernels.launch_mla_rope_interleaved_f32(
                                    k_pe_t,
                                    1,
                                    rope_dim,
                                    rope_dim,
                                    pos,
                                    self.cfg.rope_freq_base,
                                )?;
                            }
                            kernels.launch_mla_kv_q8_store(
                                ws.kv_cmpr_f32.as_device_ptr(),
                                k_pe_t,
                                kv_q8_ptr,
                                kv_sc_ptr,
                                k_pe_cache_ptr,
                                phys_pos,
                                kv_lora,
                                rope_dim,
                            )?;
                            if let Some(layer_kv) = gpu_kv.layer(il) {
                                if let Some(ref kv_f32_buf) = layer_kv.kv_f32 {
                                    kv_f32_buf.copy_from_dev_async(
                                        phys_pos * kv_lora * 4,
                                        ws.kv_cmpr_f32.as_device_ptr(),
                                        kv_lora * 4,
                                        stream,
                                    )?;
                                }
                            }
                            if per_tok_sel[ti].is_empty() {
                                let take = (pos + 1).min(ws.sel_kv_cap);
                                for t in 0..take {
                                    per_tok_sel[ti].push(phys_token_slot(seq, t)? as i32);
                                }
                            }
                            let n_sel = per_tok_sel[ti].len();
                            ws.sel_pos_i32
                                .upload_at_async(0, &per_tok_sel[ti][..n_sel], stream)?;
                            run_gpu_mla_attention_one_token(
                                kernels,
                                prefill,
                                &gl.attn,
                                ws,
                                kv_q8_ptr,
                                kv_sc_ptr,
                                k_pe_cache_ptr,
                                kv_f32_opt,
                                false,
                                q_all_t,
                                ws.q_pe_f32.as_device_ptr(),
                                ws.sel_pos_i32.as_device_ptr(),
                                &per_tok_sel[ti][..n_sel],
                                n_sel,
                                concat_t,
                                &self.cfg,
                                kq_scale,
                                None,
                            )?;
                        }
                    }

                    batched_or_matvec_add(
                        &gl.attn.o_proj,
                        d_concat.as_device_ptr(),
                        d_x_a,
                        d_attn_out.as_device_ptr(),
                        am,
                    )?;
                    a_start += am;
                }
                }

                kernels.launch_rmsnorm_batch_f32(
                    d_x.as_device_ptr(),
                    gl.post_attention_layernorm.as_device_ptr(),
                    d_norm.as_device_ptr(),
                    m,
                    n_embd,
                    self.cfg.rms_eps,
                )?;

                match &gl.mlp {
                    GpuLayerMlp::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                        ..
                    } => {
                        attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);
                        let t_g = Instant::now();
                        let inter = gate_proj.out_features();
                        let m_tile = (pfb.g_buf_elems / inter.max(1)).clamp(1, m);
                        let mut t0 = 0usize;
                        while t0 < m {
                            let tm = (m - t0).min(m_tile);
                            let dn = d_norm.as_device_ptr() + (t0 * n_embd * 4) as u64;
                            let dx_t = d_x.as_device_ptr() + (t0 * n_embd * 4) as u64;
                            let dm = d_moe_out.as_device_ptr() + (t0 * n_embd * 4) as u64;
                            batched_or_matvec(gate_proj, dn, d_g.as_device_ptr(), tm)?;
                            batched_or_matvec(up_proj, dn, d_u.as_device_ptr(), tm)?;
                            kernels.launch_swiglu_clamp_f32(
                                d_g.as_device_ptr(),
                                d_u.as_device_ptr(),
                                d_mid.as_device_ptr(),
                                tm * inter,
                                0.0,
                            )?;
                            batched_or_matvec_add(down_proj, d_mid.as_device_ptr(), dx_t, dm, tm)?;
                            t0 += tm;
                        }
                        gpu_moe_us = gpu_moe_us.saturating_add(t_g.elapsed().as_micros() as u64);
                    }
                    GpuLayerMlp::SparseMoE {
                        router,
                        router_bias,
                        shared_gate,
                        shared_up,
                        shared_down,
                        lowrank_a_t,
                        lowrank_b_t,
                        ..
                    } => {
                        batched_or_matvec(
                            router,
                            d_norm.as_device_ptr(),
                            d_router.as_device_ptr(),
                            m,
                        )?;
                        kernels.launch_router_sigmoid_bias_topk_batch(
                            d_router.as_device_ptr(),
                            router_bias.as_ref().map(|b| b.as_device_ptr()).unwrap_or(0),
                            m,
                            self.cfg.n_expert,
                            top_k,
                            self.cfg.norm_topk_prob,
                            self.cfg.routed_scaling_factor,
                            pfb.d_topk_ids.as_device_ptr(),
                            pfb.d_topk_weights.as_device_ptr(),
                        )?;
                        kernels.ev_router_ready().record(stream)?;
                        d2h_stream.wait_event(kernels.ev_router_ready())?;

                        let s_inter = shared_gate.out_features();
                        let s_tile = (pfb.g_buf_elems / s_inter.max(1)).clamp(1, m);
                        let mut t0 = 0usize;
                        while t0 < m {
                            let tm = (m - t0).min(s_tile);
                            let dn = d_norm.as_device_ptr() + (t0 * n_embd * 4) as u64;
                            let dm = d_moe_out.as_device_ptr() + (t0 * n_embd * 4) as u64;
                            batched_or_matvec(shared_gate, dn, d_g.as_device_ptr(), tm)?;
                            batched_or_matvec(shared_up, dn, d_u.as_device_ptr(), tm)?;
                            kernels.launch_swiglu_clamp_f32(
                                d_g.as_device_ptr(),
                                d_u.as_device_ptr(),
                                d_mid.as_device_ptr(),
                                tm * s_inter,
                                0.0,
                            )?;
                            batched_or_matvec(shared_down, d_mid.as_device_ptr(), dm, tm)?;
                            t0 += tm;
                        }

                        d_norm.download_at_async(0, &mut host_norm[..m * n_embd], d2h_stream)?;
                        pfb.d_topk_ids.download_at_async(
                            0,
                            &mut self.prefill_topk_ids_host[..m * top_k],
                            d2h_stream,
                        )?;
                        pfb.d_topk_weights.download_at_async(
                            0,
                            &mut self.prefill_topk_wts_host[..m * top_k],
                            d2h_stream,
                        )?;
                        kernels.ev_d2h_done().record(d2h_stream)?;
                        kernels.ev_d2h_done().synchronize()?;

                        let mut per_tok_topk: Vec<Vec<(usize, f32)>> = Vec::with_capacity(m);
                        for ti in 0..m {
                            let mut row = Vec::with_capacity(top_k);
                            for k_i in 0..top_k {
                                let eid = self.prefill_topk_ids_host[ti * top_k + k_i] as usize;
                                let wt = self.prefill_topk_wts_host[ti * top_k + k_i];
                                let p_idx = il * self.cfg.n_expert + eid;
                                if let Some(slot) = self.expert_profile_counts.get_mut(p_idx) {
                                    *slot = slot.saturating_add(1);
                                }
                                row.push((eid, wt));
                            }
                            per_tok_topk.push(row);
                        }
                        attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);

                        let t_g = Instant::now();

                        if let (Some((ref la_t, rank, dim)), Some((ref lb_t, _, _))) =
                            (lowrank_a_t, lowrank_b_t)
                        {
                            for ti in 0..m {
                                kernels.launch_bf16_gemv_m1(
                                    la_t.as_device_ptr(),
                                    d_norm.as_device_ptr() + (ti * n_embd * 4) as u64,
                                    ws.lowrank_mid_f32.as_device_ptr(),
                                    *rank,
                                    *dim,
                                )?;
                                kernels.launch_bf16_gemv_m1(
                                    lb_t.as_device_ptr(),
                                    ws.lowrank_mid_f32.as_device_ptr(),
                                    ws.lowrank_tmp_f32.as_device_ptr(),
                                    *dim,
                                    *rank,
                                )?;
                                kernels.launch_vec_add_f32(
                                    d_moe_out.as_device_ptr() + (ti * n_embd * 4) as u64,
                                    ws.lowrank_tmp_f32.as_device_ptr(),
                                    *dim,
                                )?;
                            }
                        }

                        let grouped = group_routed_tokens_by_expert(&per_tok_topk);
                        host_cpu_moe[..m * n_embd].fill(0.0);
                        let mut vcache_groups: Vec<(&BatchedExpertRouting, &GpuExpertWeights, usize)> =
                            Vec::new();
                        let mut cpu_groups: Vec<(&BatchedExpertRouting, Exlr8PlacementTier)> =
                            Vec::new();
                        self.prefill_vcache_ids_host.clear();
                        self.prefill_vcache_wts_host.clear();

                        for grp in &grouped {
                            let eid = grp.expert_id;
                            if let Some(ve) = vcache.and_then(|vc| vc.get(il, eid)) {
                                let v_off = self.prefill_vcache_ids_host.len();
                                for (&ti, &wt) in grp.token_indices.iter().zip(grp.weights.iter()) {
                                    self.prefill_vcache_ids_host.push(ti as i32);
                                    self.prefill_vcache_wts_host.push(wt);
                                }
                                let hits = grp.token_indices.len() as u64;
                                self.telemetry.vram_hits =
                                    self.telemetry.vram_hits.saturating_add(hits);
                                vram_hits = vram_hits.saturating_add(hits);
                                vcache_groups.push((grp, ve, v_off));
                            } else {
                                let (tier, exp_bytes) =
                                    classify_backend_expert_tier(backend_ref, il, eid);
                                let n_reads = match backend_ref {
                                    CpuMoeBackendRef::Exlr8V4(_) => 1u64,
                                    CpuMoeBackendRef::Exl3(_) => grp.token_indices.len() as u64,
                                };
                                let read_bytes = exp_bytes.saturating_mul(n_reads);
                                match tier {
                                    Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                                        self.telemetry.zone_a_hits = self
                                            .telemetry
                                            .zone_a_hits
                                            .saturating_add(grp.token_indices.len() as u64);
                                        self.telemetry.zone_a_bytes_read = self
                                            .telemetry
                                            .zone_a_bytes_read
                                            .saturating_add(read_bytes);
                                    }
                                    Exlr8PlacementTier::OptanePool => {
                                        self.telemetry.optane_pool_hits = self
                                            .telemetry
                                            .optane_pool_hits
                                            .saturating_add(grp.token_indices.len() as u64);
                                        self.telemetry.optane_bytes_read = self
                                            .telemetry
                                            .optane_bytes_read
                                            .saturating_add(read_bytes);
                                        optane_bytes = optane_bytes.saturating_add(read_bytes);
                                    }
                                    Exlr8PlacementTier::OptanePmem0 => {
                                        self.telemetry.optane_pmem0_hits = self
                                            .telemetry
                                            .optane_pmem0_hits
                                            .saturating_add(grp.token_indices.len() as u64);
                                        self.telemetry.optane_bytes_read = self
                                            .telemetry
                                            .optane_bytes_read
                                            .saturating_add(read_bytes);
                                        optane_bytes = optane_bytes.saturating_add(read_bytes);
                                    }
                                }
                                cpu_misses = cpu_misses
                                    .saturating_add(grp.token_indices.len() as u64);
                                cpu_groups.push((grp, tier));
                            }
                        }

                        let v_total = self.prefill_vcache_ids_host.len();
                        if v_total > 0 {
                            pfb.d_vcache_ids.upload_at_async(
                                0,
                                &self.prefill_vcache_ids_host[..v_total],
                                stream,
                            )?;
                            pfb.d_vcache_weights.upload_at_async(
                                0,
                                &self.prefill_vcache_wts_host[..v_total],
                                stream,
                            )?;
                            for &(grp, ve, v_off) in &vcache_groups {
                                let e_inter = ve.gate.out_features();
                                let m_g = grp.token_indices.len();
                                let e_tile = (pfb.g_buf_elems / e_inter.max(1))
                                    .min(pfb.m_attn_max)
                                    .clamp(1, m_g);
                                let mut k0 = 0usize;
                                while k0 < m_g {
                                    let km = (m_g - k0).min(e_tile);
                                    let ids_ptr = pfb.d_vcache_ids.as_device_ptr()
                                        + ((v_off + k0) * 4) as u64;
                                    let wts_ptr = pfb.d_vcache_weights.as_device_ptr()
                                        + ((v_off + k0) * 4) as u64;
                                    kernels.launch_gather_rows_f32(
                                        d_norm.as_device_ptr(),
                                        ids_ptr,
                                        pfb.d_vcache_in.as_device_ptr(),
                                        km,
                                        n_embd,
                                    )?;
                                    batched_or_matvec(
                                        &ve.gate,
                                        pfb.d_vcache_in.as_device_ptr(),
                                        d_g.as_device_ptr(),
                                        km,
                                    )?;
                                    batched_or_matvec(
                                        &ve.up,
                                        pfb.d_vcache_in.as_device_ptr(),
                                        d_u.as_device_ptr(),
                                        km,
                                    )?;
                                    kernels.launch_swiglu_clamp_f32(
                                        d_g.as_device_ptr(),
                                        d_u.as_device_ptr(),
                                        d_mid.as_device_ptr(),
                                        km * e_inter,
                                        0.0,
                                    )?;
                                    batched_or_matvec(
                                        &ve.down,
                                        d_mid.as_device_ptr(),
                                        pfb.d_vcache_out.as_device_ptr(),
                                        km,
                                    )?;
                                    kernels.launch_scatter_weighted_add_f32(
                                        pfb.d_vcache_out.as_device_ptr(),
                                        ids_ptr,
                                        wts_ptr,
                                        d_moe_out.as_device_ptr(),
                                        km,
                                        n_embd,
                                    )?;
                                    k0 += km;
                                }
                            }
                        }
                        gpu_moe_us = gpu_moe_us.saturating_add(t_g.elapsed().as_micros() as u64);

                        if !cpu_groups.is_empty() {
                            let t_c = Instant::now();
                            let tune = CpuMoeTune::from_runtime(&self.gpu_cfg.runtime);
                            let (za_us, opt_us) = dispatch_prefill_cpu_moe_parallel(
                                backend_ref,
                                self.worker_pool.as_ref(),
                                &mut self.imc,
                                dax_dec,
                                tune,
                                il,
                                m,
                                n_embd,
                                &host_norm[..m * n_embd],
                                &cpu_groups,
                                &mut self.decode_scratch.expert_slots,
                                &mut self.prefill_batch_slots,
                                &mut self.v4_meta_slots,
                                &mut self.unit_split_partials,
                                &mut self.prefill_host_xrot,
                                &mut self.prefill_worker_acc,
                                &mut host_cpu_moe[..m * n_embd],
                            )?;
                            self.telemetry.cpu_zone_a_us_total = self
                                .telemetry
                                .cpu_zone_a_us_total
                                .saturating_add(za_us);
                            self.telemetry.cpu_optane_us_total = self
                                .telemetry
                                .cpu_optane_us_total
                                .saturating_add(opt_us);
                            d_cpu_moe.upload_at_async(0, &host_cpu_moe[..m * n_embd], stream)?;
                            kernels.launch_vec_add2_f32(
                                d_x.as_device_ptr(),
                                d_moe_out.as_device_ptr(),
                                d_cpu_moe.as_device_ptr(),
                                m * n_embd,
                            )?;
                            cpu_moe_us =
                                cpu_moe_us.saturating_add(t_c.elapsed().as_micros() as u64);
                        } else {
                            kernels.launch_vec_add_f32(
                                d_x.as_device_ptr(),
                                d_moe_out.as_device_ptr(),
                                m * n_embd,
                            )?;
                        }
                    }
                }
            }
            }

            let t_head = Instant::now();
            let last_ti = m - 1;
            let vocab = self.cfg.vocab_size;
            let all_rows_wanted =
                (0..m).all(|ti| logit_rows.contains(&(row_offset + sub_start + ti)));
            let head_scratch_ok = match &trunk.output {
                GpuMatrix::DenseF32 { .. } => false,
                GpuMatrix::Trellis16x16 { .. } => {
                    m.saturating_mul(n_embd) <= ws.x_rot_f32.bytes() / 4
                        && m.saturating_mul(vocab) <= ws.z_tmp_f32.bytes() / 4
                }
                GpuMatrix::Unit128MixedOut { n_suh, .. } => {
                    m.saturating_mul(*n_suh).saturating_mul(n_embd) <= ws.x_rot_f32.bytes() / 4
                        && m.saturating_mul(vocab) <= ws.z_tmp_f32.bytes() / 4
                }
                _ => true,
            };
            let can_batch_head = (m == 2 || m == 3) && all_rows_wanted && head_scratch_ok;

            if can_batch_head {
                let graphs_on = decode_graphs.enabled;
                let bg = if m == 2 {
                    &mut decode_graphs.m2
                } else {
                    &mut decode_graphs.m3
                };
                if graphs_on {
                    if bg.head_all_logits.is_none() {
                        let g = stream.capture_graph(|_| {
                            kernels.launch_rmsnorm_batch_f32(
                                d_x.as_device_ptr(),
                                trunk.output_norm.as_device_ptr(),
                                d_norm.as_device_ptr(),
                                m,
                                n_embd,
                                self.cfg.rms_eps,
                            )?;
                            let ok = trunk.output.matvec_batch_f32(
                                kernels,
                                d_norm.as_device_ptr(),
                                ws.logits_f32.as_device_ptr(),
                                m,
                                x_rot_ptr,
                                z_tmp_ptr,
                            )?;
                            if !ok {
                                return Err(
                                    "batched lm_head matvec_batch_f32 unsupported".to_string(),
                                );
                            }
                            Ok(())
                        })?;
                        bg.head_all_logits = Some(g);
                    }
                    if let Some(ref g) = bg.head_all_logits {
                        g.launch(stream)?;
                    }
                } else {
                    kernels.launch_rmsnorm_batch_f32(
                        d_x.as_device_ptr(),
                        trunk.output_norm.as_device_ptr(),
                        d_norm.as_device_ptr(),
                        m,
                        n_embd,
                        self.cfg.rms_eps,
                    )?;
                    let ok = trunk.output.matvec_batch_f32(
                        kernels,
                        d_norm.as_device_ptr(),
                        ws.logits_f32.as_device_ptr(),
                        m,
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    if !ok {
                        return Err("batched lm_head matvec_batch_f32 unsupported".to_string());
                    }
                }
                d_norm.download_at_async(
                    0,
                    pinned_as_f32_mut(&mut ws.router_norm_pinned, m * n_embd)?,
                    stream,
                )?;
                ws.logits_f32.download_at_async(
                    0,
                    pinned_as_f32_mut(&mut ws.logits_pinned, m * vocab)?,
                    stream,
                )?;
                stream.synchronize()?;
                let norm_all = pinned_as_f32_slice(&ws.router_norm_pinned, m * n_embd)?;
                let logits_all = pinned_as_f32_slice(&ws.logits_pinned, m * vocab)?;
                for ti in 0..m {
                    let global_row = row_offset + sub_start + ti;
                    all_logits[global_row] =
                        Some(logits_all[ti * vocab..(ti + 1) * vocab].to_vec());
                    if let Some(ref mut vh) = verify_hiddens {
                        if let Some(slot) = vh.get_mut(global_row) {
                            *slot = Some(norm_all[ti * n_embd..(ti + 1) * n_embd].to_vec());
                        }
                    }
                }
                self.decode_scratch.norm[..n_embd]
                    .copy_from_slice(&norm_all[last_ti * n_embd..(last_ti + 1) * n_embd]);
            } else {
                let mut last_norm_ready = false;
                for ti in 0..m {
                    let global_row = row_offset + sub_start + ti;
                    if logit_rows.contains(&global_row) {
                        kernels.launch_rmsnorm_f32(
                            d_x.as_device_ptr() + (ti * n_embd * 4) as u64,
                            trunk.output_norm.as_device_ptr(),
                            ws.x_norm_f32.as_device_ptr(),
                            n_embd,
                            self.cfg.rms_eps,
                        )?;
                        let need_norm_d2h = verify_hiddens.is_some() || ti == last_ti;
                        if need_norm_d2h {
                            ws.x_norm_f32.download_at_async(
                                0,
                                pinned_as_f32_mut(&mut ws.router_norm_pinned, n_embd)?,
                                stream,
                            )?;
                        }
                        trunk.output.matvec_f32(
                            kernels,
                            ws.x_norm_f32.as_device_ptr(),
                            ws.logits_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;
                        ws.logits_f32.download_at_async(
                            0,
                            pinned_as_f32_mut(&mut ws.logits_pinned, vocab)?,
                            stream,
                        )?;
                        stream.synchronize()?;
                        all_logits[global_row] =
                            Some(pinned_as_f32_slice(&ws.logits_pinned, vocab)?.to_vec());
                        if need_norm_d2h {
                            let norm_ro = pinned_as_f32_slice(&ws.router_norm_pinned, n_embd)?;
                            if let Some(ref mut vh) = verify_hiddens {
                                if let Some(slot) = vh.get_mut(global_row) {
                                    *slot = Some(norm_ro.to_vec());
                                }
                            }
                            if ti == last_ti {
                                self.decode_scratch.norm[..n_embd].copy_from_slice(norm_ro);
                                last_norm_ready = true;
                            }
                        }
                    }
                }
                if !last_norm_ready {
                    kernels.launch_rmsnorm_f32(
                        d_x.as_device_ptr() + (last_ti * n_embd * 4) as u64,
                        trunk.output_norm.as_device_ptr(),
                        ws.x_norm_f32.as_device_ptr(),
                        n_embd,
                        self.cfg.rms_eps,
                    )?;
                    ws.x_norm_f32.download_at_async(
                        0,
                        pinned_as_f32_mut(&mut ws.router_norm_pinned, n_embd)?,
                        stream,
                    )?;
                    stream.synchronize()?;
                    self.decode_scratch.norm[..n_embd]
                        .copy_from_slice(pinned_as_f32_slice(&ws.router_norm_pinned, n_embd)?);
                }
            }
            head_us = head_us.saturating_add(t_head.elapsed().as_micros() as u64);
            store_last_hidden(
                &mut self.seq_last_hidden,
                seq_id,
                &self.decode_scratch.norm[..n_embd],
            );
            let last_pos = usize::try_from(positions[sub_start + last_ti]).unwrap_or(0);
            gpu_kv.set_seq_len(seq_id, last_pos + 1);
            if let Some(st) = self.seq_states.get_mut(&seq_id) {
                st.seq_len = last_pos + 1;
            }
            sub_start += m;
        }

        Ok(Some((
            vram_hits,
            cpu_misses,
            optane_bytes.saturating_sub(obs_optane_bytes),
            gpu_moe_us,
            cpu_moe_us,
            attn_us,
            head_us,
        )))
    }

    fn forward_exl3_token_gpu(
        &mut self,
        seq: &SeqKvState,
        tok: usize,
        pos: usize,
        compute_logits: bool,
        st: &mut Glm53CpuState,
    ) -> Result<(u64, u64, u64, u64, u64, u64, u64), String> {
        let seq_id = seq.swa_ring_id;
        let backend_ref = match &self.backend {
            Glm53Backend::Exl3Safetensors(b) => CpuMoeBackendRef::Exl3(b),
            Glm53Backend::Exlr8V4(b) => CpuMoeBackendRef::Exlr8V4(b),
            Glm53Backend::GgufCpu { .. } => {
                return Err("forward_exl3_token_gpu called on GGUF backend".to_string());
            }
        };
        let Some(ref mut gpu) = self.gpu else {
            return Err("forward_exl3_token_gpu called without live GPU".to_string());
        };
        let GpuLiveState {
            ref kernels,
            ref prefill,
            ref trunk,
            ref vcache,
            ref mut kv,
            ref mut ws,
            ref mut decode_graphs,
            ..
        } = *gpu;
        let (Some(ref trunk), Some(ref mut gpu_kv), Some(ref mut ws)) = (trunk, kv, ws) else {
            return Err("forward_exl3_token_gpu missing GPU trunk/kv/ws".to_string());
        };
        let vcache = vcache.as_ref();
        let stream = kernels.compute_stream();
        let d2h_stream = kernels.d2h_stream();
        let compact_q8 = gpu_kv.is_compact_q8();

        let n_blks = seq.block_table.len();
        if n_blks.saturating_mul(4) > ws.block_table_i32.bytes() {
            return Err(format!(
                "decode block_table len {} exceeds workspace capacity {}",
                n_blks,
                ws.block_table_i32.bytes() / 4
            ));
        }
        if n_blks > 0 {
            {
                let bt_pin = pinned_as_i32_mut(&mut ws.block_table_pinned, n_blks)?;
                for (dst, &pb) in bt_pin.iter_mut().zip(seq.block_table.iter()) {
                    *dst = pb as i32;
                }
            }
            ws.block_table_i32.upload_at_async(
                0,
                pinned_as_i32_slice(&ws.block_table_pinned, n_blks)?,
                stream,
            )?;
        }
        let phys_pos = phys_token_slot(seq, pos)?;

        self.decode_scratch.clear_step();
        let n_embd = self.cfg.n_embd;
        let q_lora = self.cfg.q_lora_rank;
        let kv_lora = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let qk_head_dim = qk_nope + rope_dim;
        let kq_scale = 1.0f32 / (qk_head_dim as f32).sqrt();

        {
            let emb_pin = pinned_as_f32_mut(&mut ws.emb_pinned, n_embd)?;
            lookup_backend_embedding_row_into(
                backend_ref,
                &self.cfg,
                tok,
                &mut self.decode_scratch.mat_svh_or_scale,
                emb_pin,
            )?;
        }
        ws.x_f32.upload_at_async(
            0,
            pinned_as_f32_slice(&ws.emb_pinned, n_embd)?,
            stream,
        )?;

        let mut vram_hits = 0u64;
        let mut cpu_misses = 0u64;
        let mut optane_bytes = 0u64;
        let mut obs_optane_bytes = 0u64;
        let mut t_dax_epoch = Instant::now();
        let mut gpu_moe_us = 0u64;
        let mut cpu_moe_us = 0u64;
        let mut attn_us = 0u64;
        let mut dax_dec = effective_dax_decision_for_temp(
            self.dax.decide_now(),
            self.telemetry.last_optane_temp_c,
        );

        let x_rot_ptr = ws.x_rot_f32.as_device_ptr();
        let z_tmp_ptr = ws.z_tmp_f32.as_device_ptr();

        let mut last_n_sel = 0usize;
        let mut topk_ids_host = [0i32; MAX_ROUTED_PER_TOKEN];
        let mut topk_weights_host = [0.0f32; MAX_ROUTED_PER_TOKEN];
        let mut sorted_topk = [(0usize, 0.0f32); MAX_ROUTED_PER_TOKEN];
        let mut vcache_weights_host = [0.0f32; MAX_ROUTED_PER_TOKEN];

        if compact_q8 {
            let seq_len = pos + 1;
            let sel_lim = self.cfg.indexer_top_k.min(ws.sel_kv_cap);
            let is_causal = seq_len <= sel_lim;
            {
                let meta = pinned_as_i32_mut(&mut ws.step_meta_pinned, 4)?;
                meta[0] = pos as i32;
                meta[1] = seq_len as i32;
                meta[2] = phys_pos as i32;
                meta[3] = if is_causal { 0 } else { sel_lim as i32 };
            }
            let meta_ro = pinned_as_i32_slice(&ws.step_meta_pinned, 4)?;
            ws.d_step_pos.upload_at_async(0, &meta_ro[0..2], stream)?;
            ws.d_step_phys.upload_at_async(0, &meta_ro[2..3], stream)?;
            ws.d_step_sel_len.upload_at_async(0, &meta_ro[3..4], stream)?;

            let mut leading_dense_end = 0usize;
            for gl in &trunk.layers {
                if matches!(gl.mlp, GpuLayerMlp::Dense { .. }) {
                    leading_dense_end += 1;
                } else {
                    break;
                }
            }

            let graphs_on = decode_graphs.enabled;
            let start_layer = if is_causal && leading_dense_end > 0 {
                for il in 0..leading_dense_end {
                    let _ = self.promoe.begin_layer(il, dax_dec);
                }
                let t_dense = Instant::now();
                if graphs_on {
                    if decode_graphs.m1.dense_mega_causal.is_none() {
                        let g = stream.capture_graph(|_| {
                            for (il, gl) in trunk.layers[..leading_dense_end].iter().enumerate() {
                                enqueue_m1_pre_idx(kernels, gl, gpu_kv, ws, &self.cfg, il)?;
                                enqueue_m1_post_idx(
                                    kernels,
                                    gl,
                                    gpu_kv,
                                    ws,
                                    &self.cfg,
                                    il,
                                    kq_scale,
                                )?;
                            }
                            Ok(())
                        })?;
                        decode_graphs.m1.dense_mega_causal = Some(g);
                    }
                    if let Some(ref g) = decode_graphs.m1.dense_mega_causal {
                        g.launch(stream)?;
                    }
                } else {
                    for (il, gl) in trunk.layers[..leading_dense_end].iter().enumerate() {
                        enqueue_m1_pre_idx(kernels, gl, gpu_kv, ws, &self.cfg, il)?;
                        enqueue_m1_post_idx(
                            kernels,
                            gl,
                            gpu_kv,
                            ws,
                            &self.cfg,
                            il,
                            kq_scale,
                        )?;
                    }
                }
                attn_us = attn_us.saturating_add(t_dense.elapsed().as_micros() as u64);
                leading_dense_end
            } else {
                0
            };

            for il in start_layer..trunk.layers.len() {
                if il > 0 && il % GLM53_DAX_LAYER_POLL_STRIDE == 0 {
                    dax_dec = refresh_mid_step_dax_and_pace(
                        &mut self.dax,
                        &mut self.telemetry,
                        &mut self.dax_halt_latched,
                        &mut obs_optane_bytes,
                        optane_bytes,
                        &mut t_dax_epoch,
                    )?;
                }
                let gl = &trunk.layers[il];
                let _ = self.promoe.begin_layer(il, dax_dec);
                let t_attn = Instant::now();
                let idx_k_opt = gpu_kv.idx_k_base_dptr(il)?;
                let idx_sc_opt = gpu_kv.idx_k_scales_base_dptr(il)?;
                let has_full_idx = gl.attn.indexer.is_some() && idx_k_opt.is_some();

                if !is_causal && !has_full_idx && last_n_sel == 0 {
                    let take = seq_len.min(sel_lim);
                    {
                        let sp = pinned_as_i32_mut(&mut ws.sel_pos_pinned, take)?;
                        for t in 0..take {
                            sp[t] = phys_token_slot(seq, t)? as i32;
                        }
                    }
                    ws.sel_pos_i32.upload_at_async(
                        0,
                        pinned_as_i32_slice(&ws.sel_pos_pinned, take)?,
                        stream,
                    )?;
                    last_n_sel = take;
                }

                if is_causal || !has_full_idx {
                    if graphs_on {
                        if decode_graphs.m1.pre_moe_causal[il].is_none() {
                            let g = stream.capture_graph(|_| {
                                enqueue_m1_pre_idx(kernels, gl, gpu_kv, ws, &self.cfg, il)?;
                                enqueue_m1_post_idx(
                                    kernels,
                                    gl,
                                    gpu_kv,
                                    ws,
                                    &self.cfg,
                                    il,
                                    kq_scale,
                                )
                            })?;
                            decode_graphs.m1.pre_moe_causal[il] = Some(g);
                        }
                        if let Some(ref g) = decode_graphs.m1.pre_moe_causal[il] {
                            g.launch(stream)?;
                        }
                    } else {
                        enqueue_m1_pre_idx(kernels, gl, gpu_kv, ws, &self.cfg, il)?;
                        enqueue_m1_post_idx(kernels, gl, gpu_kv, ws, &self.cfg, il, kq_scale)?;
                    }
                } else {
                    if graphs_on {
                        if decode_graphs.m1.pre_idx[il].is_none() {
                            let g = stream.capture_graph(|_| {
                                enqueue_m1_pre_idx(kernels, gl, gpu_kv, ws, &self.cfg, il)
                            })?;
                            decode_graphs.m1.pre_idx[il] = Some(g);
                        }
                        if let Some(ref g) = decode_graphs.m1.pre_idx[il] {
                            g.launch(stream)?;
                        }
                    } else {
                        enqueue_m1_pre_idx(kernels, gl, gpu_kv, ws, &self.cfg, il)?;
                    }

                    let idx_k_base = idx_k_opt.ok_or_else(|| {
                        format!("compact Q8 indexer layer {il} missing idx_k")
                    })?;
                    let idx_sc_base = idx_sc_opt.ok_or_else(|| {
                        format!("compact Q8 indexer layer {il} missing idx_k_scales")
                    })?;
                    kernels.launch_indexer_score_q8_paged_batch(
                        ws.iq_f32.as_device_ptr(),
                        idx_k_base,
                        idx_sc_base,
                        ws.idx_wp_f32.as_device_ptr(),
                        ws.block_table_i32.as_device_ptr(),
                        ws.d_step_pos.as_device_ptr() + 4,
                        ws.idx_scores_f32.as_device_ptr(),
                        1,
                        seq_len,
                        self.cfg.indexer_n_head,
                        self.cfg.indexer_head_dim,
                    )?;
                    let take = seq_len.min(sel_lim);
                    kernels.launch_idx_topk_radix_i32(
                        ws.idx_scores_f32.as_device_ptr(),
                        ws.d_step_pos.as_device_ptr() + 4,
                        ws.block_table_i32.as_device_ptr(),
                        ws.sel_pos_i32.as_device_ptr(),
                        1,
                        seq_len,
                        sel_lim,
                        sel_lim,
                    )?;
                    last_n_sel = take;

                    if graphs_on {
                        if decode_graphs.m1.post_idx[il].is_none() {
                            let g = stream.capture_graph(|_| {
                                enqueue_m1_post_idx(
                                    kernels,
                                    gl,
                                    gpu_kv,
                                    ws,
                                    &self.cfg,
                                    il,
                                    kq_scale,
                                )
                            })?;
                            decode_graphs.m1.post_idx[il] = Some(g);
                        }
                        if let Some(ref g) = decode_graphs.m1.post_idx[il] {
                            g.launch(stream)?;
                        }
                    } else {
                        enqueue_m1_post_idx(kernels, gl, gpu_kv, ws, &self.cfg, il, kq_scale)?;
                    }
                }

                if matches!(gl.mlp, GpuLayerMlp::Dense { .. }) {
                    attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);
                    continue;
                }

                let top_k = self.cfg.n_expert_used.min(MAX_ROUTED_PER_TOKEN);
                kernels.ev_router_ready().record(stream)?;
                d2h_stream.wait_event(kernels.ev_router_ready())?;
                ws.topk_ids_i32.download_at_async(
                    0,
                    pinned_as_i32_mut(&mut ws.router_ids_pinned, top_k)?,
                    d2h_stream,
                )?;
                ws.topk_weights_f32.download_at_async(
                    0,
                    pinned_as_f32_mut(&mut ws.router_wts_pinned, top_k)?,
                    d2h_stream,
                )?;
                ws.x_norm_f32.download_at_async(
                    0,
                    pinned_as_f32_mut(&mut ws.router_norm_pinned, n_embd)?,
                    d2h_stream,
                )?;
                kernels.ev_d2h_done().record(d2h_stream)?;

                if graphs_on {
                    if decode_graphs.m1.shexp[il].is_none() {
                        kernels.ev_d2h_done().synchronize()?;
                        let g = stream.capture_graph(|_| enqueue_m1_shexp(kernels, gl, ws))?;
                        decode_graphs.m1.shexp[il] = Some(g);
                    }
                    if let Some(ref g) = decode_graphs.m1.shexp[il] {
                        g.launch(stream)?;
                    }
                } else {
                    enqueue_m1_shexp(kernels, gl, ws)?;
                }
                kernels.ev_d2h_done().synchronize()?;
                attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);

                let t_g0 = Instant::now();
                {
                    let ids_pin = pinned_as_i32_slice(&ws.router_ids_pinned, top_k)?;
                    let wts_pin = pinned_as_f32_slice(&ws.router_wts_pinned, top_k)?;
                    for k_i in 0..top_k {
                        sorted_topk[k_i] = (ids_pin[k_i] as usize, wts_pin[k_i]);
                    }
                }
                sorted_topk[..top_k].sort_unstable_by_key(|&(eid, _)| eid);

                let mut n_vcache_hits = 0usize;
                let mut cpu_jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
                let mut n_cpu_jobs = 0usize;

                for &(eid, wt) in &sorted_topk[..top_k] {
                    let p_idx = il * self.cfg.n_expert + eid;
                    if let Some(slot) = self.expert_profile_counts.get_mut(p_idx) {
                        *slot = slot.saturating_add(1);
                    }
                    let _ = self.promoe.consume_ready(il, eid);
                    if let Some(ve) = vcache.and_then(|vc| vc.get(il, eid)) {
                        let e_inter = ve.gate.out_features();
                        let out_slot_ptr = ws.vcache_outs_f32.as_device_ptr()
                            + (n_vcache_hits * n_embd * 4) as u64;
                        ve.gate.matvec_f32(
                            kernels,
                            ws.x_norm_f32.as_device_ptr(),
                            ws.expert_g_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;
                        ve.up.matvec_f32(
                            kernels,
                            ws.x_norm_f32.as_device_ptr(),
                            ws.expert_u_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;
                        kernels.launch_swiglu_clamp_f32(
                            ws.expert_g_f32.as_device_ptr(),
                            ws.expert_u_f32.as_device_ptr(),
                            ws.expert_mid_f32.as_device_ptr(),
                            e_inter,
                            0.0,
                        )?;
                        ve.down.matvec_f32(
                            kernels,
                            ws.expert_mid_f32.as_device_ptr(),
                            out_slot_ptr,
                            x_rot_ptr,
                            z_tmp_ptr,
                        )?;
                        vcache_weights_host[n_vcache_hits] = wt;
                        n_vcache_hits += 1;
                        self.telemetry.vram_hits = self.telemetry.vram_hits.saturating_add(1);
                        vram_hits = vram_hits.saturating_add(1);
                    } else {
                        let (tier, exp_bytes) =
                            classify_backend_expert_tier(backend_ref, il, eid);
                        match tier {
                            Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                                self.telemetry.zone_a_hits =
                                    self.telemetry.zone_a_hits.saturating_add(1);
                                self.telemetry.zone_a_bytes_read =
                                    self.telemetry.zone_a_bytes_read.saturating_add(exp_bytes);
                            }
                            Exlr8PlacementTier::OptanePool => {
                                self.telemetry.optane_pool_hits =
                                    self.telemetry.optane_pool_hits.saturating_add(1);
                                self.telemetry.optane_bytes_read =
                                    self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                optane_bytes = optane_bytes.saturating_add(exp_bytes);
                            }
                            Exlr8PlacementTier::OptanePmem0 => {
                                self.telemetry.optane_pmem0_hits =
                                    self.telemetry.optane_pmem0_hits.saturating_add(1);
                                self.telemetry.optane_bytes_read =
                                    self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                optane_bytes = optane_bytes.saturating_add(exp_bytes);
                            }
                        }
                        cpu_misses = cpu_misses.saturating_add(1);
                        if n_cpu_jobs < self.decode_scratch.expert_slots.len()
                            && n_cpu_jobs < MAX_ROUTED_PER_TOKEN
                        {
                            cpu_jobs[n_cpu_jobs] = CpuExpertJob {
                                slot_idx: n_cpu_jobs,
                                expert_id: eid,
                                weight: wt,
                                tier,
                            };
                            n_cpu_jobs += 1;
                        }
                    }
                }

                if n_vcache_hits > 0 {
                    let slot_bytes = MAX_ROUTED_PER_TOKEN * 4;
                    let n_slots_pin = (ws.vcache_weights_pinned.bytes() / slot_bytes).max(1);
                    let pin_off = (il % n_slots_pin) * slot_bytes;
                    let nbytes = n_vcache_hits * 4;
                    {
                        let dst_pin = &mut ws.vcache_weights_pinned.as_mut_slice()
                            [pin_off..pin_off + nbytes];
                        for (idx_w, &w_val) in
                            vcache_weights_host[..n_vcache_hits].iter().enumerate()
                        {
                            dst_pin[idx_w * 4..(idx_w + 1) * 4]
                                .copy_from_slice(&w_val.to_le_bytes());
                        }
                    }
                    ws.vcache_weights_f32.upload_at_async(
                        0,
                        &ws.vcache_weights_pinned.as_slice()[pin_off..pin_off + nbytes],
                        stream,
                    )?;
                    kernels.launch_vcache_swiglu_scatter(
                        ws.vcache_outs_f32.as_device_ptr(),
                        ws.vcache_weights_f32.as_device_ptr(),
                        ws.moe_out_f32.as_device_ptr(),
                        n_vcache_hits,
                        n_embd,
                    )?;
                }
                gpu_moe_us = gpu_moe_us.saturating_add(t_g0.elapsed().as_micros() as u64);

                if n_cpu_jobs > 0 {
                    let t_c = Instant::now();
                    let x_norm_pin = pinned_as_f32_slice(&ws.router_norm_pinned, n_embd)?;
                    let shared_xrot = prepare_backend_shared_xrot(
                        backend_ref,
                        il,
                        x_norm_pin,
                        &mut self.decode_scratch.x_rot_shared[..n_embd],
                    )?;
                    let tune = CpuMoeTune::from_runtime(&self.gpu_cfg.runtime);
                    let (za_us, opt_us) = dispatch_cpu_moe_imc_zero_alloc(
                        backend_ref,
                        self.worker_pool.as_ref(),
                        &mut self.imc,
                        dax_dec,
                        tune,
                        il,
                        x_norm_pin,
                        shared_xrot,
                        &cpu_jobs[..n_cpu_jobs],
                        &mut self.decode_scratch.expert_slots,
                        &mut self.prefill_batch_slots,
                        &mut self.v4_meta_slots,
                        &mut self.unit_split_partials,
                        pinned_as_f32_mut(&mut ws.cpu_moe_pinned, n_embd)?,
                        false,
                    )?;
                    self.telemetry.cpu_zone_a_us_total = self
                        .telemetry
                        .cpu_zone_a_us_total
                        .saturating_add(za_us);
                    self.telemetry.cpu_optane_us_total = self
                        .telemetry
                        .cpu_optane_us_total
                        .saturating_add(opt_us);
                    ws.cpu_moe_in_f32.upload_at_async(
                        0,
                        pinned_as_f32_slice(&ws.cpu_moe_pinned, n_embd)?,
                        stream,
                    )?;
                    kernels.launch_vec_add2_f32(
                        ws.x_f32.as_device_ptr(),
                        ws.moe_out_f32.as_device_ptr(),
                        ws.cpu_moe_in_f32.as_device_ptr(),
                        n_embd,
                    )?;
                    cpu_moe_us = cpu_moe_us.saturating_add(t_c.elapsed().as_micros() as u64);
                } else {
                    kernels.launch_vec_add_f32(
                        ws.x_f32.as_device_ptr(),
                        ws.moe_out_f32.as_device_ptr(),
                        n_embd,
                    )?;
                }
            }
        } else {
        for (il, gl) in trunk.layers.iter().enumerate() {
            let _ = self.promoe.begin_layer(il, dax_dec);
            let t_attn = Instant::now();

            kernels.launch_rmsnorm_f32(
                ws.x_f32.as_device_ptr(),
                gl.input_layernorm.as_device_ptr(),
                ws.x_norm_f32.as_device_ptr(),
                n_embd,
                self.cfg.rms_eps,
            )?;

            gl.attn.q_a_proj.matvec_f32(
                kernels,
                ws.x_norm_f32.as_device_ptr(),
                ws.qr_raw_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            kernels.launch_rmsnorm_f32(
                ws.qr_raw_f32.as_device_ptr(),
                gl.attn.q_a_layernorm.as_device_ptr(),
                ws.qr_f32.as_device_ptr(),
                q_lora,
                self.cfg.rms_eps,
            )?;
            gl.attn.q_b_proj.matvec_f32(
                kernels,
                ws.qr_f32.as_device_ptr(),
                ws.q_all_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;

            gl.attn.kv_a_proj_with_mqa.matvec_f32(
                kernels,
                ws.x_norm_f32.as_device_ptr(),
                ws.kv_raw_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            kernels.launch_rmsnorm_f32(
                ws.kv_raw_f32.as_device_ptr(),
                gl.attn.kv_a_layernorm.as_device_ptr(),
                ws.kv_cmpr_f32.as_device_ptr(),
                kv_lora,
                self.cfg.rms_eps,
            )?;

            let k_pe_dptr = ws.kv_raw_f32.as_device_ptr() + (kv_lora * 4) as u64;
            if rope_dim > 0 {
                kernels.launch_extract_q_pe_f32(
                    ws.q_all_f32.as_device_ptr(),
                    ws.q_pe_f32.as_device_ptr(),
                    self.cfg.n_head,
                    qk_nope,
                    rope_dim,
                )?;
                kernels.launch_mla_rope_interleaved_f32(
                    ws.q_pe_f32.as_device_ptr(),
                    self.cfg.n_head,
                    rope_dim,
                    rope_dim,
                    pos,
                    self.cfg.rope_freq_base,
                )?;
                kernels.launch_mla_rope_interleaved_f32(
                    k_pe_dptr,
                    1,
                    rope_dim,
                    rope_dim,
                    pos,
                    self.cfg.rope_freq_base,
                )?;
            }

            let kv_q8_ptr = gpu_kv.kv_q8_base_dptr(il)?;
            let kv_sc_ptr = gpu_kv.kv_scales_base_dptr(il)?;
            let k_pe_cache_ptr = gpu_kv.k_pe_base_dptr(il)?;
            if compact_q8 {
                kernels.launch_mla_kv_q8_f16kpe_store(
                    ws.kv_cmpr_f32.as_device_ptr(),
                    k_pe_dptr,
                    kv_q8_ptr,
                    kv_sc_ptr,
                    k_pe_cache_ptr,
                    phys_pos,
                    kv_lora,
                    rope_dim,
                )?;
            } else {
                kernels.launch_mla_kv_q8_store(
                    ws.kv_cmpr_f32.as_device_ptr(),
                    k_pe_dptr,
                    kv_q8_ptr,
                    kv_sc_ptr,
                    k_pe_cache_ptr,
                    phys_pos,
                    kv_lora,
                    rope_dim,
                )?;
                if let Some(layer_kv) = gpu_kv.layer(il) {
                    if let Some(ref kv_f32_buf) = layer_kv.kv_f32 {
                        kv_f32_buf.copy_from_dev_async(
                            phys_pos * kv_lora * 4,
                            ws.kv_cmpr_f32.as_device_ptr(),
                            kv_lora * 4,
                            stream,
                        )?;
                    }
                }
            }

            let seq_len = pos + 1;
            let idx_k_sc_opt = gpu_kv.idx_k_scales_base_dptr(il)?;
            let n_sel = if let (Some(ref ix), Some(idx_k_base)) =
                (&gl.attn.indexer, gpu_kv.idx_k_base_dptr(il)?)
            {
                ix.attn_q_b.matvec_f32(
                    kernels,
                    ws.qr_f32.as_device_ptr(),
                    ws.iq_f32.as_device_ptr(),
                    x_rot_ptr,
                    z_tmp_ptr,
                )?;
                if rope_dim > 0 {
                    kernels.launch_mla_rope_interleaved_f32(
                        ws.iq_f32.as_device_ptr(),
                        self.cfg.indexer_n_head,
                        self.cfg.indexer_head_dim,
                        rope_dim,
                        pos,
                        self.cfg.rope_freq_base,
                    )?;
                }
                ix.attn_k.matvec_f32(
                    kernels,
                    ws.x_norm_f32.as_device_ptr(),
                    ws.ik_raw_f32.as_device_ptr(),
                    x_rot_ptr,
                    z_tmp_ptr,
                )?;
                if compact_q8 {
                    kernels.launch_layernorm_f32(
                        ws.ik_raw_f32.as_device_ptr(),
                        ix.k_norm_weight.as_device_ptr(),
                        ix.k_norm_bias.as_device_ptr(),
                        ws.ik_f32.as_device_ptr(),
                        self.cfg.indexer_head_dim,
                        self.cfg.ln_eps,
                    )?;
                    if rope_dim > 0 {
                        kernels.launch_mla_rope_interleaved_f32(
                            ws.ik_f32.as_device_ptr(),
                            1,
                            self.cfg.indexer_head_dim,
                            rope_dim,
                            pos,
                            self.cfg.rope_freq_base,
                        )?;
                    }
                    let idx_sc_base = idx_k_sc_opt.ok_or_else(|| {
                        format!("compact Q8 indexer layer {il} missing idx_k_scales")
                    })?;
                    kernels.launch_idx_k_q8_store(
                        ws.ik_f32.as_device_ptr(),
                        idx_k_base,
                        idx_sc_base,
                        phys_pos,
                        self.cfg.indexer_head_dim,
                    )?;
                } else {
                    let idx_slot_dptr =
                        idx_k_base + (phys_pos * self.cfg.indexer_head_dim * 4) as u64;
                    kernels.launch_layernorm_f32(
                        ws.ik_raw_f32.as_device_ptr(),
                        ix.k_norm_weight.as_device_ptr(),
                        ix.k_norm_bias.as_device_ptr(),
                        idx_slot_dptr,
                        self.cfg.indexer_head_dim,
                        self.cfg.ln_eps,
                    )?;
                    if rope_dim > 0 {
                        kernels.launch_mla_rope_interleaved_f32(
                            idx_slot_dptr,
                            1,
                            self.cfg.indexer_head_dim,
                            rope_dim,
                            pos,
                            self.cfg.rope_freq_base,
                        )?;
                    }
                }
                ix.proj.matvec_f32(
                    kernels,
                    ws.x_norm_f32.as_device_ptr(),
                    ws.idx_wp_f32.as_device_ptr(),
                    x_rot_ptr,
                    z_tmp_ptr,
                )?;

                let sel_lim = self.cfg.indexer_top_k.min(ws.sel_kv_cap);
                let take = if seq_len <= sel_lim {
                    for t in 0..seq_len {
                        self.sel_pos_i32_host[t] = phys_token_slot(seq, t)? as i32;
                    }
                    seq_len
                } else {
                    let sl_one = [seq_len as i32];
                    ws.sel_pos_i32.upload_at_async(0, &sl_one, stream)?;
                    if compact_q8 {
                        let idx_sc_base = idx_k_sc_opt.ok_or_else(|| {
                            format!("compact Q8 indexer layer {il} missing idx_k_scales")
                        })?;
                        kernels.launch_indexer_score_q8_paged_batch(
                            ws.iq_f32.as_device_ptr(),
                            idx_k_base,
                            idx_sc_base,
                            ws.idx_wp_f32.as_device_ptr(),
                            ws.block_table_i32.as_device_ptr(),
                            ws.sel_pos_i32.as_device_ptr(),
                            ws.idx_scores_f32.as_device_ptr(),
                            1,
                            seq_len,
                            self.cfg.indexer_n_head,
                            self.cfg.indexer_head_dim,
                        )?;
                    } else {
                        kernels.launch_indexer_score_f32_paged_batch(
                            ws.iq_f32.as_device_ptr(),
                            idx_k_base,
                            ws.idx_wp_f32.as_device_ptr(),
                            ws.block_table_i32.as_device_ptr(),
                            ws.sel_pos_i32.as_device_ptr(),
                            ws.idx_scores_f32.as_device_ptr(),
                            1,
                            seq_len,
                            self.cfg.indexer_n_head,
                            self.cfg.indexer_head_dim,
                        )?;
                    }
                    ws.idx_scores_f32
                        .download_at_async(0, &mut self.idx_scores_host[..seq_len], stream)?;
                    stream.synchronize()?;
                    self.idx_scored_pairs.clear();
                    for t in 0..seq_len {
                        self.idx_scored_pairs.push((t, self.idx_scores_host[t]));
                    }
                    self.idx_scored_pairs
                        .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let take = seq_len.min(sel_lim);
                    self.idx_scored_pairs.truncate(take);
                    self.idx_scored_pairs.sort_unstable_by_key(|&(t, _)| t);
                    for (si, &(t, _)) in self.idx_scored_pairs.iter().enumerate() {
                        self.sel_pos_i32_host[si] = phys_token_slot(seq, t)? as i32;
                    }
                    take
                };
                ws.sel_pos_i32
                    .upload_at_async(0, &self.sel_pos_i32_host[..take], stream)?;
                last_n_sel = take;
                take
            } else if last_n_sel > 0 {
                last_n_sel
            } else {
                let take = seq_len.min(ws.sel_kv_cap);
                for t in 0..take {
                    self.sel_pos_i32_host[t] = phys_token_slot(seq, t)? as i32;
                }
                ws.sel_pos_i32
                    .upload_at_async(0, &self.sel_pos_i32_host[..take], stream)?;
                last_n_sel = take;
                take
            };

            let kv_f32_opt = gpu_kv.kv_f32_base_dptr(il)?;
            run_gpu_mla_attention_one_token(
                kernels,
                prefill,
                &gl.attn,
                ws,
                kv_q8_ptr,
                kv_sc_ptr,
                k_pe_cache_ptr,
                kv_f32_opt,
                compact_q8,
                ws.q_all_f32.as_device_ptr(),
                ws.q_pe_f32.as_device_ptr(),
                ws.sel_pos_i32.as_device_ptr(),
                &self.sel_pos_i32_host[..n_sel],
                n_sel,
                ws.concat_out_f32.as_device_ptr(),
                &self.cfg,
                kq_scale,
                None,
            )?;

            gl.attn.o_proj.matvec_f32(
                kernels,
                ws.concat_out_f32.as_device_ptr(),
                ws.attn_out_f32.as_device_ptr(),
                x_rot_ptr,
                z_tmp_ptr,
            )?;
            kernels.launch_vec_add_f32(
                ws.x_f32.as_device_ptr(),
                ws.attn_out_f32.as_device_ptr(),
                n_embd,
            )?;

            kernels.launch_rmsnorm_f32(
                ws.x_f32.as_device_ptr(),
                gl.post_attention_layernorm.as_device_ptr(),
                ws.x_norm_f32.as_device_ptr(),
                n_embd,
                self.cfg.rms_eps,
            )?;

            match &gl.mlp {
                GpuLayerMlp::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                    ..
                } => {
                    attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);
                    let t_g = Instant::now();
                    let inter = gate_proj.out_features();
                    gate_proj.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.expert_g_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    up_proj.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.expert_u_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    kernels.launch_swiglu_clamp_f32(
                        ws.expert_g_f32.as_device_ptr(),
                        ws.expert_u_f32.as_device_ptr(),
                        ws.expert_mid_f32.as_device_ptr(),
                        inter,
                        0.0,
                    )?;
                    down_proj.matvec_f32(
                        kernels,
                        ws.expert_mid_f32.as_device_ptr(),
                        ws.moe_out_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    kernels.launch_vec_add_f32(
                        ws.x_f32.as_device_ptr(),
                        ws.moe_out_f32.as_device_ptr(),
                        n_embd,
                    )?;
                    gpu_moe_us = gpu_moe_us.saturating_add(t_g.elapsed().as_micros() as u64);
                }
                GpuLayerMlp::SparseMoE {
                    router,
                    router_bias,
                    shared_gate,
                    shared_up,
                    shared_down,
                    lowrank_a_t,
                    lowrank_b_t,
                    ..
                } => {
                    let top_k = self.cfg.n_expert_used.min(MAX_ROUTED_PER_TOKEN);
                    router.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.router_logits_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    kernels.launch_router_sigmoid_bias_topk(
                        ws.router_logits_f32.as_device_ptr(),
                        router_bias.as_ref().map(|b| b.as_device_ptr()).unwrap_or(0),
                        self.cfg.n_expert,
                        top_k,
                        self.cfg.norm_topk_prob,
                        self.cfg.routed_scaling_factor,
                        ws.topk_ids_i32.as_device_ptr(),
                        ws.topk_weights_f32.as_device_ptr(),
                    )?;
                    ws.topk_ids_i32
                        .download_at_async(0, &mut topk_ids_host[..top_k], stream)?;
                    ws.topk_weights_f32
                        .download_at_async(0, &mut topk_weights_host[..top_k], stream)?;
                    ws.x_norm_f32.download_at_async(
                        0,
                        &mut self.decode_scratch.norm[..n_embd],
                        stream,
                    )?;
                    stream.synchronize()?;
                    attn_us = attn_us.saturating_add(t_attn.elapsed().as_micros() as u64);

                    let t_g0 = Instant::now();

                    let s_inter = shared_gate.out_features();
                    shared_gate.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.expert_g_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    shared_up.matvec_f32(
                        kernels,
                        ws.x_norm_f32.as_device_ptr(),
                        ws.expert_u_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;
                    kernels.launch_swiglu_clamp_f32(
                        ws.expert_g_f32.as_device_ptr(),
                        ws.expert_u_f32.as_device_ptr(),
                        ws.expert_mid_f32.as_device_ptr(),
                        s_inter,
                        0.0,
                    )?;
                    shared_down.matvec_f32(
                        kernels,
                        ws.expert_mid_f32.as_device_ptr(),
                        ws.moe_out_f32.as_device_ptr(),
                        x_rot_ptr,
                        z_tmp_ptr,
                    )?;

                    if let (Some((ref la_t, rank, dim)), Some((ref lb_t, _, _))) =
                        (lowrank_a_t, lowrank_b_t)
                    {
                        kernels.launch_bf16_gemv_m1(
                            la_t.as_device_ptr(),
                            ws.x_norm_f32.as_device_ptr(),
                            ws.lowrank_mid_f32.as_device_ptr(),
                            *rank,
                            *dim,
                        )?;
                        kernels.launch_bf16_gemv_m1(
                            lb_t.as_device_ptr(),
                            ws.lowrank_mid_f32.as_device_ptr(),
                            ws.lowrank_tmp_f32.as_device_ptr(),
                            *dim,
                            *rank,
                        )?;
                        kernels.launch_vec_add_f32(
                            ws.moe_out_f32.as_device_ptr(),
                            ws.lowrank_tmp_f32.as_device_ptr(),
                            *dim,
                        )?;
                    }

                    for k_i in 0..top_k {
                        sorted_topk[k_i] = (topk_ids_host[k_i] as usize, topk_weights_host[k_i]);
                    }
                    sorted_topk[..top_k].sort_unstable_by_key(|&(eid, _)| eid);

                    let mut n_vcache_hits = 0usize;
                    let mut cpu_jobs = [CpuExpertJob::default(); MAX_ROUTED_PER_TOKEN];
                    let mut n_cpu_jobs = 0usize;

                    for &(eid, wt) in &sorted_topk[..top_k] {
                        let p_idx = il * self.cfg.n_expert + eid;
                        if let Some(slot) = self.expert_profile_counts.get_mut(p_idx) {
                            *slot = slot.saturating_add(1);
                        }
                        let _ = self.promoe.consume_ready(il, eid);
                        if let Some(ve) = vcache.and_then(|vc| vc.get(il, eid)) {
                            let e_inter = ve.gate.out_features();
                            let out_slot_ptr = ws.vcache_outs_f32.as_device_ptr()
                                + (n_vcache_hits * n_embd * 4) as u64;
                            ve.gate.matvec_f32(
                                kernels,
                                ws.x_norm_f32.as_device_ptr(),
                                ws.expert_g_f32.as_device_ptr(),
                                x_rot_ptr,
                                z_tmp_ptr,
                            )?;
                            ve.up.matvec_f32(
                                kernels,
                                ws.x_norm_f32.as_device_ptr(),
                                ws.expert_u_f32.as_device_ptr(),
                                x_rot_ptr,
                                z_tmp_ptr,
                            )?;
                            kernels.launch_swiglu_clamp_f32(
                                ws.expert_g_f32.as_device_ptr(),
                                ws.expert_u_f32.as_device_ptr(),
                                ws.expert_mid_f32.as_device_ptr(),
                                e_inter,
                                0.0,
                            )?;
                            ve.down.matvec_f32(
                                kernels,
                                ws.expert_mid_f32.as_device_ptr(),
                                out_slot_ptr,
                                x_rot_ptr,
                                z_tmp_ptr,
                            )?;
                            vcache_weights_host[n_vcache_hits] = wt;
                            n_vcache_hits += 1;
                            self.telemetry.vram_hits = self.telemetry.vram_hits.saturating_add(1);
                            vram_hits = vram_hits.saturating_add(1);
                        } else {
                            let (tier, exp_bytes) =
                                classify_backend_expert_tier(backend_ref, il, eid);
                            match tier {
                                Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA => {
                                    self.telemetry.zone_a_hits =
                                        self.telemetry.zone_a_hits.saturating_add(1);
                                    self.telemetry.zone_a_bytes_read =
                                        self.telemetry.zone_a_bytes_read.saturating_add(exp_bytes);
                                }
                                Exlr8PlacementTier::OptanePool => {
                                    self.telemetry.optane_pool_hits =
                                        self.telemetry.optane_pool_hits.saturating_add(1);
                                    self.telemetry.optane_bytes_read =
                                        self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                    optane_bytes = optane_bytes.saturating_add(exp_bytes);
                                }
                                Exlr8PlacementTier::OptanePmem0 => {
                                    self.telemetry.optane_pmem0_hits =
                                        self.telemetry.optane_pmem0_hits.saturating_add(1);
                                    self.telemetry.optane_bytes_read =
                                        self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                    optane_bytes = optane_bytes.saturating_add(exp_bytes);
                                }
                            }
                            cpu_misses = cpu_misses.saturating_add(1);
                            if n_cpu_jobs < self.decode_scratch.expert_slots.len()
                                && n_cpu_jobs < MAX_ROUTED_PER_TOKEN
                            {
                                cpu_jobs[n_cpu_jobs] = CpuExpertJob {
                                    slot_idx: n_cpu_jobs,
                                    expert_id: eid,
                                    weight: wt,
                                    tier,
                                };
                                n_cpu_jobs += 1;
                            }
                        }
                    }

                    if n_vcache_hits > 0 {
                        let slot_bytes = MAX_ROUTED_PER_TOKEN * 4;
                        let n_slots_pin = (ws.vcache_weights_pinned.bytes() / slot_bytes).max(1);
                        let pin_off = (il % n_slots_pin) * slot_bytes;
                        let nbytes = n_vcache_hits * 4;
                        {
                            let dst_pin = &mut ws.vcache_weights_pinned.as_mut_slice()
                                [pin_off..pin_off + nbytes];
                            for (idx_w, &w_val) in
                                vcache_weights_host[..n_vcache_hits].iter().enumerate()
                            {
                                dst_pin[idx_w * 4..(idx_w + 1) * 4]
                                    .copy_from_slice(&w_val.to_le_bytes());
                            }
                        }
                        ws.vcache_weights_f32.upload_at_async(
                            0,
                            &ws.vcache_weights_pinned.as_slice()[pin_off..pin_off + nbytes],
                            stream,
                        )?;
                        kernels.launch_vcache_swiglu_scatter(
                            ws.vcache_outs_f32.as_device_ptr(),
                            ws.vcache_weights_f32.as_device_ptr(),
                            ws.moe_out_f32.as_device_ptr(),
                            n_vcache_hits,
                            n_embd,
                        )?;
                    }
                    gpu_moe_us = gpu_moe_us.saturating_add(t_g0.elapsed().as_micros() as u64);

                    if n_cpu_jobs > 0 {
                        let t_c = Instant::now();
                        let shared_xrot = prepare_backend_shared_xrot(
                            backend_ref,
                            il,
                            &self.decode_scratch.norm[..n_embd],
                            &mut self.decode_scratch.x_rot_shared[..n_embd],
                        )?;
                        let tune = CpuMoeTune::from_runtime(&self.gpu_cfg.runtime);
                        let (za_us, opt_us) = dispatch_cpu_moe_imc_zero_alloc(
                            backend_ref,
                            self.worker_pool.as_ref(),
                            &mut self.imc,
                            dax_dec,
                            tune,
                            il,
                            &self.decode_scratch.norm[..n_embd],
                            shared_xrot,
                            &cpu_jobs[..n_cpu_jobs],
                            &mut self.decode_scratch.expert_slots,
                            &mut self.prefill_batch_slots,
                            &mut self.v4_meta_slots,
                            &mut self.unit_split_partials,
                            &mut self.decode_scratch.moe_out[..n_embd],
                            false,
                        )?;
                        self.telemetry.cpu_zone_a_us_total = self
                            .telemetry
                            .cpu_zone_a_us_total
                            .saturating_add(za_us);
                        self.telemetry.cpu_optane_us_total = self
                            .telemetry
                            .cpu_optane_us_total
                            .saturating_add(opt_us);
                        ws.cpu_moe_in_f32
                            .upload_async(&self.decode_scratch.moe_out[..n_embd], stream)?;
                        kernels.launch_vec_add_f32(
                            ws.moe_out_f32.as_device_ptr(),
                            ws.cpu_moe_in_f32.as_device_ptr(),
                            n_embd,
                        )?;
                        cpu_moe_us = cpu_moe_us.saturating_add(t_c.elapsed().as_micros() as u64);
                    }

                    kernels.launch_vec_add_f32(
                        ws.x_f32.as_device_ptr(),
                        ws.moe_out_f32.as_device_ptr(),
                        n_embd,
                    )?;
                }
            }
        }
        }

        let t_head = Instant::now();
        let graphs_on = decode_graphs.enabled && compact_q8;
        if graphs_on {
            if compute_logits {
                if decode_graphs.m1.head_logits.is_none() {
                    let g = stream.capture_graph(|_| {
                        kernels.launch_rmsnorm_f32(
                            ws.x_f32.as_device_ptr(),
                            trunk.output_norm.as_device_ptr(),
                            ws.x_norm_f32.as_device_ptr(),
                            n_embd,
                            self.cfg.rms_eps,
                        )?;
                        trunk.output.matvec_f32(
                            kernels,
                            ws.x_norm_f32.as_device_ptr(),
                            ws.logits_f32.as_device_ptr(),
                            x_rot_ptr,
                            z_tmp_ptr,
                        )
                    })?;
                    decode_graphs.m1.head_logits = Some(g);
                }
                if let Some(ref g) = decode_graphs.m1.head_logits {
                    g.launch(stream)?;
                }
            } else {
                if decode_graphs.m1.head_no_logits.is_none() {
                    let g = stream.capture_graph(|_| {
                        kernels.launch_rmsnorm_f32(
                            ws.x_f32.as_device_ptr(),
                            trunk.output_norm.as_device_ptr(),
                            ws.x_norm_f32.as_device_ptr(),
                            n_embd,
                            self.cfg.rms_eps,
                        )
                    })?;
                    decode_graphs.m1.head_no_logits = Some(g);
                }
                if let Some(ref g) = decode_graphs.m1.head_no_logits {
                    g.launch(stream)?;
                }
            }
        } else {
            kernels.launch_rmsnorm_f32(
                ws.x_f32.as_device_ptr(),
                trunk.output_norm.as_device_ptr(),
                ws.x_norm_f32.as_device_ptr(),
                n_embd,
                self.cfg.rms_eps,
            )?;
            if compute_logits {
                trunk.output.matvec_f32(
                    kernels,
                    ws.x_norm_f32.as_device_ptr(),
                    ws.logits_f32.as_device_ptr(),
                    x_rot_ptr,
                    z_tmp_ptr,
                )?;
            }
        }
        ws.x_norm_f32.download_at_async(
            0,
            pinned_as_f32_mut(&mut ws.router_norm_pinned, n_embd)?,
            stream,
        )?;
        if compute_logits {
            ws.logits_f32.download_at_async(
                0,
                pinned_as_f32_mut(&mut ws.logits_pinned, self.cfg.vocab_size)?,
                stream,
            )?;
        }
        stream.synchronize()?;
        self.decode_scratch.norm[..n_embd]
            .copy_from_slice(pinned_as_f32_slice(&ws.router_norm_pinned, n_embd)?);
        if compute_logits {
            self.decode_scratch.logits[..self.cfg.vocab_size].copy_from_slice(
                pinned_as_f32_slice(&ws.logits_pinned, self.cfg.vocab_size)?,
            );
        }
        let head_us = t_head.elapsed().as_micros() as u64;
        store_last_hidden(
            &mut self.seq_last_hidden,
            seq_id,
            &self.decode_scratch.norm[..n_embd],
        );
        gpu_kv.set_seq_len(seq_id, pos + 1);
        st.seq_len = pos + 1;
        Ok((
            vram_hits,
            cpu_misses,
            optane_bytes.saturating_sub(obs_optane_bytes),
            gpu_moe_us,
            cpu_moe_us,
            attn_us,
            head_us,
        ))
    }

    pub fn check_determinism_smoke(&mut self, prompt_tokens: &[i32]) -> Result<(), String> {
        if prompt_tokens.is_empty() {
            return Err("check_determinism_smoke requires non-empty prompt_tokens".to_string());
        }
        let positions: Vec<i32> = (0..prompt_tokens.len()).map(|i| i as i32).collect();
        let last_row = [prompt_tokens.len() - 1];

        let mut seq_a = self.allocate_seq(prompt_tokens)?;
        let slots_a = self.reserve_positions(&mut seq_a, prompt_tokens.len())?;
        let seq_refs_a: Vec<&SeqKvState> = vec![&seq_a; prompt_tokens.len()];
        let logits_a =
            self.step_batch(prompt_tokens, &positions, &seq_refs_a, &slots_a, &last_row)?;
        self.free_seq(seq_a);

        let mut seq_b = self.allocate_seq(prompt_tokens)?;
        let slots_b = self.reserve_positions(&mut seq_b, prompt_tokens.len())?;
        let seq_refs_b: Vec<&SeqKvState> = vec![&seq_b; prompt_tokens.len()];
        let logits_b =
            self.step_batch(prompt_tokens, &positions, &seq_refs_b, &slots_b, &last_row)?;
        self.free_seq(seq_b);

        if logits_a.len() != logits_b.len() {
            return Err(format!(
                "determinism smoke len mismatch {} != {}",
                logits_a.len(),
                logits_b.len()
            ));
        }
        for (i, (&a, &b)) in logits_a.iter().zip(logits_b.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                return Err(format!(
                    "determinism smoke mismatch at vocab[{i}]: run1={a} (0x{:08x}) != run2={b} (0x{:08x})",
                    a.to_bits(),
                    b.to_bits()
                ));
            }
        }
        Ok(())
    }

    pub fn check_radix_greedy_smoke(
        &mut self,
        prompt_tokens: &[i32],
        decode_steps: usize,
    ) -> Result<(usize, usize), String> {
        if prompt_tokens.len() <= KV_BLOCK_SIZE {
            return Err(format!(
                "check_radix_greedy_smoke requires prompt len {} > {KV_BLOCK_SIZE}",
                prompt_tokens.len()
            ));
        }
        let vocab_sz = self.cfg.vocab_size;
        let greedy = SamplingParams::default();

        let argmax_slice = |s: &[f32]| -> usize {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in s.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i
        };

        let saved_spec = self.spec.clone();

        let run_greedy_trace = |rt: &mut Self,
                                expect_cached: bool,
                                sim_ver_ms: f32|
         -> Result<(usize, Vec<f32>, Vec<i32>, Vec<Vec<f32>>, Vec<usize>, usize), String> {
            let mut seq = rt.allocate_seq(prompt_tokens)?;
            let cached = seq.seq_len;
            if !expect_cached && cached != 0 {
                rt.free_seq(seq);
                return Err(format!(
                    "radix greedy cold run expected cached=0, got {cached}"
                ));
            }
            if expect_cached && (cached < KV_BLOCK_SIZE || cached >= prompt_tokens.len()) {
                rt.free_seq(seq);
                return Err(format!(
                    "radix greedy warm run expected cached in {}..{}, got {cached}",
                    KV_BLOCK_SIZE,
                    prompt_tokens.len()
                ));
            }
            let rem_toks = &prompt_tokens[cached..];
            let rem_pos: Vec<i32> = (cached..prompt_tokens.len()).map(|i| i as i32).collect();
            let pf_slots = rt.reserve_positions(&mut seq, rem_toks.len())?;
            let pf_refs: Vec<&SeqKvState> = vec![&seq; rem_toks.len()];
            let pf_logits = rt.step_batch(
                rem_toks,
                &rem_pos,
                &pf_refs,
                &pf_slots,
                &[rem_toks.len() - 1],
            )?;
            if !expect_cached {
                rt.commit_prefix(&seq, prompt_tokens);
            }

            let mut hist = prompt_tokens.to_vec();
            let mut anchor = argmax_slice(&pf_logits) as i32;
            let mut cur_pos = prompt_tokens.len();
            let mut gen_toks = Vec::with_capacity(decode_steps);
            let mut step_logits: Vec<Vec<f32>> = Vec::with_capacity(decode_steps);
            let mut draft_lens: Vec<usize> = Vec::new();
            let mut total_drafted = 0usize;
            let mut rng_state = 42u64;

            if decode_steps > 0 {
                gen_toks.push(anchor);
            }
            while gen_toks.len() < decode_steps {
                let rem = decode_steps - gen_toks.len();
                let max_k = 2usize.min(rem);
                let drafts = rt.draft_tokens_with_history(
                    anchor,
                    cur_pos,
                    &seq,
                    &hist,
                    max_k,
                    &greedy,
                    &mut rng_state,
                )?;
                draft_lens.push(drafts.len());
                if drafts.is_empty() {
                    let sl = rt.reserve_positions(&mut seq, 1)?;
                    let l = rt.step_batch(&[anchor], &[cur_pos as i32], &[&seq], &sl, &[0])?;
                    hist.push(anchor);
                    anchor = argmax_slice(&l) as i32;
                    step_logits.push(l);
                    gen_toks.push(anchor);
                    cur_pos += 1;
                    continue;
                }
                let k_len = drafts.len();
                total_drafted = total_drafted.saturating_add(k_len);
                let mut v_toks = Vec::with_capacity(k_len + 1);
                let mut v_pos = Vec::with_capacity(k_len + 1);
                let mut l_rows = Vec::with_capacity(k_len + 1);
                v_toks.push(anchor);
                v_pos.push(cur_pos as i32);
                l_rows.push(0usize);
                for (di, d) in drafts.iter().enumerate() {
                    v_toks.push(d.token_id);
                    v_pos.push((cur_pos + 1 + di) as i32);
                    l_rows.push(di + 1);
                }
                let orig_len = cur_pos;
                let v_slots = rt.reserve_positions(&mut seq, v_toks.len())?;
                let v_refs: Vec<&SeqKvState> = vec![&seq; v_toks.len()];
                let flat = rt.step_batch(&v_toks, &v_pos, &v_refs, &v_slots, &l_rows)?;
                let mut accepted = 0usize;
                let mut next_tok = anchor;
                for di in 0..k_len {
                    let row_l = flat[di * vocab_sz..(di + 1) * vocab_sz].to_vec();
                    let pred = argmax_slice(&row_l) as i32;
                    step_logits.push(row_l);
                    hist.push(v_toks[di]);
                    gen_toks.push(pred);
                    next_tok = pred;
                    if pred == drafts[di].token_id {
                        accepted += 1;
                        if gen_toks.len() >= decode_steps {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if accepted == k_len && gen_toks.len() < decode_steps {
                    let row_l = flat[k_len * vocab_sz..(k_len + 1) * vocab_sz].to_vec();
                    let bonus = argmax_slice(&row_l) as i32;
                    step_logits.push(row_l);
                    hist.push(v_toks[k_len]);
                    gen_toks.push(bonus);
                    next_tok = bonus;
                }
                let final_len = orig_len + accepted + 1;
                rt.finish_spec_verify(&mut seq, final_len, accepted, orig_len + v_toks.len())?;
                rt.notify_spec_outcome(k_len, accepted, sim_ver_ms);
                cur_pos = final_len;
                anchor = next_tok;
            }
            rt.free_seq(seq);
            Ok((
                cached,
                pf_logits,
                gen_toks,
                step_logits,
                draft_lens,
                total_drafted,
            ))
        };

        let (_, pf1, gen1, sl1, dl1, drafted1) = run_greedy_trace(self, false, 850.0)?;

        self.spec.observe_t1_ms(2400.0);
        self.spec.observe_draft_ms(220.0);

        let vocab_mod = vocab_sz.max(2) as i32;
        let first_avoid = prompt_tokens[0];
        let noise_toks: Vec<i32> = (0..KV_BLOCK_SIZE)
            .map(|i| {
                let mut t = ((first_avoid as usize + 1 + i * 5) % (vocab_mod as usize)) as i32;
                if i == 0 && t == first_avoid {
                    t = (t + 1) % vocab_mod;
                }
                t
            })
            .collect();
        let noise_pos: Vec<i32> = (0..KV_BLOCK_SIZE).map(|i| i as i32).collect();
        let mut seq_noise = self.allocate_seq(&noise_toks)?;
        let rem_n = &noise_toks[seq_noise.seq_len..];
        let rem_np = &noise_pos[seq_noise.seq_len..];
        if !rem_n.is_empty() {
            let slots_n = self.reserve_positions(&mut seq_noise, rem_n.len())?;
            let refs_n: Vec<&SeqKvState> = vec![&seq_noise; rem_n.len()];
            let _ = self.step_batch(rem_n, rem_np, &refs_n, &slots_n, &[rem_n.len() - 1])?;
        }
        self.free_seq(seq_noise);

        let (cached2, pf2, gen2, sl2, dl2, drafted2) = run_greedy_trace(self, true, 2700.0)?;
        self.spec = saved_spec;

        if pf1.len() != pf2.len() {
            return Err(format!(
                "radix greedy prefill logits len mismatch {} != {}",
                pf1.len(),
                pf2.len()
            ));
        }
        for (vi, (&a, &b)) in pf1.iter().zip(pf2.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                return Err(format!(
                    "radix greedy prefill drift at vocab[{vi}]: cold={a} (0x{:08x}) != warm={b} (0x{:08x})",
                    a.to_bits(),
                    b.to_bits()
                ));
            }
        }
        if dl1 != dl2 {
            return Err(format!(
                "radix greedy draft_lens drift: cold={dl1:?} != warm={dl2:?}"
            ));
        }
        if gen1 != gen2 {
            return Err(format!(
                "radix greedy token drift: cold={gen1:?} != warm={gen2:?}"
            ));
        }
        if sl1.len() != sl2.len() {
            return Err(format!(
                "radix greedy step_logits count mismatch {} != {}",
                sl1.len(),
                sl2.len()
            ));
        }
        for (si, (la, lb)) in sl1.iter().zip(sl2.iter()).enumerate() {
            for (vi, (&a, &b)) in la.iter().zip(lb.iter()).enumerate() {
                if a.to_bits() != b.to_bits() {
                    return Err(format!(
                        "radix greedy decode step {si} drift at vocab[{vi}]: cold={a} (0x{:08x}) != warm={b} (0x{:08x})",
                        a.to_bits(),
                        b.to_bits()
                    ));
                }
            }
        }
        Ok((cached2, drafted1.max(drafted2)))
    }
}

fn store_last_hidden(map: &mut BTreeMap<usize, Vec<f32>>, seq_id: usize, src: &[f32]) {
    if let Some(existing) = map.get_mut(&seq_id) {
        if existing.len() == src.len() {
            existing.copy_from_slice(src);
            return;
        }
    }
    map.insert(seq_id, src.to_vec());
}

fn classify_backend_expert_tier(
    backend: CpuMoeBackendRef<'_>,
    layer_idx: usize,
    expert_id: usize,
) -> (Exlr8PlacementTier, u64) {
    match backend {
        CpuMoeBackendRef::Exl3(loaded) => {
            let exp_bytes = loaded
                .map
                .layers
                .get(layer_idx)
                .and_then(|l| match &l.mlp {
                    Exl3LayerMlpTensors::SparseMoE { experts, .. } => experts.get(expert_id),
                    _ => None,
                })
                .map(|e| {
                    (e.gate_proj.total_bytes()
                        + e.up_proj.total_bytes()
                        + e.down_proj.total_bytes()) as u64
                })
                .unwrap_or(0);
            let in_za = loaded
                .zone_a_arena
                .as_ref()
                .map(|a| a.contains_expert(layer_idx, expert_id))
                .unwrap_or(false);
            if in_za {
                return (Exlr8PlacementTier::ZoneA, exp_bytes);
            }
            let tier = loaded
                .map
                .layers
                .get(layer_idx)
                .and_then(|l| match &l.mlp {
                    Exl3LayerMlpTensors::SparseMoE { experts, .. } => experts.get(expert_id),
                    _ => None,
                })
                .map(|e| match e.tier {
                    Exlr8PlacementTier::Vram => Exlr8PlacementTier::ZoneA,
                    other => other,
                })
                .unwrap_or(Exlr8PlacementTier::OptanePool);
            (tier, exp_bytes)
        }
        CpuMoeBackendRef::Exlr8V4(loaded) => {
            let exp_bytes = loaded
                .rel
                .expert_index(layer_idx)
                .map(|eidx| {
                    let ew = loaded.rel.manifest.expert_width(layer_idx, expert_id);
                    let elems = eidx.hidden_dim.saturating_mul(eidx.inter_dim);
                    (elems
                        .saturating_mul(
                            ew.gate_bits as usize + ew.up_bits as usize + ew.down_bits as usize,
                        )
                        / 8) as u64
                })
                .unwrap_or(0);
            let in_za = loaded
                .zone_a_arena
                .as_ref()
                .map(|a| a.contains_expert(layer_idx, expert_id))
                .unwrap_or(false);
            if in_za {
                return (Exlr8PlacementTier::ZoneA, exp_bytes);
            }
            let tier = match loaded.rel.expert_primary_tier(layer_idx, expert_id) {
                Exlr8PlacementTier::Vram => Exlr8PlacementTier::ZoneA,
                other => other,
            };
            (tier, exp_bytes)
        }
    }
}

fn prepare_backend_shared_xrot<'a>(
    backend: CpuMoeBackendRef<'_>,
    layer_idx: usize,
    x_norm: &[f32],
    x_rot_dst: &'a mut [f32],
) -> Result<Option<&'a [f32]>, String> {
    match backend {
        CpuMoeBackendRef::Exl3(loaded) => {
            if let Some(ref suh) = loaded.layer_vecs[layer_idx].shared_layer_suh {
                apply_suh_fwht128(x_norm, suh, x_rot_dst)?;
                Ok(Some(&x_rot_dst[..]))
            } else {
                Ok(None)
            }
        }
        CpuMoeBackendRef::Exlr8V4(loaded) => {
            let eidx = loaded
                .rel
                .expert_index(layer_idx)
                .ok_or_else(|| format!("exlr8 v4 missing expert index for layer {layer_idx}"))?;
            let signs_in = eidx.signs_in_raw()?;
            apply_signs_bytes_fwht128_into(x_norm, signs_in, x_rot_dst)?;
            Ok(Some(&x_rot_dst[..]))
        }
    }
}

fn top1_with_prob(logits: &[f32]) -> (usize, f32) {
    if logits.is_empty() {
        return (0, 0.0);
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - best_val) as f64).exp();
    }
    let prob = if sum_exp > 0.0 {
        (1.0 / sum_exp) as f32
    } else {
        0.0
    };
    (best_idx, prob.clamp(0.0, 1.0))
}
