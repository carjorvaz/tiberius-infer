pub mod gpu_exec;
pub mod gpu_weights;

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::GgufModel;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_moe::dax_throttle::DaxThrottleConfig;
use ti_moe::vcache_policy::{VcachePolicyConfig, DEFAULT_MIN_SLOTS_PER_LAYER};
use ti_sched::{compute_target_probs, DraftCandidate, RunnerStepMetrics, SamplingParams};

use crate::config::{
    plan_nemochonk_memory_budget, NemoChonkBudgetInput, NemoChonkConfig, NemoChonkKvQuant,
    NemoChonkRuntimeConfig, NemoChonkTensorMap, NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB,
    NEMOCHONK_MTP_MAX_DEPTH,
};
use crate::cpu_moe::CpuMoePrecision;
use crate::forward_cpu::{
    forward_mtp_step_cpu_with_opts, forward_token_cpu_with_opts, NemoChonkCpuModel, RawWeightMatrix,
};
use crate::ptx::NemoChonkPtx;
use crate::repack_r4::NemochonkCpuArena;
use crate::state::{NemoChonkState, StateCheckpoint};
use crate::vcache::{load_nemochonk_expert_profile, NemoChonkVcache};

use gpu_exec::{
    forward_mtp_step_gpu, forward_token_gpu, GpuScratch, GpuSlotState, GpuSpecSnapshots,
    GpuStepTimings, GpuStepTrace,
};
use gpu_weights::{
    load_gpu_and_cpu_arena_from_gguf, upload_gpu_from_cpu_model, GpuModelWeights,
};

const MAX_PREFIX_CHECKPOINTS: usize = 6;
const MAX_PREFIX_CACHE_BYTES: usize = 512 * 1024 * 1024;
const PREFIX_STRIDE_TOKENS: usize = 256;

#[derive(Clone, Debug, Default)]
pub struct NemoChonkTelemetry {
    pub active_isa: &'static str,
    pub gpu_active: bool,
    pub vram_used_bytes: usize,
    pub zone_a_used_bytes: usize,
    pub vram_expert_count: usize,
    pub zone_a_expert_count: usize,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub vram_hits: u64,
    pub zone_a_hits: u64,
    pub optane_hits: u64,
    pub zone_a_bytes_read: u64,
    pub optane_bytes_read: u64,
    pub last_optane_read_mb_s: u32,
    pub last_optane_temp_c: i32,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub mtp_rollbacks: u64,
    pub wdown_skipped_cols: u64,
    pub wdown_total_cols: u64,
}

#[derive(Clone, Debug)]
pub struct MtpGreedyRunResult {
    pub output_ids: Vec<i32>,
    pub step0_logits: Vec<f32>,
    pub checkpoints: BTreeMap<String, Vec<f32>>,
    pub moe_topk: BTreeMap<usize, Vec<(usize, f32)>>,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub rollbacks: u64,
}

struct GpuPrefixEntry {
    tokens: Vec<i32>,
    conv_states: Vec<Vec<f32>>,
    s_states: Vec<Vec<f32>>,
    mqa_k: Vec<Vec<u8>>,
    mqa_v: Vec<Vec<u8>>,
    mqa_idx_k: Vec<Vec<u8>>,
    last_h_final: Vec<f32>,
    byte_size: usize,
    last_used_tick: u64,
}

struct CpuPrefixEntry {
    tokens: Vec<i32>,
    state: NemoChonkState,
    last_h_final: Vec<f32>,
    byte_size: usize,
    last_used_tick: u64,
}

pub struct GpuRuntimeInner {
    pub ctx: CudaContext,
    pub ptx: NemoChonkPtx,
    pub stream: CudaStream,
    pub weights: GpuModelWeights,
    pub token_embd: RawWeightMatrix,
    pub arena: Option<NemochonkCpuArena>,
    pub vcache: NemoChonkVcache,
    pub slots: Vec<GpuSlotState>,
    pub spec_snapshots: GpuSpecSnapshots,
    pub scratch: GpuScratch,
    prefix_cache: Vec<GpuPrefixEntry>,
    pub prefix_cache_bytes: usize,
    pub prefix_tick: u64,
    pub vram_total_bytes: usize,
}

pub struct CpuRuntimeInner {
    pub model: NemoChonkCpuModel,
    pub slots: Vec<NemoChonkState>,
    pub slot_last_h: Vec<Vec<f32>>,
    pub spec_snapshots: Vec<StateCheckpoint>,
    pub spec_h_finals: Vec<Vec<f32>>,
    prefix_cache: Vec<CpuPrefixEntry>,
    pub prefix_cache_bytes: usize,
    pub prefix_tick: u64,
}

enum RuntimeBackend {
    Gpu(Box<GpuRuntimeInner>),
    Cpu(Box<CpuRuntimeInner>),
}

pub struct NemoChonkRuntime {
    cfg: NemoChonkConfig,
    rt_cfg: NemoChonkRuntimeConfig,
    backend: RuntimeBackend,
    pool: Option<PinnedWorkerPool>,
    kv_pool: PagedKvPool,
    slot_tokens: Vec<Vec<i32>>,
    pending_spec_slot: Option<usize>,
    pending_spec_drafts: Vec<i32>,
    pending_spec_inputs: Vec<i32>,
    pending_spec_pre_h: Vec<f32>,
    pending_spec_h: Vec<Vec<f32>>,
    telemetry: NemoChonkTelemetry,
    pending_step_metrics: RunnerStepMetrics,
}

fn detect_active_isa() -> &'static str {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if ti_moe::isa::has_cascadelake_vnni() {
            return "avx512-vnni";
        }
    }
    "scalar"
}

fn argmax_f32(logits: &[f32]) -> Result<i32, String> {
    if logits.is_empty() {
        return Err("argmax_f32 called on empty logits".to_string());
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    i32::try_from(best_idx).map_err(|_| format!("argmax index {best_idx} overflows i32"))
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn sample_draft_candidate(
    logits: &[f32],
    sampling: &SamplingParams,
    rng_state: &mut u64,
) -> Result<DraftCandidate, String> {
    if sampling.temperature <= 0.0 || sampling.top_k == 1 {
        let tok = argmax_f32(logits)?;
        return Ok(DraftCandidate {
            token_id: tok,
            q_dist: vec![(tok, 1.0)],
        });
    }
    let probs = compute_target_probs(logits, sampling);
    if probs.is_empty() {
        let tok = argmax_f32(logits)?;
        return Ok(DraftCandidate {
            token_id: tok,
            q_dist: vec![(tok, 1.0)],
        });
    }
    let u = ((splitmix64_next(rng_state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut acc = 0.0f64;
    let mut chosen = probs[0].0;
    for &(id, p) in &probs {
        acc += p;
        if u < acc {
            chosen = id;
            break;
        }
    }
    let q_dist: Vec<(i32, f32)> = probs
        .iter()
        .map(|&(id, p)| (id as i32, p as f32))
        .collect();
    Ok(DraftCandidate {
        token_id: chosen as i32,
        q_dist,
    })
}

fn build_vcache_for_cfg(
    cfg: &NemoChonkConfig,
    rt_cfg: &NemoChonkRuntimeConfig,
    dense_vram_bytes: usize,
    token_embd_bytes: usize,
    total_routed_bytes: usize,
) -> Result<NemoChonkVcache, String> {
    let mut slot_strides = Vec::new();
    for il in 0..cfg.block_count() {
        if let Some(exp_b) = cfg.mxfp4_expert_bytes(il) {
            slot_strides.push(exp_b);
        }
    }
    let n_moe = slot_strides.len();
    if n_moe == 0 {
        return Err("NemoChonk model has zero MoE layers".to_string());
    }
    let mean_expert_bytes = slot_strides.iter().copied().sum::<usize>() / n_moe;
    let allow_optane_dax = cfg.variant() == crate::config::NemoChonkVariant::Flash422B;
    let gdp_bytes_per_slot = cfg.gdp_state_bytes_per_seq_f32();
    let spec_snap_bytes = gdp_bytes_per_slot.saturating_mul(NEMOCHONK_MTP_MAX_DEPTH + 1);
    let scratch_vram_bytes = (256usize * 1024 * 1024).saturating_add(spec_snap_bytes);

    let budget = plan_nemochonk_memory_budget(
        cfg,
        &NemoChonkBudgetInput {
            dense_vram_bytes,
            token_embd_host_bytes: token_embd_bytes,
            total_routed_bytes,
            mean_expert_bytes,
            max_context: rt_cfg.max_context,
            max_slots: rt_cfg.max_slots,
            kv_quant: rt_cfg.kv_quant,
            mtp_draft_depth: rt_cfg.mtp_draft_depth,
            vram_cap_bytes: rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024),
            zone_a_cap_bytes: rt_cfg.zone_a_cap_mib.saturating_mul(1024 * 1024),
            sys_ram_cap_bytes: rt_cfg.sys_ram_cap_mib.saturating_mul(1024 * 1024),
            zone_a_reserve_bytes: 16 * 1024 * 1024 * 1024,
            scratch_vram_bytes,
            cuda_overhead_bytes: NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB * 1024 * 1024,
            target_decode_tok_s: if allow_optane_dax { 12.0 } else { 35.0 },
            hot_hit_rate: if allow_optane_dax { 0.85 } else { 1.0 },
            optane_max_read_mb_s: if allow_optane_dax {
                rt_cfg.optane_max_read_mb_s
            } else {
                0
            },
            allow_optane_dax,
        },
    )?;

    let initial_profile = rt_cfg
        .expert_profile_path
        .as_deref()
        .and_then(|p| load_nemochonk_expert_profile(p, n_moe, cfg.n_expert));

    let vcache_cfg = VcachePolicyConfig {
        mode: rt_cfg.vcache_mode,
        min_floor_slots: DEFAULT_MIN_SLOTS_PER_LAYER.min(cfg.n_expert),
        max_swaps_per_layer: rt_cfg.vcache_max_swaps.clamp(1, 6),
        admit_min_score: 0.0,
        ema_decay_override: None,
        deterministic: rt_cfg.deterministic,
    };
    let mut dax_cfg = DaxThrottleConfig::default();
    if rt_cfg.optane_max_read_mb_s > 0 {
        dax_cfg.max_read_mb_per_s = rt_cfg.optane_max_read_mb_s;
    }
    if rt_cfg.optane_throttle_temp_c < dax_cfg.critical_temp_c
        && rt_cfg.optane_throttle_temp_c > dax_cfg.resume_temp_c
    {
        dax_cfg.throttle_temp_c = rt_cfg.optane_throttle_temp_c;
    }

    let zone_a_slots_per_layer = if !allow_optane_dax {
        cfg.n_expert
    } else {
        (budget.zone_a_expert_slots / n_moe).min(cfg.n_expert)
    };

    NemoChonkVcache::new(
        &slot_strides,
        cfg.n_expert,
        budget.vcache_vram_bytes,
        zone_a_slots_per_layer,
        allow_optane_dax,
        initial_profile.as_deref(),
        vcache_cfg,
        dax_cfg,
    )
}

fn build_kv_pool(cfg: &NemoChonkConfig, rt_cfg: &NemoChonkRuntimeConfig) -> PagedKvPool {
    let n_mqa = cfg.n_mqa_dsa_layers().max(1);
    let max_blocks = rt_cfg
        .max_context
        .div_ceil(KV_BLOCK_SIZE)
        .saturating_mul(rt_cfg.max_slots.max(1))
        .max(16);
    let dtype = match rt_cfg.kv_quant {
        NemoChonkKvQuant::F16 => KvDtype::Fp16,
        NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => KvDtype::Q8,
    };
    PagedKvPool::new(vec![false; n_mqa], 64, dtype, max_blocks, rt_cfg.max_slots.max(1))
}

impl NemoChonkRuntime {
    pub fn open(gguf_path: &Path, rt_cfg: NemoChonkRuntimeConfig) -> Result<Self, String> {
        rt_cfg.validate()?;
        let model = GgufModel::open(gguf_path)
            .map_err(|e| format!("open GGUF {}: {e}", gguf_path.display()))?;
        let cfg = NemoChonkConfig::from_gguf(&model).map_err(|e| e.to_string())?;
        let tmap = NemoChonkTensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;

        let ctx = CudaContext::new(0)?;
        let ptx = NemoChonkPtx::load(&ctx)?;
        let stream = ctx.new_stream()?;

        let vcache = build_vcache_for_cfg(
            &cfg,
            &rt_cfg,
            tmap.total_vram_dense_bytes,
            tmap.token_embd_bytes,
            tmap.total_routed_bytes,
        )?;

        let vram_cap_bytes = rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let strict_node0 = rt_cfg.zone_b_spill_max_mib == 0;

        let (weights, token_embd, arena) = load_gpu_and_cpu_arena_from_gguf(
            &ctx,
            &ptx,
            &stream,
            &model,
            &cfg,
            &tmap,
            &vcache,
            vram_cap_bytes,
            strict_node0,
        )?;

        Self::finish_gpu_init(ctx, ptx, stream, weights, token_embd, arena, vcache, rt_cfg)
    }

    pub fn from_cpu_model_gpu(
        cpu_model: &NemoChonkCpuModel,
        rt_cfg: NemoChonkRuntimeConfig,
    ) -> Result<Self, String> {
        rt_cfg.validate()?;
        let cfg = &cpu_model.cfg;
        let ctx = CudaContext::new(0)?;
        let ptx = NemoChonkPtx::load(&ctx)?;
        let stream = ctx.new_stream()?;

        let mut slot_strides = Vec::new();
        for il in 0..cfg.block_count() {
            if let Some(exp_b) = cfg.mxfp4_expert_bytes(il) {
                slot_strides.push(exp_b);
            }
        }
        let n_moe = slot_strides.len().max(1);
        let half_vram_bytes: usize = slot_strides
            .iter()
            .map(|&s| s.saturating_mul((cfg.n_expert / 2).max(1)))
            .sum();
        let vcache = NemoChonkVcache::new(
            if slot_strides.is_empty() {
                &[1024]
            } else {
                &slot_strides
            },
            cfg.n_expert.max(1),
            half_vram_bytes,
            cfg.n_expert.max(1),
            false,
            None,
            VcachePolicyConfig {
                mode: rt_cfg.vcache_mode,
                min_floor_slots: 1.min(cfg.n_expert.max(1)),
                max_swaps_per_layer: 1,
                admit_min_score: 0.0,
                ema_decay_override: None,
                deterministic: true,
            },
            DaxThrottleConfig::default(),
        )?;
        let _ = n_moe;

        let vram_cap_bytes = rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let (weights, token_embd, arena) =
            upload_gpu_from_cpu_model(&ctx, &ptx, &stream, cpu_model, &vcache, vram_cap_bytes)?;

        Self::finish_gpu_init(ctx, ptx, stream, weights, token_embd, arena, vcache, rt_cfg)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_gpu_init(
        ctx: CudaContext,
        ptx: NemoChonkPtx,
        stream: CudaStream,
        weights: GpuModelWeights,
        token_embd: RawWeightMatrix,
        arena: Option<NemochonkCpuArena>,
        vcache: NemoChonkVcache,
        rt_cfg: NemoChonkRuntimeConfig,
    ) -> Result<Self, String> {
        let cfg = weights.cfg.clone();
        let vram_cap_bytes = rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let mut vram_used = weights.vram_weight_bytes;

        let mut slots = Vec::with_capacity(rt_cfg.max_slots);
        for _ in 0..rt_cfg.max_slots {
            slots.push(GpuSlotState::allocate(
                &ctx,
                &stream,
                &cfg,
                rt_cfg.max_context,
                rt_cfg.kv_quant,
                &mut vram_used,
                vram_cap_bytes,
            )?);
        }

        let spec_snapshots = GpuSpecSnapshots::allocate(
            &ctx,
            &stream,
            &cfg,
            NEMOCHONK_MTP_MAX_DEPTH + 1,
            &mut vram_used,
            vram_cap_bytes,
        )?;

        let scratch = GpuScratch::allocate(
            &ctx,
            &cfg,
            rt_cfg.max_context,
            &mut vram_used,
            vram_cap_bytes,
        )?;
        stream.synchronize()?;

        let zone_a_used_bytes = arena.as_ref().map_or(0, NemochonkCpuArena::used_bytes);
        let zone_a_expert_count = arena.as_ref().map_or(0, NemochonkCpuArena::expert_count);
        let vram_expert_count = weights.vram_experts.resident_experts;

        let pool = if rt_cfg.cpu_threads > 1 {
            Some(PinnedWorkerPool::new(rt_cfg.cpu_threads))
        } else {
            None
        };
        let kv_pool = build_kv_pool(&cfg, &rt_cfg);
        let slot_tokens = vec![Vec::new(); rt_cfg.max_slots];

        let telemetry = NemoChonkTelemetry {
            active_isa: detect_active_isa(),
            gpu_active: true,
            vram_used_bytes: vram_used,
            zone_a_used_bytes,
            vram_expert_count,
            zone_a_expert_count,
            ..NemoChonkTelemetry::default()
        };

        let inner = GpuRuntimeInner {
            ctx,
            ptx,
            stream,
            weights,
            token_embd,
            arena,
            vcache,
            slots,
            spec_snapshots,
            scratch,
            prefix_cache: Vec::new(),
            prefix_cache_bytes: 0,
            prefix_tick: 0,
            vram_total_bytes: vram_used,
        };

        Ok(Self {
            cfg,
            rt_cfg,
            backend: RuntimeBackend::Gpu(Box::new(inner)),
            pool,
            kv_pool,
            slot_tokens,
            pending_spec_slot: None,
            pending_spec_drafts: Vec::new(),
            pending_spec_inputs: Vec::new(),
            pending_spec_pre_h: Vec::new(),
            pending_spec_h: Vec::new(),
            telemetry,
            pending_step_metrics: RunnerStepMetrics::default(),
        })
    }

    pub fn open_cpu_fallback(
        gguf_path: &Path,
        rt_cfg: NemoChonkRuntimeConfig,
    ) -> Result<Self, String> {
        rt_cfg.validate()?;
        let model = GgufModel::open(gguf_path)
            .map_err(|e| format!("open GGUF {}: {e}", gguf_path.display()))?;
        let cfg = NemoChonkConfig::from_gguf(&model).map_err(|e| e.to_string())?;
        let tmap = NemoChonkTensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;
        let cpu_model = NemoChonkCpuModel::from_gguf_with_policy(
            &model,
            &cfg,
            &tmap,
            rt_cfg.zone_b_spill_max_mib == 0,
        )?;
        Self::from_cpu_model_cpu(cpu_model, rt_cfg)
    }

    pub fn from_cpu_model_cpu(
        cpu_model: NemoChonkCpuModel,
        rt_cfg: NemoChonkRuntimeConfig,
    ) -> Result<Self, String> {
        rt_cfg.validate()?;
        let cfg = cpu_model.cfg.clone();
        let mut slots = Vec::with_capacity(rt_cfg.max_slots);
        for _ in 0..rt_cfg.max_slots {
            slots.push(NemoChonkState::new(&cfg, rt_cfg.max_context)?);
        }
        let spec_snapshots: Vec<StateCheckpoint> = (0..=NEMOCHONK_MTP_MAX_DEPTH)
            .map(|_| slots[0].alloc_checkpoint())
            .collect();
        let spec_h_finals = vec![vec![0.0f32; cfg.n_embd]; NEMOCHONK_MTP_MAX_DEPTH + 1];
        let slot_last_h = vec![vec![0.0f32; cfg.n_embd]; rt_cfg.max_slots];
        let zone_a_used_bytes = cpu_model
            .arena
            .as_ref()
            .map_or(0, NemochonkCpuArena::used_bytes);
        let zone_a_expert_count = cpu_model
            .arena
            .as_ref()
            .map_or(0, NemochonkCpuArena::expert_count);

        let pool = if rt_cfg.cpu_threads > 1 {
            Some(PinnedWorkerPool::new(rt_cfg.cpu_threads))
        } else {
            None
        };
        let kv_pool = build_kv_pool(&cfg, &rt_cfg);
        let slot_tokens = vec![Vec::new(); rt_cfg.max_slots];

        let telemetry = NemoChonkTelemetry {
            active_isa: detect_active_isa(),
            gpu_active: false,
            vram_used_bytes: 0,
            zone_a_used_bytes,
            vram_expert_count: 0,
            zone_a_expert_count,
            ..NemoChonkTelemetry::default()
        };

        let inner = CpuRuntimeInner {
            model: cpu_model,
            slots,
            slot_last_h,
            spec_snapshots,
            spec_h_finals,
            prefix_cache: Vec::new(),
            prefix_cache_bytes: 0,
            prefix_tick: 0,
        };

        Ok(Self {
            cfg,
            rt_cfg,
            backend: RuntimeBackend::Cpu(Box::new(inner)),
            pool,
            kv_pool,
            slot_tokens,
            pending_spec_slot: None,
            pending_spec_drafts: Vec::new(),
            pending_spec_inputs: Vec::new(),
            pending_spec_pre_h: Vec::new(),
            pending_spec_h: Vec::new(),
            telemetry,
            pending_step_metrics: RunnerStepMetrics::default(),
        })
    }

    pub fn set_cuda_ctx_current(&self) -> Result<(), String> {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.ctx.set_current(),
            RuntimeBackend::Cpu(_) => Ok(()),
        }
    }

    #[inline]
    pub fn config(&self) -> &NemoChonkConfig {
        &self.cfg
    }

    #[inline]
    pub fn runtime_config(&self) -> &NemoChonkRuntimeConfig {
        &self.rt_cfg
    }

    #[inline]
    pub fn telemetry(&self) -> &NemoChonkTelemetry {
        &self.telemetry
    }

    #[inline]
    pub fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        core::mem::take(&mut self.pending_step_metrics)
    }

    pub fn flush_profile(&self) {}

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    #[inline]
    pub fn kv_window(&self) -> usize {
        self.rt_cfg.max_context
    }

    #[inline]
    pub fn kv_budget_blocks(&self) -> usize {
        self.kv_pool.max_dsa_blocks
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.rt_cfg.max_context
    }

    #[inline]
    pub fn vram_used_bytes(&self) -> usize {
        self.telemetry.vram_used_bytes
    }

    #[inline]
    pub fn vram_expert_count(&self) -> usize {
        self.telemetry.vram_expert_count
    }

    #[inline]
    pub fn zone_a_expert_count(&self) -> usize {
        self.telemetry.zone_a_expert_count
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        self.slot_tokens[slot].clear();
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                g.slots[slot].reset(&g.stream)?;
                g.stream.synchronize()
            }
            RuntimeBackend::Cpu(c) => {
                c.slots[slot].reset();
                c.slot_last_h[slot].fill(0.0);
                Ok(())
            }
        }
    }

    fn cpu_precision(&self) -> CpuMoePrecision {
        if self.rt_cfg.deterministic {
            CpuMoePrecision::ExactF32
        } else {
            CpuMoePrecision::FastQ8_1
        }
    }

    pub fn forward_token_with_trace(
        &mut self,
        slot: usize,
        token_id: u32,
        collect_checkpoints: bool,
    ) -> Result<GpuStepTrace, String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        let prec = self.cpu_precision();
        let pool_ref = self.pool.as_ref();
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let tr = forward_token_gpu(
                    &g.ptx,
                    &g.weights,
                    &g.token_embd,
                    g.arena.as_ref(),
                    &mut g.vcache,
                    &mut g.slots[slot],
                    &mut g.scratch,
                    pool_ref,
                    token_id,
                    prec,
                    collect_checkpoints,
                    &g.stream,
                )?;
                self.record_gpu_timings(&tr.timings);
                self.slot_tokens[slot].push(token_id as i32);
                Ok(tr)
            }
            RuntimeBackend::Cpu(c) => {
                let t0 = Instant::now();
                let out = forward_token_cpu_with_opts(
                    &c.model,
                    &mut c.slots[slot],
                    token_id,
                    prec,
                    pool_ref,
                )?;
                let us = t0.elapsed().as_micros() as u64;
                c.slot_last_h[slot].copy_from_slice(&out.h_final);
                self.slot_tokens[slot].push(token_id as i32);
                let mut moe_topk = BTreeMap::new();
                if collect_checkpoints {
                    for tr in &out.moe_traces {
                        moe_topk.insert(tr.layer, tr.topk.clone());
                    }
                }
                let mut checkpoints = BTreeMap::new();
                if collect_checkpoints {
                    checkpoints.insert("result_norm".to_string(), out.h_final.clone());
                    checkpoints.insert("result_output".to_string(), out.logits.clone());
                }
                let timings = GpuStepTimings {
                    cpu_moe_us: us,
                    zone_a_hits: (out.moe_traces.len() * self.cfg.n_expert_used) as u64,
                    zone_a_bytes_read: out.total_wdown_stats.bytes_read as u64,
                    wdown_skipped_cols: out.total_wdown_stats.skipped_cols as u64,
                    wdown_total_cols: out.total_wdown_stats.total_cols as u64,
                    ..GpuStepTimings::default()
                };
                self.record_gpu_timings(&timings);
                Ok(GpuStepTrace {
                    h_final: out.h_final,
                    logits: out.logits,
                    checkpoints,
                    moe_topk,
                    timings,
                })
            }
        }
    }

    pub fn forward_mtp_step(
        &mut self,
        slot: usize,
        token_id: u32,
        prev_h: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        let prec = self.cpu_precision();
        let pool_ref = self.pool.as_ref();
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let (h_out, logits, timings) = forward_mtp_step_gpu(
                    &g.ptx,
                    &g.weights,
                    &g.token_embd,
                    g.arena.as_ref(),
                    &g.vcache,
                    &mut g.slots[slot],
                    &mut g.scratch,
                    pool_ref,
                    token_id,
                    prev_h,
                    prec,
                    &g.stream,
                )?;
                self.record_gpu_timings(&timings);
                Ok((h_out, logits))
            }
            RuntimeBackend::Cpu(c) => {
                let out = forward_mtp_step_cpu_with_opts(
                    &c.model,
                    &mut c.slots[slot],
                    token_id,
                    prev_h,
                    prec,
                    pool_ref,
                )?;
                Ok((out.h_out, out.logits))
            }
        }
    }

    fn record_gpu_timings(&mut self, t: &GpuStepTimings) {
        self.telemetry.vram_hits = self.telemetry.vram_hits.saturating_add(t.vram_hits);
        self.telemetry.zone_a_hits = self.telemetry.zone_a_hits.saturating_add(t.zone_a_hits);
        self.telemetry.zone_a_bytes_read = self
            .telemetry
            .zone_a_bytes_read
            .saturating_add(t.zone_a_bytes_read);
        self.telemetry.wdown_skipped_cols = self
            .telemetry
            .wdown_skipped_cols
            .saturating_add(t.wdown_skipped_cols);
        self.telemetry.wdown_total_cols = self
            .telemetry
            .wdown_total_cols
            .saturating_add(t.wdown_total_cols);
        self.pending_step_metrics.vram_hits = self
            .pending_step_metrics
            .vram_hits
            .saturating_add(t.vram_hits);
        self.pending_step_metrics.cpu_misses = self
            .pending_step_metrics
            .cpu_misses
            .saturating_add(t.zone_a_hits);
        self.pending_step_metrics.attn_router_us = self
            .pending_step_metrics
            .attn_router_us
            .saturating_add(t.attn_router_us);
        self.pending_step_metrics.cpu_moe_us = self
            .pending_step_metrics
            .cpu_moe_us
            .saturating_add(t.cpu_moe_us);
        self.pending_step_metrics.gpu_moe_us = self
            .pending_step_metrics
            .gpu_moe_us
            .saturating_add(t.gpu_moe_us);
        self.pending_step_metrics.head_us = self
            .pending_step_metrics
            .head_us
            .saturating_add(t.head_us);
        self.pending_step_metrics.vcache_slots = self.telemetry.vram_expert_count as u64;
    }

    fn capture_spec_snapshot(&mut self, slot: usize, snap_idx: usize) -> Result<(), String> {
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => g
                .spec_snapshots
                .capture_from_slot(&g.ptx, &g.slots[slot], snap_idx, &g.stream),
            RuntimeBackend::Cpu(c) => {
                c.slots[slot].snapshot_into(&mut c.spec_snapshots[snap_idx])?;
                c.spec_h_finals[snap_idx].copy_from_slice(&c.slot_last_h[slot]);
                Ok(())
            }
        }
    }

    fn restore_spec_snapshot(
        &mut self,
        slot: usize,
        snap_idx: usize,
        new_len: usize,
    ) -> Result<(), String> {
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                g.spec_snapshots
                    .restore_to_slot(&g.ptx, &mut g.slots[slot], snap_idx, &g.stream)?;
                g.slots[slot].seq_len = new_len;
                g.stream.synchronize()
            }
            RuntimeBackend::Cpu(c) => {
                c.slots[slot].rollback_to(&c.spec_snapshots[snap_idx])?;
                c.slots[slot].seq_len = new_len;
                c.slot_last_h[slot].copy_from_slice(&c.spec_h_finals[snap_idx]);
                Ok(())
            }
        }
    }

    fn save_prefix_checkpoint(&mut self, slot: usize) -> Result<(), String> {
        let toks = self.slot_tokens[slot].clone();
        let n_tok = toks.len();
        if n_tok < 16 {
            return Ok(());
        }
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                if g.prefix_cache.iter().any(|e| e.tokens == toks) {
                    return Ok(());
                }
                let s = &g.slots[slot];
                let mut conv_states = Vec::with_capacity(s.gdp_conv_states.len());
                let mut s_states = Vec::with_capacity(s.gdp_s_states.len());
                let mut total_b = toks.len() * 4;
                for cb in &s.gdp_conv_states {
                    let mut host = vec![0.0f32; cb.bytes() / 4];
                    cb.download_async(&mut host, &g.stream)?;
                    total_b = total_b.saturating_add(cb.bytes());
                    conv_states.push(host);
                }
                for sb in &s.gdp_s_states {
                    let mut host = vec![0.0f32; sb.bytes() / 4];
                    sb.download_async(&mut host, &g.stream)?;
                    total_b = total_b.saturating_add(sb.bytes());
                    s_states.push(host);
                }
                let kv_row_b = match s.kv_quant {
                    NemoChonkKvQuant::F16 => self.cfg.head_dim * 2,
                    NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => {
                        (self.cfg.head_dim / 32) * 34
                    }
                };
                let idx_row_b = match s.kv_quant {
                    NemoChonkKvQuant::F16 => self.cfg.indexer_head_dim * 2,
                    NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => {
                        (self.cfg.indexer_head_dim / 32) * 34
                    }
                };
                let k_bytes = n_tok.saturating_mul(kv_row_b);
                let idx_bytes = n_tok.saturating_mul(idx_row_b);
                let mut mqa_k = Vec::with_capacity(s.mqa_k_caches.len());
                let mut mqa_v = Vec::with_capacity(s.mqa_v_caches.len());
                let mut mqa_idx_k = Vec::with_capacity(s.mqa_idx_k_caches.len());
                for i in 0..s.mqa_k_caches.len() {
                    let mut kh = vec![0u8; k_bytes];
                    let mut vh = vec![0u8; k_bytes];
                    let mut ih = vec![0u8; idx_bytes];
                    s.mqa_k_caches[i].download_at_async(0, &mut kh, &g.stream)?;
                    s.mqa_v_caches[i].download_at_async(0, &mut vh, &g.stream)?;
                    s.mqa_idx_k_caches[i].download_at_async(0, &mut ih, &g.stream)?;
                    total_b = total_b.saturating_add(k_bytes * 2 + idx_bytes);
                    mqa_k.push(kh);
                    mqa_v.push(vh);
                    mqa_idx_k.push(ih);
                }
                g.stream.synchronize()?;
                if total_b > MAX_PREFIX_CACHE_BYTES {
                    return Ok(());
                }
                while g.prefix_cache.len() >= MAX_PREFIX_CHECKPOINTS
                    || g.prefix_cache_bytes.saturating_add(total_b) > MAX_PREFIX_CACHE_BYTES
                {
                    if let Some((ev_idx, _)) = g
                        .prefix_cache
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.last_used_tick)
                    {
                        let removed = g.prefix_cache.remove(ev_idx);
                        g.prefix_cache_bytes =
                            g.prefix_cache_bytes.saturating_sub(removed.byte_size);
                    } else {
                        break;
                    }
                }
                g.prefix_tick = g.prefix_tick.saturating_add(1);
                g.prefix_cache_bytes = g.prefix_cache_bytes.saturating_add(total_b);
                g.prefix_cache.push(GpuPrefixEntry {
                    tokens: toks,
                    conv_states,
                    s_states,
                    mqa_k,
                    mqa_v,
                    mqa_idx_k,
                    last_h_final: s.last_h_final.clone(),
                    byte_size: total_b,
                    last_used_tick: g.prefix_tick,
                });
                Ok(())
            }
            RuntimeBackend::Cpu(c) => {
                if c.prefix_cache.iter().any(|e| e.tokens == toks) {
                    return Ok(());
                }
                let st_clone = c.slots[slot].clone();
                let total_b = st_clone.gdp_state_bytes_f32() + toks.len() * 4;
                while c.prefix_cache.len() >= MAX_PREFIX_CHECKPOINTS
                    || c.prefix_cache_bytes.saturating_add(total_b) > MAX_PREFIX_CACHE_BYTES
                {
                    if let Some((ev_idx, _)) = c
                        .prefix_cache
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.last_used_tick)
                    {
                        let removed = c.prefix_cache.remove(ev_idx);
                        c.prefix_cache_bytes =
                            c.prefix_cache_bytes.saturating_sub(removed.byte_size);
                    } else {
                        break;
                    }
                }
                c.prefix_tick = c.prefix_tick.saturating_add(1);
                c.prefix_cache_bytes = c.prefix_cache_bytes.saturating_add(total_b);
                c.prefix_cache.push(CpuPrefixEntry {
                    tokens: toks,
                    state: st_clone,
                    last_h_final: c.slot_last_h[slot].clone(),
                    byte_size: total_b,
                    last_used_tick: c.prefix_tick,
                });
                Ok(())
            }
        }
    }

    fn try_restore_prefix(&mut self, slot: usize, prompt_tokens: &[i32]) -> Result<usize, String> {
        if prompt_tokens.len() <= 1 {
            return Ok(0);
        }
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let best_idx = g
                    .prefix_cache
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        !e.tokens.is_empty()
                            && e.tokens.len() < prompt_tokens.len()
                            && prompt_tokens.starts_with(&e.tokens)
                    })
                    .max_by_key(|(_, e)| e.tokens.len())
                    .map(|(idx, _)| idx);
                let Some(idx) = best_idx else {
                    return Ok(0);
                };
                g.prefix_tick = g.prefix_tick.saturating_add(1);
                g.prefix_cache[idx].last_used_tick = g.prefix_tick;
                let cp = &g.prefix_cache[idx];
                let s = &mut g.slots[slot];
                for (dst, src) in s.gdp_conv_states.iter().zip(cp.conv_states.iter()) {
                    dst.upload_async(src, &g.stream)?;
                }
                for (dst, src) in s.gdp_s_states.iter().zip(cp.s_states.iter()) {
                    dst.upload_async(src, &g.stream)?;
                }
                for i in 0..s.mqa_k_caches.len() {
                    s.mqa_k_caches[i].upload_at_async(0, &cp.mqa_k[i], &g.stream)?;
                    s.mqa_v_caches[i].upload_at_async(0, &cp.mqa_v[i], &g.stream)?;
                    s.mqa_idx_k_caches[i].upload_at_async(0, &cp.mqa_idx_k[i], &g.stream)?;
                }
                g.stream.synchronize()?;
                s.seq_len = cp.tokens.len();
                s.mtp_seq_len = 0;
                s.last_h_final.copy_from_slice(&cp.last_h_final);
                self.slot_tokens[slot] = cp.tokens.clone();
                Ok(cp.tokens.len())
            }
            RuntimeBackend::Cpu(c) => {
                let best_idx = c
                    .prefix_cache
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        !e.tokens.is_empty()
                            && e.tokens.len() < prompt_tokens.len()
                            && prompt_tokens.starts_with(&e.tokens)
                    })
                    .max_by_key(|(_, e)| e.tokens.len())
                    .map(|(idx, _)| idx);
                let Some(idx) = best_idx else {
                    return Ok(0);
                };
                c.prefix_tick = c.prefix_tick.saturating_add(1);
                c.prefix_cache[idx].last_used_tick = c.prefix_tick;
                let cp = &c.prefix_cache[idx];
                c.slots[slot] = cp.state.clone();
                c.slot_last_h[slot].copy_from_slice(&cp.last_h_final);
                self.slot_tokens[slot] = cp.tokens.clone();
                Ok(cp.tokens.len())
            }
        }
    }

    pub fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        let (mut seq, _) = self.kv_pool.allocate_seq(&[])?;
        let slot = seq.swa_ring_id;
        self.reset_slot(slot)?;
        if let RuntimeBackend::Gpu(g) = &mut self.backend {
            g.slots[slot].in_use = true;
        }
        let cached = self.try_restore_prefix(slot, prompt_tokens)?;
        if cached > 0 {
            let _ = self.kv_pool.reserve_positions(&mut seq, cached)?;
            seq.cached_tokens = cached;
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
        if seq.seq_len > orig_len {
            self.kv_pool.rollback_seq(seq, orig_len);
        }
    }

    pub fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let _ = full_tokens;
        let slot = seq.swa_ring_id;
        if slot < self.rt_cfg.max_slots && self.slot_tokens[slot].len() >= 16 {
            let _ = self.save_prefix_checkpoint(slot);
        }
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        let slot = seq.swa_ring_id;
        if slot < self.rt_cfg.max_slots {
            if let RuntimeBackend::Gpu(g) = &mut self.backend {
                g.slots[slot].in_use = false;
            }
            self.slot_tokens[slot].clear();
        }
        self.kv_pool.free_seq(seq);
    }

    pub fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        _history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        let depth = max_draft
            .min(self.rt_cfg.mtp_draft_depth)
            .min(NEMOCHONK_MTP_MAX_DEPTH);
        if depth == 0 || !self.cfg.has_mtp() {
            return Ok(Vec::new());
        }
        let slot = seq.swa_ring_id;
        if slot >= self.rt_cfg.max_slots || anchor_pos + depth >= self.rt_cfg.max_context {
            return Ok(Vec::new());
        }
        let (saved_mtp_len, mut cur_h) = match &self.backend {
            RuntimeBackend::Gpu(g) => (g.slots[slot].mtp_seq_len, g.slots[slot].last_h_final.clone()),
            RuntimeBackend::Cpu(c) => (c.slots[slot].mtp_seq_len, c.slot_last_h[slot].clone()),
        };

        let mut cands = Vec::with_capacity(depth);
        let mut cur_tok = anchor_tok;
        for _ in 0..depth {
            let tok_u32 = u32::try_from(cur_tok)
                .map_err(|_| format!("negative MTP draft input token {cur_tok}"))?;
            let (h_out, logits) = self.forward_mtp_step(slot, tok_u32, &cur_h)?;
            let cand = sample_draft_candidate(&logits, sampling, rng_state)?;
            cur_tok = cand.token_id;
            cur_h = h_out;
            cands.push(cand);
        }

        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                g.slots[slot].mtp_seq_len = saved_mtp_len;
            }
            RuntimeBackend::Cpu(c) => {
                c.slots[slot].rollback_mtp_only(saved_mtp_len)?;
            }
        }

        self.telemetry.mtp_drafted = self
            .telemetry
            .mtp_drafted
            .saturating_add(cands.len() as u64);
        self.pending_spec_slot = Some(slot);
        self.pending_spec_drafts = cands.iter().map(|c| c.token_id).collect();
        self.pending_spec_inputs.clear();
        self.pending_spec_pre_h = match &self.backend {
            RuntimeBackend::Gpu(g) => g.slots[slot].last_h_final.clone(),
            RuntimeBackend::Cpu(c) => c.slot_last_h[slot].clone(),
        };
        self.pending_spec_h.clear();
        Ok(cands)
    }

    pub fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _rollback_from: usize,
    ) -> Result<(), String> {
        let slot = seq.swa_ring_id;
        let drafted_k = self.pending_spec_drafts.len();
        if self.pending_spec_slot == Some(slot) && drafted_k > 0 {
            if accepted_row < drafted_k {
                self.restore_spec_snapshot(slot, accepted_row, new_len)?;
                self.telemetry.mtp_rollbacks = self.telemetry.mtp_rollbacks.saturating_add(1);
            }
            if self.slot_tokens[slot].len() > new_len {
                self.slot_tokens[slot].truncate(new_len);
            }
            if self.cfg.has_mtp() && !self.pending_spec_pre_h.is_empty() {
                let inputs = core::mem::take(&mut self.pending_spec_inputs);
                let step_hs = core::mem::take(&mut self.pending_spec_h);
                let mut mtp_h = core::mem::take(&mut self.pending_spec_pre_h);
                let n_catchup = (accepted_row + 1).min(inputs.len()).min(step_hs.len());
                for r in 0..n_catchup {
                    if let Ok(tok_u) = u32::try_from(inputs[r]) {
                        let _ = self.forward_mtp_step(slot, tok_u, &mtp_h);
                    }
                    mtp_h = step_hs[r].clone();
                }
            }
        }
        if seq.seq_len > new_len {
            self.kv_pool.rollback_seq(seq, new_len);
        }
        self.pending_spec_slot = None;
        self.pending_spec_drafts.clear();
        self.pending_spec_inputs.clear();
        self.pending_spec_pre_h.clear();
        self.pending_spec_h.clear();
        Ok(())
    }

    pub fn notify_spec_outcome(&mut self, _drafted: usize, accepted: usize, _verify_ms: f32) {
        self.telemetry.mtp_accepted = self
            .telemetry
            .mtp_accepted
            .saturating_add(accepted as u64);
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
        if tokens.len() != positions.len() || tokens.len() != seq_states.len() {
            return Err("step_batch input slice length mismatch".to_string());
        }
        let is_prefill = tokens.len() > 1 && logit_rows.len() <= 1;
        let is_spec_verify = logit_rows.len() > 1
            && seq_states
                .iter()
                .all(|s| s.swa_ring_id == seq_states[0].swa_ring_id);
        let vocab = self.cfg.vocab_size;
        let mut out_logits = Vec::with_capacity(logit_rows.len().saturating_mul(vocab));

        for idx in 0..tokens.len() {
            let slot = seq_states[idx].swa_ring_id;
            let tok = u32::try_from(tokens[idx])
                .map_err(|_| format!("negative token id {} in step_batch", tokens[idx]))?;
            let prev_h_for_mtp = if !is_spec_verify
                && self.rt_cfg.mtp_draft_depth > 0
                && self.cfg.has_mtp()
            {
                match &self.backend {
                    RuntimeBackend::Gpu(g) if g.slots[slot].seq_len > 0 && g.slots[slot].mtp_seq_len < g.slots[slot].seq_len => {
                        Some(g.slots[slot].last_h_final.clone())
                    }
                    RuntimeBackend::Cpu(c) if c.slots[slot].seq_len > 0 && c.slots[slot].mtp_seq_len < c.slots[slot].seq_len => {
                        Some(c.slot_last_h[slot].clone())
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(prev_h) = prev_h_for_mtp {
                let _ = self.forward_mtp_step(slot, tok, &prev_h);
            }
            let tr = self.forward_token_with_trace(slot, tok, false)?;

            if is_spec_verify && idx <= NEMOCHONK_MTP_MAX_DEPTH {
                self.capture_spec_snapshot(slot, idx)?;
                self.pending_spec_inputs.push(tokens[idx]);
                self.pending_spec_h.push(tr.h_final.clone());
            }

            if is_prefill {
                self.telemetry.prefill_tokens = self.telemetry.prefill_tokens.saturating_add(1);
                let cur_len = self.slot_tokens[slot].len();
                if cur_len == 128 || (cur_len > 0 && cur_len % PREFIX_STRIDE_TOKENS == 0) {
                    let _ = self.save_prefix_checkpoint(slot);
                }
            } else {
                self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(1);
            }

            if logit_rows.contains(&idx) {
                out_logits.extend_from_slice(&tr.logits);
            }
        }
        Ok(out_logits)
    }

    pub fn generate_greedy_mtp(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        use_mtp: bool,
        mtp_depth: usize,
    ) -> Result<MtpGreedyRunResult, String> {
        self.generate_greedy_mtp_with_checkpoints(
            slot,
            prompt_tokens,
            max_new_tokens,
            use_mtp,
            mtp_depth,
            false,
        )
    }

    pub fn generate_greedy_mtp_with_checkpoints(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        use_mtp: bool,
        mtp_depth: usize,
        collect_prompt_checkpoints: bool,
    ) -> Result<MtpGreedyRunResult, String> {
        if prompt_tokens.is_empty() {
            return Err("generate_greedy_mtp requires non-empty prompt_tokens".to_string());
        }
        self.reset_slot(slot)?;
        let mut last_trace: Option<GpuStepTrace> = None;
        let mut prev_h_opt: Option<Vec<f32>> = None;
        let mut acc_checkpoints: BTreeMap<String, Vec<f32>> = BTreeMap::new();

        for (idx, &tok_i) in prompt_tokens.iter().enumerate() {
            let tok_u = u32::try_from(tok_i)
                .map_err(|_| format!("invalid prompt token {tok_i}"))?;
            let is_last = idx + 1 == prompt_tokens.len();
            if use_mtp && self.cfg.has_mtp() {
                if let Some(prev_h) = &prev_h_opt {
                    let _ = self.forward_mtp_step(slot, tok_u, prev_h)?;
                }
            }
            let tr = self.forward_token_with_trace(slot, tok_u, collect_prompt_checkpoints)?;
            prev_h_opt = Some(tr.h_final.clone());
            if collect_prompt_checkpoints {
                for (name, vals) in &tr.checkpoints {
                    if name.starts_with("l_out-") {
                        acc_checkpoints
                            .entry(name.clone())
                            .or_default()
                            .extend_from_slice(vals);
                    } else if is_last && (name == "result_norm" || name == "result_output") {
                        acc_checkpoints.insert(name.clone(), vals.clone());
                    }
                }
                for (&il, topk) in &tr.moe_topk {
                    let entry = acc_checkpoints
                        .entry(format!("ffn_moe_topk-{il}"))
                        .or_default();
                    for &(eid, _) in topk {
                        entry.push(eid as f32);
                    }
                }
            }
            if is_last {
                last_trace = Some(tr);
            }
        }

        let tr0 = last_trace.ok_or_else(|| "prompt forward produced no output".to_string())?;
        let step0_logits = tr0.logits;
        let checkpoints = if collect_prompt_checkpoints {
            acc_checkpoints
        } else {
            tr0.checkpoints
        };
        let moe_topk = tr0.moe_topk;
        let mut cur_h = tr0.h_final;

        let mut output_ids = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(MtpGreedyRunResult {
                output_ids,
                step0_logits,
                checkpoints,
                moe_topk,
                drafted_tokens: 0,
                accepted_tokens: 0,
                rollbacks: 0,
            });
        }

        let mut next_tok = argmax_f32(&step0_logits)?;
        output_ids.push(next_tok);
        let eff_depth = if use_mtp && self.cfg.has_mtp() {
            mtp_depth.min(NEMOCHONK_MTP_MAX_DEPTH)
        } else {
            0
        };
        let mut drafted_tokens = 0u64;
        let mut accepted_tokens = 0u64;
        let mut rollbacks = 0u64;

        while output_ids.len() < max_new_tokens {
            if eff_depth == 0 {
                let tr = self.forward_token_with_trace(slot, next_tok as u32, false)?;
                next_tok = argmax_f32(&tr.logits)?;
                cur_h = tr.h_final;
                output_ids.push(next_tok);
                continue;
            }

            let remaining = max_new_tokens - output_ids.len();
            let k = eff_depth.min(remaining);
            let saved_mtp_len = match &self.backend {
                RuntimeBackend::Gpu(g) => g.slots[slot].mtp_seq_len,
                RuntimeBackend::Cpu(c) => c.slots[slot].mtp_seq_len,
            };

            let mut drafts = Vec::with_capacity(k);
            let mut d_tok = next_tok;
            let mut d_h = cur_h.clone();
            for _ in 0..k {
                let (h_out, logits) = self.forward_mtp_step(slot, d_tok as u32, &d_h)?;
                let pred = argmax_f32(&logits)?;
                drafts.push(pred);
                d_tok = pred;
                d_h = h_out;
            }
            match &mut self.backend {
                RuntimeBackend::Gpu(g) => g.slots[slot].mtp_seq_len = saved_mtp_len,
                RuntimeBackend::Cpu(c) => c.slots[slot].rollback_mtp_only(saved_mtp_len)?,
            }
            drafted_tokens = drafted_tokens.saturating_add(k as u64);

            let base_seq_len = match &self.backend {
                RuntimeBackend::Gpu(g) => g.slots[slot].seq_len,
                RuntimeBackend::Cpu(c) => c.slots[slot].seq_len,
            };

            let mut verify_inputs = Vec::with_capacity(k + 1);
            verify_inputs.push(next_tok);
            verify_inputs.extend_from_slice(&drafts);

            let mut target_preds = Vec::with_capacity(k + 1);
            let mut step_hs = Vec::with_capacity(k + 1);
            for (r, &vt) in verify_inputs.iter().enumerate() {
                let tr = self.forward_token_with_trace(slot, vt as u32, false)?;
                self.capture_spec_snapshot(slot, r)?;
                target_preds.push(argmax_f32(&tr.logits)?);
                step_hs.push(tr.h_final);
            }

            let mut acc = 0usize;
            while acc < k && target_preds[acc] == drafts[acc] {
                acc += 1;
            }
            let bonus = target_preds[acc];
            accepted_tokens = accepted_tokens.saturating_add(acc as u64);

            if acc < k {
                let new_len = base_seq_len + 1 + acc;
                self.restore_spec_snapshot(slot, acc, new_len)?;
                if self.slot_tokens[slot].len() > new_len {
                    self.slot_tokens[slot].truncate(new_len);
                }
                rollbacks = rollbacks.saturating_add(1);
            }

            let mut mtp_h = cur_h;
            for r in 0..=acc {
                let _ = self.forward_mtp_step(slot, verify_inputs[r] as u32, &mtp_h)?;
                mtp_h = step_hs[r].clone();
            }
            cur_h = step_hs[acc].clone();

            for &d in drafts.iter().take(acc) {
                if output_ids.len() < max_new_tokens {
                    output_ids.push(d);
                }
            }
            if output_ids.len() < max_new_tokens {
                output_ids.push(bonus);
            }
            next_tok = bonus;
        }

        Ok(MtpGreedyRunResult {
            output_ids,
            step0_logits,
            checkpoints,
            moe_topk,
            drafted_tokens,
            accepted_tokens,
            rollbacks,
        })
    }
}
