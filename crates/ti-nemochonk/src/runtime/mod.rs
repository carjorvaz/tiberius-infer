pub mod cuda_graphs;
pub mod gpu_exec;
pub mod gpu_weights;
pub mod hybrid_graph;
pub mod span_gpu;
pub mod span_prefill;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_cuda::cublas::CublasHandle;
use ti_cuda::{CudaContext, CudaEvent, CudaStream};
use ti_engram::donor_bpe::DonorBpeTokenizer;
use ti_engram::graft::{
    CausalSuffixBridge, Ds41Q8EngramTable, EngramGraftMeta, NemoSandAdapterWeights,
    DS41_ENGRAM_N_COLS,
};
use ti_format::gguf::GgufModel;
use ti_format::lora::{validate_lora_scale, LoraAdapter};
use ti_format::ortho_proj::{
    validate_engram_alpha, validate_proj_strength, OrthoProjBasis, OrthoProjMode,
};
use ti_format::router_steer::{validate_steer_strength, RouterSteerBias, RouterSteerSpace};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_moe::dax_throttle::{
    DaxCachePriorConfig, DaxStepDecision, DaxThrottleConfig, DaxThrottleMode, DaxThrottleState,
};
use ti_moe::dual_reality::{
    apply_dual_reality_logits_in_place, evaluate_official_gate, DualRealityConfig,
    DualRealityGateDecision, DualRealityTelemetry,
};
use ti_moe::gdp_steer::{
    fnv1a64, CompiledGdpPrompt, GdpStateDelta, GdpStateGeometry, GdpSteerStats,
    GDP_STATE_FLAG_HAS_LAST_H, GDP_STATE_FLAG_HAS_MQA_KV,
};
use ti_moe::vcache_policy::{VcachePolicyConfig, DEFAULT_MIN_SLOTS_PER_LAYER};
use ti_sched::{
    compact_row_covers_top_p, compute_target_probs, DraftCandidate, LogitRow, RunnerStepMetrics,
    SamplingParams,
};

use crate::config::{
    elastic_kv_init_vram_bytes, elastic_kv_should_enable, greedy_argmax_readout_eligible,
    parse_nemochonk_shortlist_text, plan_nemochonk_memory_budget, NemoChonkBudgetInput,
    NemoChonkCachePriorMode, NemoChonkConfig, NemoChonkEngramConfig, NemoChonkKvQuant,
    NemoChonkRuntimeConfig, NemoChonkTensorMap, NC_KV_VMM_INIT_TOKENS,
    NEMOCHONK_DEFAULT_CUDA_OVERHEAD_MIB, NEMOCHONK_MTP_MAX_DEPTH,
};
use crate::cpu_moe::{CpuMoePrecision, NemochonkExpertProfiler};
use crate::forward_cpu::{
    forward_mtp_step_cpu_with_opts, forward_token_cpu_with_adapters,
    record_forward_output_into_profiler, CpuEngramStepInput, CpuForwardAdapters, NemoChonkCpuModel,
    RawWeightMatrix,
};
use crate::mtp::{AdaptiveMtpConfig, NemoChonkAdaptiveMtpGate};
use crate::ptx::{NcCompactLogitsWire, NemoChonkPtx, NC_HIST1024_MAX_CANDS, NC_LOGITS_TOPK_MAX};
use crate::repack_r4::{NemochonkCpuArena, OptaneDaxDirectStore};
use crate::state::{NemoChonkState, StateCheckpoint};
use crate::thermal::{parse_thermal_poll_interval_ms, OptaneThermalPoller};
use crate::tokenizer_tekken::TekkenTokenizer;
use crate::vcache::{load_nemochonk_expert_profile, NemoChonkVcache};

use cuda_graphs::NemoChonkDecodeGraphs;

pub use gpu_exec::{GpuBatchOutput, DECODE_BATCH_MAX, PREFILL_CHUNK_MAX};
use gpu_exec::{
    calibrate_mtp_routing_step_gpu, draft_mtp_greedy_gpu, draft_mtp_stochastic_gpu,
    extract_chunk_last_tok_residuals_gpu, forward_batch_gpu, forward_batch_gpu_with_adapters_ext,
    forward_mtp_kv_catchup_batch_gpu, forward_mtp_step_gpu, forward_token_gpu_with_adapters_ext,
    GpuBatchMode, GpuCpuMoeWork, GpuLogitReadout, GpuMtpDraftShortlist, GpuScratch, GpuSlotPool,
    GpuSpecSnapshots, GpuStepTimings, GpuStepTrace, PinnedBuf,
};
use gpu_weights::{
    alloc_tracked, estimate_engram_vram_bytes, load_gpu_and_cpu_arena_from_gguf,
    upload_gpu_from_cpu_model, GpuEngramGraft, GpuModelWeights,
};
use hybrid_graph::NcWholeStepResources;
use span_gpu::{forward_span_prefill_gpu_with_adapters, SpanPrefillGpuWorkspace};
use span_prefill::{
    max_borrowable_span_tokens_with_w_f16, SpanActSlabLayout, SpanPrefillConfig,
    MAX_SINGLE_PASS_SPAN_TOKENS,
};

const MAX_PREFIX_CHECKPOINTS: usize = 24;
const MAX_PREFIX_CACHE_BYTES: usize = 8 * 1024 * 1024 * 1024;
const PREFIX_CHECKPOINT_LENS: &[usize] = &[
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072,
];
const DEFAULT_PREFILL_SWAPS_PER_CHUNK: usize = 8;
const MAX_PREFILL_SWAPS_PER_CHUNK: usize = 64;
const MTP_POOL_ISOLATION_STRIDE_PAD: usize = 64;
pub const MAX_MTP_VRAM_WEIGHT: f64 = 16.0;
const THERMAL_EPOCH_MIN_MS: u64 = 25;
const THERMAL_HALT_SLEEP_MS: u64 = 250;
const MAX_THERMAL_HALT_WAIT_TICKS: usize = 480;
const MAX_THERMAL_PACE_SLEEP_US: u64 = 250_000;

#[derive(Clone, Debug, Default)]
pub struct NemoChonkTelemetry {
    pub active_isa: &'static str,
    pub gpu_active: bool,
    pub startup_ms: u64,
    pub vram_used_bytes: usize,
    pub zone_a_used_bytes: usize,
    pub vram_expert_count: usize,
    pub zone_a_expert_count: usize,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub gpu_trunk_us: u64,
    pub gdp_us: u64,
    pub attn_dsa_us: u64,
    pub gpu_moe_us: u64,
    pub cpu_moe_us: u64,
    pub overlap_saved_us: u64,
    pub head_us: u64,
    pub mtp_draft_us: u64,
    pub vram_hits: u64,
    pub zone_a_hits: u64,
    pub optane_hits: u64,
    pub vcache_promotes: u64,
    pub vcache_promote_us: u64,
    pub vcache_promote_bytes: u64,
    pub zone_a_bytes_read: u64,
    pub optane_bytes_read: u64,
    pub last_optane_read_mb_s: u32,
    pub last_optane_temp_c: i32,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub mtp_rollbacks: u64,
    pub wdown_skipped_cols: u64,
    pub wdown_total_cols: u64,
    pub engram_us: u64,
    pub engram_tokens_seen: u64,
    pub engram_dead_tokens: u64,
    pub engram_cache_hits: u64,
    pub engram_cache_misses: u64,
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
    adapter_key: u64,
    tokens: Vec<i32>,
    conv_states: Vec<Vec<f32>>,
    s_states: Vec<Vec<f32>>,
    mqa_k: Vec<Vec<u8>>,
    mqa_v: Vec<Vec<u8>>,
    mqa_idx_k: Vec<Vec<u8>>,
    mtp_k: Option<Vec<u8>>,
    mtp_v: Option<Vec<u8>>,
    mtp_idx_k: Option<Vec<u8>>,
    mtp_seq_len: usize,
    last_h_final: Vec<f32>,
    byte_size: usize,
    last_used_tick: u64,
}

struct CpuPrefixEntry {
    adapter_key: u64,
    tokens: Vec<i32>,
    state: NemoChonkState,
    last_h_final: Vec<f32>,
    byte_size: usize,
    last_used_tick: u64,
}

pub struct GpuRuntimeInner {
    pub cublas: Option<CublasHandle>,
    pub graphs: NemoChonkDecodeGraphs,
    pub whole_step: Option<NcWholeStepResources>,
    pub span_workspace: Option<SpanPrefillGpuWorkspace>,
    pub cpu_work: GpuCpuMoeWork,
    pub scratch: GpuScratch,
    pub spec_snapshots: GpuSpecSnapshots,
    pub slot_pool: GpuSlotPool,
    pub weights: GpuModelWeights,
    pub token_embd: RawWeightMatrix,
    pub arena: Option<NemochonkCpuArena>,
    pub dax_store: Option<OptaneDaxDirectStore>,
    pub vcache: NemoChonkVcache,
    pub mtp_shortlist: GpuMtpDraftShortlist,
    pub stream: CudaStream,
    pub ptx: NemoChonkPtx,
    prefix_cache: Vec<GpuPrefixEntry>,
    pub prefix_cache_bytes: usize,
    pub prefix_tick: u64,
    pub vram_total_bytes: usize,
    pub ctx: CudaContext,
}

impl Drop for GpuRuntimeInner {
    fn drop(&mut self) {
        let _ = self.ctx.set_current();
        let _ = self.stream.synchronize();
        if let Some(ws) = &self.whole_step {
            if let Some(co) = &ws.coexec {
                let _ = co.coexec_stream.synchronize();
            }
        }
        if let Some(ws) = &self.span_workspace {
            let _ = ws.dma_stream.synchronize();
        }
        let _ = self.graphs.invalidate(&self.stream);
        let _ = self.whole_step.take();
        let _ = self.span_workspace.take();
        let _ = self.cublas.take();
    }
}

pub struct CpuRuntimeInner {
    pub model: NemoChonkCpuModel,
    pub slots: Vec<NemoChonkState>,
    pub slot_last_h: Vec<Vec<f32>>,
    pub spec_snapshots: Vec<StateCheckpoint>,
    pub spec_h_finals: Vec<Vec<f32>>,
    pub profiler: Option<NemochonkExpertProfiler>,
    prefix_cache: Vec<CpuPrefixEntry>,
    pub prefix_cache_bytes: usize,
    pub prefix_tick: u64,
}

enum RuntimeBackend {
    Gpu(Box<GpuRuntimeInner>),
    Cpu(Box<CpuRuntimeInner>),
}

struct HostEngramState {
    tekken: TekkenTokenizer,
    donor_bpe: DonorBpeTokenizer,
    meta: EngramGraftMeta,
    bridge: CausalSuffixBridge,
    table: Ds41Q8EngramTable,
    adapter: NemoSandAdapterWeights,
    cfg: NemoChonkEngramConfig,
    h_rows_gpu: Option<PinnedBuf<f32>>,
    h_keep_gpu: Option<PinnedBuf<f32>>,
    h_alphas_gpu: Option<PinnedBuf<f32>>,
    h2d_done: Option<CudaEvent>,
    h2d_pending: bool,
    cpu_row: Vec<f32>,
    scratch_bytes: Vec<u8>,
    scratch_ds_ids: Vec<i32>,
    row_ids_batch: Vec<[u32; DS41_ENGRAM_N_COLS]>,
    keep_batch: Vec<f32>,
    alphas_batch: Vec<f32>,
}

impl HostEngramState {
    fn open_from_model(
        model: &GgufModel,
        cfg: &NemoChonkConfig,
        ecfg: &NemoChonkEngramConfig,
        ctx: Option<&CudaContext>,
        max_batch: usize,
    ) -> Result<Self, String> {
        ecfg.validate()?;
        let graft_dir = ecfg
            .graft_dir
            .as_deref()
            .ok_or_else(|| "NemoSand engram missing graft_dir".to_string())?;
        let engram_file = ecfg
            .engram_file
            .as_deref()
            .ok_or_else(|| "NemoSand engram missing engram_file".to_string())?;
        let donor_gguf = ecfg
            .donor_gguf
            .as_deref()
            .ok_or_else(|| "NemoSand engram missing donor_gguf".to_string())?;
        let tekken = TekkenTokenizer::from_gguf(model)?;
        let donor_bpe = DonorBpeTokenizer::from_gguf_path(donor_gguf)?;
        let meta = EngramGraftMeta::load_from_dir_and_gguf(graft_dir, Some(donor_gguf))?;
        let bridge = CausalSuffixBridge::new(ecfg.window, ecfg.think_bridge_mode)?;
        let table = Ds41Q8EngramTable::open(engram_file, ecfg.cache_slots)?;
        if meta.head_dim != table.head_dim() {
            return Err(format!(
                "NemoSand engram head_dim mismatch: meta={} table={}",
                meta.head_dim,
                table.head_dim()
            ));
        }
        meta.validate_against_table_rows(table.num_rows() as u64)?;
        let row_dim = table.row_dim();
        let adapter = NemoSandAdapterWeights::load_from_dir(
            graft_dir,
            cfg.n_embd,
            row_dim,
            cfg.wide_stream_count,
            &ecfg.stream_mask,
        )?;
        let cap_b = max_batch.max(1);
        let (h_rows_gpu, h_keep_gpu, h_alphas_gpu, h2d_done) = if let Some(c) = ctx {
            (
                Some(PinnedBuf::alloc_zeroed(c, cap_b.saturating_mul(row_dim))?),
                Some(PinnedBuf::alloc_zeroed(c, cap_b)?),
                Some(PinnedBuf::alloc_zeroed(c, cap_b)?),
                Some(c.new_event()?),
            )
        } else {
            (None, None, None, None)
        };
        Ok(Self {
            tekken,
            donor_bpe,
            meta,
            bridge,
            table,
            adapter,
            cfg: ecfg.clone(),
            h_rows_gpu,
            h_keep_gpu,
            h_alphas_gpu,
            h2d_done,
            h2d_pending: false,
            cpu_row: vec![0.0f32; row_dim],
            scratch_bytes: Vec::with_capacity(256),
            scratch_ds_ids: Vec::with_capacity(64),
            row_ids_batch: vec![[0u32; DS41_ENGRAM_N_COLS]; cap_b],
            keep_batch: vec![0.0f32; cap_b],
            alphas_batch: vec![0.0f32; cap_b],
        })
    }

    fn estimated_gpu_vram_bytes(&self, max_batch: usize) -> usize {
        let q8_b = self.adapter.w_kv_q8_0.len();
        let gate_b = self.adapter.w_gate_f32.len().saturating_mul(4);
        let rows_b = max_batch
            .saturating_mul(self.adapter.row_dim)
            .saturating_mul(4);
        let aux_b = max_batch
            .saturating_mul(8)
            .saturating_add(self.adapter.n_streams.saturating_mul(4));
        let raw = q8_b
            .saturating_add(gate_b)
            .saturating_add(rows_b)
            .saturating_add(aux_b);
        let align_2m = 2 * 1024 * 1024;
        raw.saturating_add(align_2m - 1) / align_2m * align_2m + align_2m
    }

    fn ensure_gpu_staging(&mut self, ctx: &CudaContext, max_batch: usize) -> Result<(), String> {
        let need_rows = max_batch.saturating_mul(self.adapter.row_dim);
        let needs_alloc = self
            .h_rows_gpu
            .as_ref()
            .is_none_or(|b| b.len() < need_rows)
            || self.h_keep_gpu.as_ref().is_none_or(|b| b.len() < max_batch)
            || self
                .h_alphas_gpu
                .as_ref()
                .is_none_or(|b| b.len() < max_batch)
            || self.h2d_done.is_none();
        if needs_alloc {
            if self.h2d_pending {
                if let Some(ref ev) = self.h2d_done {
                    let _ = ev.synchronize();
                }
                self.h2d_pending = false;
            }
            self.h_rows_gpu = Some(PinnedBuf::alloc_zeroed(ctx, need_rows)?);
            self.h_keep_gpu = Some(PinnedBuf::alloc_zeroed(ctx, max_batch)?);
            self.h_alphas_gpu = Some(PinnedBuf::alloc_zeroed(ctx, max_batch)?);
            self.h2d_done = Some(ctx.new_event()?);
        }
        if self.row_ids_batch.len() < max_batch {
            self.row_ids_batch
                .resize(max_batch, [0u32; DS41_ENGRAM_N_COLS]);
            self.keep_batch.resize(max_batch, 0.0);
            self.alphas_batch.resize(max_batch, 0.0);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_and_upload_gpu<'a>(
        &mut self,
        graft: &GpuEngramGraft,
        m: usize,
        mut item_fn: impl FnMut(usize) -> (&'a [i32], &'a [i32], usize, usize, f32),
        stream: &CudaStream,
        telemetry: &mut NemoChonkTelemetry,
    ) -> Result<bool, String> {
        if m == 0 {
            return Ok(false);
        }
        if m > graft.max_batch {
            return Err(format!(
                "HostEngramState::prepare_and_upload_gpu m={m} > graft.max_batch={}",
                graft.max_batch
            ));
        }
        if self.row_ids_batch.len() < m {
            self.row_ids_batch.resize(m, [0u32; DS41_ENGRAM_N_COLS]);
            self.keep_batch.resize(m, 0.0);
            self.alphas_batch.resize(m, 0.0);
        }
        let mut any_alpha = false;
        let t0 = Instant::now();
        let hits_before = self.table.cache_hits();
        let misses_before = self.table.cache_misses();
        let mut any_alive = false;
        let shuffled = self.cfg.shuffled_control;
        let shuffle_seed = self.cfg.shuffle_seed;
        for t in 0..m {
            let (prefix, tail, tail_pos, slot, alpha) = item_fn(t);
            self.alphas_batch[t] = alpha;
            if alpha == 0.0 {
                self.keep_batch[t] = 0.0;
                self.row_ids_batch[t].fill(0);
                continue;
            }
            any_alpha = true;
            telemetry.engram_tokens_seen = telemetry.engram_tokens_seen.saturating_add(1);
            let alive = self.bridge.bridge_split_to_rows(
                prefix,
                tail,
                tail_pos,
                |id| self.tekken.is_control_token(id),
                |id, buf| buf.extend_from_slice(&self.tekken.token_bytes(id, false)),
                &mut self.donor_bpe,
                &self.meta,
                shuffled,
                shuffle_seed,
                slot,
                &mut self.scratch_bytes,
                &mut self.scratch_ds_ids,
                &mut self.row_ids_batch[t],
            );
            if alive {
                self.keep_batch[t] = 1.0;
                any_alive = true;
            } else {
                self.keep_batch[t] = 0.0;
                telemetry.engram_dead_tokens = telemetry.engram_dead_tokens.saturating_add(1);
            }
        }
        if !any_alpha {
            return Ok(false);
        }
        if !any_alive {
            telemetry.engram_us = telemetry
                .engram_us
                .saturating_add(t0.elapsed().as_micros() as u64);
            return Ok(false);
        }
        if self.h2d_pending {
            if let Some(ref ev) = self.h2d_done {
                ev.synchronize()?;
            }
            self.h2d_pending = false;
        }
        let row_dim = self.table.row_dim();
        let h_rows = self
            .h_rows_gpu
            .as_mut()
            .ok_or_else(|| "HostEngramState missing GPU h_rows staging".to_string())?;
        let h_keep = self
            .h_keep_gpu
            .as_mut()
            .ok_or_else(|| "HostEngramState missing GPU h_keep staging".to_string())?;
        let h_alphas = self
            .h_alphas_gpu
            .as_mut()
            .ok_or_else(|| "HostEngramState missing GPU h_alphas staging".to_string())?;
        self.table.gather_batch_rows(
            &self.row_ids_batch[..m],
            &self.keep_batch[..m],
            &mut h_rows[..m * row_dim],
        )?;
        h_keep[..m].copy_from_slice(&self.keep_batch[..m]);
        h_alphas[..m].copy_from_slice(&self.alphas_batch[..m]);
        graft
            .d_rows
            .upload_at_async(0, &h_rows[..m * row_dim], stream)?;
        graft.d_keep.upload_at_async(0, &h_keep[..m], stream)?;
        graft.d_alphas.upload_at_async(0, &h_alphas[..m], stream)?;
        if let Some(ref ev) = self.h2d_done {
            ev.record(stream)?;
            self.h2d_pending = true;
        }
        telemetry.engram_cache_hits = telemetry
            .engram_cache_hits
            .saturating_add(self.table.cache_hits().saturating_sub(hits_before));
        telemetry.engram_cache_misses = telemetry
            .engram_cache_misses
            .saturating_add(self.table.cache_misses().saturating_sub(misses_before));
        telemetry.engram_us = telemetry
            .engram_us
            .saturating_add(t0.elapsed().as_micros() as u64);
        Ok(true)
    }

    fn prepare_cpu_single(
        &mut self,
        prefix: &[i32],
        tok: i32,
        slot: usize,
        alpha: f32,
        telemetry: &mut NemoChonkTelemetry,
    ) -> Result<Option<CpuEngramStepInput<'_>>, String> {
        if alpha == 0.0 {
            return Ok(None);
        }
        let t0 = Instant::now();
        let hits_before = self.table.cache_hits();
        let misses_before = self.table.cache_misses();
        telemetry.engram_tokens_seen = telemetry.engram_tokens_seen.saturating_add(1);
        let tail = [tok];
        let mut rids = [0u32; DS41_ENGRAM_N_COLS];
        let alive = self.bridge.bridge_split_to_rows(
            prefix,
            &tail,
            0,
            |id| self.tekken.is_control_token(id),
            |id, buf| buf.extend_from_slice(&self.tekken.token_bytes(id, false)),
            &mut self.donor_bpe,
            &self.meta,
            self.cfg.shuffled_control,
            self.cfg.shuffle_seed,
            slot,
            &mut self.scratch_bytes,
            &mut self.scratch_ds_ids,
            &mut rids,
        );
        if !alive {
            telemetry.engram_dead_tokens = telemetry.engram_dead_tokens.saturating_add(1);
            telemetry.engram_us = telemetry
                .engram_us
                .saturating_add(t0.elapsed().as_micros() as u64);
            return Ok(None);
        }
        self.table.gather_row(&rids, &mut self.cpu_row)?;
        telemetry.engram_cache_hits = telemetry
            .engram_cache_hits
            .saturating_add(self.table.cache_hits().saturating_sub(hits_before));
        telemetry.engram_cache_misses = telemetry
            .engram_cache_misses
            .saturating_add(self.table.cache_misses().saturating_sub(misses_before));
        telemetry.engram_us = telemetry
            .engram_us
            .saturating_add(t0.elapsed().as_micros() as u64);
        Ok(Some(CpuEngramStepInput {
            adapter: &self.adapter,
            engram_row: &self.cpu_row,
            stream_mask: &self.cfg.stream_mask,
            keep: 1.0,
            alpha,
            tau: self.cfg.tau,
            smooth_temp: self.cfg.smooth_temp,
        }))
    }
}

pub struct NemoChonkRuntime {
    cfg: NemoChonkConfig,
    rt_cfg: NemoChonkRuntimeConfig,
    backend: RuntimeBackend,
    pool: Option<PinnedWorkerPool>,
    kv_pool: PagedKvPool,
    slot_tokens: Vec<Vec<i32>>,
    slot_adapter_keys: Vec<u64>,
    slot_lora_scales: Vec<f32>,
    batch_lora_scales: Vec<f32>,
    slot_proj_scales: Vec<f32>,
    batch_proj_scales: Vec<f32>,
    default_proj_scale: f32,
    cpu_ortho_proj: Option<(OrthoProjBasis, OrthoProjMode)>,
    host_engram: Option<Box<HostEngramState>>,
    slot_engram_alphas: Vec<f32>,
    batch_engram_alphas: Vec<f32>,
    default_engram_alpha: f32,
    cpu_router_steer: Option<RouterSteerBias>,
    slot_steer_strengths: Vec<f32>,
    batch_steer_strengths: Vec<f32>,
    default_steer_strength: f32,
    dual_reality_cfg: DualRealityConfig,
    dual_reality_telemetry: DualRealityTelemetry,
    slot_decode_steps: Vec<usize>,
    slot_mtp_gates: Vec<NemoChonkAdaptiveMtpGate>,
    pending_spec_slot: Option<usize>,
    last_spec_slot: Option<usize>,
    last_m1_decode_slot: Option<usize>,
    pending_spec_drafts: Vec<i32>,
    pending_spec_inputs: Vec<i32>,
    pending_spec_pre_h: Vec<f32>,
    pending_spec_h: Vec<Vec<f32>>,
    record_profile_path: Option<PathBuf>,
    decode_swaps_per_step: usize,
    prefill_swaps_per_chunk: usize,
    layer_major_prefill_enabled: bool,
    span_prefill_cfg: SpanPrefillConfig,
    thermal_poller: Option<OptaneThermalPoller>,
    last_dax_epoch_at: Instant,
    last_dax_observed_bytes: u64,
    last_dax_state: DaxThrottleState,
    last_dax_cache_prior_active: bool,
    telemetry: NemoChonkTelemetry,
    pending_step_metrics: RunnerStepMetrics,
}

fn env_opt_bool(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    if matches!(s.as_str(), "0" | "false" | "no" | "off") {
        Some(false)
    } else if matches!(s.as_str(), "1" | "true" | "yes" | "on") {
        Some(true)
    } else {
        None
    }
}

fn env_opt_usize(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    s.parse::<usize>().ok().filter(|&v| v > 0)
}

fn next_span_radix_cap(cur_pos: usize, rem: usize, cap: usize) -> usize {
    let cap = cap.max(1);
    let max_len = rem.min(cap).max(1);
    if rem <= cap {
        return max_len;
    }
    let min_spans = rem.div_ceil(cap);
    let mut best: Option<usize> = None;
    for &target in PREFIX_CHECKPOINT_LENS {
        if target >= 512 && cur_pos < target && cur_pos.saturating_add(max_len) >= target {
            let step = target - cur_pos;
            let tail = rem.saturating_sub(step);
            if tail == 0 || 1usize.saturating_add(tail.div_ceil(cap)) <= min_spans {
                best = Some(step);
            }
        }
    }
    best.unwrap_or(max_len)
}

fn build_slot_mtp_gates(
    rt_cfg: &NemoChonkRuntimeConfig,
) -> Result<Vec<NemoChonkAdaptiveMtpGate>, String> {
    let adaptive_env = match std::env::var("TI_NEMOCHONK_ADAPTIVE_MTP") {
        Ok(raw) => {
            let s = raw.trim().to_ascii_lowercase();
            !matches!(s.as_str(), "0" | "false" | "no" | "off")
        }
        Err(_) => true,
    };
    let gate_cfg = AdaptiveMtpConfig {
        enabled: adaptive_env && !rt_cfg.deterministic && rt_cfg.mtp_draft_depth > 0,
        max_depth: rt_cfg.mtp_draft_depth.min(NEMOCHONK_MTP_MAX_DEPTH),
        ..AdaptiveMtpConfig::default()
    };
    let mut gates = Vec::with_capacity(rt_cfg.max_slots);
    for _ in 0..rt_cfg.max_slots {
        gates.push(NemoChonkAdaptiveMtpGate::new(gate_cfg)?);
    }
    Ok(gates)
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

fn env_record_profile_path() -> Option<PathBuf> {
    std::env::var("TI_NEMOCHONK_RECORD_PROFILE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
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

fn sample_draft_from_topk(
    vals: &[f32],
    idxs: &[i32],
    sampling: &SamplingParams,
    rng_state: &mut u64,
) -> Result<DraftCandidate, String> {
    let n = vals.len().min(idxs.len());
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let id = idxs[i];
        let v = vals[i];
        if id >= 0 && v.is_finite() {
            cands.push((id as usize, v));
        }
    }
    if cands.is_empty() {
        return Err("sample_draft_from_topk received no valid candidates".to_string());
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if sampling.temperature <= 0.0 || sampling.top_k == 1 {
        let tok = i32::try_from(cands[0].0)
            .map_err(|_| format!("topk token {} overflows i32", cands[0].0))?;
        return Ok(DraftCandidate {
            token_id: tok,
            q_dist: vec![(tok, 1.0)],
        });
    }
    let inv_t = 1.0f32 / sampling.temperature.max(1e-5);
    let max_l = cands[0].1;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(cands.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &cands {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        let tok = i32::try_from(cands[0].0)
            .map_err(|_| format!("topk token {} overflows i32", cands[0].0))?;
        return Ok(DraftCandidate {
            token_id: tok,
            q_dist: vec![(tok, 1.0)],
        });
    }
    let top_p = sampling.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / psum;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    probs.truncate(keep);
    let sub_sum: f64 = probs.iter().map(|x| x.1).sum();
    if sub_sum > 0.0 {
        for x in &mut probs {
            x.1 /= sub_sum;
        }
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

fn resolve_vcache_swap_budgets(
    rt_cfg: &NemoChonkRuntimeConfig,
    profile_prewarmed: bool,
) -> Result<(usize, usize), String> {
    if rt_cfg.deterministic {
        return Ok((0, 0));
    }
    let explicit_swaps_env = std::env::var("TI_NEMOCHONK_VCACHE_MAX_SWAPS")
        .ok()
        .filter(|s| !s.is_empty())
        .is_some();
    let decode_swaps = if profile_prewarmed && !explicit_swaps_env {
        0
    } else {
        rt_cfg.vcache_max_swaps
    };
    let prefill_swaps = match std::env::var("TI_NEMOCHONK_VCACHE_PREFILL_SWAPS")
        .ok()
        .filter(|s| !s.is_empty())
    {
        Some(raw) => {
            let v = raw.trim().parse::<usize>().map_err(|e| {
                format!("invalid TI_NEMOCHONK_VCACHE_PREFILL_SWAPS={raw:?}: {e}")
            })?;
            if v > MAX_PREFILL_SWAPS_PER_CHUNK {
                return Err(format!(
                    "TI_NEMOCHONK_VCACHE_PREFILL_SWAPS ({v}) exceeds max {MAX_PREFILL_SWAPS_PER_CHUNK}"
                ));
            }
            v
        }
        None => {
            if profile_prewarmed {
                DEFAULT_PREFILL_SWAPS_PER_CHUNK
            } else {
                rt_cfg.vcache_max_swaps
            }
        }
    };
    Ok((decode_swaps, prefill_swaps))
}

pub fn parse_mtp_vram_weight_env(
    raw: Option<&str>,
    mtp_draft_depth: usize,
) -> Result<f64, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(if mtp_draft_depth == 0 {
            0.0
        } else {
            (mtp_draft_depth as f64).min(MAX_MTP_VRAM_WEIGHT)
        });
    };
    let v = s
        .parse::<f64>()
        .map_err(|e| format!("invalid TI_NEMOCHONK_MTP_VRAM_WEIGHT={s:?}: {e}"))?;
    if !v.is_finite() || !(0.0..=MAX_MTP_VRAM_WEIGHT).contains(&v) {
        return Err(format!(
            "TI_NEMOCHONK_MTP_VRAM_WEIGHT ({v}) must be finite and in 0.0..={MAX_MTP_VRAM_WEIGHT}"
        ));
    }
    Ok(v)
}

pub fn build_nemochonk_layer_weights(cfg: &NemoChonkConfig, mtp_vram_weight: f64) -> Vec<f64> {
    let mut weights = Vec::new();
    for il in 0..cfg.block_count() {
        if cfg.mxfp4_expert_bytes(il).is_some() {
            if il >= cfg.n_layer {
                weights.push(mtp_vram_weight);
            } else {
                weights.push(1.0);
            }
        }
    }
    weights
}

pub fn resolve_vcache_min_floor_slots(
    n_expert: usize,
    active_layers: usize,
    vcache_vram_bytes: usize,
    mean_expert_bytes: usize,
    has_weighted_priority: bool,
) -> usize {
    let base = DEFAULT_MIN_SLOTS_PER_LAYER.min(n_expert);
    if !has_weighted_priority || active_layers == 0 || mean_expert_bytes == 0 {
        return base;
    }
    let est_total_slots = vcache_vram_bytes / mean_expert_bytes;
    let avg_per_layer = est_total_slots / active_layers;
    if avg_per_layer >= base.saturating_mul(2) {
        base
    } else {
        (avg_per_layer / 3).min(base).min(n_expert)
    }
}

fn ensure_gpu_slot_kv_capacity(
    g: &mut GpuRuntimeInner,
    slot: usize,
    needed_tokens: usize,
    vram_cap_bytes: usize,
    telemetry: &mut NemoChonkTelemetry,
) -> Result<(), String> {
    let need = g.slot_pool.slot_needed_vmm_chunks(slot, needed_tokens);
    if need == 0 {
        return Ok(());
    }
    let gran = g.slot_pool.vmm_granularity;
    if gran == 0 {
        return Ok(());
    }
    let free_vram = vram_cap_bytes.saturating_sub(g.vram_total_bytes);
    let fresh_chunks = (free_vram / gran).min(need);
    let shortfall = need - fresh_chunks;
    let mut donors = if shortfall > 0 {
        g.weights
            .vram_experts
            .shrink_vmm_for_kv(&mut g.vcache, shortfall, &g.stream)?
    } else {
        Vec::new()
    };
    if donors.len() < shortfall {
        let donated_cnt = donors.len();
        if donated_cnt > 0 {
            let _ = g
                .weights
                .vram_experts
                .regrow_vmm_from_kv(&mut g.vcache, donors);
            telemetry.vram_expert_count = g.weights.vram_experts.resident_experts;
        }
        return Err(format!(
            "elastic VMM KV grow for slot {slot} to {needed_tokens} tokens needs {need} chunks ({} MiB), only {} available (fresh={fresh_chunks}, vcache={donated_cnt})",
            (need.saturating_mul(gran)) >> 20,
            fresh_chunks.saturating_add(donated_cnt),
        ));
    }
    let mut fresh_added = 0usize;
    for _ in 0..fresh_chunks {
        match g.ctx.create_vmm_chunk(gran) {
            Ok(ch) => {
                donors.push(ch);
                fresh_added += 1;
            }
            Err(e) => {
                let _ = g
                    .weights
                    .vram_experts
                    .regrow_vmm_from_kv(&mut g.vcache, donors);
                telemetry.vram_expert_count = g.weights.vram_experts.resident_experts;
                return Err(e);
            }
        }
    }
    let mapped_res = g
        .slot_pool
        .grow_slot_vmm_to(&g.ctx, slot, needed_tokens, &mut donors);
    let leftover = donors.len();
    let mut dropped_chunks = 0usize;
    if leftover > 0 {
        let regrown = g
            .weights
            .vram_experts
            .regrow_vmm_from_kv(&mut g.vcache, donors)?;
        dropped_chunks = leftover.saturating_sub(regrown);
    }
    if fresh_added >= dropped_chunks {
        g.vram_total_bytes = g
            .vram_total_bytes
            .saturating_add((fresh_added - dropped_chunks).saturating_mul(gran));
    } else {
        g.vram_total_bytes = g
            .vram_total_bytes
            .saturating_sub((dropped_chunks - fresh_added).saturating_mul(gran));
    }
    telemetry.vram_used_bytes = g.vram_total_bytes;
    telemetry.vram_expert_count = g.weights.vram_experts.resident_experts;
    mapped_res.map(|_| ())
}

fn shrink_gpu_slot_kv_on_release(
    g: &mut GpuRuntimeInner,
    slot: usize,
    max_context: usize,
    telemetry: &mut NemoChonkTelemetry,
) -> Result<(), String> {
    if !g.slot_pool.vmm_kv_enabled {
        return Ok(());
    }
    let keep_tokens = if slot == 0 {
        max_context.min(NC_KV_VMM_INIT_TOKENS)
    } else {
        0
    };
    let freed = g.slot_pool.shrink_slot_vmm_to(slot, keep_tokens)?;
    if !freed.is_empty() {
        let total_freed = freed.len();
        let gran = g.slot_pool.vmm_granularity;
        let regrown = g
            .weights
            .vram_experts
            .regrow_vmm_from_kv(&mut g.vcache, freed)?;
        let dropped = total_freed.saturating_sub(regrown);
        if dropped > 0 {
            g.vram_total_bytes = g
                .vram_total_bytes
                .saturating_sub(dropped.saturating_mul(gran));
        }
        telemetry.vram_used_bytes = g.vram_total_bytes;
        telemetry.vram_expert_count = g.weights.vram_experts.resident_experts;
    }
    Ok(())
}

fn build_vcache_for_cfg(
    cfg: &NemoChonkConfig,
    rt_cfg: &NemoChonkRuntimeConfig,
    dense_vram_bytes: usize,
    token_embd_bytes: usize,
    total_routed_bytes: usize,
    vmm_gran_for_kv: Option<usize>,
) -> Result<(NemoChonkVcache, usize, usize, DaxThrottleConfig), String> {
    let mtp_weight_raw = std::env::var("TI_NEMOCHONK_MTP_VRAM_WEIGHT").ok();
    let mtp_vram_weight =
        parse_mtp_vram_weight_env(mtp_weight_raw.as_deref(), rt_cfg.mtp_draft_depth)?;
    let mut slot_strides = Vec::new();
    for il in 0..cfg.block_count() {
        if let Some(exp_b) = cfg.mxfp4_expert_bytes(il) {
            if il >= cfg.n_layer && rt_cfg.mtp_draft_depth > 0 && mtp_vram_weight > 0.0 {
                slot_strides.push(exp_b.saturating_add(MTP_POOL_ISOLATION_STRIDE_PAD));
            } else {
                slot_strides.push(exp_b);
            }
        }
    }
    let n_moe = slot_strides.len();
    if n_moe == 0 {
        return Err("NemoChonk model has zero MoE layers".to_string());
    }
    let mean_expert_bytes = slot_strides.iter().copied().sum::<usize>() / n_moe;
    let allow_optane_dax = cfg.variant() == crate::config::NemoChonkVariant::Flash422B;
    let gdp_bytes_per_slot = cfg.gdp_state_bytes_per_seq_f32();
    let spec_snap_count = if cfg.has_mtp() && rt_cfg.mtp_draft_depth > 0 {
        rt_cfg.mtp_draft_depth.min(NEMOCHONK_MTP_MAX_DEPTH) + 1
    } else {
        0
    };
    let spec_snap_bytes = gdp_bytes_per_slot.saturating_mul(spec_snap_count);
    let scratch_est = GpuScratch::estimate_vram_bytes(cfg, rt_cfg.max_context);
    let (plan_max_ctx, plan_max_slots, vmm_extra_pad) = if let Some(gran) = vmm_gran_for_kv {
        let init_ctx = rt_cfg.max_context.min(NC_KV_VMM_INIT_TOKENS).max(1);
        let init_kv_bytes =
            elastic_kv_init_vram_bytes(cfg, rt_cfg.kv_quant, rt_cfg.max_context, gran);
        let plan_kv_raw =
            init_ctx.saturating_mul(cfg.kv_and_indexer_bytes_per_tok(rt_cfg.kv_quant));
        let kv_round_pad = init_kv_bytes.saturating_sub(plan_kv_raw);
        let gdp_snapshots = if cfg.has_mtp() && rt_cfg.mtp_draft_depth > 0 {
            2usize
        } else {
            1usize
        };
        let extra_gdp = rt_cfg
            .max_slots
            .saturating_sub(1)
            .saturating_mul(gdp_snapshots)
            .saturating_mul(gdp_bytes_per_slot);
        let mut uniq_strides = slot_strides.clone();
        uniq_strides.sort_unstable();
        uniq_strides.dedup();
        let pool_round_pad = uniq_strides.len().saturating_mul(gran);
        (
            init_ctx,
            1usize,
            kv_round_pad
                .saturating_add(extra_gdp)
                .saturating_add(pool_round_pad),
        )
    } else {
        (rt_cfg.max_context, rt_cfg.max_slots, 0usize)
    };
    let scratch_vram_bytes = scratch_est
        .saturating_add(64usize * 1024 * 1024)
        .saturating_add(spec_snap_bytes)
        .saturating_add(vmm_extra_pad);

    let budget = plan_nemochonk_memory_budget(
        cfg,
        &NemoChonkBudgetInput {
            dense_vram_bytes,
            token_embd_host_bytes: token_embd_bytes,
            total_routed_bytes,
            mean_expert_bytes,
            max_context: plan_max_ctx,
            max_slots: plan_max_slots,
            kv_quant: rt_cfg.kv_quant,
            mtp_draft_depth: rt_cfg.mtp_draft_depth,
            vram_cap_bytes: rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024),
            zone_a_cap_bytes: rt_cfg.zone_a_cap_mib.saturating_mul(1024 * 1024),
            sys_ram_cap_bytes: rt_cfg.sys_ram_cap_mib.saturating_mul(1024 * 1024),
            zone_a_reserve_bytes: rt_cfg.zone_a_reserve_mib.saturating_mul(1024 * 1024),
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

    let mut initial_profile = rt_cfg
        .expert_profile_path
        .as_deref()
        .and_then(|p| load_nemochonk_expert_profile(p, n_moe, cfg.n_expert));
    if rt_cfg.mtp_draft_depth == 0 && cfg.has_mtp() {
        let n_trunk_moe = cfg.n_trunk_moe_layers();
        let trunk_end = n_trunk_moe.saturating_mul(cfg.n_expert);
        if let Some(prof) = initial_profile.as_mut() {
            if trunk_end < prof.len() {
                prof[trunk_end..].fill(0);
            }
        }
    }
    let (decode_swaps, prefill_swaps) =
        resolve_vcache_swap_budgets(rt_cfg, initial_profile.is_some())?;
    let freeze_swaps = rt_cfg.deterministic || (decode_swaps == 0 && prefill_swaps == 0);

    let layer_weights_vec = build_nemochonk_layer_weights(cfg, mtp_vram_weight);
    let use_layer_weights =
        cfg.has_mtp() && layer_weights_vec.len() == n_moe && (mtp_vram_weight - 1.0).abs() > 1e-12;
    let active_layers = if use_layer_weights {
        layer_weights_vec.iter().filter(|&&w| w > 0.0).count().max(1)
    } else {
        n_moe
    };
    let min_floor_slots = resolve_vcache_min_floor_slots(
        cfg.n_expert,
        active_layers,
        budget.vcache_vram_bytes,
        mean_expert_bytes,
        use_layer_weights || initial_profile.is_some(),
    );

    let vcache_cfg = VcachePolicyConfig {
        mode: rt_cfg.vcache_mode,
        min_floor_slots,
        max_swaps_per_layer: decode_swaps.max(prefill_swaps).clamp(1, 6),
        admit_min_score: 0.0,
        ema_decay_override: None,
        deterministic: freeze_swaps,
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

    let arena_exclusive = rt_cfg.resolve_arena_exclusive(allow_optane_dax);
    let zone_a_total_slots = if !allow_optane_dax {
        n_moe.saturating_mul(cfg.n_expert)
    } else {
        budget.zone_a_expert_slots
    };
    let mut cache_prior_cfg = if rt_cfg.deterministic || !allow_optane_dax {
        DaxCachePriorConfig::disabled()
    } else {
        match rt_cfg.cache_prior {
            NemoChonkCachePriorMode::Off => DaxCachePriorConfig::disabled(),
            NemoChonkCachePriorMode::Auto => DaxCachePriorConfig::default(),
            NemoChonkCachePriorMode::Force2Of2 => DaxCachePriorConfig::forced_2x(),
        }
    };
    if cache_prior_cfg.enabled && cache_prior_cfg.trigger_temp_c >= dax_cfg.throttle_temp_c {
        cache_prior_cfg.trigger_temp_c = dax_cfg.throttle_temp_c - 1;
        cache_prior_cfg.resume_temp_c = cache_prior_cfg
            .resume_temp_c
            .min(cache_prior_cfg.trigger_temp_c - 3);
    }

    let vcache = NemoChonkVcache::new_with_global_zone_a_weighted(
        &slot_strides,
        cfg.n_expert,
        budget.vcache_vram_bytes,
        zone_a_total_slots,
        allow_optane_dax,
        arena_exclusive,
        initial_profile.as_deref(),
        if use_layer_weights {
            Some(layer_weights_vec.as_slice())
        } else {
            None
        },
        vcache_cfg,
        dax_cfg,
        cache_prior_cfg,
    )?;
    Ok((vcache, decode_swaps, prefill_swaps, dax_cfg))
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

fn kv_row_bytes_for_quant(dim: usize, kv_quant: NemoChonkKvQuant) -> usize {
    match kv_quant {
        NemoChonkKvQuant::F16 => dim.saturating_mul(2),
        NemoChonkKvQuant::Q8_0 | NemoChonkKvQuant::Int8 => (dim / 32).saturating_mul(34),
    }
}

fn should_checkpoint_prefix_len(prev_len: usize, cur_len: usize) -> bool {
    for &target in PREFIX_CHECKPOINT_LENS {
        if prev_len < target && cur_len >= target {
            return true;
        }
    }
    false
}

enum NcReadoutPlan {
    Full,
    GreedyArgmax,
    CompactTopK64 {
        inv_temps: Vec<f32>,
        top_k: usize,
    },
    Hist1024 {
        inv_temps: Vec<f32>,
        top_ps: Vec<f32>,
        top_ks: Vec<u32>,
    },
}

impl NcReadoutPlan {
    fn for_sampling(
        row_sampling: &[&SamplingParams],
        hist1024_enabled: bool,
        gpu_greedy_argmax: bool,
    ) -> Self {
        if row_sampling.is_empty() {
            return Self::Full;
        }
        if row_sampling.iter().all(|sp| {
            greedy_argmax_readout_eligible(
                gpu_greedy_argmax,
                sp.temperature,
                sp.top_k,
                sp.has_penalties(),
                sp.has_contrastive_beta(),
            )
        }) {
            return Self::GreedyArgmax;
        }
        let wants_hist1024 = hist1024_enabled
            && row_sampling.iter().any(|sp| {
                !sp.has_penalties()
                    && sp.temperature > 0.0
                    && ((sp.top_k == 0 && sp.top_p < 1.0)
                        || (sp.top_k > NC_LOGITS_TOPK_MAX && sp.top_k <= NC_HIST1024_MAX_CANDS))
            });
        if wants_hist1024 {
            let mut inv_temps = Vec::with_capacity(row_sampling.len());
            let mut top_ps = Vec::with_capacity(row_sampling.len());
            let mut top_ks = Vec::with_capacity(row_sampling.len());
            for sp in row_sampling {
                if sp.has_penalties() || sp.temperature <= 0.0 || sp.top_k == 1 {
                    inv_temps.push(0.0f32);
                    top_ps.push(1.0f32);
                    top_ks.push(1u32);
                } else {
                    inv_temps.push(1.0f32 / sp.temperature.max(1e-5));
                    top_ps.push(sp.top_p.clamp(1e-6, 1.0));
                    top_ks.push(sp.top_k.min(u32::MAX as usize) as u32);
                }
            }
            return Self::Hist1024 {
                inv_temps,
                top_ps,
                top_ks,
            };
        }
        if row_sampling
            .iter()
            .all(|sp| sp.has_penalties() || sp.top_k > NC_LOGITS_TOPK_MAX)
        {
            return Self::Full;
        }
        let mut inv_temps = Vec::with_capacity(row_sampling.len());
        let mut max_k = 1usize;
        for sp in row_sampling {
            if sp.has_penalties()
                || sp.top_k > NC_LOGITS_TOPK_MAX
                || sp.temperature <= 0.0
                || sp.top_k == 1
            {
                inv_temps.push(0.0f32);
            } else {
                inv_temps.push(1.0f32 / sp.temperature.max(1e-5));
                let req_k = if sp.top_k == 0 {
                    NC_LOGITS_TOPK_MAX
                } else {
                    sp.top_k.min(NC_LOGITS_TOPK_MAX)
                };
                if req_k > max_k {
                    max_k = req_k;
                }
            }
        }
        Self::CompactTopK64 {
            inv_temps,
            top_k: max_k,
        }
    }

    #[inline]
    fn as_readout(&self) -> GpuLogitReadout<'_> {
        match self {
            Self::Full => GpuLogitReadout::Full,
            Self::GreedyArgmax => GpuLogitReadout::GreedyArgmax,
            Self::CompactTopK64 { inv_temps, top_k } => GpuLogitReadout::CompactWithZ {
                inv_temps,
                top_k: *top_k,
            },
            Self::Hist1024 {
                inv_temps,
                top_ps,
                top_ks,
            } => GpuLogitReadout::Hist1024 {
                inv_temps,
                top_ps,
                top_ks,
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_planned_logit_rows(
    plan: &NcReadoutPlan,
    compact_wires: &[NcCompactLogitsWire],
    argmax_ids: &[u32],
    full_logits: &[f32],
    row_sampling: &[&SamplingParams],
    sc: &mut GpuScratch,
    vocab: usize,
    stream: &CudaStream,
) -> Result<Vec<LogitRow>, String> {
    match plan {
        NcReadoutPlan::Full => {
            let n_rows = if vocab > 0 {
                full_logits.len() / vocab
            } else {
                0
            };
            let mut out = Vec::with_capacity(n_rows);
            for i in 0..n_rows {
                out.push(LogitRow::Full(
                    full_logits[i * vocab..(i + 1) * vocab].to_vec(),
                ));
            }
            Ok(out)
        }
        NcReadoutPlan::GreedyArgmax => {
            if argmax_ids.len() != row_sampling.len() {
                return Err(format!(
                    "finalize_planned_logit_rows argmax_ids len {} != row_sampling len {}",
                    argmax_ids.len(),
                    row_sampling.len()
                ));
            }
            let mut out = Vec::with_capacity(argmax_ids.len());
            for &id in argmax_ids {
                let tok = id as usize;
                if tok >= vocab {
                    return Err(format!(
                        "finalize_planned_logit_rows argmax id {tok} >= vocab {vocab}"
                    ));
                }
                out.push(LogitRow::Compact(vec![(tok, 0.0f32)]));
            }
            Ok(out)
        }
        NcReadoutPlan::CompactTopK64 { .. } => {
            if compact_wires.len() != row_sampling.len() {
                return Err(format!(
                    "finalize_planned_logit_rows wires len {} != row_sampling len {}",
                    compact_wires.len(),
                    row_sampling.len()
                ));
            }
            let mut out = Vec::with_capacity(compact_wires.len());
            for (local_idx, (wire, &sp)) in compact_wires.iter().zip(row_sampling.iter()).enumerate() {
                let (pairs, sum_exp_all) = wire.to_pairs_and_z(vocab);
                if !sp.has_penalties()
                    && sp.top_k <= NC_LOGITS_TOPK_MAX
                    && compact_row_covers_top_p(&pairs, sp, sum_exp_all)
                {
                    out.push(LogitRow::CompactWithZ { pairs, sum_exp_all });
                } else {
                    let full = sc.download_single_logit_row(local_idx, vocab, stream)?;
                    out.push(LogitRow::Full(full));
                }
            }
            Ok(out)
        }
        NcReadoutPlan::Hist1024 { .. } => {
            let n_rows = row_sampling.len();
            if n_rows > sc.h_hist_out.len() {
                return Err(format!(
                    "finalize_planned_logit_rows hist1024 rows {n_rows} > cap {}",
                    sc.h_hist_out.len()
                ));
            }
            let mut unpacked = Vec::with_capacity(n_rows);
            for i in 0..n_rows {
                unpacked.push(sc.h_hist_out[i].to_pairs_and_z(vocab));
            }
            let mut out = Vec::with_capacity(n_rows);
            for (local_idx, (item, &sp)) in unpacked.into_iter().zip(row_sampling.iter()).enumerate() {
                match item {
                    Some((pairs, sum_exp_all))
                        if !sp.has_penalties()
                            && compact_row_covers_top_p(&pairs, sp, sum_exp_all) =>
                    {
                        out.push(LogitRow::CompactWithZ { pairs, sum_exp_all });
                    }
                    _ => {
                        let full = sc.download_single_logit_row(local_idx, vocab, stream)?;
                        out.push(LogitRow::Full(full));
                    }
                }
            }
            Ok(out)
        }
    }
}

impl NemoChonkRuntime {
    pub fn open(gguf_path: &Path, rt_cfg: NemoChonkRuntimeConfig) -> Result<Self, String> {
        let t_start = Instant::now();
        rt_cfg.validate()?;
        let model = GgufModel::open(gguf_path)
            .map_err(|e| format!("open GGUF {}: {e}", gguf_path.display()))?;
        let cfg = NemoChonkConfig::from_gguf(&model).map_err(|e| e.to_string())?;
        let tmap = NemoChonkTensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;

        let ctx = CudaContext::new(0)?;
        let ptx = NemoChonkPtx::load(&ctx)?;
        let stream = ctx.new_stream()?;
        let pool = if rt_cfg.cpu_threads > 1 {
            Some(PinnedWorkerPool::new(rt_cfg.cpu_threads))
        } else {
            None
        };

        let lora_adapter = match &rt_cfg.lora_path {
            Some(lp) => Some(LoraAdapter::open(lp)?),
            None => None,
        };
        let lora_est_bytes = lora_adapter
            .as_ref()
            .map_or(0, LoraAdapter::total_2d_fp32_bytes);
        let engram_max_batch = rt_cfg.max_context.min(PREFILL_CHUNK_MAX).max(DECODE_BATCH_MAX);
        let host_engram = if rt_cfg.engram.is_configured() {
            Some(Box::new(HostEngramState::open_from_model(
                &model,
                &cfg,
                &rt_cfg.engram,
                Some(&ctx),
                engram_max_batch,
            )?))
        } else {
            None
        };
        let engram_est_bytes = host_engram.as_ref().map_or(0, |he| {
            estimate_engram_vram_bytes(&cfg, engram_max_batch)
                .max(he.estimated_gpu_vram_bytes(engram_max_batch))
        });
        let router_steer_bias = match &rt_cfg.router_steer_path {
            Some(sp) => Some(RouterSteerBias::load(sp)?),
            None => None,
        };
        let steer_est_bytes = router_steer_bias.as_ref().map_or(0, |b| {
            b.active_layer_count()
                .saturating_mul(cfg.n_expert)
                .saturating_mul(4)
        });
        let dense_vram_bytes = tmap
            .effective_vram_dense_bytes_for_mode(
                rt_cfg.effective_trunk_quant(),
                rt_cfg.trunk_q4k_head,
            )
            .saturating_add(lora_est_bytes)
            .saturating_add(engram_est_bytes)
            .saturating_add(steer_est_bytes);
        let allow_optane_dax = cfg.variant() == crate::config::NemoChonkVariant::Flash422B;
        let arena_exclusive = rt_cfg.resolve_arena_exclusive(allow_optane_dax);
        let can_evict_vram = !arena_exclusive || allow_optane_dax;
        let vmm_gran = ctx.vmm_granularity()?;
        let use_vmm_kv = elastic_kv_should_enable(
            rt_cfg.kv_grow,
            rt_cfg.max_slots,
            rt_cfg.max_context,
            vmm_gran,
            can_evict_vram,
        );
        let vmm_gran_for_kv = if use_vmm_kv { vmm_gran } else { None };
        let (vcache, decode_swaps, prefill_swaps, dax_cfg) = build_vcache_for_cfg(
            &cfg,
            &rt_cfg,
            dense_vram_bytes,
            tmap.token_embd_bytes,
            tmap.total_routed_bytes,
            vmm_gran_for_kv,
        )?;
        let use_vmm_kv = use_vmm_kv && vcache.can_evict_vram_without_copy();

        let vram_cap_bytes = rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let strict_node0 = rt_cfg.zone_b_spill_max_mib == 0;

        let (mut weights, token_embd, arena, dax_store) = load_gpu_and_cpu_arena_from_gguf(
            &ctx,
            &ptx,
            &stream,
            &model,
            &cfg,
            &tmap,
            &vcache,
            vram_cap_bytes,
            strict_node0,
            rt_cfg.effective_trunk_quant(),
            rt_cfg.trunk_q4k_head,
            dax_cfg,
            rt_cfg.hugetlb_1g,
            rt_cfg.sparse_wdown,
            use_vmm_kv,
            pool.as_ref(),
        )?;
        if let Some(ref adapter) = lora_adapter {
            let _ = weights.attach_lora(&ctx, &stream, adapter, vram_cap_bytes)?;
        }
        if let Some(ref bias) = router_steer_bias {
            weights.attach_router_steer(&ctx, &stream, bias, vram_cap_bytes)?;
        }

        Self::finish_gpu_init(
            ctx,
            ptx,
            stream,
            weights,
            token_embd,
            arena,
            dax_store,
            vcache,
            pool,
            host_engram,
            rt_cfg,
            use_vmm_kv,
            decode_swaps,
            prefill_swaps,
            t_start.elapsed().as_millis() as u64,
        )
    }

    pub fn from_cpu_model_gpu(
        cpu_model: &NemoChonkCpuModel,
        rt_cfg: NemoChonkRuntimeConfig,
    ) -> Result<Self, String> {
        let t_start = Instant::now();
        rt_cfg.validate()?;
        let cfg = &cpu_model.cfg;
        let ctx = CudaContext::new(0)?;
        let ptx = NemoChonkPtx::load(&ctx)?;
        let stream = ctx.new_stream()?;
        let pool = if rt_cfg.cpu_threads > 1 {
            Some(PinnedWorkerPool::new(rt_cfg.cpu_threads))
        } else {
            None
        };

        let mut slot_strides = Vec::new();
        for il in 0..cfg.block_count() {
            if let Some(exp_b) = cfg.mxfp4_expert_bytes(il) {
                slot_strides.push(exp_b);
            }
        }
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
                max_swaps_per_layer: rt_cfg.vcache_max_swaps.clamp(1, 6),
                admit_min_score: 0.0,
                ema_decay_override: None,
                deterministic: rt_cfg.deterministic || rt_cfg.vcache_max_swaps == 0,
            },
            DaxThrottleConfig::default(),
        )?;

        let vram_cap_bytes = rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let (weights, token_embd, arena) = upload_gpu_from_cpu_model(
            &ctx,
            &ptx,
            &stream,
            cpu_model,
            &vcache,
            vram_cap_bytes,
            rt_cfg.sparse_wdown,
        )?;

        let (decode_swaps, prefill_swaps) = resolve_vcache_swap_budgets(&rt_cfg, false)?;
        Self::finish_gpu_init(
            ctx,
            ptx,
            stream,
            weights,
            token_embd,
            arena,
            None,
            vcache,
            pool,
            None,
            rt_cfg,
            false,
            decode_swaps,
            prefill_swaps,
            t_start.elapsed().as_millis() as u64,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_gpu_init(
        ctx: CudaContext,
        ptx: NemoChonkPtx,
        stream: CudaStream,
        mut weights: GpuModelWeights,
        token_embd: RawWeightMatrix,
        arena: Option<NemochonkCpuArena>,
        dax_store: Option<OptaneDaxDirectStore>,
        vcache: NemoChonkVcache,
        pool: Option<PinnedWorkerPool>,
        mut host_engram: Option<Box<HostEngramState>>,
        rt_cfg: NemoChonkRuntimeConfig,
        use_vmm_kv: bool,
        decode_swaps_per_step: usize,
        prefill_swaps_per_chunk: usize,
        startup_ms: u64,
    ) -> Result<Self, String> {
        let cfg = weights.cfg.clone();
        let vram_cap_bytes = rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let mut vram_used = weights.vram_weight_bytes;
        let cublas = CublasHandle::new().ok();

        let slot_pool = GpuSlotPool::allocate(
            &ctx,
            &stream,
            &cfg,
            rt_cfg.max_slots,
            rt_cfg.max_context,
            rt_cfg.kv_quant,
            use_vmm_kv,
            &mut vram_used,
            vram_cap_bytes,
        )?;

        let spec_snap_count = if cfg.has_mtp() && rt_cfg.mtp_draft_depth > 0 {
            rt_cfg.mtp_draft_depth.min(NEMOCHONK_MTP_MAX_DEPTH) + 1
        } else {
            0
        };
        let spec_snapshots = GpuSpecSnapshots::allocate(
            &ctx,
            &stream,
            &cfg,
            spec_snap_count,
            &mut vram_used,
            vram_cap_bytes,
        )?;

        let scratch = GpuScratch::allocate(
            &ctx,
            &cfg,
            rt_cfg.max_context,
            weights.vram_experts.max_exp_up_bytes,
            weights.vram_experts.max_exp_dn_bytes,
            &mut vram_used,
            vram_cap_bytes,
        )?;
        if let Some(ref mut he) = host_engram {
            he.ensure_gpu_staging(&ctx, scratch.max_batch)?;
            let added = weights.attach_engram_graft(
                &ctx,
                &stream,
                &he.adapter,
                &he.cfg.stream_mask,
                scratch.max_batch,
                scratch.max_ff,
                scratch.max_q8_cols,
                he.cfg.tau,
                he.cfg.smooth_temp,
                vram_cap_bytes,
            )?;
            vram_used = vram_used.saturating_add(added);
            if vram_used > vram_cap_bytes {
                return Err(format!(
                    "NemoSand VRAM budget exceeded: {} MiB > cap {} MiB",
                    vram_used >> 20,
                    vram_cap_bytes >> 20
                ));
            }
        }
        let cpu_work = GpuCpuMoeWork::allocate(&ctx, &cfg, scratch.max_batch)?;
        if vcache.allow_optane_dax()
            && rt_cfg.cache_prior != NemoChonkCachePriorMode::Off
            && !rt_cfg.deterministic
        {
            weights.vram_experts.ensure_resident_masks(
                &ctx,
                &stream,
                &vcache,
                weights.moe_layer_indices.len(),
                &mut vram_used,
                vram_cap_bytes,
            )?;
        }
        let mtp_shortlist = if let Some(ref sl_path) = rt_cfg.draft_shortlist_path {
            let raw = std::fs::read_to_string(sl_path).map_err(|e| {
                format!(
                    "read NemoChonk draft shortlist {}: {e}",
                    sl_path.display()
                )
            })?;
            let h_ids = parse_nemochonk_shortlist_text(&raw, cfg.vocab_size)?;
            let d_ids = alloc_tracked(
                &ctx,
                h_ids.len().saturating_mul(4),
                &mut vram_used,
                vram_cap_bytes,
            )?;
            d_ids.upload_async(&h_ids, &stream)?;
            GpuMtpDraftShortlist::Custom { h_ids, d_ids }
        } else if rt_cfg.mtp_shortlist_vocab > 0 && rt_cfg.mtp_shortlist_vocab < cfg.vocab_size {
            GpuMtpDraftShortlist::Prefix(rt_cfg.mtp_shortlist_vocab)
        } else {
            GpuMtpDraftShortlist::Full
        };
        let want_whole_graph = rt_cfg.use_cuda_graphs
            && match env_opt_bool("TI_NEMOCHONK_WHOLE_GRAPH") {
                Some(v) => v,
                None => ctx.can_use_stream_mem_ops_v1(),
            };
        let whole_step = if want_whole_graph && stream.probe_stream_mem_ops_graph_safe(&ctx) {
            weights.vram_experts.ensure_vram_table(
                &ctx,
                &stream,
                &vcache,
                weights.moe_layer_indices.len(),
                cfg.n_expert,
                &mut vram_used,
                vram_cap_bytes,
            )?;
            NcWholeStepResources::allocate_if_supported(
                &ctx,
                &stream,
                &cfg,
                &weights,
                true,
                rt_cfg.miss_coexec,
                rt_cfg.sparse_wdown,
                &mut vram_used,
                vram_cap_bytes,
            )?
        } else {
            None
        };
        stream.synchronize()?;

        let zone_a_used_bytes = arena.as_ref().map_or(0, NemochonkCpuArena::used_bytes);
        let zone_a_expert_count = arena.as_ref().map_or(0, NemochonkCpuArena::expert_count);
        let vram_expert_count = weights.vram_experts.resident_experts;
        eprintln!(
            "[nemochonk] zone_a_budget: cap_mib={} reserve_mib={} used_mib={} experts={} arena_excl={}",
            rt_cfg.zone_a_cap_mib,
            rt_cfg.zone_a_reserve_mib,
            zone_a_used_bytes / (1024 * 1024),
            zone_a_expert_count,
            vcache.arena_exclusive(),
        );
        eprintln!(
            "[nemochonk] kv_vmm: enabled={} gran_kib={} mapped_kv_mib={} vcache_vmm_pools={} vram_experts={}",
            slot_pool.vmm_kv_enabled,
            slot_pool.vmm_granularity / 1024,
            slot_pool.mapped_kv_bytes() / (1024 * 1024),
            weights.vram_experts.pool_bufs.iter().filter(|p| p.is_vmm()).count(),
            vram_expert_count,
        );
        let mtp_moe_idx = cfg.n_trunk_moe_layers();
        if cfg.has_mtp() && mtp_moe_idx < vcache.n_moe_layers() {
            let (mtp_vram, mtp_za, mtp_opt) = vcache.count_layer_tiers(mtp_moe_idx);
            eprintln!(
                "[nemochonk] mtp_vcache: blk={} moe_idx={} vram={} zone_a={} optane={}",
                cfg.n_layer, mtp_moe_idx, mtp_vram, mtp_za, mtp_opt
            );
        }

        let kv_pool = build_kv_pool(&cfg, &rt_cfg);
        let slot_tokens = vec![Vec::new(); rt_cfg.max_slots];
        let slot_adapter_keys = vec![0u64; rt_cfg.max_slots];
        let slot_lora_scales = vec![0.0f32; rt_cfg.max_slots];
        let slot_proj_scales = vec![0.0f32; rt_cfg.max_slots];
        let slot_engram_alphas = vec![0.0f32; rt_cfg.max_slots];
        let slot_steer_strengths = vec![0.0f32; rt_cfg.max_slots];
        let default_engram_alpha = if host_engram.is_some() && rt_cfg.engram.default_on {
            rt_cfg.engram.alpha
        } else {
            0.0
        };
        let slot_mtp_gates = build_slot_mtp_gates(&rt_cfg)?;
        let graphs = NemoChonkDecodeGraphs::new(rt_cfg.use_cuda_graphs);
        let layer_major_prefill_enabled = rt_cfg.layer_major_prefill
            || env_opt_bool("TI_NEMOCHONK_LAYER_MAJOR_PREFILL").unwrap_or(false);
        let mut span_prefill_cfg = if layer_major_prefill_enabled {
            SpanPrefillConfig::single_pass_24k()
        } else {
            SpanPrefillConfig::default()
        };
        if let Some(toks) = env_opt_usize("TI_NEMOCHONK_SPAN_TOKENS") {
            span_prefill_cfg.span_tokens =
                toks.clamp(span_prefill_cfg.min_tokens, MAX_SINGLE_PASS_SPAN_TOKENS);
        }

        let mut vcache = vcache;
        let mut dax_store = dax_store;
        let thermal_poller = if vcache.allow_optane_dax() && !rt_cfg.deterministic {
            let poll_ms_raw = std::env::var("TI_NEMOCHONK_THERMAL_POLL_MS").ok();
            let poll_ms = parse_thermal_poll_interval_ms(poll_ms_raw.as_deref())?;
            let poller = OptaneThermalPoller::spawn(poll_ms)?;
            let snap = poller.snapshot();
            eprintln!(
                "[nemochonk] optane_thermal_poller: live={} dimms={} max_temp={}C media_all_ok={} poll_ms={}",
                snap.live_sensor,
                snap.dimm_count,
                snap.max_temp_c,
                snap.media_all_ok,
                poller.poll_interval_ms(),
            );
            Some(poller)
        } else {
            None
        };
        let mut initial_optane_temp_c = 0i32;
        let mut initial_optane_read_mb_s = 0u32;
        if let Some(ref poller) = thermal_poller {
            let snap = poller.snapshot();
            if snap.live_sensor {
                initial_optane_temp_c = snap.max_temp_c;
                let epoch_ms = vcache.dax_throttle().config().epoch_ms.max(1);
                let dec =
                    vcache.observe_dax_epoch(0, epoch_ms, snap.max_temp_c, snap.media_all_ok);
                if let Some(ref mut dax) = dax_store {
                    let _ = dax.observe_epoch(0, epoch_ms, snap.max_temp_c, snap.media_all_ok);
                }
                initial_optane_read_mb_s = dec.window_read_mb_per_s;
                let st = vcache.dax_throttle().state();
                let cp = vcache.cache_prior_decision().cache_prior_active;
                if st != DaxThrottleState::Nominal || cp {
                    eprintln!(
                        "[nemochonk] dax_thermal: Nominal -> {:?} (optane={}C, media_ok={}, cache_prior={}, bw={}MB/s, pace_us={})",
                        st,
                        snap.max_temp_c,
                        snap.media_all_ok,
                        cp,
                        dec.window_read_mb_per_s,
                        dec.pace_delay_us,
                    );
                }
            }
        }
        let last_dax_state = vcache.dax_throttle().state();
        let last_dax_cache_prior_active = vcache.cache_prior_decision().cache_prior_active;
        let last_dax_observed_bytes = dax_store
            .as_ref()
            .map_or(0, OptaneDaxDirectStore::total_optane_bytes_read);

        let telemetry = NemoChonkTelemetry {
            active_isa: detect_active_isa(),
            gpu_active: true,
            startup_ms,
            vram_used_bytes: vram_used,
            zone_a_used_bytes,
            vram_expert_count,
            zone_a_expert_count,
            last_optane_read_mb_s: initial_optane_read_mb_s,
            last_optane_temp_c: initial_optane_temp_c,
            ..NemoChonkTelemetry::default()
        };

        let inner = GpuRuntimeInner {
            ctx,
            cublas,
            ptx,
            stream,
            weights,
            token_embd,
            arena,
            dax_store,
            vcache,
            mtp_shortlist,
            slot_pool,
            spec_snapshots,
            scratch,
            cpu_work,
            graphs,
            whole_step,
            span_workspace: None,
            prefix_cache: Vec::new(),
            prefix_cache_bytes: 0,
            prefix_tick: 0,
            vram_total_bytes: vram_used,
        };

        let slot_decode_steps = vec![0usize; slot_tokens.len()];
        Ok(Self {
            cfg,
            rt_cfg,
            backend: RuntimeBackend::Gpu(Box::new(inner)),
            pool,
            kv_pool,
            slot_tokens,
            slot_adapter_keys,
            slot_lora_scales,
            batch_lora_scales: Vec::new(),
            slot_proj_scales,
            batch_proj_scales: Vec::new(),
            default_proj_scale: 0.0,
            cpu_ortho_proj: None,
            host_engram,
            slot_engram_alphas,
            batch_engram_alphas: Vec::new(),
            default_engram_alpha,
            cpu_router_steer: None,
            slot_steer_strengths,
            batch_steer_strengths: Vec::new(),
            default_steer_strength: 0.0,
            dual_reality_cfg: DualRealityConfig::default(),
            dual_reality_telemetry: DualRealityTelemetry::default(),
            slot_decode_steps,
            slot_mtp_gates,
            pending_spec_slot: None,
            last_spec_slot: None,
            last_m1_decode_slot: None,
            pending_spec_drafts: Vec::new(),
            pending_spec_inputs: Vec::new(),
            pending_spec_pre_h: Vec::new(),
            pending_spec_h: Vec::new(),
            record_profile_path: env_record_profile_path(),
            decode_swaps_per_step,
            prefill_swaps_per_chunk,
            layer_major_prefill_enabled,
            span_prefill_cfg,
            thermal_poller,
            last_dax_epoch_at: Instant::now(),
            last_dax_observed_bytes,
            last_dax_state,
            last_dax_cache_prior_active,
            telemetry,
            pending_step_metrics: RunnerStepMetrics::default(),
        })
    }

    pub fn open_cpu_fallback(
        gguf_path: &Path,
        rt_cfg: NemoChonkRuntimeConfig,
    ) -> Result<Self, String> {
        let t_start = Instant::now();
        rt_cfg.validate()?;
        let model = GgufModel::open(gguf_path)
            .map_err(|e| format!("open GGUF {}: {e}", gguf_path.display()))?;
        let cfg = NemoChonkConfig::from_gguf(&model).map_err(|e| e.to_string())?;
        let tmap = NemoChonkTensorMap::from_gguf(&model, &cfg).map_err(|e| e.to_string())?;
        let pool = if rt_cfg.cpu_threads > 1 {
            Some(PinnedWorkerPool::new(rt_cfg.cpu_threads))
        } else {
            None
        };
        let mut cpu_model = NemoChonkCpuModel::from_gguf_with_pool(
            &model,
            &cfg,
            &tmap,
            rt_cfg.zone_b_spill_max_mib == 0,
            pool.as_ref(),
        )?;
        if let Some(ref lp) = rt_cfg.lora_path {
            let adapter = LoraAdapter::open(lp)?;
            let _ = cpu_model.attach_lora(&adapter)?;
        }
        let host_engram = if rt_cfg.engram.is_configured() {
            Some(Box::new(HostEngramState::open_from_model(
                &model,
                &cfg,
                &rt_cfg.engram,
                None,
                DECODE_BATCH_MAX,
            )?))
        } else {
            None
        };
        let cpu_router_steer = match &rt_cfg.router_steer_path {
            Some(sp) => Some(RouterSteerBias::load(sp)?),
            None => None,
        };
        let mut rt = Self::from_cpu_model_cpu_with_pool(cpu_model, rt_cfg, pool)?;
        if host_engram.is_some() && rt.rt_cfg.engram.default_on {
            rt.default_engram_alpha = rt.rt_cfg.engram.alpha;
        }
        rt.host_engram = host_engram;
        rt.cpu_router_steer = cpu_router_steer;
        rt.telemetry.startup_ms = t_start.elapsed().as_millis() as u64;
        Ok(rt)
    }

    pub fn from_cpu_model_cpu(
        cpu_model: NemoChonkCpuModel,
        rt_cfg: NemoChonkRuntimeConfig,
    ) -> Result<Self, String> {
        let pool = if rt_cfg.cpu_threads > 1 {
            Some(PinnedWorkerPool::new(rt_cfg.cpu_threads))
        } else {
            None
        };
        Self::from_cpu_model_cpu_with_pool(cpu_model, rt_cfg, pool)
    }

    fn from_cpu_model_cpu_with_pool(
        cpu_model: NemoChonkCpuModel,
        rt_cfg: NemoChonkRuntimeConfig,
        pool: Option<PinnedWorkerPool>,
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
        let profiler = NemochonkExpertProfiler::new(&cfg).ok();

        let kv_pool = build_kv_pool(&cfg, &rt_cfg);
        let slot_tokens = vec![Vec::new(); rt_cfg.max_slots];
        let slot_adapter_keys = vec![0u64; rt_cfg.max_slots];
        let slot_lora_scales = vec![0.0f32; rt_cfg.max_slots];
        let slot_proj_scales = vec![0.0f32; rt_cfg.max_slots];
        let slot_engram_alphas = vec![0.0f32; rt_cfg.max_slots];
        let slot_steer_strengths = vec![0.0f32; rt_cfg.max_slots];
        let slot_mtp_gates = build_slot_mtp_gates(&rt_cfg)?;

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
            profiler,
            prefix_cache: Vec::new(),
            prefix_cache_bytes: 0,
            prefix_tick: 0,
        };

        let slot_decode_steps = vec![0usize; slot_tokens.len()];
        Ok(Self {
            cfg,
            rt_cfg,
            backend: RuntimeBackend::Cpu(Box::new(inner)),
            pool,
            kv_pool,
            slot_tokens,
            slot_adapter_keys,
            slot_lora_scales,
            batch_lora_scales: Vec::new(),
            slot_proj_scales,
            batch_proj_scales: Vec::new(),
            default_proj_scale: 0.0,
            cpu_ortho_proj: None,
            host_engram: None,
            slot_engram_alphas,
            batch_engram_alphas: Vec::new(),
            default_engram_alpha: 0.0,
            cpu_router_steer: None,
            slot_steer_strengths,
            batch_steer_strengths: Vec::new(),
            default_steer_strength: 0.0,
            dual_reality_cfg: DualRealityConfig::default(),
            dual_reality_telemetry: DualRealityTelemetry::default(),
            slot_decode_steps,
            slot_mtp_gates,
            pending_spec_slot: None,
            last_spec_slot: None,
            last_m1_decode_slot: None,
            pending_spec_drafts: Vec::new(),
            pending_spec_inputs: Vec::new(),
            pending_spec_pre_h: Vec::new(),
            pending_spec_h: Vec::new(),
            record_profile_path: env_record_profile_path(),
            decode_swaps_per_step: 0,
            prefill_swaps_per_chunk: 0,
            layer_major_prefill_enabled: false,
            span_prefill_cfg: SpanPrefillConfig::default(),
            thermal_poller: None,
            last_dax_epoch_at: Instant::now(),
            last_dax_observed_bytes: 0,
            last_dax_state: DaxThrottleState::Nominal,
            last_dax_cache_prior_active: false,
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
    pub fn is_gpu_active(&self) -> bool {
        matches!(self.backend, RuntimeBackend::Gpu(_))
    }

    pub fn hist1024_sampling(&self) -> bool {
        self.rt_cfg.hist1024_sampling
    }

    pub fn set_record_profile_path(&mut self, path: Option<PathBuf>) {
        self.record_profile_path = path;
    }

    #[inline]
    pub fn has_lora(&self) -> bool {
        self.lora_pair_count() > 0
    }

    #[inline]
    pub fn lora_hash(&self) -> u64 {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.lora_hash,
            RuntimeBackend::Cpu(c) => c.model.lora_hash,
        }
    }

    #[inline]
    pub fn lora_pair_count(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.lora_pair_count,
            RuntimeBackend::Cpu(c) => c.model.lora_pair_count,
        }
    }

    pub fn attach_lora(&mut self, adapter: &LoraAdapter) -> Result<usize, String> {
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let prev_lora_b = g.weights.lora_vram_bytes;
                let attached = g.weights.attach_lora(&g.ctx, &g.stream, adapter, vram_cap_bytes)?;
                g.graphs.invalidate(&g.stream)?;
                g.prefix_cache.clear();
                g.prefix_cache_bytes = 0;
                g.vram_total_bytes = g
                    .vram_total_bytes
                    .saturating_sub(prev_lora_b)
                    .saturating_add(g.weights.lora_vram_bytes);
                self.telemetry.vram_used_bytes = g.vram_total_bytes;
                Ok(attached)
            }
            RuntimeBackend::Cpu(c) => {
                let attached = c.model.attach_lora(adapter)?;
                c.prefix_cache.clear();
                c.prefix_cache_bytes = 0;
                Ok(attached)
            }
        }
    }

    pub fn set_slot_lora_scale(&mut self, slot: usize, scale: f32) -> Result<(), String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!(
                "set_slot_lora_scale slot {slot} >= max_slots {}",
                self.rt_cfg.max_slots
            ));
        }
        let s = validate_lora_scale(scale)?;
        if s != 0.0 && !self.has_lora() {
            return Err("non-zero lora_scale requested with no LoRA adapter loaded".to_string());
        }
        self.slot_lora_scales[slot] = s;
        Ok(())
    }

    pub fn set_batch_lora_scales(&mut self, row_lora_scales: &[f32]) {
        self.batch_lora_scales.clear();
        self.batch_lora_scales.extend_from_slice(row_lora_scales);
    }

    #[inline]
    pub fn has_ortho_proj(&self) -> bool {
        self.ortho_proj_active_layers() > 0
    }

    #[inline]
    pub fn ortho_proj_hash(&self) -> u64 {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.ortho_proj_hash,
            RuntimeBackend::Cpu(_) => self
                .cpu_ortho_proj
                .as_ref()
                .map_or(0, |(b, _)| b.proj_hash_u64()),
        }
    }

    #[inline]
    pub fn ortho_proj_mode(&self) -> OrthoProjMode {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.ortho_proj_mode,
            RuntimeBackend::Cpu(_) => self
                .cpu_ortho_proj
                .as_ref()
                .map_or(OrthoProjMode::HalfSpace, |(_, m)| *m),
        }
    }

    #[inline]
    pub fn ortho_proj_active_layers(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.ortho_proj_active_layers,
            RuntimeBackend::Cpu(_) => self
                .cpu_ortho_proj
                .as_ref()
                .map_or(0, |(b, _)| b.active_layer_count()),
        }
    }

    #[inline]
    pub fn ortho_proj_vram_bytes(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.ortho_proj_vram_bytes,
            RuntimeBackend::Cpu(_) => 0,
        }
    }

    pub fn attach_ortho_proj(
        &mut self,
        basis: &OrthoProjBasis,
        mode_override: Option<OrthoProjMode>,
    ) -> Result<(), String> {
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let prev_b = g.weights.ortho_proj_vram_bytes;
                g.weights.attach_ortho_proj(
                    &g.ctx,
                    &g.stream,
                    basis,
                    mode_override,
                    vram_cap_bytes,
                )?;
                g.graphs.invalidate(&g.stream)?;
                g.prefix_cache.clear();
                g.prefix_cache_bytes = 0;
                g.vram_total_bytes = g
                    .vram_total_bytes
                    .saturating_sub(prev_b)
                    .saturating_add(g.weights.ortho_proj_vram_bytes);
                self.telemetry.vram_used_bytes = g.vram_total_bytes;
                Ok(())
            }
            RuntimeBackend::Cpu(c) => {
                if basis.hidden_dim != self.cfg.n_embd {
                    return Err(format!(
                        "NemoChonkRuntime::attach_ortho_proj hidden_dim {} != {}",
                        basis.hidden_dim, self.cfg.n_embd
                    ));
                }
                let mode = basis.effective_mode(mode_override);
                self.cpu_ortho_proj = Some((basis.clone(), mode));
                c.prefix_cache.clear();
                c.prefix_cache_bytes = 0;
                Ok(())
            }
        }
    }

    pub fn clear_ortho_proj(&mut self) {
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let prev_b = g.weights.ortho_proj_vram_bytes;
                g.weights.clear_ortho_proj();
                let _ = g.graphs.invalidate(&g.stream);
                g.prefix_cache.clear();
                g.prefix_cache_bytes = 0;
                g.vram_total_bytes = g.vram_total_bytes.saturating_sub(prev_b);
                self.telemetry.vram_used_bytes = g.vram_total_bytes;
            }
            RuntimeBackend::Cpu(c) => {
                self.cpu_ortho_proj = None;
                c.prefix_cache.clear();
                c.prefix_cache_bytes = 0;
            }
        }
        self.default_proj_scale = 0.0;
        self.batch_proj_scales.clear();
        for s in &mut self.slot_proj_scales {
            *s = 0.0;
        }
    }

    pub fn set_default_proj_scale(&mut self, scale: f32) -> Result<(), String> {
        let s = validate_proj_strength(scale)?;
        if s != 0.0 && !self.has_ortho_proj() {
            return Err("non-zero decensor_strength requested with no ortho_proj basis loaded".to_string());
        }
        self.default_proj_scale = s;
        Ok(())
    }

    pub fn set_slot_proj_scale(&mut self, slot: usize, scale: f32) -> Result<(), String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!(
                "set_slot_proj_scale slot {slot} >= max_slots {}",
                self.rt_cfg.max_slots
            ));
        }
        let s = validate_proj_strength(scale)?;
        if s != 0.0 && !self.has_ortho_proj() {
            return Err("non-zero decensor_strength requested with no ortho_proj basis loaded".to_string());
        }
        self.slot_proj_scales[slot] = s;
        Ok(())
    }

    pub fn set_batch_proj_scales(&mut self, row_proj_scales: &[f32]) {
        self.batch_proj_scales.clear();
        self.batch_proj_scales.extend_from_slice(row_proj_scales);
    }

    #[inline]
    fn effective_slot_proj_scale(&self, slot: usize) -> f32 {
        let s = self.slot_proj_scales.get(slot).copied().unwrap_or(0.0);
        if s != 0.0 {
            s
        } else {
            self.default_proj_scale
        }
    }

    #[inline]
    pub fn has_engram_graft(&self) -> bool {
        self.host_engram.is_some()
    }

    #[inline]
    pub fn engram_hash(&self) -> u64 {
        self.host_engram
            .as_ref()
            .map_or(0, |he| he.adapter.adapter_hash_u64)
    }

    #[inline]
    pub fn engram_tau(&self) -> f32 {
        self.host_engram.as_ref().map_or(0.0, |he| he.cfg.tau)
    }

    #[inline]
    pub fn engram_smooth_temp(&self) -> f32 {
        self.host_engram
            .as_ref()
            .map_or(0.0, |he| he.cfg.smooth_temp)
    }

    #[inline]
    pub fn engram_shuffled(&self) -> bool {
        self.host_engram
            .as_ref()
            .is_some_and(|he| he.cfg.shuffled_control)
    }

    #[inline]
    pub fn engram_default_alpha(&self) -> f32 {
        self.default_engram_alpha
    }

    #[inline]
    pub fn engram_vram_bytes(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.engram_graft.as_ref().map_or(0, |eg| eg.vram_bytes),
            RuntimeBackend::Cpu(_) => 0,
        }
    }

    pub fn set_default_engram_alpha(&mut self, alpha: f32) -> Result<(), String> {
        let a = validate_engram_alpha(alpha)?;
        if a != 0.0 && !self.has_engram_graft() {
            return Err("non-zero engram_alpha requested with no NemoSand graft loaded".to_string());
        }
        self.default_engram_alpha = a;
        Ok(())
    }

    pub fn set_slot_engram_alpha(&mut self, slot: usize, alpha: f32) -> Result<(), String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!(
                "set_slot_engram_alpha slot {slot} >= max_slots {}",
                self.rt_cfg.max_slots
            ));
        }
        let a = validate_engram_alpha(alpha)?;
        if a != 0.0 && !self.has_engram_graft() {
            return Err("non-zero engram_alpha requested with no NemoSand graft loaded".to_string());
        }
        self.slot_engram_alphas[slot] = a;
        Ok(())
    }

    pub fn set_batch_engram_alphas(&mut self, row_alphas: &[f32]) {
        self.batch_engram_alphas.clear();
        self.batch_engram_alphas.extend_from_slice(row_alphas);
    }

    #[inline]
    fn effective_slot_engram_alpha(&self, slot: usize) -> f32 {
        let a = self.slot_engram_alphas.get(slot).copied().unwrap_or(0.0);
        if a != 0.0 {
            a
        } else {
            self.default_engram_alpha
        }
    }

    #[inline]
    pub fn has_router_steer(&self) -> bool {
        self.router_steer_active_layers() > 0
    }

    #[inline]
    pub fn router_steer_hash(&self) -> u64 {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.router_steer_hash,
            RuntimeBackend::Cpu(_) => self
                .cpu_router_steer
                .as_ref()
                .map_or(0, RouterSteerBias::steer_hash_u64),
        }
    }

    #[inline]
    pub fn router_steer_space(&self) -> RouterSteerSpace {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.router_steer_space,
            RuntimeBackend::Cpu(_) => self
                .cpu_router_steer
                .as_ref()
                .map_or(RouterSteerSpace::Selection, |b| b.space),
        }
    }

    #[inline]
    pub fn router_steer_active_layers(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.router_steer_active_layers,
            RuntimeBackend::Cpu(_) => self
                .cpu_router_steer
                .as_ref()
                .map_or(0, RouterSteerBias::active_layer_count),
        }
    }

    #[inline]
    pub fn router_steer_vram_bytes(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.router_steer_vram_bytes,
            RuntimeBackend::Cpu(_) => 0,
        }
    }

    pub fn attach_router_steer(&mut self, bias: &RouterSteerBias) -> Result<(), String> {
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let prev_b = g.weights.router_steer_vram_bytes;
                g.weights
                    .attach_router_steer(&g.ctx, &g.stream, bias, vram_cap_bytes)?;
                g.graphs.invalidate(&g.stream)?;
                g.prefix_cache.clear();
                g.prefix_cache_bytes = 0;
                g.vram_total_bytes = g
                    .vram_total_bytes
                    .saturating_sub(prev_b)
                    .saturating_add(g.weights.router_steer_vram_bytes);
                self.telemetry.vram_used_bytes = g.vram_total_bytes;
                Ok(())
            }
            RuntimeBackend::Cpu(c) => {
                if bias.n_experts != self.cfg.n_expert {
                    return Err(format!(
                        "NemoChonkRuntime::attach_router_steer n_experts {} != {}",
                        bias.n_experts, self.cfg.n_expert
                    ));
                }
                if bias.n_layers > self.cfg.n_layer {
                    return Err(format!(
                        "NemoChonkRuntime::attach_router_steer n_layers {} > {}",
                        bias.n_layers, self.cfg.n_layer
                    ));
                }
                self.cpu_router_steer = Some(bias.clone());
                c.prefix_cache.clear();
                c.prefix_cache_bytes = 0;
                Ok(())
            }
        }
    }

    pub fn clear_router_steer(&mut self) {
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let prev_b = g.weights.router_steer_vram_bytes;
                g.weights.clear_router_steer();
                let _ = g.graphs.invalidate(&g.stream);
                g.prefix_cache.clear();
                g.prefix_cache_bytes = 0;
                g.vram_total_bytes = g.vram_total_bytes.saturating_sub(prev_b);
                self.telemetry.vram_used_bytes = g.vram_total_bytes;
            }
            RuntimeBackend::Cpu(c) => {
                self.cpu_router_steer = None;
                c.prefix_cache.clear();
                c.prefix_cache_bytes = 0;
            }
        }
        self.default_steer_strength = 0.0;
        self.batch_steer_strengths.clear();
        for s in &mut self.slot_steer_strengths {
            *s = 0.0;
        }
    }

    pub fn set_default_steer_strength(&mut self, strength: f32) -> Result<(), String> {
        let s = validate_steer_strength(strength)?;
        if s != 0.0 && !self.has_router_steer() {
            return Err(
                "non-zero router_steer_strength requested with no router_steer loaded".to_string(),
            );
        }
        self.default_steer_strength = s;
        Ok(())
    }

    pub fn set_slot_steer_strength(&mut self, slot: usize, strength: f32) -> Result<(), String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!(
                "set_slot_steer_strength slot {slot} >= max_slots {}",
                self.rt_cfg.max_slots
            ));
        }
        let s = validate_steer_strength(strength)?;
        if s != 0.0 && !self.has_router_steer() {
            return Err(
                "non-zero router_steer_strength requested with no router_steer loaded".to_string(),
            );
        }
        self.slot_steer_strengths[slot] = s;
        Ok(())
    }

    pub fn set_batch_steer_strengths(&mut self, row_strengths: &[f32]) {
        self.batch_steer_strengths.clear();
        self.batch_steer_strengths.extend_from_slice(row_strengths);
    }

    #[inline]
    fn effective_slot_steer_strength(&self, slot: usize) -> f32 {
        let s = self.slot_steer_strengths.get(slot).copied().unwrap_or(0.0);
        if s != 0.0 {
            s
        } else {
            self.default_steer_strength
        }
    }

    pub fn extract_layer_residuals_f32(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>, String> {
        if tokens.is_empty() {
            return Err("extract_layer_residuals_f32 requires non-empty tokens".to_string());
        }
        let slot = 0usize;
        self.reset_slot(slot)?;
        let mut tok_u32 = Vec::with_capacity(tokens.len());
        for &t in tokens {
            tok_u32.push(
                u32::try_from(t)
                    .map_err(|_| format!("negative token id {t} in extract_layer_residuals_f32"))?,
            );
        }
        let prec = self.cpu_precision();
        let pool_ref = self.pool.as_ref();
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let RuntimeBackend::Gpu(g) = &mut self.backend else {
            return Err("NemoChonkRuntime::extract_layer_residuals_f32 requires CUDA GPU backend".to_string());
        };
        let n = tok_u32.len();
        ensure_gpu_slot_kv_capacity(g, slot, n, vram_cap_bytes, &mut self.telemetry)?;
        let mut off = 0usize;
        let mut out = Vec::new();
        while off < n {
            let chunk_len = (n - off).min(PREFILL_CHUNK_MAX);
            let is_last = off + chunk_len == n;
            let res = extract_chunk_last_tok_residuals_gpu(
                &g.ptx,
                g.cublas.as_ref(),
                &g.weights,
                &g.token_embd,
                g.arena.as_mut(),
                g.dax_store.as_ref(),
                &mut g.vcache,
                &mut g.slot_pool,
                &mut g.scratch,
                &mut g.cpu_work,
                &mut g.graphs,
                pool_ref,
                &tok_u32[off..off + chunk_len],
                slot,
                off,
                prec,
                is_last,
                &g.stream,
            )?;
            if is_last {
                out = res;
            }
            off += chunk_len;
        }
        Ok(out)
    }

    pub fn save_expert_profile(&self, path: &Path) -> Result<(), String> {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.vcache.save_profile(path),
            RuntimeBackend::Cpu(c) => {
                let prof = c
                    .profiler
                    .as_ref()
                    .ok_or_else(|| "CPU fallback model has no MoE expert profiler".to_string())?;
                prof.save(path)
            }
        }
    }

    pub fn routing_profile_layer_bounds(&self) -> (u64, u64, u64) {
        match &self.backend {
            RuntimeBackend::Gpu(g) => {
                let counts = g.vcache.routing_counts();
                let n_moe = g.vcache.n_moe_layers();
                let n_exp = g.vcache.n_expert();
                if n_moe == 0 || n_exp == 0 || counts.len() < n_moe * n_exp {
                    return (0, 0, 0);
                }
                let mut total = 0u64;
                let mut min_l = u64::MAX;
                let mut max_l = 0u64;
                for il in 0..n_moe {
                    let s: u64 = counts[il * n_exp..(il + 1) * n_exp]
                        .iter()
                        .copied()
                        .fold(0u64, u64::saturating_add);
                    total = total.saturating_add(s);
                    min_l = min_l.min(s);
                    max_l = max_l.max(s);
                }
                (total, min_l, max_l)
            }
            RuntimeBackend::Cpu(c) => {
                let tot = c.profiler.as_ref().map_or(0, |p| p.total_evals());
                (tot, tot, tot)
            }
        }
    }

    pub fn calibrate_routing_sequence(
        &mut self,
        slot: usize,
        tokens: &[i32],
        mtp_sample_limit: usize,
    ) -> Result<(usize, usize), String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        if tokens.is_empty() {
            return Ok((0, 0));
        }
        let max_len = tokens.len().min(self.rt_cfg.max_context);
        let toks_slice = &tokens[..max_len];
        self.reset_slot(slot)?;
        let prev_frozen = self.set_vcache_swaps_frozen(true);
        let res = (|| -> Result<(usize, usize), String> {
            let prec = self.cpu_precision();
            let d = self.cfg.n_embd;
            let has_mtp = self.cfg.has_mtp();
            let is_gpu = matches!(self.backend, RuntimeBackend::Gpu(_));
            if is_gpu {
                let mut tok_u32 = Vec::with_capacity(max_len);
                for &t in toks_slice {
                    tok_u32.push(
                        u32::try_from(t)
                            .map_err(|_| format!("negative token id {t} in calibration"))?,
                    );
                }
                let mut off = 0usize;
                let mut mtp_sampled = 0usize;
                let mut carry_h: Vec<f32> = Vec::new();
                while off < max_len {
                    let chunk_len = (max_len - off).min(PREFILL_CHUNK_MAX);
                    let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                    let out = {
                        let pool_ref = self.pool.as_ref();
                        let RuntimeBackend::Gpu(g) = &mut self.backend else {
                            return Err("calibrate_routing_sequence GPU mismatch".to_string());
                        };
                        ensure_gpu_slot_kv_capacity(
                            g,
                            slot,
                            off.saturating_add(chunk_len),
                            vram_cap_bytes,
                            &mut self.telemetry,
                        )?;
                        forward_batch_gpu(
                            &g.ptx,
                            g.cublas.as_ref(),
                            &g.weights,
                            &g.token_embd,
                            g.arena.as_mut(),
                            g.dax_store.as_ref(),
                            &mut g.vcache,
                            &mut g.slot_pool,
                            None,
                            &mut g.scratch,
                            &mut g.cpu_work,
                            &mut g.graphs,
                            pool_ref,
                            &tok_u32[off..off + chunk_len],
                            GpuBatchMode::SingleSeqPrefill {
                                slot,
                                start_pos: off,
                            },
                            &[],
                            prec,
                            0,
                            0,
                            false,
                            &g.stream,
                        )?
                    };
                    self.record_gpu_timings(&out.timings);
                    if has_mtp && mtp_sampled < mtp_sample_limit {
                        let start_r = if off == 0 { 1 } else { 0 };
                        for r in start_r..chunk_len {
                            if mtp_sampled >= mtp_sample_limit {
                                break;
                            }
                            let prev_h: &[f32] = if r == 0 {
                                &carry_h
                            } else {
                                &out.h_finals[(r - 1) * d..r * d]
                            };
                            if prev_h.len() == d {
                                let t_mtp = {
                                    let pool_ref = self.pool.as_ref();
                                    let RuntimeBackend::Gpu(g) = &mut self.backend else {
                                        return Err(
                                            "calibrate_routing_sequence GPU mismatch".to_string(),
                                        );
                                    };
                                    let need_mtp = g.slot_pool.mtp_seq_len[slot].saturating_add(1);
                                    ensure_gpu_slot_kv_capacity(
                                        g,
                                        slot,
                                        need_mtp,
                                        vram_cap_bytes,
                                        &mut self.telemetry,
                                    )?;
                                    calibrate_mtp_routing_step_gpu(
                                        &g.ptx,
                                        g.cublas.as_ref(),
                                        &g.weights,
                                        &g.token_embd,
                                        g.arena.as_ref(),
                                        g.dax_store.as_ref(),
                                        &mut g.vcache,
                                        &mut g.slot_pool,
                                        slot,
                                        &mut g.scratch,
                                        &mut g.cpu_work,
                                        &mut g.graphs,
                                        pool_ref,
                                        tok_u32[off + r],
                                        prev_h,
                                        prec,
                                        &g.stream,
                                    )?
                                };
                                self.record_gpu_timings(&t_mtp);
                                mtp_sampled += 1;
                            }
                        }
                        if mtp_sampled < mtp_sample_limit && chunk_len > 0 {
                            carry_h.clear();
                            carry_h.extend_from_slice(
                                &out.h_finals[(chunk_len - 1) * d..chunk_len * d],
                            );
                        }
                    }
                    off += chunk_len;
                }
                Ok((max_len, mtp_sampled))
            } else {
                let mut mtp_sampled = 0usize;
                let mut prev_h: Option<Vec<f32>> = None;
                for &t in toks_slice {
                    let tok_u = u32::try_from(t)
                        .map_err(|_| format!("negative token id {t} in calibration"))?;
                    if has_mtp && mtp_sampled < mtp_sample_limit {
                        if let Some(ph) = &prev_h {
                            let _ = self.forward_mtp_step(slot, tok_u, ph)?;
                            mtp_sampled += 1;
                        }
                    }
                    let tr = self.forward_token_with_trace(slot, tok_u, false)?;
                    prev_h = Some(tr.h_final);
                }
                Ok((max_len, mtp_sampled))
            }
        })();
        let _ = self.set_vcache_swaps_frozen(prev_frozen);
        res
    }

    pub fn flush_profile(&self) {
        let Some(path) = &self.record_profile_path else {
            return;
        };
        let has_samples = match &self.backend {
            RuntimeBackend::Gpu(g) => g.vcache.total_routing_samples() > 0,
            RuntimeBackend::Cpu(c) => c.profiler.as_ref().is_some_and(|p| p.total_evals() > 0),
        };
        if has_samples {
            let _ = self.save_expert_profile(path);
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

    #[inline]
    pub fn has_cublas(&self) -> bool {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.cublas.is_some(),
            RuntimeBackend::Cpu(_) => false,
        }
    }

    #[inline]
    pub fn cuda_graph_count(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.graphs.len(),
            RuntimeBackend::Cpu(_) => 0,
        }
    }

    #[inline]
    pub fn whole_graph_enabled(&self) -> bool {
        match &self.backend {
            RuntimeBackend::Gpu(g) => {
                g.graphs.is_enabled() && g.whole_step.as_ref().is_some_and(|w| w.enabled)
            }
            RuntimeBackend::Cpu(_) => false,
        }
    }

    #[inline]
    pub fn whole_graph_count(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.graphs.whole_len(),
            RuntimeBackend::Cpu(_) => 0,
        }
    }

    pub fn set_whole_graph_enabled(&mut self, enabled: bool) -> bool {
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                if let Some(ws) = &mut g.whole_step {
                    let prev = ws.enabled;
                    ws.enabled = enabled;
                    prev
                } else {
                    false
                }
            }
            RuntimeBackend::Cpu(_) => false,
        }
    }

    pub fn try_enable_whole_graph(&mut self) -> Result<bool, String> {
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                if !g.graphs.is_enabled() {
                    return Ok(false);
                }
                if let Some(ws) = &mut g.whole_step {
                    ws.enabled = true;
                    return Ok(true);
                }
                if !g.stream.probe_stream_mem_ops_graph_safe(&g.ctx) {
                    return Ok(false);
                }
                let mut next_vram = g.vram_total_bytes;
                g.weights.vram_experts.ensure_vram_table(
                    &g.ctx,
                    &g.stream,
                    &g.vcache,
                    g.weights.moe_layer_indices.len(),
                    self.cfg.n_expert,
                    &mut next_vram,
                    vram_cap_bytes,
                )?;
                let ws = NcWholeStepResources::allocate_if_supported(
                    &g.ctx,
                    &g.stream,
                    &self.cfg,
                    &g.weights,
                    true,
                    self.rt_cfg.miss_coexec,
                    self.rt_cfg.sparse_wdown,
                    &mut next_vram,
                    vram_cap_bytes,
                )?;
                g.stream.synchronize()?;
                g.vram_total_bytes = next_vram;
                self.telemetry.vram_used_bytes = next_vram;
                let ok = ws.is_some();
                g.whole_step = ws;
                Ok(ok)
            }
            RuntimeBackend::Cpu(_) => Ok(false),
        }
    }

    #[inline]
    pub fn layer_major_prefill_enabled(&self) -> bool {
        self.layer_major_prefill_enabled
    }

    pub fn set_layer_major_prefill_enabled(&mut self, enabled: bool) -> bool {
        let prev = self.layer_major_prefill_enabled;
        self.layer_major_prefill_enabled = enabled;
        prev
    }

    pub fn set_span_prefill_config(&mut self, cfg: SpanPrefillConfig) -> Result<(), String> {
        cfg.validate()?;
        self.span_prefill_cfg = cfg;
        Ok(())
    }

    #[inline]
    pub fn span_borrow_active_count(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g
                .span_workspace
                .as_ref()
                .map_or(0, |w| w.borrow_state.active_borrowed()),
            RuntimeBackend::Cpu(_) => 0,
        }
    }

    #[inline]
    pub fn span_borrow_totals(&self) -> (u64, u64) {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.span_workspace.as_ref().map_or((0, 0), |w| {
                (w.borrow_state.total_borrows(), w.borrow_state.total_restores())
            }),
            RuntimeBackend::Cpu(_) => (0, 0),
        }
    }

    pub fn prefill_single_seq_tokens(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("prefill_single_seq_tokens requires non-empty tokens".to_string());
        }
        self.sync_dax_thermal_before_step();
        self.reset_slot(slot)?;
        let n = tokens.len();
        let slot_scale = self.slot_lora_scales.get(slot).copied().unwrap_or(0.0);
        let scales = if slot_scale != 0.0 {
            vec![slot_scale; n]
        } else {
            Vec::new()
        };
        let slot_proj = self.effective_slot_proj_scale(slot);
        let proj_scales = if slot_proj != 0.0 {
            vec![slot_proj; n]
        } else {
            Vec::new()
        };
        let slot_engram = self.effective_slot_engram_alpha(slot);
        let engram_alphas = if slot_engram != 0.0 {
            vec![slot_engram; n]
        } else {
            Vec::new()
        };
        let slot_steer = self.effective_slot_steer_strength(slot);
        let steer_strengths = if slot_steer != 0.0 {
            vec![slot_steer; n]
        } else {
            Vec::new()
        };
        let mut logit_slots = vec![None; 1];
        self.run_gpu_single_seq_prefill_run(
            slot,
            tokens,
            &scales,
            &proj_scales,
            &engram_alphas,
            &steer_strengths,
            &[],
            0,
            0,
            &[n - 1],
            None,
            &mut logit_slots,
            false,
        )?;
        match logit_slots[0].take() {
            Some(LogitRow::Full(v)) => Ok(v),
            _ => Err("prefill_single_seq_tokens produced no full logits".to_string()),
        }
    }

    #[inline]
    pub fn adaptive_mtp_gate(&self, slot: usize) -> Option<&NemoChonkAdaptiveMtpGate> {
        self.slot_mtp_gates.get(slot)
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        self.slot_tokens[slot].clear();
        self.slot_mtp_gates[slot].reset();
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                g.slot_pool.reset_slot(slot, &g.stream)?;
                g.stream.synchronize()?;
                shrink_gpu_slot_kv_on_release(
                    g,
                    slot,
                    self.rt_cfg.max_context,
                    &mut self.telemetry,
                )
            }
            RuntimeBackend::Cpu(c) => {
                c.slots[slot].reset();
                c.slot_last_h[slot].fill(0.0);
                Ok(())
            }
        }
    }

    pub fn set_vcache_swaps_frozen(&mut self, frozen: bool) -> bool {
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let prev = g.vcache.is_deterministic();
                g.vcache.set_deterministic(frozen);
                prev
            }
            RuntimeBackend::Cpu(_) => false,
        }
    }

    fn cpu_precision(&self) -> CpuMoePrecision {
        if self.rt_cfg.deterministic {
            CpuMoePrecision::ExactF32
        } else {
            CpuMoePrecision::FastQ8_1
        }
    }

    fn max_swaps_per_step(&self) -> usize {
        if self.rt_cfg.deterministic || self.decode_swaps_per_step == 0 {
            return 0;
        }
        if let RuntimeBackend::Gpu(g) = &self.backend {
            if g.vcache.is_deterministic() {
                return 0;
            }
        }
        self.decode_swaps_per_step
    }

    fn prefill_swaps_per_chunk(&self) -> usize {
        if self.rt_cfg.deterministic || self.prefill_swaps_per_chunk == 0 {
            return 0;
        }
        if let RuntimeBackend::Gpu(g) = &self.backend {
            if g.vcache.is_deterministic() {
                return 0;
            }
        }
        self.prefill_swaps_per_chunk
    }

    pub fn forward_token_with_trace(
        &mut self,
        slot: usize,
        token_id: u32,
        collect_checkpoints: bool,
    ) -> Result<GpuStepTrace, String> {
        let scale = self.slot_lora_scales.get(slot).copied().unwrap_or(0.0);
        let proj = self.effective_slot_proj_scale(slot);
        self.forward_token_with_trace_and_adapters(slot, token_id, scale, proj, collect_checkpoints)
    }

    pub fn forward_token_with_trace_and_lora(
        &mut self,
        slot: usize,
        token_id: u32,
        lora_scale: f32,
        collect_checkpoints: bool,
    ) -> Result<GpuStepTrace, String> {
        let proj = self.effective_slot_proj_scale(slot);
        self.forward_token_with_trace_and_adapters(
            slot,
            token_id,
            lora_scale,
            proj,
            collect_checkpoints,
        )
    }

    pub fn forward_token_with_trace_and_adapters(
        &mut self,
        slot: usize,
        token_id: u32,
        lora_scale: f32,
        proj_scale: f32,
        collect_checkpoints: bool,
    ) -> Result<GpuStepTrace, String> {
        let engram_alpha = self.effective_slot_engram_alpha(slot);
        let steer_strength = self.effective_slot_steer_strength(slot);
        self.forward_token_with_trace_and_adapters_ext(
            slot,
            token_id,
            lora_scale,
            proj_scale,
            engram_alpha,
            steer_strength,
            None,
            GpuLogitReadout::Full,
            collect_checkpoints,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_with_trace_and_adapters_ext(
        &mut self,
        slot: usize,
        token_id: u32,
        lora_scale: f32,
        proj_scale: f32,
        engram_alpha: f32,
        steer_strength: f32,
        tok_history: Option<&[i32]>,
        readout: GpuLogitReadout<'_>,
        collect_checkpoints: bool,
    ) -> Result<GpuStepTrace, String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        self.sync_dax_thermal_before_step();
        let prec = self.cpu_precision();
        let max_swaps = self.max_swaps_per_step();
        let pool_ref = self.pool.as_ref();
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let tok_i32 = token_id as i32;
        let single_tail = [tok_i32];
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let need_toks = g.slot_pool.seq_len[slot].saturating_add(1);
                ensure_gpu_slot_kv_capacity(
                    g,
                    slot,
                    need_toks,
                    vram_cap_bytes,
                    &mut self.telemetry,
                )?;
                let engram_active = if engram_alpha != 0.0 {
                    if let (Some(he), Some(graft)) =
                        (self.host_engram.as_mut(), g.weights.engram_graft.as_ref())
                    {
                        let (prefix, tail, tail_pos): (&[i32], &[i32], usize) = match tok_history {
                            Some(h) if !h.is_empty() => (&[], h, h.len() - 1),
                            _ => (&self.slot_tokens[slot], &single_tail, 0),
                        };
                        he.prepare_and_upload_gpu(
                            graft,
                            1,
                            |_| (prefix, tail, tail_pos, slot, engram_alpha),
                            &g.stream,
                            &mut self.telemetry,
                        )?
                    } else {
                        false
                    }
                } else {
                    false
                };
                let tr = forward_token_gpu_with_adapters_ext(
                    &g.ptx,
                    g.cublas.as_ref(),
                    &g.weights,
                    &g.token_embd,
                    g.arena.as_mut(),
                    g.dax_store.as_ref(),
                    &mut g.vcache,
                    &mut g.slot_pool,
                    slot,
                    &mut g.scratch,
                    &mut g.cpu_work,
                    &mut g.graphs,
                    g.whole_step.as_mut(),
                    pool_ref,
                    token_id,
                    lora_scale,
                    proj_scale,
                    steer_strength,
                    engram_active,
                    readout,
                    prec,
                    max_swaps,
                    collect_checkpoints,
                    &g.stream,
                )?;
                self.record_gpu_timings(&tr.timings);
                self.slot_tokens[slot].push(tok_i32);
                Ok(tr)
            }
            RuntimeBackend::Cpu(c) => {
                let t0 = Instant::now();
                let prefix_slice: &[i32] = match tok_history {
                    Some(h) if h.len() > 1 => &h[..h.len() - 1],
                    Some(_) => &[],
                    None => &self.slot_tokens[slot],
                };
                let engram_inp = if engram_alpha != 0.0 {
                    if let Some(he) = self.host_engram.as_mut() {
                        he.prepare_cpu_single(
                            prefix_slice,
                            tok_i32,
                            slot,
                            engram_alpha,
                            &mut self.telemetry,
                        )?
                    } else {
                        None
                    }
                } else {
                    None
                };
                let out = forward_token_cpu_with_adapters(
                    &c.model,
                    &mut c.slots[slot],
                    token_id,
                    prec,
                    pool_ref,
                    CpuForwardAdapters {
                        lora_scale,
                        engram: engram_inp,
                        router_steer: self.cpu_router_steer.as_ref(),
                        router_steer_strength: steer_strength,
                    },
                )?;
                let us = t0.elapsed().as_micros() as u64;
                if let Some(prof) = c.profiler.as_mut() {
                    let _ = record_forward_output_into_profiler(&out, prof);
                }
                c.slot_last_h[slot].copy_from_slice(&out.h_final);
                self.slot_tokens[slot].push(tok_i32);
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
                let argmax_ids = if matches!(readout, GpuLogitReadout::GreedyArgmax) {
                    vec![argmax_f32(&out.logits)? as u32]
                } else {
                    Vec::new()
                };
                self.record_gpu_timings(&timings);
                Ok(GpuStepTrace {
                    h_final: out.h_final,
                    logits: out.logits,
                    compact_wires: Vec::new(),
                    argmax_ids,
                    checkpoints,
                    moe_topk,
                    timings,
                })
            }
        }
    }

    pub fn prefill_batch_with_checkpoints(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<GpuBatchOutput, String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        if tokens.is_empty() {
            return Err("prefill_batch_with_checkpoints requires non-empty tokens".to_string());
        }
        self.sync_dax_thermal_before_step();
        self.reset_slot(slot)?;
        let prec = self.cpu_precision();
        let pool_ref = self.pool.as_ref();
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let last_row = [tokens.len() - 1];
        let RuntimeBackend::Gpu(g) = &mut self.backend else {
            return Err("prefill_batch_with_checkpoints requires GPU backend".to_string());
        };
        ensure_gpu_slot_kv_capacity(g, slot, tokens.len(), vram_cap_bytes, &mut self.telemetry)?;
        forward_batch_gpu(
            &g.ptx,
            g.cublas.as_ref(),
            &g.weights,
            &g.token_embd,
            g.arena.as_mut(),
            g.dax_store.as_ref(),
            &mut g.vcache,
            &mut g.slot_pool,
            None,
            &mut g.scratch,
            &mut g.cpu_work,
            &mut g.graphs,
            pool_ref,
            tokens,
            GpuBatchMode::SingleSeqPrefill { slot, start_pos: 0 },
            &last_row,
            prec,
            0,
            0,
            true,
            &g.stream,
        )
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
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let need_mtp = g.slot_pool.mtp_seq_len[slot].saturating_add(1);
                ensure_gpu_slot_kv_capacity(
                    g,
                    slot,
                    need_mtp,
                    vram_cap_bytes,
                    &mut self.telemetry,
                )?;
                let (h_out, logits, timings) = forward_mtp_step_gpu(
                    &g.ptx,
                    g.cublas.as_ref(),
                    &g.weights,
                    &g.token_embd,
                    g.arena.as_ref(),
                    g.dax_store.as_ref(),
                    &mut g.vcache,
                    &mut g.slot_pool,
                    slot,
                    &mut g.scratch,
                    &mut g.cpu_work,
                    &mut g.graphs,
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

    fn catchup_mtp_kv_batch_gpu(
        &mut self,
        slot: usize,
        tokens: &[u32],
        prev_hs: &[f32],
    ) -> Result<(), String> {
        if tokens.is_empty() || !self.cfg.has_mtp() {
            return Ok(());
        }
        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
        let RuntimeBackend::Gpu(g) = &mut self.backend else {
            return Ok(());
        };
        let need_mtp = g.slot_pool.mtp_seq_len[slot].saturating_add(tokens.len());
        ensure_gpu_slot_kv_capacity(g, slot, need_mtp, vram_cap_bytes, &mut self.telemetry)?;
        let d = self.cfg.n_embd;
        let max_b = g.scratch.mtp_max_batch;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(max_b);
            forward_mtp_kv_catchup_batch_gpu(
                &g.ptx,
                g.cublas.as_ref(),
                &g.weights,
                &g.token_embd,
                &mut g.slot_pool,
                slot,
                &mut g.scratch,
                &tokens[off..off + take],
                &prev_hs[off * d..(off + take) * d],
                &g.stream,
            )?;
            off += take;
        }
        Ok(())
    }

    fn record_gpu_timings(&mut self, t: &GpuStepTimings) {
        self.telemetry.gpu_trunk_us = self.telemetry.gpu_trunk_us.saturating_add(t.gpu_trunk_us);
        self.telemetry.gdp_us = self.telemetry.gdp_us.saturating_add(t.gdp_us);
        self.telemetry.attn_dsa_us = self.telemetry.attn_dsa_us.saturating_add(t.attn_dsa_us);
        self.telemetry.gpu_moe_us = self.telemetry.gpu_moe_us.saturating_add(t.gpu_moe_us);
        self.telemetry.cpu_moe_us = self.telemetry.cpu_moe_us.saturating_add(t.cpu_moe_us);
        self.telemetry.overlap_saved_us = self
            .telemetry
            .overlap_saved_us
            .saturating_add(t.overlap_saved_us);
        self.telemetry.head_us = self.telemetry.head_us.saturating_add(t.head_us);
        self.telemetry.vram_hits = self.telemetry.vram_hits.saturating_add(t.vram_hits);
        self.telemetry.zone_a_hits = self.telemetry.zone_a_hits.saturating_add(t.zone_a_hits);
        self.telemetry.optane_hits = self.telemetry.optane_hits.saturating_add(t.optane_hits);
        self.telemetry.vcache_promotes = self
            .telemetry
            .vcache_promotes
            .saturating_add(t.vcache_promotes);
        self.telemetry.vcache_promote_us = self
            .telemetry
            .vcache_promote_us
            .saturating_add(t.vcache_promote_us);
        self.telemetry.vcache_promote_bytes = self
            .telemetry
            .vcache_promote_bytes
            .saturating_add(t.vcache_promote_bytes);
        self.telemetry.zone_a_bytes_read = self
            .telemetry
            .zone_a_bytes_read
            .saturating_add(t.zone_a_bytes_read);
        self.telemetry.optane_bytes_read = self
            .telemetry
            .optane_bytes_read
            .saturating_add(t.optane_bytes_read);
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
            .saturating_add(t.zone_a_hits.saturating_add(t.optane_hits));
        self.pending_step_metrics.attn_router_us = self
            .pending_step_metrics
            .attn_router_us
            .saturating_add(t.gdp_us.saturating_add(t.attn_dsa_us));
        self.pending_step_metrics.cpu_moe_us = self
            .pending_step_metrics
            .cpu_moe_us
            .saturating_add(t.cpu_moe_us);
        self.pending_step_metrics.gpu_moe_us = self
            .pending_step_metrics
            .gpu_moe_us
            .saturating_add(t.gpu_moe_us.saturating_add(t.gpu_trunk_us));
        self.pending_step_metrics.head_us = self
            .pending_step_metrics
            .head_us
            .saturating_add(t.head_us);
        self.pending_step_metrics.vcache_slots = self.telemetry.vram_expert_count as u64;
        self.pending_step_metrics.vcache_promotes_total = self.telemetry.vcache_promotes;
        self.pace_dax_thermal_after_step();
    }

    pub fn observe_dax_thermal_epoch(
        &mut self,
        optane_temp_c: i32,
        dax_bytes_read: u64,
    ) -> DaxStepDecision {
        self.observe_dax_thermal_epoch_full(optane_temp_c, dax_bytes_read, 100, true)
    }

    pub fn observe_dax_thermal_epoch_full(
        &mut self,
        optane_temp_c: i32,
        dax_bytes_read: u64,
        elapsed_ms: u32,
        media_all_ok: bool,
    ) -> DaxStepDecision {
        self.telemetry.last_optane_temp_c = optane_temp_c;
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                if !g.vcache.allow_optane_dax() {
                    return g.vcache.dax_throttle().decide_now();
                }
                let dt_ms = elapsed_ms.max(1);
                let dec = g.vcache.observe_dax_epoch(
                    dax_bytes_read,
                    dt_ms,
                    optane_temp_c,
                    media_all_ok,
                );
                if let Some(dax) = g.dax_store.as_mut() {
                    let _ = dax.observe_epoch(dax_bytes_read, dt_ms, optane_temp_c, media_all_ok);
                }
                self.telemetry.last_optane_read_mb_s = dec.window_read_mb_per_s;
                let next_state = g.vcache.dax_throttle().state();
                let next_cp = g.vcache.cache_prior_decision().cache_prior_active;
                if next_state != self.last_dax_state || next_cp != self.last_dax_cache_prior_active
                {
                    eprintln!(
                        "[nemochonk] dax_thermal: {:?} -> {:?} (optane={}C, media_ok={}, cache_prior={}, bw={}MB/s, pace_us={})",
                        self.last_dax_state,
                        next_state,
                        optane_temp_c,
                        media_all_ok,
                        next_cp,
                        dec.window_read_mb_per_s,
                        dec.pace_delay_us,
                    );
                    self.last_dax_state = next_state;
                    self.last_dax_cache_prior_active = next_cp;
                }
                dec
            }
            RuntimeBackend::Cpu(_) => DaxStepDecision {
                mode: DaxThrottleMode::Nominal,
                allowed_cold_experts: 0,
                allow_bg_repack: true,
                pace_delay_us: 0,
                window_read_mb_per_s: 0,
            },
        }
    }

    #[inline]
    pub fn dax_thermal_state(&self) -> DaxThrottleState {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.vcache.dax_throttle().state(),
            RuntimeBackend::Cpu(_) => DaxThrottleState::Nominal,
        }
    }

    #[inline]
    pub fn dax_cache_prior_active(&self) -> bool {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.vcache.cache_prior_decision().cache_prior_active,
            RuntimeBackend::Cpu(_) => false,
        }
    }

    fn sample_poller_and_observe(&mut self, min_elapsed_ms: u64) -> Option<DaxStepDecision> {
        let snap = self.thermal_poller.as_ref()?.snapshot();
        if !snap.live_sensor {
            return None;
        }
        let elapsed_ms = self.last_dax_epoch_at.elapsed().as_millis() as u64;
        if elapsed_ms < min_elapsed_ms
            && snap.max_temp_c == self.telemetry.last_optane_temp_c
            && snap.media_all_ok
        {
            return None;
        }
        let total_bytes = match &self.backend {
            RuntimeBackend::Gpu(g) => g
                .dax_store
                .as_ref()
                .map_or(0, OptaneDaxDirectStore::total_optane_bytes_read),
            RuntimeBackend::Cpu(_) => 0,
        };
        let delta_bytes = total_bytes.saturating_sub(self.last_dax_observed_bytes);
        self.last_dax_observed_bytes = total_bytes;
        self.last_dax_epoch_at = Instant::now();
        let dt_ms = elapsed_ms.clamp(1, u32::MAX as u64) as u32;
        Some(self.observe_dax_thermal_epoch_full(
            snap.max_temp_c,
            delta_bytes,
            dt_ms,
            snap.media_all_ok,
        ))
    }

    fn wait_for_thermal_halt_cooldown(&mut self) {
        if self.thermal_poller.is_none() {
            return;
        }
        for _ in 0..MAX_THERMAL_HALT_WAIT_TICKS {
            std::thread::sleep(Duration::from_millis(THERMAL_HALT_SLEEP_MS));
            let Some(snap) = self.thermal_poller.as_ref().map(OptaneThermalPoller::snapshot) else {
                break;
            };
            if !snap.live_sensor {
                break;
            }
            let dec = self.observe_dax_thermal_epoch_full(
                snap.max_temp_c,
                0,
                THERMAL_HALT_SLEEP_MS as u32,
                snap.media_all_ok,
            );
            self.last_dax_epoch_at = Instant::now();
            if dec.mode != DaxThrottleMode::ThermalHalt {
                break;
            }
        }
    }

    fn sync_dax_thermal_before_step(&mut self) {
        if let Some(dec) = self.sample_poller_and_observe(THERMAL_EPOCH_MIN_MS) {
            if dec.mode == DaxThrottleMode::ThermalHalt {
                self.wait_for_thermal_halt_cooldown();
            }
            return;
        }
        let already_halted = match &self.backend {
            RuntimeBackend::Gpu(g) => g
                .dax_store
                .as_ref()
                .is_some_and(OptaneDaxDirectStore::is_thermal_halted),
            RuntimeBackend::Cpu(_) => false,
        };
        if already_halted {
            self.wait_for_thermal_halt_cooldown();
        }
    }

    fn pace_dax_thermal_after_step(&mut self) {
        if let Some(dec) = self.sample_poller_and_observe(THERMAL_EPOCH_MIN_MS) {
            if dec.mode == DaxThrottleMode::ThermalHalt {
                self.wait_for_thermal_halt_cooldown();
            } else if dec.pace_delay_us > 0 {
                let sleep_us = u64::from(dec.pace_delay_us).min(MAX_THERMAL_PACE_SLEEP_US);
                std::thread::sleep(Duration::from_micros(sleep_us));
            }
        }
    }

    fn capture_spec_snapshot(&mut self, slot: usize, snap_idx: usize) -> Result<(), String> {
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => g.spec_snapshots.capture_from_slot(
                &g.ptx,
                &g.slot_pool,
                slot,
                snap_idx,
                &g.stream,
            ),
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
                g.spec_snapshots.restore_to_slot(
                    &g.ptx,
                    &mut g.slot_pool,
                    slot,
                    snap_idx,
                    &g.stream,
                )?;
                g.slot_pool.seq_len[slot] = new_len;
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
        let ak = self.slot_adapter_keys[slot];
        let n_tok = toks.len();
        if n_tok < 16 {
            return Ok(());
        }
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                if g.prefix_cache
                    .iter()
                    .any(|e| e.adapter_key == ak && e.tokens == toks)
                {
                    return Ok(());
                }
                let sp = &g.slot_pool;
                let kv_row_b = kv_row_bytes_for_quant(self.cfg.head_dim, sp.kv_quant);
                let idx_row_b = kv_row_bytes_for_quant(self.cfg.indexer_head_dim, sp.kv_quant);
                let k_bytes = n_tok.saturating_mul(kv_row_b);
                let idx_bytes = n_tok.saturating_mul(idx_row_b);
                let n_mqa = sp.mqa_k_caches[slot].len();
                let mtp_len = sp.mtp_seq_len[slot];
                let has_mtp_caches = mtp_len > 0
                    && sp.mtp_k_caches[slot].is_some()
                    && sp.mtp_v_caches[slot].is_some()
                    && sp.mtp_idx_k_caches[slot].is_some();
                let mtp_bytes = if has_mtp_caches {
                    mtp_len
                        .saturating_mul(kv_row_b)
                        .saturating_mul(2)
                        .saturating_add(mtp_len.saturating_mul(idx_row_b))
                } else {
                    0
                };
                let est_total_b = toks
                    .len()
                    .saturating_mul(4)
                    .saturating_add(
                        sp.gdp_conv_pools
                            .len()
                            .saturating_mul(sp.gdp_conv_slot_bytes),
                    )
                    .saturating_add(sp.gdp_s_pools.len().saturating_mul(sp.gdp_s_slot_bytes))
                    .saturating_add(
                        n_mqa.saturating_mul(k_bytes.saturating_mul(2).saturating_add(idx_bytes)),
                    )
                    .saturating_add(mtp_bytes);
                if est_total_b > MAX_PREFIX_CACHE_BYTES {
                    return Ok(());
                }
                let conv_off = slot.saturating_mul(sp.gdp_conv_slot_bytes);
                let s_off = slot.saturating_mul(sp.gdp_s_slot_bytes);
                let mut conv_states = Vec::with_capacity(sp.gdp_conv_pools.len());
                let mut s_states = Vec::with_capacity(sp.gdp_s_pools.len());
                let mut total_b = toks.len().saturating_mul(4);
                for cb in &sp.gdp_conv_pools {
                    let mut host = vec![0.0f32; sp.gdp_conv_slot_bytes / 4];
                    cb.download_at_async(conv_off, &mut host, &g.stream)?;
                    total_b = total_b.saturating_add(sp.gdp_conv_slot_bytes);
                    conv_states.push(host);
                }
                for sb in &sp.gdp_s_pools {
                    let mut host = vec![0.0f32; sp.gdp_s_slot_bytes / 4];
                    sb.download_at_async(s_off, &mut host, &g.stream)?;
                    total_b = total_b.saturating_add(sp.gdp_s_slot_bytes);
                    s_states.push(host);
                }
                let mut mqa_k = Vec::with_capacity(n_mqa);
                let mut mqa_v = Vec::with_capacity(n_mqa);
                let mut mqa_idx_k = Vec::with_capacity(n_mqa);
                for i in 0..n_mqa {
                    let mut kh = vec![0u8; k_bytes];
                    let mut vh = vec![0u8; k_bytes];
                    let mut ih = vec![0u8; idx_bytes];
                    sp.mqa_k_caches[slot][i].download_at_async(0, &mut kh, &g.stream)?;
                    sp.mqa_v_caches[slot][i].download_at_async(0, &mut vh, &g.stream)?;
                    sp.mqa_idx_k_caches[slot][i].download_at_async(0, &mut ih, &g.stream)?;
                    total_b = total_b.saturating_add(k_bytes * 2 + idx_bytes);
                    mqa_k.push(kh);
                    mqa_v.push(vh);
                    mqa_idx_k.push(ih);
                }
                let (mtp_k, mtp_v, mtp_idx_k) = if has_mtp_caches {
                    if let (Some(kc), Some(vc), Some(ic)) = (
                        &sp.mtp_k_caches[slot],
                        &sp.mtp_v_caches[slot],
                        &sp.mtp_idx_k_caches[slot],
                    ) {
                        let mk_b = mtp_len.saturating_mul(kv_row_b);
                        let mi_b = mtp_len.saturating_mul(idx_row_b);
                        let mut kh = vec![0u8; mk_b];
                        let mut vh = vec![0u8; mk_b];
                        let mut ih = vec![0u8; mi_b];
                        kc.download_at_async(0, &mut kh, &g.stream)?;
                        vc.download_at_async(0, &mut vh, &g.stream)?;
                        ic.download_at_async(0, &mut ih, &g.stream)?;
                        total_b = total_b.saturating_add(mk_b * 2 + mi_b);
                        (Some(kh), Some(vh), Some(ih))
                    } else {
                        (None, None, None)
                    }
                } else {
                    (None, None, None)
                };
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
                    adapter_key: ak,
                    tokens: toks,
                    conv_states,
                    s_states,
                    mqa_k,
                    mqa_v,
                    mqa_idx_k,
                    mtp_k,
                    mtp_v,
                    mtp_idx_k,
                    mtp_seq_len: mtp_len,
                    last_h_final: sp.last_h_final[slot].clone(),
                    byte_size: total_b,
                    last_used_tick: g.prefix_tick,
                });
                Ok(())
            }
            RuntimeBackend::Cpu(c) => {
                if c.prefix_cache
                    .iter()
                    .any(|e| e.adapter_key == ak && e.tokens == toks)
                {
                    return Ok(());
                }
                let st_clone = c.slots[slot].clone();
                let total_b = st_clone.gdp_state_bytes_f32() + toks.len() * 4;
                if total_b > MAX_PREFIX_CACHE_BYTES {
                    return Ok(());
                }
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
                    adapter_key: ak,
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

    fn try_restore_prefix(
        &mut self,
        slot: usize,
        prompt_tokens: &[i32],
        adapter_key: u64,
    ) -> Result<usize, String> {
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
                        e.adapter_key == adapter_key
                            && !e.tokens.is_empty()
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
                let need_toks = g.prefix_cache[idx]
                    .tokens
                    .len()
                    .max(g.prefix_cache[idx].mtp_seq_len);
                let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                ensure_gpu_slot_kv_capacity(
                    g,
                    slot,
                    need_toks,
                    vram_cap_bytes,
                    &mut self.telemetry,
                )?;
                let cp = &g.prefix_cache[idx];
                let sp = &mut g.slot_pool;
                let conv_off = slot.saturating_mul(sp.gdp_conv_slot_bytes);
                let s_off = slot.saturating_mul(sp.gdp_s_slot_bytes);
                for (dst, src) in sp.gdp_conv_pools.iter().zip(cp.conv_states.iter()) {
                    dst.upload_at_async(conv_off, src, &g.stream)?;
                }
                for (dst, src) in sp.gdp_s_pools.iter().zip(cp.s_states.iter()) {
                    dst.upload_at_async(s_off, src, &g.stream)?;
                }
                for i in 0..sp.mqa_k_caches[slot].len() {
                    sp.mqa_k_caches[slot][i].upload_at_async(0, &cp.mqa_k[i], &g.stream)?;
                    sp.mqa_v_caches[slot][i].upload_at_async(0, &cp.mqa_v[i], &g.stream)?;
                    sp.mqa_idx_k_caches[slot][i].upload_at_async(0, &cp.mqa_idx_k[i], &g.stream)?;
                }
                if let (
                    Some(mk),
                    Some(mv),
                    Some(mi),
                    Some(kc),
                    Some(vc),
                    Some(ic),
                ) = (
                    &cp.mtp_k,
                    &cp.mtp_v,
                    &cp.mtp_idx_k,
                    &sp.mtp_k_caches[slot],
                    &sp.mtp_v_caches[slot],
                    &sp.mtp_idx_k_caches[slot],
                ) {
                    kc.upload_at_async(0, mk, &g.stream)?;
                    vc.upload_at_async(0, mv, &g.stream)?;
                    ic.upload_at_async(0, mi, &g.stream)?;
                    sp.mtp_seq_len[slot] = cp.mtp_seq_len;
                } else {
                    sp.mtp_seq_len[slot] = 0;
                }
                g.stream.synchronize()?;
                sp.seq_len[slot] = cp.tokens.len();
                sp.last_h_final[slot].copy_from_slice(&cp.last_h_final);
                self.slot_tokens[slot] = cp.tokens.clone();
                Ok(cp.tokens.len())
            }
            RuntimeBackend::Cpu(c) => {
                let best_idx = c
                    .prefix_cache
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        e.adapter_key == adapter_key
                            && !e.tokens.is_empty()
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

    pub fn set_dual_reality_config(&mut self, cfg: DualRealityConfig) -> Result<(), String> {
        cfg.validate()?;
        if cfg.is_active() && cfg.heretic_lora_scale != 0.0 && !self.has_lora() {
            return Err(
                "dual_reality alpha != 0 with heretic_lora_scale != 0 requires a loaded LoRA adapter"
                    .to_string(),
            );
        }
        self.dual_reality_cfg = cfg;
        Ok(())
    }

    #[inline]
    pub fn dual_reality_config(&self) -> &DualRealityConfig {
        &self.dual_reality_cfg
    }

    #[inline]
    pub fn dual_reality_telemetry(&self) -> DualRealityTelemetry {
        self.dual_reality_telemetry
    }

    pub fn gdp_config_hash64(&self) -> u64 {
        let mut buf = [0u8; 72];
        buf[0..8].copy_from_slice(&(self.cfg.n_layer as u64).to_le_bytes());
        buf[8..16].copy_from_slice(&(self.cfg.n_embd as u64).to_le_bytes());
        buf[16..24].copy_from_slice(&(self.cfg.vocab_size as u64).to_le_bytes());
        buf[24..32].copy_from_slice(&(self.cfg.n_gdp_layers() as u64).to_le_bytes());
        buf[32..40].copy_from_slice(&(self.cfg.ssm_group_count as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&(self.cfg.ssm_state_size as u64).to_le_bytes());
        buf[48..56].copy_from_slice(&(self.cfg.gdp_v_head_dim() as u64).to_le_bytes());
        buf[56..64].copy_from_slice(&(self.cfg.ssm_conv_kernel as u64).to_le_bytes());
        buf[64..72].copy_from_slice(&(self.cfg.n_mqa_dsa_layers() as u64).to_le_bytes());
        fnv1a64(&buf)
    }

    pub fn gdp_state_geometry(&self) -> GdpStateGeometry {
        let (kv_quant_tag, mqa_k_row_bytes, mqa_v_row_bytes, mqa_idx_row_bytes) =
            match &self.backend {
                RuntimeBackend::Gpu(g) => {
                    let tag = match g.slot_pool.kv_quant {
                        NemoChonkKvQuant::F16 => 1u32,
                        NemoChonkKvQuant::Q8_0 => 2u32,
                        NemoChonkKvQuant::Int8 => 3u32,
                    };
                    (
                        tag,
                        kv_row_bytes_for_quant(self.cfg.head_dim, g.slot_pool.kv_quant) as u32,
                        kv_row_bytes_for_quant(self.cfg.value_head_dim, g.slot_pool.kv_quant)
                            as u32,
                        kv_row_bytes_for_quant(self.cfg.indexer_head_dim, g.slot_pool.kv_quant)
                            as u32,
                    )
                }
                RuntimeBackend::Cpu(c) => {
                    let n_kv = c
                        .slots
                        .first()
                        .and_then(|s| s.mqa_caches.first())
                        .map_or(1usize, |m| m.n_kv_heads);
                    (
                        0u32,
                        (n_kv.saturating_mul(self.cfg.head_dim).saturating_mul(4)) as u32,
                        (n_kv
                            .saturating_mul(self.cfg.value_head_dim)
                            .saturating_mul(4)) as u32,
                        (self.cfg.indexer_head_dim.saturating_mul(4)) as u32,
                    )
                }
            };
        GdpStateGeometry {
            n_gdp_layers: self.cfg.n_gdp_layers() as u32,
            n_heads: self.cfg.ssm_group_count as u32,
            k_dim: self.cfg.ssm_state_size as u32,
            v_dim: self.cfg.gdp_v_head_dim() as u32,
            d_conv: self.cfg.ssm_conv_kernel as u32,
            conv_channels: self.cfg.gdp_conv_channels() as u32,
            hidden_dim: self.cfg.n_embd as u32,
            n_mqa_layers: self.cfg.n_mqa_dsa_layers() as u32,
            mqa_k_row_bytes,
            mqa_v_row_bytes,
            mqa_idx_row_bytes,
            kv_quant_tag,
        }
    }

    pub fn export_compiled_gdp_prompt(
        &mut self,
        slot: usize,
        include_mqa_kv: bool,
    ) -> Result<CompiledGdpPrompt, String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        let geometry = self.gdp_state_geometry();
        let config_hash64 = self.gdp_config_hash64();
        let adapter_key = self.slot_adapter_keys[slot];
        let prefix_tokens = self.slot_tokens[slot].clone();
        let n_tok = prefix_tokens.len();
        let mut flags = GDP_STATE_FLAG_HAS_LAST_H;
        if include_mqa_kv {
            flags |= GDP_STATE_FLAG_HAS_MQA_KV;
        }
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let sp = &g.slot_pool;
                let conv_off = slot.saturating_mul(sp.gdp_conv_slot_bytes);
                let s_off = slot.saturating_mul(sp.gdp_s_slot_bytes);
                let mut conv_states = Vec::with_capacity(sp.gdp_conv_pools.len());
                let mut s_states = Vec::with_capacity(sp.gdp_s_pools.len());
                for cb in &sp.gdp_conv_pools {
                    let mut host = vec![0.0f32; sp.gdp_conv_slot_bytes / 4];
                    cb.download_at_async(conv_off, &mut host, &g.stream)?;
                    conv_states.push(host);
                }
                for sb in &sp.gdp_s_pools {
                    let mut host = vec![0.0f32; sp.gdp_s_slot_bytes / 4];
                    sb.download_at_async(s_off, &mut host, &g.stream)?;
                    s_states.push(host);
                }
                let mut mqa_k = Vec::new();
                let mut mqa_v = Vec::new();
                let mut mqa_idx_k = Vec::new();
                if include_mqa_kv {
                    let n_mqa = sp.mqa_k_caches[slot].len();
                    let k_bytes = n_tok.saturating_mul(geometry.mqa_k_row_bytes as usize);
                    let v_bytes = n_tok.saturating_mul(geometry.mqa_v_row_bytes as usize);
                    let idx_bytes = n_tok.saturating_mul(geometry.mqa_idx_row_bytes as usize);
                    mqa_k.reserve(n_mqa);
                    mqa_v.reserve(n_mqa);
                    mqa_idx_k.reserve(n_mqa);
                    for i in 0..n_mqa {
                        let mut kh = vec![0u8; k_bytes];
                        let mut vh = vec![0u8; v_bytes];
                        let mut ih = vec![0u8; idx_bytes];
                        if k_bytes > 0 {
                            sp.mqa_k_caches[slot][i].download_at_async(0, &mut kh, &g.stream)?;
                        }
                        if v_bytes > 0 {
                            sp.mqa_v_caches[slot][i].download_at_async(0, &mut vh, &g.stream)?;
                        }
                        if idx_bytes > 0 {
                            sp.mqa_idx_k_caches[slot][i].download_at_async(0, &mut ih, &g.stream)?;
                        }
                        mqa_k.push(kh);
                        mqa_v.push(vh);
                        mqa_idx_k.push(ih);
                    }
                }
                g.stream.synchronize()?;
                let prompt = CompiledGdpPrompt {
                    geometry,
                    flags,
                    adapter_key,
                    config_hash64,
                    prefix_tokens,
                    conv_states,
                    s_states,
                    last_h_final: sp.last_h_final[slot].clone(),
                    mqa_k,
                    mqa_v,
                    mqa_idx_k,
                };
                prompt.validate()?;
                Ok(prompt)
            }
            RuntimeBackend::Cpu(c) => {
                let st = &c.slots[slot];
                let conv_states: Vec<Vec<f32>> = st
                    .gdp_states
                    .iter()
                    .map(|g| g.conv_state.clone())
                    .collect();
                let s_states: Vec<Vec<f32>> =
                    st.gdp_states.iter().map(|g| g.s_mat.clone()).collect();
                let mut mqa_k = Vec::new();
                let mut mqa_v = Vec::new();
                let mut mqa_idx_k = Vec::new();
                if include_mqa_kv {
                    let n_mqa = st.mqa_caches.len();
                    mqa_k.reserve(n_mqa);
                    mqa_v.reserve(n_mqa);
                    mqa_idx_k.reserve(n_mqa);
                    for cache in &st.mqa_caches {
                        let k_elems = n_tok.saturating_mul(cache.k_stride());
                        let v_elems = n_tok.saturating_mul(cache.v_stride());
                        let i_elems = n_tok.saturating_mul(cache.indexer_head_dim);
                        let mut kb = Vec::with_capacity(k_elems.saturating_mul(4));
                        for &v in &cache.k_cache[..k_elems] {
                            kb.extend_from_slice(&v.to_le_bytes());
                        }
                        let mut vb = Vec::with_capacity(v_elems.saturating_mul(4));
                        for &v in &cache.v_cache[..v_elems] {
                            vb.extend_from_slice(&v.to_le_bytes());
                        }
                        let mut ib = Vec::with_capacity(i_elems.saturating_mul(4));
                        for &v in &cache.idx_k_cache[..i_elems] {
                            ib.extend_from_slice(&v.to_le_bytes());
                        }
                        mqa_k.push(kb);
                        mqa_v.push(vb);
                        mqa_idx_k.push(ib);
                    }
                }
                let prompt = CompiledGdpPrompt {
                    geometry,
                    flags,
                    adapter_key,
                    config_hash64,
                    prefix_tokens,
                    conv_states,
                    s_states,
                    last_h_final: c.slot_last_h[slot].clone(),
                    mqa_k,
                    mqa_v,
                    mqa_idx_k,
                };
                prompt.validate()?;
                Ok(prompt)
            }
        }
    }

    pub fn import_compiled_gdp_prompt(
        &mut self,
        slot: usize,
        prompt: &CompiledGdpPrompt,
    ) -> Result<usize, String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        prompt.validate()?;
        let expected_hash = self.gdp_config_hash64();
        if prompt.config_hash64 != expected_hash {
            return Err(format!(
                "CompiledGdpPrompt config_hash64 mismatch: got {:#018x}, expected {:#018x}",
                prompt.config_hash64, expected_hash
            ));
        }
        let expected_geom = self.gdp_state_geometry();
        if prompt.geometry.n_gdp_layers != expected_geom.n_gdp_layers
            || prompt.geometry.n_heads != expected_geom.n_heads
            || prompt.geometry.k_dim != expected_geom.k_dim
            || prompt.geometry.v_dim != expected_geom.v_dim
            || prompt.geometry.d_conv != expected_geom.d_conv
            || prompt.geometry.conv_channels != expected_geom.conv_channels
            || prompt.geometry.hidden_dim != expected_geom.hidden_dim
        {
            return Err("CompiledGdpPrompt GDP geometry mismatch".to_string());
        }
        if prompt.has_mqa_kv() && prompt.geometry != expected_geom {
            return Err("CompiledGdpPrompt MQA KV geometry/quant mismatch".to_string());
        }
        let n_tok = prompt.prefix_tokens.len();
        if prompt.has_mqa_kv() && n_tok > self.rt_cfg.max_context {
            return Err(format!(
                "CompiledGdpPrompt prefix_len {n_tok} > max_context {}",
                self.rt_cfg.max_context
            ));
        }
        self.reset_slot(slot)?;
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                if prompt.has_mqa_kv() {
                    let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                    ensure_gpu_slot_kv_capacity(
                        g,
                        slot,
                        n_tok,
                        vram_cap_bytes,
                        &mut self.telemetry,
                    )?;
                }
                let sp = &mut g.slot_pool;
                let conv_off = slot.saturating_mul(sp.gdp_conv_slot_bytes);
                let s_off = slot.saturating_mul(sp.gdp_s_slot_bytes);
                for (dst, src) in sp.gdp_conv_pools.iter().zip(prompt.conv_states.iter()) {
                    dst.upload_at_async(conv_off, src, &g.stream)?;
                }
                for (dst, src) in sp.gdp_s_pools.iter().zip(prompt.s_states.iter()) {
                    dst.upload_at_async(s_off, src, &g.stream)?;
                }
                if prompt.has_mqa_kv() {
                    for i in 0..sp.mqa_k_caches[slot].len() {
                        if !prompt.mqa_k[i].is_empty() {
                            sp.mqa_k_caches[slot][i].upload_at_async(
                                0,
                                &prompt.mqa_k[i],
                                &g.stream,
                            )?;
                        }
                        if !prompt.mqa_v[i].is_empty() {
                            sp.mqa_v_caches[slot][i].upload_at_async(
                                0,
                                &prompt.mqa_v[i],
                                &g.stream,
                            )?;
                        }
                        if !prompt.mqa_idx_k[i].is_empty() {
                            sp.mqa_idx_k_caches[slot][i].upload_at_async(
                                0,
                                &prompt.mqa_idx_k[i],
                                &g.stream,
                            )?;
                        }
                    }
                    sp.seq_len[slot] = n_tok;
                } else {
                    sp.seq_len[slot] = 0;
                }
                sp.mtp_seq_len[slot] = 0;
                if prompt.has_last_h_final() {
                    sp.last_h_final[slot].copy_from_slice(&prompt.last_h_final);
                }
                g.stream.synchronize()?;
            }
            RuntimeBackend::Cpu(c) => {
                let st = &mut c.slots[slot];
                for (dst, src) in st.gdp_states.iter_mut().zip(prompt.conv_states.iter()) {
                    dst.conv_state.copy_from_slice(src);
                }
                for (dst, src) in st.gdp_states.iter_mut().zip(prompt.s_states.iter()) {
                    dst.s_mat.copy_from_slice(src);
                }
                if prompt.has_mqa_kv() {
                    for (il, cache) in st.mqa_caches.iter_mut().enumerate() {
                        for (dst, ch) in cache
                            .k_cache
                            .iter_mut()
                            .zip(prompt.mqa_k[il].chunks_exact(4))
                        {
                            *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        }
                        for (dst, ch) in cache
                            .v_cache
                            .iter_mut()
                            .zip(prompt.mqa_v[il].chunks_exact(4))
                        {
                            *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        }
                        for (dst, ch) in cache
                            .idx_k_cache
                            .iter_mut()
                            .zip(prompt.mqa_idx_k[il].chunks_exact(4))
                        {
                            *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        }
                        cache.seq_len = n_tok;
                    }
                    st.seq_len = n_tok;
                } else {
                    for cache in &mut st.mqa_caches {
                        cache.seq_len = 0;
                    }
                    st.seq_len = 0;
                }
                st.mtp_seq_len = 0;
                if prompt.has_last_h_final() {
                    c.slot_last_h[slot].copy_from_slice(&prompt.last_h_final);
                }
            }
        }
        if prompt.has_mqa_kv() {
            self.slot_tokens[slot] = prompt.prefix_tokens.clone();
            Ok(n_tok)
        } else {
            self.slot_tokens[slot].clear();
            Ok(0)
        }
    }

    pub fn inject_gdp_state_delta(
        &mut self,
        slot: usize,
        delta: &GdpStateDelta,
        beta: f32,
    ) -> Result<GdpSteerStats, String> {
        if slot >= self.rt_cfg.max_slots {
            return Err(format!("slot {slot} >= max_slots {}", self.rt_cfg.max_slots));
        }
        delta.validate()?;
        let expected_hash = self.gdp_config_hash64();
        if delta.config_hash64 != expected_hash {
            return Err(format!(
                "GdpStateDelta config_hash64 mismatch: got {:#018x}, expected {:#018x}",
                delta.config_hash64, expected_hash
            ));
        }
        if beta == 0.0 {
            return Ok(GdpSteerStats::default());
        }
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let sp = &g.slot_pool;
                let conv_off = slot.saturating_mul(sp.gdp_conv_slot_bytes);
                let s_off = slot.saturating_mul(sp.gdp_s_slot_bytes);
                let mut conv_states = Vec::with_capacity(if delta.include_conv {
                    sp.gdp_conv_pools.len()
                } else {
                    0
                });
                let mut s_states = Vec::with_capacity(sp.gdp_s_pools.len());
                if delta.include_conv {
                    for cb in &sp.gdp_conv_pools {
                        let mut host = vec![0.0f32; sp.gdp_conv_slot_bytes / 4];
                        cb.download_at_async(conv_off, &mut host, &g.stream)?;
                        conv_states.push(host);
                    }
                }
                for sb in &sp.gdp_s_pools {
                    let mut host = vec![0.0f32; sp.gdp_s_slot_bytes / 4];
                    sb.download_at_async(s_off, &mut host, &g.stream)?;
                    s_states.push(host);
                }
                g.stream.synchronize()?;
                let stats = delta.apply_in_place(&mut conv_states, &mut s_states, beta)?;
                if delta.include_conv {
                    for (dst, src) in sp.gdp_conv_pools.iter().zip(conv_states.iter()) {
                        dst.upload_at_async(conv_off, src, &g.stream)?;
                    }
                }
                for (dst, src) in sp.gdp_s_pools.iter().zip(s_states.iter()) {
                    dst.upload_at_async(s_off, src, &g.stream)?;
                }
                g.stream.synchronize()?;
                Ok(stats)
            }
            RuntimeBackend::Cpu(c) => {
                let st = &mut c.slots[slot];
                let mut conv_states = Vec::with_capacity(if delta.include_conv {
                    st.gdp_states.len()
                } else {
                    0
                });
                let mut s_states = Vec::with_capacity(st.gdp_states.len());
                for g in &st.gdp_states {
                    if delta.include_conv {
                        conv_states.push(g.conv_state.clone());
                    }
                    s_states.push(g.s_mat.clone());
                }
                let stats = delta.apply_in_place(&mut conv_states, &mut s_states, beta)?;
                for (il, g) in st.gdp_states.iter_mut().enumerate() {
                    g.s_mat.copy_from_slice(&s_states[il]);
                    if delta.include_conv {
                        g.conv_state.copy_from_slice(&conv_states[il]);
                    }
                }
                Ok(stats)
            }
        }
    }

    pub fn step_dual_reality_token(
        &mut self,
        official_slot: usize,
        heretic_shadow_slot: Option<usize>,
        token_id: u32,
        decode_step: usize,
    ) -> Result<(Vec<f32>, DualRealityGateDecision), String> {
        let cfg = self.dual_reality_cfg.clone();
        cfg.validate()?;
        if official_slot >= self.rt_cfg.max_slots {
            return Err(format!(
                "step_dual_reality_token official_slot {official_slot} >= max_slots {}",
                self.rt_cfg.max_slots
            ));
        }
        let proj_scale = self.effective_slot_proj_scale(official_slot);
        let engram_alpha = self.effective_slot_engram_alpha(official_slot);
        let steer_strength = self.effective_slot_steer_strength(official_slot);

        if let Some(shadow_slot) = heretic_shadow_slot {
            if shadow_slot >= self.rt_cfg.max_slots || shadow_slot == official_slot {
                return Err(format!(
                    "step_dual_reality_token invalid heretic_shadow_slot {shadow_slot} (official={official_slot}, max={})",
                    self.rt_cfg.max_slots
                ));
            }
            if cfg.is_active()
                && cfg.prefer_m2_batch
                && matches!(self.backend, RuntimeBackend::Gpu(_))
            {
                let (pos_o, pos_h) = match &self.backend {
                    RuntimeBackend::Gpu(g) => (
                        g.slot_pool.seq_len[official_slot] as i32,
                        g.slot_pool.seq_len[shadow_slot] as i32,
                    ),
                    RuntimeBackend::Cpu(_) => return Err("backend mismatch".to_string()),
                };
                let slots = [official_slot, shadow_slot];
                let positions = [pos_o, pos_h];
                let tok_u32 = [token_id, token_id];
                let row_lora_scales = [0.0f32, cfg.heretic_lora_scale];
                let row_proj_scales = [proj_scale, proj_scale];
                let row_steer_strengths = [steer_strength, steer_strength];
                let local_lrs = [0usize, 1usize];
                let prec = self.cpu_precision();
                let max_swaps = self.max_swaps_per_step();
                let vocab = self.cfg.vocab_size;
                let out = {
                    let pool_ref = self.pool.as_ref();
                    let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                    let RuntimeBackend::Gpu(g) = &mut self.backend else {
                        return Err("dual_reality M2 GPU backend mismatch".to_string());
                    };
                    let need_o = usize::try_from(pos_o).unwrap_or(0).saturating_add(1);
                    let need_h = usize::try_from(pos_h).unwrap_or(0).saturating_add(1);
                    ensure_gpu_slot_kv_capacity(
                        g,
                        official_slot,
                        need_o,
                        vram_cap_bytes,
                        &mut self.telemetry,
                    )?;
                    ensure_gpu_slot_kv_capacity(
                        g,
                        shadow_slot,
                        need_h,
                        vram_cap_bytes,
                        &mut self.telemetry,
                    )?;
                    forward_batch_gpu_with_adapters_ext(
                        &g.ptx,
                        g.cublas.as_ref(),
                        &g.weights,
                        &g.token_embd,
                        g.arena.as_mut(),
                        g.dax_store.as_ref(),
                        &mut g.vcache,
                        &mut g.slot_pool,
                        None,
                        &mut g.scratch,
                        &mut g.cpu_work,
                        &mut g.graphs,
                        g.whole_step.as_mut(),
                        pool_ref,
                        &tok_u32,
                        &row_lora_scales,
                        &row_proj_scales,
                        &row_steer_strengths,
                        false,
                        GpuLogitReadout::Full,
                        GpuBatchMode::MultiSlotDecode {
                            slots: &slots,
                            positions: &positions,
                        },
                        &local_lrs,
                        prec,
                        max_swaps,
                        0,
                        false,
                        &g.stream,
                    )?
                };
                self.record_gpu_timings(&out.timings);
                self.slot_tokens[official_slot].push(token_id as i32);
                self.slot_tokens[shadow_slot].push(token_id as i32);
                self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(2);
                if out.logits.len() < vocab.saturating_mul(2) {
                    return Err(format!(
                        "dual_reality M2 logits len {} < 2*vocab {}",
                        out.logits.len(),
                        vocab.saturating_mul(2)
                    ));
                }
                let off_logits = &out.logits[..vocab];
                let her_logits = &out.logits[vocab..vocab * 2];
                let gate = evaluate_official_gate(off_logits, decode_step, &cfg)?;
                self.dual_reality_telemetry.record(gate.decision, true);
                if gate.decision.should_fire() {
                    let mut blended = vec![0.0f32; vocab];
                    apply_dual_reality_logits_in_place(
                        off_logits,
                        her_logits,
                        cfg.alpha,
                        cfg.plausibility_beta,
                        &mut blended,
                    )?;
                    return Ok((blended, gate.decision));
                }
                return Ok((off_logits.to_vec(), gate.decision));
            }
            let tr_off = self.forward_token_with_trace_and_adapters_ext(
                official_slot,
                token_id,
                0.0,
                proj_scale,
                engram_alpha,
                steer_strength,
                None,
                GpuLogitReadout::Full,
                false,
            )?;
            let tr_her = self.forward_token_with_trace_and_adapters_ext(
                shadow_slot,
                token_id,
                cfg.heretic_lora_scale,
                proj_scale,
                engram_alpha,
                steer_strength,
                None,
                GpuLogitReadout::Full,
                false,
            )?;
            let gate = evaluate_official_gate(&tr_off.logits, decode_step, &cfg)?;
            self.dual_reality_telemetry.record(gate.decision, false);
            if gate.decision.should_fire() {
                let mut blended = vec![0.0f32; tr_off.logits.len()];
                apply_dual_reality_logits_in_place(
                    &tr_off.logits,
                    &tr_her.logits,
                    cfg.alpha,
                    cfg.plausibility_beta,
                    &mut blended,
                )?;
                return Ok((blended, gate.decision));
            }
            return Ok((tr_off.logits, gate.decision));
        }

        if !cfg.is_active() {
            let tr = self.forward_token_with_trace_and_adapters_ext(
                official_slot,
                token_id,
                self.slot_lora_scales.get(official_slot).copied().unwrap_or(0.0),
                proj_scale,
                engram_alpha,
                steer_strength,
                None,
                GpuLogitReadout::Full,
                false,
            )?;
            self.dual_reality_telemetry
                .record(DualRealityGateDecision::Disabled, false);
            return Ok((tr.logits, DualRealityGateDecision::Disabled));
        }

        let pre_len = self.slot_tokens[official_slot].len();
        let use_d2d_snap = match &self.backend {
            RuntimeBackend::Gpu(g) => !g.spec_snapshots.sets.is_empty(),
            RuntimeBackend::Cpu(c) => !c.spec_snapshots.is_empty(),
        };
        let host_snap = if use_d2d_snap {
            self.capture_spec_snapshot(official_slot, 0)?;
            None
        } else {
            Some(self.export_compiled_gdp_prompt(official_slot, true)?)
        };

        let tr_off = self.forward_token_with_trace_and_adapters_ext(
            official_slot,
            token_id,
            0.0,
            proj_scale,
            engram_alpha,
            steer_strength,
            None,
            GpuLogitReadout::Full,
            false,
        )?;
        let gate = evaluate_official_gate(&tr_off.logits, decode_step, &cfg)?;
        self.dual_reality_telemetry.record(gate.decision, false);
        if !gate.decision.should_fire() {
            return Ok((tr_off.logits, gate.decision));
        }

        if let Some(ref snap) = host_snap {
            let _ = self.import_compiled_gdp_prompt(official_slot, snap)?;
        } else {
            self.restore_spec_snapshot(official_slot, 0, pre_len)?;
            self.slot_tokens[official_slot].truncate(pre_len);
        }
        let tr_her = self.forward_token_with_trace_and_adapters_ext(
            official_slot,
            token_id,
            cfg.heretic_lora_scale,
            proj_scale,
            engram_alpha,
            steer_strength,
            None,
            GpuLogitReadout::Full,
            false,
        )?;
        let mut blended = vec![0.0f32; tr_off.logits.len()];
        apply_dual_reality_logits_in_place(
            &tr_off.logits,
            &tr_her.logits,
            cfg.alpha,
            cfg.plausibility_beta,
            &mut blended,
        )?;
        Ok((blended, gate.decision))
    }

    pub fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.allocate_seq_with_adapter(prompt_tokens, 0)
    }

    pub fn allocate_seq_with_adapter(
        &mut self,
        prompt_tokens: &[i32],
        adapter_key: u64,
    ) -> Result<SeqKvState, String> {
        let (mut seq, _) = self.kv_pool.allocate_seq_for_adapter(&[], adapter_key)?;
        let slot = seq.swa_ring_id;
        self.reset_slot(slot)?;
        self.slot_adapter_keys[slot] = adapter_key;
        self.slot_lora_scales[slot] = 0.0;
        self.slot_proj_scales[slot] = 0.0;
        self.slot_engram_alphas[slot] = 0.0;
        self.slot_steer_strengths[slot] = 0.0;
        self.slot_decode_steps[slot] = 0;
        if let RuntimeBackend::Gpu(g) = &mut self.backend {
            g.slot_pool.in_use[slot] = true;
        }
        let cached = self.try_restore_prefix(slot, prompt_tokens, adapter_key)?;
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
                g.slot_pool.in_use[slot] = false;
                if g.slot_pool.vmm_kv_enabled && g.stream.synchronize().is_ok() {
                    let _ = shrink_gpu_slot_kv_on_release(
                        g,
                        slot,
                        self.rt_cfg.max_context,
                        &mut self.telemetry,
                    );
                }
            }
            self.slot_tokens[slot].clear();
            self.slot_adapter_keys[slot] = 0;
            self.slot_lora_scales[slot] = 0.0;
            self.slot_proj_scales[slot] = 0.0;
            self.slot_engram_alphas[slot] = 0.0;
            self.slot_steer_strengths[slot] = 0.0;
            self.slot_decode_steps[slot] = 0;
            self.slot_mtp_gates[slot].reset();
            if self.last_spec_slot == Some(slot) {
                self.last_spec_slot = None;
            }
            if self.last_m1_decode_slot == Some(slot) {
                self.last_m1_decode_slot = None;
            }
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
        let base_depth = max_draft
            .min(self.rt_cfg.mtp_draft_depth)
            .min(NEMOCHONK_MTP_MAX_DEPTH);
        let slot = seq.swa_ring_id;
        if base_depth == 0 || !self.cfg.has_mtp() || slot >= self.rt_cfg.max_slots {
            return Ok(Vec::new());
        }
        let depth = self.slot_mtp_gates[slot].recommended_depth(base_depth, self.rt_cfg.deterministic);
        if depth == 0 || anchor_pos + depth >= self.rt_cfg.max_context {
            return Ok(Vec::new());
        }
        let t_draft = Instant::now();
        let cands = if matches!(self.backend, RuntimeBackend::Gpu(_)) {
            let prec = self.cpu_precision();
            let (cands, timings) = {
                let pool_ref = self.pool.as_ref();
                let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                let RuntimeBackend::Gpu(g) = &mut self.backend else {
                    return Err("draft_tokens_with_history GPU backend mismatch".to_string());
                };
                let need_mtp = g.slot_pool.mtp_seq_len[slot].saturating_add(depth);
                ensure_gpu_slot_kv_capacity(
                    g,
                    slot,
                    need_mtp,
                    vram_cap_bytes,
                    &mut self.telemetry,
                )?;
                draft_mtp_stochastic_gpu(
                    &g.ptx,
                    g.cublas.as_ref(),
                    &g.weights,
                    &g.token_embd,
                    g.arena.as_ref(),
                    g.dax_store.as_ref(),
                    &mut g.vcache,
                    &mut g.slot_pool,
                    slot,
                    &mut g.scratch,
                    &mut g.cpu_work,
                    &mut g.graphs,
                    pool_ref,
                    anchor_tok,
                    depth,
                    sampling,
                    rng_state,
                    prec,
                    &g.mtp_shortlist,
                    &g.stream,
                )?
            };
            self.record_gpu_timings(&timings);
            cands
        } else {
            let (saved_mtp_len, mut cur_h) = match &self.backend {
                RuntimeBackend::Cpu(c) => (c.slots[slot].mtp_seq_len, c.slot_last_h[slot].clone()),
                RuntimeBackend::Gpu(_) => return Err("CPU backend mismatch".to_string()),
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
            if let RuntimeBackend::Cpu(c) = &mut self.backend {
                c.slots[slot].rollback_mtp_only(saved_mtp_len)?;
            }
            cands
        };
        self.telemetry.mtp_draft_us = self
            .telemetry
            .mtp_draft_us
            .saturating_add(t_draft.elapsed().as_micros() as u64);

        self.telemetry.mtp_drafted = self
            .telemetry
            .mtp_drafted
            .saturating_add(cands.len() as u64);
        self.pending_spec_slot = Some(slot);
        self.last_spec_slot = Some(slot);
        self.pending_spec_drafts = cands.iter().map(|c| c.token_id).collect();
        self.pending_spec_inputs.clear();
        self.pending_spec_pre_h = match &self.backend {
            RuntimeBackend::Gpu(g) => g.slot_pool.last_h_final[slot].clone(),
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
                let pre_h = core::mem::take(&mut self.pending_spec_pre_h);
                let n_catchup = (accepted_row + 1).min(inputs.len()).min(step_hs.len());
                if n_catchup > 0 {
                    match &self.backend {
                        RuntimeBackend::Gpu(_) => {
                            let d = self.cfg.n_embd;
                            let mut cu_toks = Vec::with_capacity(n_catchup);
                            let mut cu_hs = Vec::with_capacity(n_catchup * d);
                            for r in 0..n_catchup {
                                if let Ok(tok_u) = u32::try_from(inputs[r]) {
                                    cu_toks.push(tok_u);
                                    if r == 0 {
                                        cu_hs.extend_from_slice(&pre_h);
                                    } else {
                                        cu_hs.extend_from_slice(&step_hs[r - 1]);
                                    }
                                }
                            }
                            if !cu_toks.is_empty() {
                                let _ = self.catchup_mtp_kv_batch_gpu(slot, &cu_toks, &cu_hs);
                            }
                        }
                        RuntimeBackend::Cpu(_) => {
                            let mut mtp_h = pre_h;
                            for r in 0..n_catchup {
                                if let Ok(tok_u) = u32::try_from(inputs[r]) {
                                    let _ = self.forward_mtp_step(slot, tok_u, &mtp_h);
                                }
                                mtp_h = step_hs[r].clone();
                            }
                        }
                    }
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

    pub fn notify_spec_outcome(
        &mut self,
        drafted: usize,
        accepted: usize,
        entropy_nats: f32,
        _verify_ms: f32,
    ) {
        self.telemetry.mtp_accepted = self
            .telemetry
            .mtp_accepted
            .saturating_add(accepted as u64);
        if let Some(slot) = self.last_spec_slot.take().or(self.pending_spec_slot) {
            if let Some(gate) = self.slot_mtp_gates.get_mut(slot) {
                gate.observe_spec_outcome(drafted, accepted, entropy_nats);
            }
        }
    }

    pub fn notify_decode_entropy(&mut self, batch_m: usize, entropy_nats: f32) {
        if batch_m == 1 {
            if let Some(slot) = self.last_m1_decode_slot {
                if let Some(gate) = self.slot_mtp_gates.get_mut(slot) {
                    gate.observe_decode_entropy(entropy_nats);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_single_seq_prefill_run(
        &mut self,
        slot: usize,
        tokens: &[i32],
        row_lora_scales: &[f32],
        row_proj_scales: &[f32],
        row_engram_alphas: &[f32],
        row_steer_strengths: &[f32],
        run_histories: &[&[i32]],
        start_pos: usize,
        global_offset: usize,
        logit_rows: &[usize],
        row_sampling: Option<&[&SamplingParams]>,
        logit_slots: &mut [Option<LogitRow>],
        update_mtp: bool,
    ) -> Result<(), String> {
        let n = tokens.len();
        let d = self.cfg.n_embd;
        let vocab = self.cfg.vocab_size;
        let prec = self.cpu_precision();
        let max_swaps = self.max_swaps_per_step();
        let prefill_swaps = self.prefill_swaps_per_chunk();
        let mut tok_u32 = Vec::with_capacity(n);
        for &t in tokens {
            tok_u32.push(
                u32::try_from(t)
                    .map_err(|_| format!("negative token id {t} in prefill batch"))?,
            );
        }

        let proj_active = self.has_ortho_proj()
            && row_proj_scales.iter().any(|&s| s.is_finite() && s != 0.0);
        let span_cfg = self.span_prefill_cfg;
        let can_span_backend = !proj_active
            && self.layer_major_prefill_enabled
            && self.cfg.moe_latent_size > 0
            && self.cfg.moe_latent_size % 32 == 0
            && match &self.backend {
                RuntimeBackend::Gpu(g) => g.cublas.is_some(),
                RuntimeBackend::Cpu(_) => false,
            };

        if let RuntimeBackend::Gpu(g) = &mut self.backend {
            let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
            let need_toks = start_pos.saturating_add(n);
            ensure_gpu_slot_kv_capacity(
                g,
                slot,
                need_toks,
                vram_cap_bytes,
                &mut self.telemetry,
            )?;
        }

        let mut off = 0usize;
        while off < n {
            let rem = n - off;
            let cur_pos = start_pos + off;
            let span_max = if can_span_backend && rem >= span_cfg.min_tokens {
                let cap = match &self.backend {
                    RuntimeBackend::Gpu(g) => {
                        let mut c = g.scratch.span_cap.min(span_cfg.span_tokens);
                        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                        let free_vram = vram_cap_bytes.saturating_sub(g.vram_total_bytes);
                        let dl = self.cfg.moe_latent_size;
                        let top_k = self.cfg.n_expert_used;
                        let max_exp_w_f16_elems = self
                            .cfg
                            .expert_feed_forward_length
                            .iter()
                            .take(self.cfg.n_layer)
                            .copied()
                            .max()
                            .unwrap_or(0)
                            .saturating_mul(dl);
                        let need_slab_w_f16_elems = if max_exp_w_f16_elems > g.scratch.w_f16_max_elems
                        {
                            max_exp_w_f16_elems
                        } else {
                            0
                        };
                        if let Ok(layout) =
                            SpanActSlabLayout::compute_with_w_f16(c, dl, top_k, need_slab_w_f16_elems)
                        {
                            let mut pool_caps =
                                Vec::with_capacity(g.weights.vram_experts.pool_bufs.len());
                            for (p_idx, buf) in g.weights.vram_experts.pool_bufs.iter().enumerate() {
                                let stride = g
                                    .weights
                                    .vram_experts
                                    .pool_strides
                                    .get(p_idx)
                                    .copied()
                                    .unwrap_or(0);
                                let n_slots = if stride > 0 { buf.bytes() / stride } else { 0 };
                                pool_caps.push((n_slots, stride));
                            }
                            let borrow_cap = max_borrowable_span_tokens_with_w_f16(
                                &pool_caps,
                                span_cfg.borrow_slots,
                                dl,
                                top_k,
                                need_slab_w_f16_elems,
                                c,
                            );
                            if borrow_cap < c
                                && layout.total_bytes > free_vram
                                && borrow_cap >= span_cfg.min_tokens
                            {
                                c = borrow_cap;
                            }
                        }
                        c
                    }
                    RuntimeBackend::Cpu(_) => PREFILL_CHUNK_MAX,
                };
                next_span_radix_cap(cur_pos, rem, cap)
            } else {
                0
            };
            let use_span_now = can_span_backend && span_max >= span_cfg.min_tokens;
            let chunk_len = if use_span_now {
                span_max
            } else {
                rem.min(PREFILL_CHUNK_MAX)
            };
            let chunk_global_start = global_offset + off;
            let chunk_global_end = chunk_global_start + chunk_len;
            let mut local_lrs = Vec::new();
            let mut lr_map = Vec::new();
            for (lr_idx, &gr) in logit_rows.iter().enumerate() {
                if gr >= chunk_global_start && gr < chunk_global_end {
                    local_lrs.push(gr - chunk_global_start);
                    lr_map.push(lr_idx);
                }
            }
            let sub_sampling: Vec<&SamplingParams> = match row_sampling {
                Some(rs) if !lr_map.is_empty() => lr_map.iter().map(|&li| rs[li]).collect(),
                _ => Vec::new(),
            };

            let (prev_h_before, mtp_aligned) = match &self.backend {
                RuntimeBackend::Gpu(g) => {
                    let aligned = update_mtp
                        && self.cfg.has_mtp()
                        && if cur_pos == 0 {
                            g.slot_pool.mtp_seq_len[slot] == 0
                        } else {
                            g.slot_pool.mtp_seq_len[slot] + 1 == cur_pos
                        };
                    let ph = if aligned && cur_pos > 0 {
                        g.slot_pool.last_h_final[slot].clone()
                    } else {
                        Vec::new()
                    };
                    (ph, aligned)
                }
                RuntimeBackend::Cpu(_) => (Vec::new(), false),
            };

            let (out, finalized_rows) = {
                let pool_ref = self.pool.as_ref();
                let RuntimeBackend::Gpu(g) = &mut self.backend else {
                    return Err("run_gpu_single_seq_prefill_run called on CPU backend".to_string());
                };
                let chunk_scales: &[f32] = if row_lora_scales.len() == n {
                    &row_lora_scales[off..off + chunk_len]
                } else {
                    &[]
                };
                let chunk_proj_scales: &[f32] = if row_proj_scales.len() == n {
                    &row_proj_scales[off..off + chunk_len]
                } else {
                    &[]
                };
                let chunk_engram_alphas: &[f32] = if row_engram_alphas.len() == n {
                    &row_engram_alphas[off..off + chunk_len]
                } else {
                    &[]
                };
                let chunk_steer_scales: &[f32] = if row_steer_strengths.len() == n {
                    &row_steer_strengths[off..off + chunk_len]
                } else {
                    &[]
                };
                let chunk_histories: &[&[i32]] = if run_histories.len() == n {
                    &run_histories[off..off + chunk_len]
                } else {
                    &[]
                };
                let chunk_toks_i32 = &tokens[off..off + chunk_len];
                let slot_prefix = &self.slot_tokens[slot];
                let any_chunk_engram = chunk_engram_alphas.iter().any(|&a| a != 0.0);

                if use_span_now {
                    if g.span_workspace.is_none() {
                        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                        g.span_workspace = Some(SpanPrefillGpuWorkspace::allocate(
                            &g.ctx,
                            &self.cfg,
                            &g.weights,
                            g.scratch.span_cap,
                            &mut g.vram_total_bytes,
                            vram_cap_bytes,
                        )?);
                        self.telemetry.vram_used_bytes = g.vram_total_bytes;
                    }
                    let cublas_ref = g
                        .cublas
                        .as_ref()
                        .ok_or_else(|| "span prefill requires cuBLAS handle".to_string())?;
                    let ws_ref = g
                        .span_workspace
                        .as_mut()
                        .ok_or_else(|| "span prefill workspace missing".to_string())?;
                    let weights_ref = &g.weights;
                    let host_engram_opt = &mut self.host_engram;
                    let telem_ref = &mut self.telemetry;
                    let mut hook_closure = |c_start: usize, cm: usize, s: &CudaStream| -> Result<bool, String> {
                        if !any_chunk_engram {
                            return Ok(false);
                        }
                        let (Some(he), Some(graft)) =
                            (host_engram_opt.as_mut(), weights_ref.engram_graft.as_ref())
                        else {
                            return Ok(false);
                        };
                        he.prepare_and_upload_gpu(
                            graft,
                            cm,
                            |lt| {
                                let s_idx = c_start + lt;
                                let alpha = chunk_engram_alphas.get(s_idx).copied().unwrap_or(0.0);
                                if let Some(h) = chunk_histories.get(s_idx).filter(|h| !h.is_empty()) {
                                    (&[], h, h.len() - 1, slot, alpha)
                                } else {
                                    (slot_prefix.as_slice(), chunk_toks_i32, s_idx, slot, alpha)
                                }
                            },
                            s,
                            telem_ref,
                        )
                    };
                    let hook_opt: Option<
                        &mut dyn FnMut(usize, usize, &CudaStream) -> Result<bool, String>,
                    > = if any_chunk_engram && weights_ref.engram_graft.is_some() {
                        Some(&mut hook_closure)
                    } else {
                        None
                    };
                    let out = forward_span_prefill_gpu_with_adapters(
                        &g.ctx,
                        &g.ptx,
                        cublas_ref,
                        weights_ref,
                        &g.token_embd,
                        g.arena.as_ref(),
                        g.dax_store.as_ref(),
                        &mut g.vcache,
                        &mut g.slot_pool,
                        &mut g.scratch,
                        ws_ref,
                        pool_ref,
                        slot,
                        cur_pos,
                        &tok_u32[off..off + chunk_len],
                        chunk_scales,
                        chunk_steer_scales,
                        hook_opt,
                        &local_lrs,
                        prec,
                        &span_cfg,
                        prefill_swaps,
                        &g.stream,
                    )?;
                    let mut rows = Vec::with_capacity(lr_map.len());
                    for i in 0..lr_map.len() {
                        rows.push(LogitRow::Full(
                            out.logits[i * vocab..(i + 1) * vocab].to_vec(),
                        ));
                    }
                    (out, rows)
                } else {
                    let engram_active = if any_chunk_engram {
                        if let (Some(he), Some(graft)) =
                            (self.host_engram.as_mut(), g.weights.engram_graft.as_ref())
                        {
                            he.prepare_and_upload_gpu(
                                graft,
                                chunk_len,
                                |lt| {
                                    let alpha = chunk_engram_alphas.get(lt).copied().unwrap_or(0.0);
                                    if let Some(h) = chunk_histories.get(lt).filter(|h| !h.is_empty()) {
                                        (&[], h, h.len() - 1, slot, alpha)
                                    } else {
                                        (slot_prefix.as_slice(), chunk_toks_i32, lt, slot, alpha)
                                    }
                                },
                                &g.stream,
                                &mut self.telemetry,
                            )?
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    let readout_plan = NcReadoutPlan::for_sampling(
                        &sub_sampling,
                        self.rt_cfg.hist1024_sampling,
                        self.rt_cfg.gpu_greedy_argmax,
                    );
                    let readout = readout_plan.as_readout();
                    let out = forward_batch_gpu_with_adapters_ext(
                        &g.ptx,
                        g.cublas.as_ref(),
                        &g.weights,
                        &g.token_embd,
                        g.arena.as_mut(),
                        g.dax_store.as_ref(),
                        &mut g.vcache,
                        &mut g.slot_pool,
                        None,
                        &mut g.scratch,
                        &mut g.cpu_work,
                        &mut g.graphs,
                        None,
                        pool_ref,
                        &tok_u32[off..off + chunk_len],
                        chunk_scales,
                        chunk_proj_scales,
                        chunk_steer_scales,
                        engram_active,
                        readout,
                        GpuBatchMode::SingleSeqPrefill {
                            slot,
                            start_pos: cur_pos,
                        },
                        &local_lrs,
                        prec,
                        max_swaps,
                        prefill_swaps,
                        false,
                        &g.stream,
                    )?;
                    let rows = finalize_planned_logit_rows(
                        &readout_plan,
                        &out.compact_wires,
                        &out.argmax_ids,
                        &out.logits,
                        &sub_sampling,
                        &mut g.scratch,
                        vocab,
                        &g.stream,
                    )?;
                    (out, rows)
                }
            };
            self.record_gpu_timings(&out.timings);

            if mtp_aligned {
                if cur_pos == 0 {
                    if chunk_len > 1 {
                        self.catchup_mtp_kv_batch_gpu(
                            slot,
                            &tok_u32[off + 1..off + chunk_len],
                            &out.h_finals[..(chunk_len - 1) * d],
                        )?;
                    }
                } else {
                    let mut mtp_hs = Vec::with_capacity(chunk_len * d);
                    mtp_hs.extend_from_slice(&prev_h_before);
                    if chunk_len > 1 {
                        mtp_hs.extend_from_slice(&out.h_finals[..(chunk_len - 1) * d]);
                    }
                    self.catchup_mtp_kv_batch_gpu(
                        slot,
                        &tok_u32[off..off + chunk_len],
                        &mtp_hs,
                    )?;
                }
            }

            let prev_len = self.slot_tokens[slot].len();
            self.slot_tokens[slot].extend_from_slice(&tokens[off..off + chunk_len]);
            let cur_len = self.slot_tokens[slot].len();
            self.telemetry.prefill_tokens = self
                .telemetry
                .prefill_tokens
                .saturating_add(chunk_len as u64);

            if should_checkpoint_prefix_len(prev_len, cur_len) {
                let _ = self.save_prefix_checkpoint(slot);
            }

            for (row, &lr_idx) in finalized_rows.into_iter().zip(lr_map.iter()) {
                logit_slots[lr_idx] = Some(row);
            }
            off += chunk_len;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_multi_slot_decode_run(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[i32],
        row_lora_scales: &[f32],
        row_proj_scales: &[f32],
        row_engram_alphas: &[f32],
        row_steer_strengths: &[f32],
        run_histories: &[&[i32]],
        global_offset: usize,
        logit_rows: &[usize],
        row_sampling: Option<&[&SamplingParams]>,
        logit_slots: &mut [Option<LogitRow>],
        update_mtp: bool,
    ) -> Result<(), String> {
        let m = tokens.len();
        let vocab = self.cfg.vocab_size;
        let prec = self.cpu_precision();
        let max_swaps = self.max_swaps_per_step();
        let mut tok_u32 = Vec::with_capacity(m);
        for &t in tokens {
            tok_u32.push(
                u32::try_from(t)
                    .map_err(|_| format!("negative token id {t} in MultiSlotDecode"))?,
            );
        }

        let mut local_lrs = Vec::new();
        let mut lr_map = Vec::new();
        for (lr_idx, &gr) in logit_rows.iter().enumerate() {
            if gr >= global_offset && gr < global_offset + m {
                local_lrs.push(gr - global_offset);
                lr_map.push(lr_idx);
            }
        }
        let sub_sampling: Vec<&SamplingParams> = match row_sampling {
            Some(rs) if !lr_map.is_empty() => lr_map.iter().map(|&li| rs[li]).collect(),
            _ => Vec::new(),
        };

        let mut prev_mtp_catchup: Vec<(usize, u32, Vec<f32>)> = Vec::new();
        if update_mtp && self.cfg.has_mtp() {
            if let RuntimeBackend::Gpu(g) = &self.backend {
                for t in 0..m {
                    let s = slots[t];
                    let sl = g.slot_pool.seq_len[s];
                    if sl > 0 && g.slot_pool.mtp_seq_len[s] + 1 == sl {
                        prev_mtp_catchup.push((
                            s,
                            tok_u32[t],
                            g.slot_pool.last_h_final[s].clone(),
                        ));
                    }
                }
            }
        }

        let (out, finalized_rows) = {
            let pool_ref = self.pool.as_ref();
            let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
            let RuntimeBackend::Gpu(g) = &mut self.backend else {
                return Err("run_gpu_multi_slot_decode_run called on CPU backend".to_string());
            };
            for (t, &s) in slots.iter().enumerate() {
                let need_toks = usize::try_from(positions[t]).unwrap_or(0).saturating_add(1);
                ensure_gpu_slot_kv_capacity(
                    g,
                    s,
                    need_toks,
                    vram_cap_bytes,
                    &mut self.telemetry,
                )?;
            }
            let any_engram = row_engram_alphas.iter().any(|&a| a != 0.0);
            let engram_active = if any_engram {
                if let (Some(he), Some(graft)) =
                    (self.host_engram.as_mut(), g.weights.engram_graft.as_ref())
                {
                    let slot_tokens_ref = &self.slot_tokens;
                    he.prepare_and_upload_gpu(
                        graft,
                        m,
                        |t| {
                            let s = slots[t];
                            let alpha = row_engram_alphas.get(t).copied().unwrap_or(0.0);
                            if let Some(h) = run_histories.get(t).filter(|h| !h.is_empty()) {
                                (&[], h, h.len() - 1, s, alpha)
                            } else {
                                (slot_tokens_ref[s].as_slice(), &tokens[t..t + 1], 0, s, alpha)
                            }
                        },
                        &g.stream,
                        &mut self.telemetry,
                    )?
                } else {
                    false
                }
            } else {
                false
            };
            let readout_plan = NcReadoutPlan::for_sampling(
                &sub_sampling,
                self.rt_cfg.hist1024_sampling,
                self.rt_cfg.gpu_greedy_argmax,
            );
            let readout = readout_plan.as_readout();
            let out = forward_batch_gpu_with_adapters_ext(
                &g.ptx,
                g.cublas.as_ref(),
                &g.weights,
                &g.token_embd,
                g.arena.as_mut(),
                g.dax_store.as_ref(),
                &mut g.vcache,
                &mut g.slot_pool,
                None,
                &mut g.scratch,
                &mut g.cpu_work,
                &mut g.graphs,
                g.whole_step.as_mut(),
                pool_ref,
                &tok_u32,
                row_lora_scales,
                row_proj_scales,
                row_steer_strengths,
                engram_active,
                readout,
                GpuBatchMode::MultiSlotDecode { slots, positions },
                &local_lrs,
                prec,
                max_swaps,
                0,
                false,
                &g.stream,
            )?;
            let rows = finalize_planned_logit_rows(
                &readout_plan,
                &out.compact_wires,
                &out.argmax_ids,
                &out.logits,
                &sub_sampling,
                &mut g.scratch,
                vocab,
                &g.stream,
            )?;
            (out, rows)
        };
        self.record_gpu_timings(&out.timings);

        for (s, tok_u, prev_h) in prev_mtp_catchup {
            self.catchup_mtp_kv_batch_gpu(s, &[tok_u], &prev_h)?;
        }

        for t in 0..m {
            self.slot_tokens[slots[t]].push(tokens[t]);
        }
        self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(m as u64);

        for (row, &lr_idx) in finalized_rows.into_iter().zip(lr_map.iter()) {
            logit_slots[lr_idx] = Some(row);
        }
        Ok(())
    }

    pub fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.step_batch_with_histories(tokens, positions, &[], seq_states, phys_slots, logit_rows)
    }

    pub fn step_batch_with_histories(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let rows = self.step_batch_rows_inner(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
            None,
        )?;
        let vocab = self.cfg.vocab_size;
        let mut out = Vec::with_capacity(rows.len().saturating_mul(vocab));
        for row in rows {
            match row {
                LogitRow::Full(v) => out.extend_from_slice(&v),
                LogitRow::Compact(_) | LogitRow::CompactWithZ { .. } => {
                    return Err(
                        "step_batch_with_histories unexpectedly received compact logit row"
                            .to_string(),
                    );
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        if logit_rows.len() != row_sampling.len() {
            return Err(format!(
                "step_batch_compact_with_z logit_rows len {} != row_sampling len {}",
                logit_rows.len(),
                row_sampling.len()
            ));
        }
        self.step_batch_rows_inner(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
            Some(row_sampling),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_rows_inner(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        row_sampling: Option<&[&SamplingParams]>,
    ) -> Result<Vec<LogitRow>, String> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n != positions.len() || n != seq_states.len() {
            return Err("step_batch input slice length mismatch".to_string());
        }
        if !tok_histories.is_empty() && tok_histories.len() != n {
            return Err(format!(
                "step_batch tok_histories len {} != tokens len {n}",
                tok_histories.len()
            ));
        }
        self.last_m1_decode_slot = if n == 1 {
            Some(seq_states[0].swa_ring_id)
        } else {
            None
        };
        let mut row_scales = Vec::with_capacity(n);
        let mut row_proj_scales = Vec::with_capacity(n);
        let mut row_engram_alphas = Vec::with_capacity(n);
        let mut row_steer_strengths = Vec::with_capacity(n);
        for (i, seq_st) in seq_states.iter().enumerate() {
            let s = if i < self.batch_lora_scales.len() {
                self.batch_lora_scales[i]
            } else {
                self.slot_lora_scales
                    .get(seq_st.swa_ring_id)
                    .copied()
                    .unwrap_or(0.0)
            };
            row_scales.push(s);
            let ps = if i < self.batch_proj_scales.len() {
                validate_proj_strength(self.batch_proj_scales[i])?
            } else {
                self.effective_slot_proj_scale(seq_st.swa_ring_id)
            };
            row_proj_scales.push(ps);
            let ea = if i < self.batch_engram_alphas.len() {
                validate_engram_alpha(self.batch_engram_alphas[i])?
            } else {
                self.effective_slot_engram_alpha(seq_st.swa_ring_id)
            };
            if ea != 0.0 && !self.has_engram_graft() {
                return Err(
                    "non-zero engram_alpha requested with no NemoSand graft loaded".to_string(),
                );
            }
            row_engram_alphas.push(ea);
            let ss = if i < self.batch_steer_strengths.len() {
                validate_steer_strength(self.batch_steer_strengths[i])?
            } else {
                self.effective_slot_steer_strength(seq_st.swa_ring_id)
            };
            if ss != 0.0 && !self.has_router_steer() {
                return Err(
                    "non-zero router_steer_strength requested with no router_steer loaded"
                        .to_string(),
                );
            }
            row_steer_strengths.push(ss);
        }
        self.batch_proj_scales.clear();
        self.batch_engram_alphas.clear();
        self.batch_steer_strengths.clear();
        let vocab = self.cfg.vocab_size;
        let is_gpu = matches!(self.backend, RuntimeBackend::Gpu(_));
        let update_mtp = self.rt_cfg.mtp_draft_depth > 0 && self.cfg.has_mtp();

        if is_gpu {
            self.sync_dax_thermal_before_step();
            let first_slot = seq_states[0].swa_ring_id;
            let all_same_slot = seq_states.iter().all(|s| s.swa_ring_id == first_slot);
            let is_spec_verify =
                all_same_slot && logit_rows.len() > 1 && n <= NEMOCHONK_MTP_MAX_DEPTH + 1;

            if is_spec_verify {
                let start_pos = usize::try_from(positions[0])
                    .map_err(|_| format!("negative SpecVerify position {}", positions[0]))?;
                let consecutive = (0..n).all(|i| positions[i] == (start_pos + i) as i32);
                let slot_matches = match &self.backend {
                    RuntimeBackend::Gpu(g) => g.slot_pool.seq_len[first_slot] == start_pos,
                    RuntimeBackend::Cpu(_) => false,
                };
                if consecutive && slot_matches {
                    let mut tok_u32 = Vec::with_capacity(n);
                    for &t in tokens {
                        tok_u32.push(
                            u32::try_from(t)
                                .map_err(|_| format!("negative SpecVerify token {t}"))?,
                        );
                    }
                    let prec = self.cpu_precision();
                    let (out, finalized_rows) = {
                        let pool_ref = self.pool.as_ref();
                        let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                        let RuntimeBackend::Gpu(g) = &mut self.backend else {
                            return Err("SpecVerify backend mismatch".to_string());
                        };
                        ensure_gpu_slot_kv_capacity(
                            g,
                            first_slot,
                            start_pos.saturating_add(n),
                            vram_cap_bytes,
                            &mut self.telemetry,
                        )?;
                        let any_engram = row_engram_alphas.iter().any(|&a| a != 0.0);
                        let engram_active = if any_engram {
                            if let (Some(he), Some(graft)) =
                                (self.host_engram.as_mut(), g.weights.engram_graft.as_ref())
                            {
                                let slot_prefix = &self.slot_tokens[first_slot];
                                he.prepare_and_upload_gpu(
                                    graft,
                                    n,
                                    |r| {
                                        let alpha = row_engram_alphas[r];
                                        if let Some(h) =
                                            tok_histories.get(r).filter(|h| !h.is_empty())
                                        {
                                            (&[], h, h.len() - 1, first_slot, alpha)
                                        } else {
                                            (slot_prefix.as_slice(), tokens, r, first_slot, alpha)
                                        }
                                    },
                                    &g.stream,
                                    &mut self.telemetry,
                                )?
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        let readout_plan = match row_sampling {
                            Some(rs) => NcReadoutPlan::for_sampling(
                                rs,
                                self.rt_cfg.hist1024_sampling,
                                self.rt_cfg.gpu_greedy_argmax,
                            ),
                            None => NcReadoutPlan::Full,
                        };
                        let readout = readout_plan.as_readout();
                        let out = forward_batch_gpu_with_adapters_ext(
                            &g.ptx,
                            g.cublas.as_ref(),
                            &g.weights,
                            &g.token_embd,
                            g.arena.as_mut(),
                            g.dax_store.as_ref(),
                            &mut g.vcache,
                            &mut g.slot_pool,
                            Some(&mut g.spec_snapshots),
                            &mut g.scratch,
                            &mut g.cpu_work,
                            &mut g.graphs,
                            g.whole_step.as_mut(),
                            pool_ref,
                            &tok_u32,
                            &row_scales,
                            &row_proj_scales,
                            &row_steer_strengths,
                            engram_active,
                            readout,
                            GpuBatchMode::SpecVerify {
                                slot: first_slot,
                                start_pos,
                            },
                            logit_rows,
                            prec,
                            0,
                            0,
                            false,
                            &g.stream,
                        )?;
                        let rows = match row_sampling {
                            Some(rs) => finalize_planned_logit_rows(
                                &readout_plan,
                                &out.compact_wires,
                                &out.argmax_ids,
                                &out.logits,
                                rs,
                                &mut g.scratch,
                                vocab,
                                &g.stream,
                            )?,
                            None => {
                                let mut v = Vec::with_capacity(logit_rows.len());
                                for i in 0..logit_rows.len() {
                                    v.push(LogitRow::Full(
                                        out.logits[i * vocab..(i + 1) * vocab].to_vec(),
                                    ));
                                }
                                v
                            }
                        };
                        (out, rows)
                    };
                    self.record_gpu_timings(&out.timings);
                    let d = self.cfg.n_embd;
                    for r in 0..n {
                        self.slot_tokens[first_slot].push(tokens[r]);
                        if r <= NEMOCHONK_MTP_MAX_DEPTH {
                            self.pending_spec_inputs.push(tokens[r]);
                            self.pending_spec_h
                                .push(out.h_finals[r * d..(r + 1) * d].to_vec());
                        }
                    }
                    self.telemetry.decode_tokens =
                        self.telemetry.decode_tokens.saturating_add(n as u64);
                    return Ok(finalized_rows);
                }
            }

            let mut logit_slots: Vec<Option<LogitRow>> = vec![None; logit_rows.len()];
            let mut idx = 0usize;
            while idx < n {
                let s0 = seq_states[idx].swa_ring_id;
                let p0 = positions[idx];
                let mut same_end = idx + 1;
                while same_end < n
                    && seq_states[same_end].swa_ring_id == s0
                    && positions[same_end] == p0 + (same_end - idx) as i32
                {
                    same_end += 1;
                }
                let run_len = same_end - idx;
                let slot_pos_ok = p0 >= 0
                    && match &self.backend {
                        RuntimeBackend::Gpu(g) => g.slot_pool.seq_len[s0] == p0 as usize,
                        RuntimeBackend::Cpu(_) => false,
                    };

                if run_len > 1 && slot_pos_ok {
                    let run_hists: &[&[i32]] = if tok_histories.len() == n {
                        &tok_histories[idx..same_end]
                    } else {
                        &[]
                    };
                    self.run_gpu_single_seq_prefill_run(
                        s0,
                        &tokens[idx..same_end],
                        &row_scales[idx..same_end],
                        &row_proj_scales[idx..same_end],
                        &row_engram_alphas[idx..same_end],
                        &row_steer_strengths[idx..same_end],
                        run_hists,
                        p0 as usize,
                        idx,
                        logit_rows,
                        row_sampling,
                        &mut logit_slots,
                        update_mtp,
                    )?;
                    idx = same_end;
                    continue;
                }

                let mut dec_slots = Vec::with_capacity(DECODE_BATCH_MAX);
                let mut dec_end = idx;
                while dec_end < n && dec_slots.len() < DECODE_BATCH_MAX {
                    let st = seq_states[dec_end].swa_ring_id;
                    let pt = positions[dec_end];
                    let pos_ok = pt >= 0
                        && match &self.backend {
                            RuntimeBackend::Gpu(g) => g.slot_pool.seq_len[st] == pt as usize,
                            RuntimeBackend::Cpu(_) => false,
                        };
                    if !pos_ok || dec_slots.contains(&st) {
                        break;
                    }
                    if dec_end + 1 < n
                        && seq_states[dec_end + 1].swa_ring_id == st
                        && positions[dec_end + 1] == pt + 1
                    {
                        break;
                    }
                    dec_slots.push(st);
                    dec_end += 1;
                }

                if dec_slots.len() > 1 {
                    let run_hists: &[&[i32]] = if tok_histories.len() == n {
                        &tok_histories[idx..dec_end]
                    } else {
                        &[]
                    };
                    self.run_gpu_multi_slot_decode_run(
                        &dec_slots,
                        &tokens[idx..dec_end],
                        &positions[idx..dec_end],
                        &row_scales[idx..dec_end],
                        &row_proj_scales[idx..dec_end],
                        &row_engram_alphas[idx..dec_end],
                        &row_steer_strengths[idx..dec_end],
                        run_hists,
                        idx,
                        logit_rows,
                        row_sampling,
                        &mut logit_slots,
                        update_mtp,
                    )?;
                    idx = dec_end;
                    continue;
                }

                let tok = u32::try_from(tokens[idx])
                    .map_err(|_| format!("negative token id {} in step_batch", tokens[idx]))?;
                if n == 1
                    && logit_rows.len() == 1
                    && logit_rows[0] == 0
                    && self.dual_reality_cfg.is_active()
                {
                    let dec_step = self.slot_decode_steps[s0];
                    self.slot_decode_steps[s0] = dec_step.saturating_add(1);
                    let (blended, _) = self.step_dual_reality_token(s0, None, tok, dec_step)?;
                    self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(1);
                    return Ok(vec![LogitRow::Full(blended)]);
                }
                let prev_mtp_catchup = if update_mtp && self.cfg.has_mtp() {
                    match &self.backend {
                        RuntimeBackend::Gpu(g) => {
                            let sl = g.slot_pool.seq_len[s0];
                            if sl > 0 && g.slot_pool.mtp_seq_len[s0] + 1 == sl {
                                Some(g.slot_pool.last_h_final[s0].clone())
                            } else {
                                None
                            }
                        }
                        RuntimeBackend::Cpu(_) => None,
                    }
                } else {
                    None
                };
                let matching_lrs: Vec<usize> = logit_rows
                    .iter()
                    .enumerate()
                    .filter_map(|(lr_idx, &gr)| if gr == idx { Some(lr_idx) } else { None })
                    .collect();
                let single_sp = if matching_lrs.len() == 1 {
                    row_sampling.map(|rs| rs[matching_lrs[0]])
                } else {
                    None
                };
                let readout_plan = match single_sp {
                    Some(sp) => NcReadoutPlan::for_sampling(
                        &[sp],
                        self.rt_cfg.hist1024_sampling,
                        self.rt_cfg.gpu_greedy_argmax,
                    ),
                    None => NcReadoutPlan::Full,
                };
                let readout = readout_plan.as_readout();
                let hist_opt = tok_histories.get(idx).copied();
                let tr = self.forward_token_with_trace_and_adapters_ext(
                    s0,
                    tok,
                    row_scales[idx],
                    row_proj_scales[idx],
                    row_engram_alphas[idx],
                    row_steer_strengths[idx],
                    hist_opt,
                    readout,
                    false,
                )?;
                let mut produced_row: Option<LogitRow> = if !matching_lrs.is_empty() {
                    match single_sp {
                        Some(sp) if !matches!(readout_plan, NcReadoutPlan::Full) => {
                            let RuntimeBackend::Gpu(g) = &mut self.backend else {
                                return Err("M1 compact finalize GPU backend mismatch".to_string());
                            };
                            let mut rows = finalize_planned_logit_rows(
                                &readout_plan,
                                &tr.compact_wires,
                                &tr.argmax_ids,
                                &tr.logits,
                                &[sp],
                                &mut g.scratch,
                                vocab,
                                &g.stream,
                            )?;
                            rows.pop()
                        }
                        _ => Some(LogitRow::Full(tr.logits)),
                    }
                } else {
                    None
                };
                if let Some(prev_h) = prev_mtp_catchup {
                    self.catchup_mtp_kv_batch_gpu(s0, &[tok], &prev_h)?;
                }
                self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(1);
                if n == 1 && logit_rows.len() == 1 && logit_rows[0] == 0 {
                    let row = produced_row.ok_or_else(|| {
                        "step_batch M1 missing produced logit row".to_string()
                    })?;
                    return Ok(vec![row]);
                }
                if matching_lrs.len() == 1 {
                    logit_slots[matching_lrs[0]] = produced_row.take();
                } else if let Some(ref row) = produced_row {
                    for &lr_idx in &matching_lrs {
                        logit_slots[lr_idx] = Some(row.clone());
                    }
                }
                idx += 1;
            }

            let mut out_rows = Vec::with_capacity(logit_rows.len());
            for (lr_idx, slot_opt) in logit_slots.into_iter().enumerate() {
                let row = slot_opt.ok_or_else(|| {
                    format!("step_batch missing logits for logit_rows[{lr_idx}]")
                })?;
                out_rows.push(row);
            }
            return Ok(out_rows);
        }

        if n == 1
            && logit_rows.len() == 1
            && logit_rows[0] == 0
            && self.dual_reality_cfg.is_active()
        {
            let slot = seq_states[0].swa_ring_id;
            let tok = u32::try_from(tokens[0])
                .map_err(|_| format!("negative token id {} in step_batch", tokens[0]))?;
            let dec_step = self.slot_decode_steps[slot];
            self.slot_decode_steps[slot] = dec_step.saturating_add(1);
            let (blended, _) = self.step_dual_reality_token(slot, None, tok, dec_step)?;
            self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(1);
            return Ok(vec![LogitRow::Full(blended)]);
        }

        let is_prefill = n > 1 && logit_rows.len() <= 1;
        let is_spec_verify = logit_rows.len() > 1
            && seq_states
                .iter()
                .all(|s| s.swa_ring_id == seq_states[0].swa_ring_id);
        let mut logit_slots: Vec<Option<LogitRow>> = vec![None; logit_rows.len()];

        for idx in 0..n {
            let slot = seq_states[idx].swa_ring_id;
            let tok = u32::try_from(tokens[idx])
                .map_err(|_| format!("negative token id {} in step_batch", tokens[idx]))?;
            let prev_h_for_mtp = if !is_spec_verify && update_mtp {
                match &self.backend {
                    RuntimeBackend::Cpu(c)
                        if c.slots[slot].seq_len > 0
                            && c.slots[slot].mtp_seq_len < c.slots[slot].seq_len =>
                    {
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
            let hist_opt = tok_histories.get(idx).copied();
            let tr = self.forward_token_with_trace_and_adapters_ext(
                slot,
                tok,
                row_scales[idx],
                row_proj_scales[idx],
                row_engram_alphas[idx],
                row_steer_strengths[idx],
                hist_opt,
                GpuLogitReadout::Full,
                false,
            )?;

            if is_spec_verify && idx <= NEMOCHONK_MTP_MAX_DEPTH {
                self.capture_spec_snapshot(slot, idx)?;
                self.pending_spec_inputs.push(tokens[idx]);
                self.pending_spec_h.push(tr.h_final.clone());
            }

            if is_prefill {
                self.telemetry.prefill_tokens = self.telemetry.prefill_tokens.saturating_add(1);
                let cur_len = self.slot_tokens[slot].len();
                if PREFIX_CHECKPOINT_LENS.contains(&cur_len) {
                    let _ = self.save_prefix_checkpoint(slot);
                }
            } else {
                self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(1);
            }

            for (lr_idx, &gr) in logit_rows.iter().enumerate() {
                if gr == idx {
                    logit_slots[lr_idx] = Some(LogitRow::Full(tr.logits.clone()));
                }
            }
        }
        let mut out_rows = Vec::with_capacity(logit_rows.len());
        for (lr_idx, slot_opt) in logit_slots.into_iter().enumerate() {
            let row = slot_opt.ok_or_else(|| {
                format!("step_batch CPU missing logits for logit_rows[{lr_idx}]")
            })?;
            out_rows.push(row);
        }
        Ok(out_rows)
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
        let is_gpu = matches!(self.backend, RuntimeBackend::Gpu(_));
        let d = self.cfg.n_embd;
        let vocab = self.cfg.vocab_size;

        let (step0_logits, checkpoints, moe_topk, mut cur_h) =
            if is_gpu && !collect_prompt_checkpoints {
                let n = prompt_tokens.len();
                let slot_scale = self.slot_lora_scales.get(slot).copied().unwrap_or(0.0);
                let prompt_scales = if slot_scale != 0.0 {
                    vec![slot_scale; n]
                } else {
                    Vec::new()
                };
                let slot_proj = self.effective_slot_proj_scale(slot);
                let prompt_proj_scales = if slot_proj != 0.0 {
                    vec![slot_proj; n]
                } else {
                    Vec::new()
                };
                let slot_engram = self.effective_slot_engram_alpha(slot);
                let prompt_engram_alphas = if slot_engram != 0.0 {
                    vec![slot_engram; n]
                } else {
                    Vec::new()
                };
                let slot_steer = self.effective_slot_steer_strength(slot);
                let prompt_steer_strengths = if slot_steer != 0.0 {
                    vec![slot_steer; n]
                } else {
                    Vec::new()
                };
                let mut logit_slots = vec![None; 1];
                self.run_gpu_single_seq_prefill_run(
                    slot,
                    prompt_tokens,
                    &prompt_scales,
                    &prompt_proj_scales,
                    &prompt_engram_alphas,
                    &prompt_steer_strengths,
                    &[],
                    0,
                    0,
                    &[n - 1],
                    None,
                    &mut logit_slots,
                    use_mtp,
                )?;
                let logits = match logit_slots[0].take() {
                    Some(LogitRow::Full(v)) => v,
                    _ => return Err("batched prompt prefill produced no full logits".to_string()),
                };
                let last_h = match &self.backend {
                    RuntimeBackend::Gpu(g) => g.slot_pool.last_h_final[slot].clone(),
                    RuntimeBackend::Cpu(_) => vec![0.0f32; d],
                };
                (logits, BTreeMap::new(), BTreeMap::new(), last_h)
            } else {
                let mut last_trace: Option<GpuStepTrace> = None;
                let mut prev_h_opt: Option<Vec<f32>> = None;
                let mut acc_checkpoints: BTreeMap<String, Vec<f32>> = BTreeMap::new();

                for (idx, &tok_i) in prompt_tokens.iter().enumerate() {
                    let tok_u = u32::try_from(tok_i)
                        .map_err(|_| format!("invalid prompt token {tok_i}"))?;
                    let is_last = idx + 1 == prompt_tokens.len();
                    if use_mtp && self.cfg.has_mtp() {
                        if let Some(prev_h) = &prev_h_opt {
                            if is_gpu {
                                self.catchup_mtp_kv_batch_gpu(slot, &[tok_u], prev_h)?;
                            } else {
                                let _ = self.forward_mtp_step(slot, tok_u, prev_h)?;
                            }
                        }
                    }
                    let tr =
                        self.forward_token_with_trace(slot, tok_u, collect_prompt_checkpoints)?;
                    prev_h_opt = Some(tr.h_final.clone());
                    if collect_prompt_checkpoints {
                        for (name, vals) in &tr.checkpoints {
                            if name.starts_with("l_out-") {
                                acc_checkpoints
                                    .entry(name.clone())
                                    .or_default()
                                    .extend_from_slice(vals);
                            } else if is_last
                                && (name == "result_norm" || name == "result_output")
                            {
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

                let tr0 =
                    last_trace.ok_or_else(|| "prompt forward produced no output".to_string())?;
                let ckpts = if collect_prompt_checkpoints {
                    acc_checkpoints
                } else {
                    tr0.checkpoints
                };
                (tr0.logits, ckpts, tr0.moe_topk, tr0.h_final)
            };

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
                let use_gpu_argmax = is_gpu && self.rt_cfg.gpu_greedy_argmax;
                let tr = if use_gpu_argmax {
                    let lora_scale = self.slot_lora_scales.get(slot).copied().unwrap_or(0.0);
                    let proj_scale = self.effective_slot_proj_scale(slot);
                    let engram_alpha = self.effective_slot_engram_alpha(slot);
                    let steer_strength = self.effective_slot_steer_strength(slot);
                    self.forward_token_with_trace_and_adapters_ext(
                        slot,
                        next_tok as u32,
                        lora_scale,
                        proj_scale,
                        engram_alpha,
                        steer_strength,
                        None,
                        GpuLogitReadout::GreedyArgmax,
                        false,
                    )?
                } else {
                    self.forward_token_with_trace(slot, next_tok as u32, false)?
                };
                self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(1);
                next_tok = if use_gpu_argmax {
                    let id = tr
                        .argmax_ids
                        .first()
                        .copied()
                        .ok_or_else(|| "decode GPU greedy argmax returned empty ids".to_string())?
                        as usize;
                    if id >= vocab {
                        return Err(format!(
                            "decode GPU greedy argmax id {id} out of vocab 0..{vocab}"
                        ));
                    }
                    id as i32
                } else {
                    argmax_f32(&tr.logits)?
                };
                cur_h = tr.h_final;
                output_ids.push(next_tok);
                continue;
            }

            let remaining = max_new_tokens - output_ids.len();
            let k = eff_depth.min(remaining);
            let t_draft = Instant::now();
            let drafts = if is_gpu {
                let prec = self.cpu_precision();
                let (drafts, timings) = {
                    let pool_ref = self.pool.as_ref();
                    let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                    let RuntimeBackend::Gpu(g) = &mut self.backend else {
                        return Err("generate_greedy_mtp GPU backend mismatch".to_string());
                    };
                    let need_mtp = g.slot_pool.mtp_seq_len[slot].saturating_add(k);
                    ensure_gpu_slot_kv_capacity(
                        g,
                        slot,
                        need_mtp,
                        vram_cap_bytes,
                        &mut self.telemetry,
                    )?;
                    draft_mtp_greedy_gpu(
                        &g.ptx,
                        g.cublas.as_ref(),
                        &g.weights,
                        &g.token_embd,
                        g.arena.as_ref(),
                        g.dax_store.as_ref(),
                        &mut g.vcache,
                        &mut g.slot_pool,
                        slot,
                        &mut g.scratch,
                        &mut g.cpu_work,
                        &mut g.graphs,
                        pool_ref,
                        next_tok,
                        &cur_h,
                        k,
                        prec,
                        &g.mtp_shortlist,
                        &g.stream,
                    )?
                };
                self.record_gpu_timings(&timings);
                drafts
            } else {
                let saved_mtp_len = match &self.backend {
                    RuntimeBackend::Cpu(c) => c.slots[slot].mtp_seq_len,
                    RuntimeBackend::Gpu(_) => return Err("CPU backend mismatch".to_string()),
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
                if let RuntimeBackend::Cpu(c) = &mut self.backend {
                    c.slots[slot].rollback_mtp_only(saved_mtp_len)?;
                }
                drafts
            };
            self.telemetry.mtp_draft_us = self
                .telemetry
                .mtp_draft_us
                .saturating_add(t_draft.elapsed().as_micros() as u64);
            drafted_tokens = drafted_tokens.saturating_add(k as u64);

            let base_seq_len = match &self.backend {
                RuntimeBackend::Gpu(g) => g.slot_pool.seq_len[slot],
                RuntimeBackend::Cpu(c) => c.slots[slot].seq_len,
            };

            let mut verify_inputs = Vec::with_capacity(k + 1);
            verify_inputs.push(next_tok);
            verify_inputs.extend_from_slice(&drafts);

            let mut target_preds = Vec::with_capacity(k + 1);
            let mut step_hs = Vec::with_capacity(k + 1);

            if is_gpu {
                let verify_u32: Vec<u32> = verify_inputs.iter().map(|&t| t as u32).collect();
                let slot_scale = self.slot_lora_scales.get(slot).copied().unwrap_or(0.0);
                let verify_scales = if slot_scale != 0.0 {
                    vec![slot_scale; verify_u32.len()]
                } else {
                    Vec::new()
                };
                let slot_proj = self.effective_slot_proj_scale(slot);
                let verify_proj_scales = if slot_proj != 0.0 {
                    vec![slot_proj; verify_u32.len()]
                } else {
                    Vec::new()
                };
                let slot_engram = self.effective_slot_engram_alpha(slot);
                let slot_steer = self.effective_slot_steer_strength(slot);
                let verify_steer_strengths = if slot_steer != 0.0 {
                    vec![slot_steer; verify_u32.len()]
                } else {
                    Vec::new()
                };
                let use_gpu_argmax = self.rt_cfg.gpu_greedy_argmax;
                let zero_inv = if use_gpu_argmax {
                    Vec::new()
                } else {
                    vec![0.0f32; verify_u32.len()]
                };
                let verify_readout = if use_gpu_argmax {
                    GpuLogitReadout::GreedyArgmax
                } else {
                    GpuLogitReadout::CompactWithZ {
                        inv_temps: &zero_inv,
                        top_k: 1,
                    }
                };
                let logit_rows: Vec<usize> = (0..=k).collect();
                let prec = self.cpu_precision();
                let out = {
                    let pool_ref = self.pool.as_ref();
                    let vram_cap_bytes = self.rt_cfg.vram_cap_mib.saturating_mul(1024 * 1024);
                    let RuntimeBackend::Gpu(g) = &mut self.backend else {
                        return Err("SpecVerify backend mismatch".to_string());
                    };
                    ensure_gpu_slot_kv_capacity(
                        g,
                        slot,
                        base_seq_len.saturating_add(verify_u32.len()),
                        vram_cap_bytes,
                        &mut self.telemetry,
                    )?;
                    let engram_active = if slot_engram != 0.0 {
                        if let (Some(he), Some(graft)) =
                            (self.host_engram.as_mut(), g.weights.engram_graft.as_ref())
                        {
                            let slot_prefix = &self.slot_tokens[slot];
                            he.prepare_and_upload_gpu(
                                graft,
                                verify_inputs.len(),
                                |r| (slot_prefix.as_slice(), &verify_inputs, r, slot, slot_engram),
                                &g.stream,
                                &mut self.telemetry,
                            )?
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    forward_batch_gpu_with_adapters_ext(
                        &g.ptx,
                        g.cublas.as_ref(),
                        &g.weights,
                        &g.token_embd,
                        g.arena.as_mut(),
                        g.dax_store.as_ref(),
                        &mut g.vcache,
                        &mut g.slot_pool,
                        Some(&mut g.spec_snapshots),
                        &mut g.scratch,
                        &mut g.cpu_work,
                        &mut g.graphs,
                        g.whole_step.as_mut(),
                        pool_ref,
                        &verify_u32,
                        &verify_scales,
                        &verify_proj_scales,
                        &verify_steer_strengths,
                        engram_active,
                        verify_readout,
                        GpuBatchMode::SpecVerify {
                            slot,
                            start_pos: base_seq_len,
                        },
                        &logit_rows,
                        prec,
                        0,
                        0,
                        false,
                        &g.stream,
                    )?
                };
                self.record_gpu_timings(&out.timings);
                for r in 0..=k {
                    self.slot_tokens[slot].push(verify_inputs[r]);
                    let pred = if use_gpu_argmax {
                        let id = out
                            .argmax_ids
                            .get(r)
                            .copied()
                            .ok_or_else(|| {
                                format!("SpecVerify missing greedy argmax for row {r}")
                            })? as usize;
                        if id >= vocab {
                            return Err(format!(
                                "SpecVerify greedy argmax id {id} out of vocab 0..{vocab}"
                            ));
                        }
                        id as i32
                    } else {
                        let p = out
                            .compact_wires
                            .get(r)
                            .and_then(|w| w.ids.first().copied())
                            .ok_or_else(|| {
                                format!("SpecVerify missing compact argmax for row {r}")
                            })?;
                        if p < 0 || (p as usize) >= vocab {
                            return Err(format!(
                                "SpecVerify compact argmax id {p} out of vocab 0..{vocab}"
                            ));
                        }
                        p
                    };
                    target_preds.push(pred);
                    step_hs.push(out.h_finals[r * d..(r + 1) * d].to_vec());
                }
                self.telemetry.decode_tokens =
                    self.telemetry.decode_tokens.saturating_add((k + 1) as u64);
            } else {
                for (r, &vt) in verify_inputs.iter().enumerate() {
                    let tr = self.forward_token_with_trace(slot, vt as u32, false)?;
                    self.capture_spec_snapshot(slot, r)?;
                    target_preds.push(argmax_f32(&tr.logits)?);
                    step_hs.push(tr.h_final);
                }
                self.telemetry.decode_tokens =
                    self.telemetry.decode_tokens.saturating_add((k + 1) as u64);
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

            if is_gpu {
                let n_cu = acc + 1;
                let cu_toks: Vec<u32> = verify_inputs[..n_cu].iter().map(|&t| t as u32).collect();
                let mut cu_hs = Vec::with_capacity(n_cu * d);
                cu_hs.extend_from_slice(&cur_h);
                for r in 1..n_cu {
                    cu_hs.extend_from_slice(&step_hs[r - 1]);
                }
                self.catchup_mtp_kv_batch_gpu(slot, &cu_toks, &cu_hs)?;
            } else {
                let mut mtp_h = cur_h;
                for r in 0..=acc {
                    let _ = self.forward_mtp_step(slot, verify_inputs[r] as u32, &mtp_h)?;
                    mtp_h = step_hs[r].clone();
                }
            }
            cur_h = step_hs[acc].clone();

            for &d_t in drafts.iter().take(acc) {
                if output_ids.len() < max_new_tokens {
                    output_ids.push(d_t);
                }
            }
            if output_ids.len() < max_new_tokens {
                output_ids.push(bonus);
            }
            next_tok = bonus;
        }

        self.telemetry.mtp_drafted = self.telemetry.mtp_drafted.saturating_add(drafted_tokens);
        self.telemetry.mtp_accepted = self.telemetry.mtp_accepted.saturating_add(accepted_tokens);
        self.telemetry.mtp_rollbacks = self.telemetry.mtp_rollbacks.saturating_add(rollbacks);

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

impl Drop for NemoChonkRuntime {
    fn drop(&mut self) {
        if let RuntimeBackend::Gpu(g) = &self.backend {
            let _ = g.ctx.set_current();
            let _ = g.stream.synchronize();
        }
        let _ = self.host_engram.take();
    }
}
