pub mod cuda_graphs;
pub mod gpu_exec;
pub mod gpu_weights;

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use ti_cuda::cublas::CublasHandle;
use ti_cuda::{CudaContext, CudaStream, OrthoProjPtx};
use ti_format::gguf::GgufModel;
use ti_format::lora::{validate_lora_scale, LoraAdapter};
use ti_format::ortho_proj::{validate_proj_strength, OrthoProjBasis, OrthoProjMode};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{
    compact_row_covers_top_p, DraftCandidate, LogitRow, RunnerStepMetrics, SamplingParams,
};

use crate::config::{
    DFlash2Config, DFlash2TensorMap, MuseConfig, MuseKvQuant, MuseRuntimeConfig, MuseTensorMap,
    MUSE_VRAM_HARD_CAP_MIB,
};
use crate::dflash2::{
    verify_greedy_draft_block, DFlash2Controller, HybridSpecConfig, HybridSpecController,
};
use crate::forward_cpu::{
    argmax_logits, dflash2_draft_block_cpu, dflash2_inject_cpu, forward_token_cpu_with_lora,
    DFlash2CpuModel, DFlash2KvCache, MuseCpuLora, MuseCpuModel, MuseKvCache,
};
use crate::ptx::{MusePtx, MUSE_HIST1024_MAX_CANDS, MUSE_LOGITS_TOPK_MAX};

use cuda_graphs::MuseDecodeGraphs;
pub use gpu_exec::{
    elapsed_ms_to_us, parse_profile_events_env_with, profile_events_enabled_from_env,
    MuseBatchMode, MuseCompactLogitRow, MuseDFlash2DraftGpuOutput, MuseGpuBatchOutput,
    MuseGpuKvPool, MuseGpuScratch, MuseHeadMode, MuseProfileEvents, MuseStepTimings,
    DECODE_BATCH_MAX, MAX_LOGIT_ROWS, PREFILL_CHUNK_MAX,
};
pub use gpu_weights::{
    compute_upload_chunks, PinnedUploadStager, MUSE_UPLOAD_STAGE_BYTES,
    MUSE_UPLOAD_STAGE_CHUNK_BYTES, MUSE_UPLOAD_STAGE_SLOTS,
};
use gpu_exec::{
    dflash2_draft_gpu, dflash2_inject_from_taps_gpu, extract_layer_residuals_gpu,
    forward_batch_gpu_with_adapters,
};
use gpu_weights::{
    load_dflash2_gpu_weights_from_gguf, load_muse_gpu_weights_from_gguf, DFlash2GpuWeights,
    MuseGpuWeights,
};

const MAX_PREFIX_CHECKPOINTS: usize = 12;
const MAX_PREFIX_CACHE_BYTES: usize = 512 * 1024 * 1024;
const PREFIX_CHECKPOINT_LENS: &[usize] = &[128, 256, 512, 1024, 2048, 4096];

#[derive(Clone, Debug, Default)]
pub struct MuseTelemetry {
    pub gpu_active: bool,
    pub startup_ms: u64,
    pub active_weight_bytes: usize,
    pub vram_used_bytes: usize,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub gpu_trunk_us: u64,
    pub attn_us: u64,
    pub ffn_us: u64,
    pub lora_us: u64,
    pub head_us: u64,
    pub dflash2_draft_us: u64,
    pub dflash2_verify_us: u64,
    pub profile_events_measured: bool,
    pub dflash2_rounds: u64,
    pub dflash2_drafted: u64,
    pub dflash2_accepted: u64,
}

#[derive(Clone, Debug)]
pub struct MuseGreedyRunResult {
    pub output_ids: Vec<i32>,
    pub step0_logits: Vec<f32>,
    pub checkpoints: BTreeMap<String, Vec<f32>>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

#[derive(Clone, Debug)]
pub struct MuseDFlash2GreedyRunResult {
    pub output_ids: Vec<i32>,
    pub step0_logits: Vec<f32>,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub rounds: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

struct GpuPrefixEntry {
    adapter_key: u64,
    tokens: Vec<i32>,
    k_layers: Vec<Vec<u8>>,
    v_layers: Vec<Vec<u8>>,
    df_k_layers: Vec<Vec<u8>>,
    df_v_layers: Vec<Vec<u8>>,
    df_len: usize,
    byte_size: usize,
    last_used_tick: u64,
}

struct CpuPrefixEntry {
    adapter_key: u64,
    tokens: Vec<i32>,
    kv: MuseKvCache,
    df_kv: Option<DFlash2KvCache>,
    byte_size: usize,
    last_used_tick: u64,
}

pub struct GpuRuntimeInner {
    pub cublas: Option<CublasHandle>,
    pub graphs: MuseDecodeGraphs,
    pub scratch: MuseGpuScratch,
    pub kv_pool: MuseGpuKvPool,
    pub weights: MuseGpuWeights,
    pub df_weights: Option<DFlash2GpuWeights>,
    pub stream: CudaStream,
    pub ptx: MusePtx,
    pub ortho_ptx: OrthoProjPtx,
    prefix_cache: Vec<GpuPrefixEntry>,
    pub prefix_cache_bytes: usize,
    pub prefix_tick: u64,
    pub use_int8_tc: bool,
    pub prefer_f16_tc_prefill: bool,
    pub use_queue_draft: bool,
    pub vram_total_bytes: usize,
    pub ctx: CudaContext,
}

impl Drop for GpuRuntimeInner {
    fn drop(&mut self) {
        let _ = self.ctx.set_current();
        let _ = self.stream.synchronize();
        let _ = self.graphs.invalidate(&self.stream);
        let _ = self.cublas.take();
    }
}

pub struct CpuRuntimeInner {
    pub gguf: GgufModel,
    pub dflash_gguf: Option<GgufModel>,
    pub slots: Vec<MuseKvCache>,
    pub df_slots: Vec<DFlash2KvCache>,
    pub pending_verify_taps: Vec<Vec<Vec<f32>>>,
    prefix_cache: Vec<CpuPrefixEntry>,
    pub prefix_cache_bytes: usize,
    pub prefix_tick: u64,
}

enum RuntimeBackend {
    Gpu(Box<GpuRuntimeInner>),
    Cpu(Box<CpuRuntimeInner>),
}

pub struct MuseRuntime {
    cfg: MuseConfig,
    df_cfg: Option<DFlash2Config>,
    rt_cfg: MuseRuntimeConfig,
    effective_max_context: usize,
    backend: RuntimeBackend,
    kv_pool: PagedKvPool,
    slot_tokens: Vec<Vec<i32>>,
    slot_adapter_keys: Vec<u64>,
    slot_proj_scales: Vec<f32>,
    batch_proj_scales: Vec<f32>,
    default_proj_scale: f32,
    cpu_ortho_proj: Option<(OrthoProjBasis, OrthoProjMode)>,
    slot_lora_scales: Vec<f32>,
    batch_lora_scales: Vec<f32>,
    default_lora_scale: f32,
    cpu_lora: Option<MuseCpuLora>,
    hybridspec_cfg: HybridSpecConfig,
    slot_hybridspec: Vec<HybridSpecController>,
    slot_df_ctrl: Vec<Option<DFlash2Controller>>,
    pending_verify_slot: Option<usize>,
    pending_verify_positions: Vec<i32>,
    last_spec_slot: Option<usize>,
    telemetry: MuseTelemetry,
    pending_step_metrics: RunnerStepMetrics,
}

fn env_bool_default(name: &str, default_val: bool) -> bool {
    match std::env::var(name) {
        Ok(raw) => {
            let s = raw.trim().to_ascii_lowercase();
            if s.is_empty() {
                default_val
            } else {
                !matches!(s.as_str(), "0" | "false" | "no" | "off")
            }
        }
        Err(_) => default_val,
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

fn build_paged_kv_pool(
    cfg: &MuseConfig,
    kv_quant: MuseKvQuant,
    max_context: usize,
    max_slots: usize,
) -> PagedKvPool {
    let max_blocks = max_context
        .div_ceil(KV_BLOCK_SIZE)
        .saturating_mul(max_slots.max(1))
        .max(16);
    let dtype = match kv_quant {
        MuseKvQuant::F16 => KvDtype::Fp16,
        MuseKvQuant::Q8_0 => KvDtype::Q8,
    };
    PagedKvPool::new(
        cfg.sliding_window_pattern.clone(),
        cfg.sliding_window.max(KV_BLOCK_SIZE),
        dtype,
        max_blocks,
        max_slots.max(1),
    )
}

fn build_slot_controllers(
    rt_cfg: &MuseRuntimeConfig,
    df_cfg: Option<&DFlash2Config>,
) -> Result<
    (
        HybridSpecConfig,
        Vec<HybridSpecController>,
        Vec<Option<DFlash2Controller>>,
    ),
    String,
> {
    let adaptive_env = env_bool_default("TI_MUSE_ADAPTIVE_DFLASH2", true);
    let max_draft = if rt_cfg.enable_dflash2 {
        df_cfg
            .map(|dc| rt_cfg.dflash2_n_max.min(dc.max_draft_tokens()))
            .unwrap_or(0)
    } else {
        0
    };
    let hs_cfg = HybridSpecConfig {
        max_draft_tokens: max_draft,
        deterministic: rt_cfg.deterministic || !rt_cfg.enable_hybridspec || !adaptive_env,
        ..HybridSpecConfig::default()
    };
    let mut hs_vec = Vec::with_capacity(rt_cfg.max_slots);
    let mut df_vec = Vec::with_capacity(rt_cfg.max_slots);
    for _ in 0..rt_cfg.max_slots {
        hs_vec.push(HybridSpecController::new(hs_cfg.clone())?);
        if let Some(dc) = df_cfg {
            df_vec.push(Some(DFlash2Controller::new(
                dc.block_size,
                dc.sliding_window,
            )?));
        } else {
            df_vec.push(None);
        }
    }
    Ok((hs_cfg, hs_vec, df_vec))
}

impl MuseRuntime {
    pub fn open(
        gguf_path: &Path,
        dflash2_path: Option<&Path>,
        rt_cfg: MuseRuntimeConfig,
        vram_cap_mib: usize,
    ) -> Result<Self, String> {
        Self::open_on_device(gguf_path, dflash2_path, rt_cfg, vram_cap_mib, 0)
    }

    pub fn open_on_device(
        gguf_path: &Path,
        dflash2_path: Option<&Path>,
        mut rt_cfg: MuseRuntimeConfig,
        vram_cap_mib: usize,
        device_ordinal: i32,
    ) -> Result<Self, String> {
        let t_start = Instant::now();
        let gguf = GgufModel::open(gguf_path)
            .map_err(|e| format!("open Muse GGUF {}: {e}", gguf_path.display()))?;
        let cfg = MuseConfig::from_gguf(&gguf)?;
        let tmap = MuseTensorMap::from_gguf(&gguf, &cfg)?;

        let dflash_opened = if let Some(dp) = dflash2_path {
            let dm = GgufModel::open(dp)
                .map_err(|e| format!("open DFlash2 GGUF {}: {e}", dp.display()))?;
            let dcfg = DFlash2Config::from_gguf(&dm)?;
            dcfg.validate(&cfg)?;
            let dmap = DFlash2TensorMap::from_gguf(&dm, &dcfg)?;
            Some((dm, dcfg, dmap))
        } else {
            None
        };
        if dflash_opened.is_none() {
            rt_cfg.enable_dflash2 = false;
        }
        rt_cfg.validate(&cfg)?;

        let capped_mib = if vram_cap_mib == 0 {
            MUSE_VRAM_HARD_CAP_MIB
        } else {
            vram_cap_mib.min(MUSE_VRAM_HARD_CAP_MIB)
        };
        let vram_cap_bytes = capped_mib.saturating_mul(1024 * 1024);

        let ctx = CudaContext::new(device_ordinal)?;
        let ptx = MusePtx::load_with_ptxgen(&ctx, rt_cfg.enable_ptxgen)?;
        let stream = ctx.new_stream()?;
        let cublas = CublasHandle::new().ok();

        let mut vram_used = 0usize;
        let dflash_reserve = dflash_opened
            .as_ref()
            .map(|(_, _, dm)| dm.total_bytes.saturating_add(256 * 1024 * 1024))
            .unwrap_or(0);
        let weight_cap_for_embd = vram_cap_bytes.saturating_sub(dflash_reserve);
        let mut weights = load_muse_gpu_weights_from_gguf(
            &ctx,
            &stream,
            &gguf,
            &cfg,
            &tmap,
            !rt_cfg.host_stage_token_embd,
            &mut vram_used,
            weight_cap_for_embd.max(vram_cap_bytes / 2),
        )?;

        if let Some(ref lp) = rt_cfg.lora_path {
            let adapter = LoraAdapter::open(lp)?;
            let _ = weights.attach_lora(&ctx, &stream, &adapter, vram_cap_bytes)?;
            vram_used = vram_used.saturating_add(weights.lora_vram_bytes);
        }

        let (df_cfg, df_weights) = if let Some((dm, dcfg, dmap)) = dflash_opened {
            let dfw = load_dflash2_gpu_weights_from_gguf(
                &ctx,
                &ptx,
                &stream,
                &dm,
                &dcfg,
                &dmap,
                &mut vram_used,
                vram_cap_bytes,
            )?;
            (Some(dcfg), Some(dfw))
        } else {
            (None, None)
        };

        let scratch_est = MuseGpuScratch::estimate_vram_bytes(&cfg, df_cfg.as_ref());
        let kv_pool_gpu = MuseGpuKvPool::new(
            &ctx,
            &stream,
            &cfg,
            df_cfg.as_ref(),
            rt_cfg.kv_quant,
            rt_cfg.max_slots,
            rt_cfg.max_context,
            scratch_est.saturating_add(32 * 1024 * 1024),
            &mut vram_used,
            vram_cap_bytes,
        )?;
        let scratch = MuseGpuScratch::new(
            &ctx,
            &cfg,
            df_cfg.as_ref(),
            &mut vram_used,
            vram_cap_bytes,
        )?;

        let effective_max_context = kv_pool_gpu.full_slots_per_seq.min(rt_cfg.max_context);
        let enable_graphs = env_bool_default("TI_MUSE_CUDA_GRAPHS", rt_cfg.enable_cuda_graphs);
        rt_cfg.hist1024_sampling = env_bool_default("TI_MUSE_HIST1024", rt_cfg.hist1024_sampling);
        let use_int8_tc = env_bool_default("TI_MUSE_INT8_TC", true);
        let prefer_f16_tc_prefill = env_bool_default("TI_MUSE_PREFILL_F16_TC", true);
        let use_queue_draft = env_bool_default("TI_MUSE_QUEUE_DRAFT", weights.token_embd.is_gpu());

        let active_weight_bytes = weights
            .active_weight_bytes
            .saturating_add(df_weights.as_ref().map_or(0, |dw| dw.weight_bytes));
        let startup_ms = t_start.elapsed().as_millis() as u64;

        let (hybridspec_cfg, slot_hybridspec, slot_df_ctrl) =
            build_slot_controllers(&rt_cfg, df_cfg.as_ref())?;
        let paged_kv = build_paged_kv_pool(&cfg, rt_cfg.kv_quant, effective_max_context, rt_cfg.max_slots);
        let slot_tokens = vec![Vec::new(); rt_cfg.max_slots];
        let slot_adapter_keys = vec![0u64; rt_cfg.max_slots];
        let slot_proj_scales = vec![0.0f32; rt_cfg.max_slots];
        let slot_lora_scales = vec![0.0f32; rt_cfg.max_slots];
        let ortho_ptx = OrthoProjPtx::load(&ctx)?;

        let inner = GpuRuntimeInner {
            cublas,
            graphs: MuseDecodeGraphs::new(enable_graphs),
            scratch,
            kv_pool: kv_pool_gpu,
            weights,
            df_weights,
            stream,
            ptx,
            ortho_ptx,
            prefix_cache: Vec::new(),
            prefix_cache_bytes: 0,
            prefix_tick: 0,
            use_int8_tc,
            prefer_f16_tc_prefill,
            use_queue_draft,
            vram_total_bytes: vram_used,
            ctx,
        };

        Ok(Self {
            cfg,
            df_cfg,
            rt_cfg,
            effective_max_context,
            backend: RuntimeBackend::Gpu(Box::new(inner)),
            kv_pool: paged_kv,
            slot_tokens,
            slot_adapter_keys,
            slot_proj_scales,
            batch_proj_scales: Vec::new(),
            default_proj_scale: 0.0,
            cpu_ortho_proj: None,
            slot_lora_scales,
            batch_lora_scales: Vec::new(),
            default_lora_scale: 0.0,
            cpu_lora: None,
            hybridspec_cfg,
            slot_hybridspec,
            slot_df_ctrl,
            pending_verify_slot: None,
            pending_verify_positions: Vec::new(),
            last_spec_slot: None,
            telemetry: MuseTelemetry {
                gpu_active: true,
                startup_ms,
                active_weight_bytes,
                vram_used_bytes: vram_used,
                ..MuseTelemetry::default()
            },
            pending_step_metrics: RunnerStepMetrics::default(),
        })
    }

    pub fn open_cpu_fallback(
        gguf_path: &Path,
        dflash2_path: Option<&Path>,
        mut rt_cfg: MuseRuntimeConfig,
    ) -> Result<Self, String> {
        let t_start = Instant::now();
        let gguf = GgufModel::open(gguf_path)
            .map_err(|e| format!("open Muse GGUF {}: {e}", gguf_path.display()))?;
        let cfg = MuseConfig::from_gguf(&gguf)?;
        let tmap = MuseTensorMap::from_gguf(&gguf, &cfg)?;

        let (dflash_gguf, df_cfg, df_bytes) = if let Some(dp) = dflash2_path {
            let dm = GgufModel::open(dp)
                .map_err(|e| format!("open DFlash2 GGUF {}: {e}", dp.display()))?;
            let dcfg = DFlash2Config::from_gguf(&dm)?;
            dcfg.validate(&cfg)?;
            let dmap = DFlash2TensorMap::from_gguf(&dm, &dcfg)?;
            (Some(dm), Some(dcfg), dmap.total_bytes)
        } else {
            (None, None, 0)
        };
        if df_cfg.is_none() {
            rt_cfg.enable_dflash2 = false;
        }
        rt_cfg.validate(&cfg)?;

        let effective_max_context = rt_cfg.max_context.min(cfg.max_context);
        let mut slots = Vec::with_capacity(rt_cfg.max_slots);
        let mut df_slots = Vec::with_capacity(rt_cfg.max_slots);
        for _ in 0..rt_cfg.max_slots {
            slots.push(MuseKvCache::new(&cfg, effective_max_context)?);
            if let Some(dc) = df_cfg.as_ref() {
                df_slots.push(DFlash2KvCache::new(dc, effective_max_context)?);
            }
        }

        let (hybridspec_cfg, slot_hybridspec, slot_df_ctrl) =
            build_slot_controllers(&rt_cfg, df_cfg.as_ref())?;
        let paged_kv = build_paged_kv_pool(&cfg, rt_cfg.kv_quant, effective_max_context, rt_cfg.max_slots);
        let slot_tokens = vec![Vec::new(); rt_cfg.max_slots];
        let slot_adapter_keys = vec![0u64; rt_cfg.max_slots];
        let slot_proj_scales = vec![0.0f32; rt_cfg.max_slots];
        let slot_lora_scales = vec![0.0f32; rt_cfg.max_slots];
        let cpu_lora = if let Some(ref lp) = rt_cfg.lora_path {
            let adapter = LoraAdapter::open(lp)?;
            Some(MuseCpuLora::from_adapter(&cfg, &adapter)?)
        } else {
            None
        };
        let startup_ms = t_start.elapsed().as_millis() as u64;

        let inner = CpuRuntimeInner {
            gguf,
            dflash_gguf,
            slots,
            df_slots,
            pending_verify_taps: Vec::new(),
            prefix_cache: Vec::new(),
            prefix_cache_bytes: 0,
            prefix_tick: 0,
        };

        Ok(Self {
            cfg,
            df_cfg,
            rt_cfg,
            effective_max_context,
            backend: RuntimeBackend::Cpu(Box::new(inner)),
            kv_pool: paged_kv,
            slot_tokens,
            slot_adapter_keys,
            slot_proj_scales,
            batch_proj_scales: Vec::new(),
            default_proj_scale: 0.0,
            cpu_ortho_proj: None,
            slot_lora_scales,
            batch_lora_scales: Vec::new(),
            default_lora_scale: 0.0,
            cpu_lora,
            hybridspec_cfg,
            slot_hybridspec,
            slot_df_ctrl,
            pending_verify_slot: None,
            pending_verify_positions: Vec::new(),
            last_spec_slot: None,
            telemetry: MuseTelemetry {
                gpu_active: false,
                startup_ms,
                active_weight_bytes: tmap.total_bytes.saturating_add(df_bytes),
                vram_used_bytes: 0,
                ..MuseTelemetry::default()
            },
            pending_step_metrics: RunnerStepMetrics::default(),
        })
    }

    #[inline]
    pub fn config(&self) -> &MuseConfig {
        &self.cfg
    }

    #[inline]
    pub fn dflash2_config(&self) -> Option<&DFlash2Config> {
        self.df_cfg.as_ref()
    }

    #[inline]
    pub fn runtime_config(&self) -> &MuseRuntimeConfig {
        &self.rt_cfg
    }

    pub fn hist1024_sampling(&self) -> bool {
        self.rt_cfg.hist1024_sampling
    }

    #[inline]
    pub fn telemetry(&self) -> &MuseTelemetry {
        &self.telemetry
    }

    #[inline]
    pub fn vram_used_bytes(&self) -> usize {
        self.telemetry.vram_used_bytes
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.effective_max_context
    }

    #[inline]
    pub fn kv_window(&self) -> usize {
        self.cfg.sliding_window
    }

    #[inline]
    pub fn kv_budget_blocks(&self) -> usize {
        self.kv_pool.max_dsa_blocks
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    #[inline]
    pub fn is_gpu_active(&self) -> bool {
        matches!(self.backend, RuntimeBackend::Gpu(_))
    }

    #[inline]
    pub fn has_cublas(&self) -> bool {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.cublas.is_some(),
            RuntimeBackend::Cpu(_) => false,
        }
    }

    #[inline]
    pub fn has_dflash2(&self) -> bool {
        self.df_cfg.is_some() && self.rt_cfg.enable_dflash2
    }

    #[inline]
    pub fn is_token_embd_gpu(&self) -> bool {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.token_embd.is_gpu(),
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

    pub fn set_cuda_ctx_current(&self) -> Result<(), String> {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.ctx.set_current(),
            RuntimeBackend::Cpu(_) => Ok(()),
        }
    }

    pub fn set_int8_tc(&mut self, enabled: bool) {
        if let RuntimeBackend::Gpu(g) = &mut self.backend {
            if g.use_int8_tc != enabled {
                g.use_int8_tc = enabled;
                let _ = g.graphs.invalidate(&g.stream);
            }
        }
    }

    pub fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        core::mem::take(&mut self.pending_step_metrics)
    }

    #[inline]
    pub fn has_lora(&self) -> bool {
        self.lora_pair_count() > 0
    }

    #[inline]
    pub fn lora_hash(&self) -> u64 {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.lora_hash,
            RuntimeBackend::Cpu(_) => self.cpu_lora.as_ref().map_or(0, |l| l.hash_u64),
        }
    }

    #[inline]
    pub fn lora_pair_count(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.lora_pair_count,
            RuntimeBackend::Cpu(_) => self.cpu_lora.as_ref().map_or(0, MuseCpuLora::pair_count),
        }
    }

    #[inline]
    pub fn lora_vram_bytes(&self) -> usize {
        match &self.backend {
            RuntimeBackend::Gpu(g) => g.weights.lora_vram_bytes,
            RuntimeBackend::Cpu(_) => 0,
        }
    }

    pub fn attach_lora(&mut self, adapter: &LoraAdapter) -> Result<usize, String> {
        let vram_cap_bytes = MUSE_VRAM_HARD_CAP_MIB.saturating_mul(1024 * 1024);
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let prev_b = g.weights.lora_vram_bytes;
                let count = g
                    .weights
                    .attach_lora(&g.ctx, &g.stream, adapter, vram_cap_bytes)?;
                g.graphs.invalidate(&g.stream)?;
                g.prefix_cache.clear();
                g.prefix_cache_bytes = 0;
                g.vram_total_bytes = g
                    .vram_total_bytes
                    .saturating_sub(prev_b)
                    .saturating_add(g.weights.lora_vram_bytes);
                self.telemetry.vram_used_bytes = g.vram_total_bytes;
                self.telemetry.active_weight_bytes = g.weights.active_weight_bytes.saturating_add(
                    g.df_weights.as_ref().map_or(0, |dw| dw.weight_bytes),
                );
                Ok(count)
            }
            RuntimeBackend::Cpu(c) => {
                let parsed = MuseCpuLora::from_adapter(&self.cfg, adapter)?;
                let count = parsed.pair_count();
                self.cpu_lora = Some(parsed);
                c.prefix_cache.clear();
                c.prefix_cache_bytes = 0;
                Ok(count)
            }
        }
    }

    pub fn clear_lora(&mut self) {
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let prev_b = g.weights.lora_vram_bytes;
                g.weights.clear_lora();
                let _ = g.graphs.invalidate(&g.stream);
                g.prefix_cache.clear();
                g.prefix_cache_bytes = 0;
                g.vram_total_bytes = g.vram_total_bytes.saturating_sub(prev_b);
                self.telemetry.vram_used_bytes = g.vram_total_bytes;
                self.telemetry.active_weight_bytes = g.weights.active_weight_bytes.saturating_add(
                    g.df_weights.as_ref().map_or(0, |dw| dw.weight_bytes),
                );
            }
            RuntimeBackend::Cpu(c) => {
                self.cpu_lora = None;
                c.prefix_cache.clear();
                c.prefix_cache_bytes = 0;
            }
        }
        self.default_lora_scale = 0.0;
        self.batch_lora_scales.clear();
        for s in &mut self.slot_lora_scales {
            *s = 0.0;
        }
    }

    pub fn set_default_lora_scale(&mut self, scale: f32) -> Result<(), String> {
        let s = validate_lora_scale(scale)?;
        if s != 0.0 && !self.has_lora() {
            return Err("non-zero lora_scale requested with no LoRA adapter loaded".to_string());
        }
        self.default_lora_scale = s;
        Ok(())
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

    fn resolve_row_lora_scales(&mut self, slot_ids: &[usize]) -> Result<Vec<f32>, String> {
        let n = slot_ids.len();
        let mut out = Vec::with_capacity(n);
        if self.batch_lora_scales.len() == n {
            for &s in &self.batch_lora_scales {
                out.push(validate_lora_scale(s)?);
            }
            self.batch_lora_scales.clear();
            return Ok(out);
        }
        self.batch_lora_scales.clear();
        for &sl in slot_ids {
            let s = self
                .slot_lora_scales
                .get(sl)
                .copied()
                .unwrap_or(self.default_lora_scale);
            let eff = if s != 0.0 { s } else { self.default_lora_scale };
            out.push(eff);
        }
        Ok(out)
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
        let vram_cap_bytes = MUSE_VRAM_HARD_CAP_MIB.saturating_mul(1024 * 1024);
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
                if basis.hidden_dim != self.cfg.hidden_size {
                    return Err(format!(
                        "MuseRuntime::attach_ortho_proj hidden_dim {} != {}",
                        basis.hidden_dim, self.cfg.hidden_size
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

    fn resolve_row_proj_scales(&mut self, slot_ids: &[usize]) -> Result<Vec<f32>, String> {
        let n = slot_ids.len();
        let mut out = Vec::with_capacity(n);
        if self.batch_proj_scales.len() == n {
            for &s in &self.batch_proj_scales {
                out.push(validate_proj_strength(s)?);
            }
            self.batch_proj_scales.clear();
            return Ok(out);
        }
        self.batch_proj_scales.clear();
        for &sl in slot_ids {
            let s = self
                .slot_proj_scales
                .get(sl)
                .copied()
                .unwrap_or(self.default_proj_scale);
            let eff = if s != 0.0 { s } else { self.default_proj_scale };
            out.push(eff);
        }
        Ok(out)
    }

    pub fn extract_layer_residuals_f32(&mut self, prompt_ids: &[i32]) -> Result<Vec<Vec<f32>>, String> {
        if prompt_ids.is_empty() {
            return Err("extract_layer_residuals_f32 requires non-empty prompt_ids".to_string());
        }
        let slot = 0usize;
        self.reset_slot(slot);
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => extract_layer_residuals_gpu(
                &g.ptx,
                &g.weights,
                &mut g.kv_pool,
                &mut g.scratch,
                g.cublas.as_ref(),
                &self.cfg,
                slot,
                prompt_ids,
                g.use_int8_tc,
                g.prefer_f16_tc_prefill,
                &g.stream,
            ),
            RuntimeBackend::Cpu(_) => Err(
                "MuseRuntime::extract_layer_residuals_f32 requires CUDA GPU backend".to_string(),
            ),
        }
    }

    fn reset_slot(&mut self, slot: usize) {
        if slot < self.rt_cfg.max_slots {
            self.slot_tokens[slot].clear();
            if let Ok(fresh_hs) = HybridSpecController::new(self.hybridspec_cfg.clone()) {
                self.slot_hybridspec[slot] = fresh_hs;
            }
            if let Some(ctrl) = self.slot_df_ctrl[slot].as_mut() {
                ctrl.reset();
            }
            match &mut self.backend {
                RuntimeBackend::Gpu(g) => {
                    g.kv_pool.clear_slot(slot);
                }
                RuntimeBackend::Cpu(c) => {
                    c.slots[slot].clear();
                    if let Some(dkv) = c.df_slots.get_mut(slot) {
                        dkv.clear();
                    }
                }
            }
        }
    }

    fn save_prefix_checkpoint(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.rt_cfg.max_slots || self.slot_tokens[slot].len() < 16 {
            return Ok(());
        }
        let ak = self.slot_adapter_keys[slot];
        let toks = self.slot_tokens[slot].clone();
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                if g.prefix_cache
                    .iter()
                    .any(|e| e.adapter_key == ak && e.tokens == toks)
                {
                    return Ok(());
                }
                let seq_len = g.kv_pool.slot_lens[slot];
                if seq_len != toks.len() {
                    return Ok(());
                }
                let mut k_layers = Vec::with_capacity(g.kv_pool.n_layers);
                let mut v_layers = Vec::with_capacity(g.kv_pool.n_layers);
                let mut total_b = toks.len() * 4;
                for il in 0..g.kv_pool.n_layers {
                    let is_swa = g.kv_pool.layer_is_swa[il];
                    let save_slots = if is_swa {
                        seq_len.min(g.kv_pool.swa_ring_slots)
                    } else {
                        seq_len
                    };
                    let nbytes = save_slots.saturating_mul(g.kv_pool.token_bytes);
                    let mut kb = vec![0u8; nbytes];
                    let mut vb = vec![0u8; nbytes];
                    g.kv_pool.k_caches[slot][il].download_at_async(0, &mut kb, &g.stream)?;
                    g.kv_pool.v_caches[slot][il].download_at_async(0, &mut vb, &g.stream)?;
                    total_b = total_b.saturating_add(nbytes.saturating_mul(2));
                    k_layers.push(kb);
                    v_layers.push(vb);
                }
                let mut df_k_layers = Vec::new();
                let mut df_v_layers = Vec::new();
                let df_len = g.kv_pool.slot_df_lens[slot];
                if g.kv_pool.df_n_layers > 0 && df_len > 0 {
                    let df_save_slots = df_len.min(g.kv_pool.df_ring_slots);
                    let nbytes = df_save_slots.saturating_mul(g.kv_pool.df_token_bytes);
                    for il in 0..g.kv_pool.df_n_layers {
                        let mut kb = vec![0u8; nbytes];
                        let mut vb = vec![0u8; nbytes];
                        g.kv_pool.df_k_caches[slot][il].download_at_async(0, &mut kb, &g.stream)?;
                        g.kv_pool.df_v_caches[slot][il].download_at_async(0, &mut vb, &g.stream)?;
                        total_b = total_b.saturating_add(nbytes.saturating_mul(2));
                        df_k_layers.push(kb);
                        df_v_layers.push(vb);
                    }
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
                    adapter_key: ak,
                    tokens: toks,
                    k_layers,
                    v_layers,
                    df_k_layers,
                    df_v_layers,
                    df_len,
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
                let kv_clone = c.slots[slot].clone();
                let df_clone = c.df_slots.get(slot).cloned();
                let est_b = toks.len().saturating_mul(4).saturating_add(1024 * 1024);
                while c.prefix_cache.len() >= MAX_PREFIX_CHECKPOINTS {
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
                c.prefix_cache_bytes = c.prefix_cache_bytes.saturating_add(est_b);
                c.prefix_cache.push(CpuPrefixEntry {
                    adapter_key: ak,
                    tokens: toks,
                    kv: kv_clone,
                    df_kv: df_clone,
                    byte_size: est_b,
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
                let cp = &g.prefix_cache[idx];
                for il in 0..g.kv_pool.n_layers {
                    g.kv_pool.k_caches[slot][il].upload_at_async(0, &cp.k_layers[il], &g.stream)?;
                    g.kv_pool.v_caches[slot][il].upload_at_async(0, &cp.v_layers[il], &g.stream)?;
                }
                if !cp.df_k_layers.is_empty() && cp.df_k_layers.len() == g.kv_pool.df_n_layers {
                    for il in 0..g.kv_pool.df_n_layers {
                        g.kv_pool.df_k_caches[slot][il].upload_at_async(
                            0,
                            &cp.df_k_layers[il],
                            &g.stream,
                        )?;
                        g.kv_pool.df_v_caches[slot][il].upload_at_async(
                            0,
                            &cp.df_v_layers[il],
                            &g.stream,
                        )?;
                    }
                    g.kv_pool.slot_df_lens[slot] = cp.df_len;
                } else {
                    g.kv_pool.slot_df_lens[slot] = 0;
                }
                g.stream.synchronize()?;
                g.kv_pool.slot_lens[slot] = cp.tokens.len();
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
                c.slots[slot] = cp.kv.clone();
                if let (Some(dst), Some(src)) = (c.df_slots.get_mut(slot), cp.df_kv.as_ref()) {
                    *dst = src.clone();
                }
                self.slot_tokens[slot] = cp.tokens.clone();
                Ok(cp.tokens.len())
            }
        }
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
        self.reset_slot(slot);
        self.slot_adapter_keys[slot] = adapter_key;
        self.slot_proj_scales[slot] = 0.0;
        self.slot_lora_scales[slot] = 0.0;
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
        let slot = seq.swa_ring_id;
        if slot < self.rt_cfg.max_slots {
            match &mut self.backend {
                RuntimeBackend::Gpu(g) => g.kv_pool.rollback_slot(slot, orig_len),
                RuntimeBackend::Cpu(c) => {
                    c.slots[slot].rollback_to(orig_len);
                    if let Some(dkv) = c.df_slots.get_mut(slot) {
                        dkv.rollback_to(orig_len);
                    }
                }
            }
            if self.slot_tokens[slot].len() > orig_len {
                self.slot_tokens[slot].truncate(orig_len);
            }
        }
    }

    pub fn commit_prefix(&mut self, seq: &SeqKvState, _full_tokens: &[i32]) {
        let slot = seq.swa_ring_id;
        if slot >= self.rt_cfg.max_slots || self.slot_tokens[slot].len() < 16 {
            return;
        }
        let ak = self.slot_adapter_keys[slot];
        let toks = &self.slot_tokens[slot];
        let covered_recently = match &self.backend {
            RuntimeBackend::Gpu(g) => g.prefix_cache.iter().any(|e| {
                e.adapter_key == ak
                    && toks.starts_with(&e.tokens)
                    && toks.len().saturating_sub(e.tokens.len()) < 64
            }),
            RuntimeBackend::Cpu(c) => c.prefix_cache.iter().any(|e| {
                e.adapter_key == ak
                    && toks.starts_with(&e.tokens)
                    && toks.len().saturating_sub(e.tokens.len()) < 64
            }),
        };
        if !covered_recently {
            let _ = self.save_prefix_checkpoint(slot);
        }
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        let slot = seq.swa_ring_id;
        self.reset_slot(slot);
        if slot < self.rt_cfg.max_slots {
            self.slot_adapter_keys[slot] = 0;
            self.slot_proj_scales[slot] = 0.0;
            self.slot_lora_scales[slot] = 0.0;
        }
        if self.pending_verify_slot == Some(slot) {
            self.pending_verify_slot = None;
            self.pending_verify_positions.clear();
        }
        if self.last_spec_slot == Some(slot) {
            self.last_spec_slot = None;
        }
        self.kv_pool.free_seq(seq);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        _history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if !self.has_dflash2() || max_draft == 0 {
            return Ok(Vec::new());
        }
        let _ = sampling;
        let slot = seq.swa_ring_id;
        if slot >= self.rt_cfg.max_slots {
            return Ok(Vec::new());
        }
        let remaining_ctx = self.effective_max_context.saturating_sub(anchor_pos);
        if remaining_ctx <= 1 {
            return Ok(Vec::new());
        }
        let selected_k = self.slot_hybridspec[slot]
            .select_depth(remaining_ctx, 1)
            .min(max_draft)
            .min(self.rt_cfg.dflash2_n_max);
        if selected_k == 0 {
            return Ok(Vec::new());
        }

        let t0 = Instant::now();
        let mut gpu_draft_us = 0u64;
        let drafted: Vec<i32> = match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let Some(dfw) = g.df_weights.as_ref() else {
                    return Ok(Vec::new());
                };
                if g.kv_pool.slot_df_lens[slot] < anchor_pos {
                    return Ok(Vec::new());
                }
                let out = dflash2_draft_gpu(
                    &g.ptx,
                    &g.weights,
                    dfw,
                    &g.kv_pool,
                    &mut g.scratch,
                    &mut g.graphs,
                    g.cublas.as_ref(),
                    g.use_int8_tc,
                    slot,
                    anchor_tok,
                    false,
                    anchor_pos,
                    selected_k,
                    &g.stream,
                )?;
                gpu_draft_us = out.draft_us;
                out.draft_tokens
            }
            RuntimeBackend::Cpu(c) => {
                let Some(df_gguf) = c.dflash_gguf.as_ref() else {
                    return Ok(Vec::new());
                };
                let target_model = MuseCpuModel::from_gguf(&c.gguf)?;
                let df_model = DFlash2CpuModel::from_gguf(df_gguf)?;
                let df_kv = c
                    .df_slots
                    .get(slot)
                    .ok_or_else(|| format!("missing CPU DFlash2 KV slot {slot}"))?;
                let out = dflash2_draft_block_cpu(
                    &target_model,
                    &df_model,
                    df_kv,
                    anchor_tok,
                    anchor_pos,
                    selected_k,
                )?;
                out.draft_tokens
            }
        };

        let draft_delta_us = if gpu_draft_us > 0 {
            self.telemetry.profile_events_measured = true;
            gpu_draft_us
        } else {
            t0.elapsed().as_micros() as u64
        };
        self.telemetry.dflash2_draft_us = self
            .telemetry
            .dflash2_draft_us
            .saturating_add(draft_delta_us);
        self.telemetry.dflash2_rounds = self.telemetry.dflash2_rounds.saturating_add(1);
        self.telemetry.dflash2_drafted = self
            .telemetry
            .dflash2_drafted
            .saturating_add(drafted.len() as u64);
        self.last_spec_slot = Some(slot);

        let mut cands = Vec::with_capacity(drafted.len());
        for tok in drafted {
            cands.push(DraftCandidate {
                token_id: tok,
                q_dist: vec![(tok, 1.0)],
            });
        }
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
        if slot < self.rt_cfg.max_slots {
            let pending_pos = if self.pending_verify_slot == Some(slot) {
                core::mem::take(&mut self.pending_verify_positions)
            } else {
                Vec::new()
            };
            self.pending_verify_slot = None;

            match &mut self.backend {
                RuntimeBackend::Gpu(g) => {
                    g.kv_pool.rollback_slot(slot, new_len);
                    let n_inject = accepted_row.saturating_add(1).min(pending_pos.len());
                    if n_inject > 0 {
                        if let Some(dfw) = g.df_weights.as_ref() {
                            dflash2_inject_from_taps_gpu(
                                &g.ptx,
                                dfw,
                                &mut g.kv_pool,
                                &g.scratch,
                                &mut g.graphs,
                                g.cublas.as_ref(),
                                g.use_int8_tc,
                                slot,
                                &pending_pos[..n_inject],
                                &g.stream,
                            )?;
                        }
                    }
                }
                RuntimeBackend::Cpu(c) => {
                    c.slots[slot].rollback_to(new_len);
                    let verify_taps = core::mem::take(&mut c.pending_verify_taps);
                    let n_inject = accepted_row
                        .saturating_add(1)
                        .min(pending_pos.len())
                        .min(verify_taps.len());
                    if n_inject > 0 {
                        if let Some(df_gguf) = c.dflash_gguf.as_ref() {
                            let df_model = DFlash2CpuModel::from_gguf(df_gguf)?;
                            if let Some(df_kv) = c.df_slots.get_mut(slot) {
                                df_kv.rollback_to(new_len);
                                for i in 0..n_inject {
                                    let p = pending_pos[i];
                                    if p >= 0 {
                                        dflash2_inject_cpu(
                                            &df_model,
                                            df_kv,
                                            &verify_taps[i],
                                            p as usize,
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if self.slot_tokens[slot].len() > new_len {
                self.slot_tokens[slot].truncate(new_len);
            }
        }
        if seq.seq_len > new_len {
            self.kv_pool.rollback_seq(seq, new_len);
        }
        Ok(())
    }

    pub fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize) {
        self.telemetry.dflash2_accepted = self
            .telemetry
            .dflash2_accepted
            .saturating_add(accepted as u64);
        if let Some(slot) = self.last_spec_slot.take() {
            if let Some(hs) = self.slot_hybridspec.get_mut(slot) {
                hs.observe_outcome(drafted, accepted);
            }
        }
    }

    pub fn notify_decode_entropy(&mut self, _batch_m: usize, _entropy_nats: f32) {}

    fn record_gpu_timings(&mut self, t: &MuseStepTimings) {
        self.telemetry.attn_us = self.telemetry.attn_us.saturating_add(t.attn_us);
        self.telemetry.ffn_us = self.telemetry.ffn_us.saturating_add(t.ffn_us);
        self.telemetry.lora_us = self.telemetry.lora_us.saturating_add(t.lora_us);
        self.telemetry.head_us = self.telemetry.head_us.saturating_add(t.head_us);
        self.telemetry.dflash2_draft_us = self
            .telemetry
            .dflash2_draft_us
            .saturating_add(t.dflash2_draft_us);
        self.telemetry.dflash2_verify_us = self
            .telemetry
            .dflash2_verify_us
            .saturating_add(t.dflash2_verify_us);
        if t.events_measured {
            self.telemetry.profile_events_measured = true;
        }
        let trunk_delta = if t.events_measured {
            t.attn_us
                .saturating_add(t.ffn_us)
                .saturating_add(t.lora_us)
                .saturating_add(t.head_us)
        } else {
            t.total_us
        };
        self.telemetry.gpu_trunk_us = self.telemetry.gpu_trunk_us.saturating_add(trunk_delta);
        self.pending_step_metrics = RunnerStepMetrics {
            attn_router_us: t.attn_us,
            gpu_moe_us: t.ffn_us.saturating_add(t.lora_us),
            head_us: t.head_us,
            ..RunnerStepMetrics::default()
        };
    }

    pub fn download_last_full_logits_row(&mut self, row_idx: usize) -> Result<Vec<f32>, String> {
        let RuntimeBackend::Gpu(g) = &mut self.backend else {
            return Err("download_last_full_logits_row called on CPU backend".to_string());
        };
        if row_idx >= MAX_LOGIT_ROWS {
            return Err(format!(
                "download_last_full_logits_row row_idx={row_idx} >= MAX_LOGIT_ROWS={MAX_LOGIT_ROWS}"
            ));
        }
        let vocab = self.cfg.vocab_size;
        let nbytes = vocab
            .checked_mul(4)
            .ok_or_else(|| "download_last_full_logits_row size overflow".to_string())?;
        let byte_off = row_idx
            .checked_mul(nbytes)
            .ok_or_else(|| "download_last_full_logits_row offset overflow".to_string())?;
        let pinned = &mut g.scratch.h_full_logits_pinned.as_mut_slice()[..nbytes];
        g.scratch
            .d_logits
            .download_at_async(byte_off, pinned, &g.stream)?;
        g.stream.synchronize()?;
        let mut row = Vec::with_capacity(vocab);
        for chunk in pinned.chunks_exact(4) {
            row.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(row)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_gpu_inner(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        slot_ids: &[usize],
        logit_rows: &[usize],
        head_mode: MuseHeadMode,
        inv_temps: &[f32],
    ) -> Result<MuseGpuBatchOutput, String> {
        let n = tokens.len();
        let row_proj_scales = self.resolve_row_proj_scales(slot_ids)?;
        let row_lora_scales = self.resolve_row_lora_scales(slot_ids)?;
        let first_slot = slot_ids[0];
        let all_same_slot = slot_ids.iter().all(|&s| s == first_slot);

        if all_same_slot {
            let is_spec_verify = logit_rows.len() > 1 && n <= MAX_LOGIT_ROWS;
            if !is_spec_verify && n > 1 && logit_rows == [n - 1] {
                let prefix_len = n - 1;
                let out_pre = {
                    let RuntimeBackend::Gpu(g) = &mut self.backend else {
                        return Err("step_batch GPU backend mismatch".to_string());
                    };
                    let auto_inject = g.df_weights.is_some();
                    forward_batch_gpu_with_adapters(
                        &g.ptx,
                        Some(&g.ortho_ptx),
                        &g.weights,
                        g.df_weights.as_ref(),
                        &mut g.kv_pool,
                        &mut g.scratch,
                        &mut g.graphs,
                        g.cublas.as_ref(),
                        &self.cfg,
                        MuseBatchMode::SingleSeqPrefill { slot: first_slot },
                        &tokens[..prefix_len],
                        &positions[..prefix_len],
                        &slot_ids[..prefix_len],
                        &[],
                        &row_proj_scales[..prefix_len],
                        &row_lora_scales[..prefix_len],
                        g.use_int8_tc,
                        g.prefer_f16_tc_prefill,
                        MuseHeadMode::ArgmaxOnly,
                        &[],
                        false,
                        auto_inject,
                        &g.stream,
                    )?
                };
                self.slot_tokens[first_slot].extend_from_slice(&tokens[..prefix_len]);
                if self.slot_tokens[first_slot].len() >= 16 {
                    let _ = self.save_prefix_checkpoint(first_slot);
                }

                let mut out_last = {
                    let RuntimeBackend::Gpu(g) = &mut self.backend else {
                        return Err("step_batch GPU backend mismatch".to_string());
                    };
                    let auto_inject = g.df_weights.is_some();
                    forward_batch_gpu_with_adapters(
                        &g.ptx,
                        Some(&g.ortho_ptx),
                        &g.weights,
                        g.df_weights.as_ref(),
                        &mut g.kv_pool,
                        &mut g.scratch,
                        &mut g.graphs,
                        g.cublas.as_ref(),
                        &self.cfg,
                        MuseBatchMode::SingleSeqDecode { slot: first_slot },
                        &tokens[prefix_len..],
                        &positions[prefix_len..],
                        &slot_ids[prefix_len..],
                        &[0],
                        &row_proj_scales[prefix_len..],
                        &row_lora_scales[prefix_len..],
                        g.use_int8_tc,
                        g.prefer_f16_tc_prefill,
                        head_mode,
                        inv_temps,
                        false,
                        auto_inject,
                        &g.stream,
                    )?
                };
                self.slot_tokens[first_slot].push(tokens[prefix_len]);
                self.telemetry.prefill_tokens =
                    self.telemetry.prefill_tokens.saturating_add(n as u64);
                out_last.timings.saturating_add_assign(&out_pre.timings);
                self.record_gpu_timings(&out_last.timings);
                return Ok(out_last);
            }

            let mode = if is_spec_verify {
                MuseBatchMode::SpecVerify { slot: first_slot }
            } else if n == 1 {
                MuseBatchMode::SingleSeqDecode { slot: first_slot }
            } else {
                MuseBatchMode::SingleSeqPrefill { slot: first_slot }
            };
            let out = {
                let RuntimeBackend::Gpu(g) = &mut self.backend else {
                    return Err("step_batch GPU backend mismatch".to_string());
                };
                let auto_inject = !is_spec_verify && g.df_weights.is_some();
                forward_batch_gpu_with_adapters(
                    &g.ptx,
                    Some(&g.ortho_ptx),
                    &g.weights,
                    g.df_weights.as_ref(),
                    &mut g.kv_pool,
                    &mut g.scratch,
                    &mut g.graphs,
                    g.cublas.as_ref(),
                    &self.cfg,
                    mode,
                    tokens,
                    positions,
                    slot_ids,
                    logit_rows,
                    &row_proj_scales,
                    &row_lora_scales,
                    g.use_int8_tc,
                    g.prefer_f16_tc_prefill,
                    head_mode,
                    inv_temps,
                    false,
                    auto_inject,
                    &g.stream,
                )?
            };
            if is_spec_verify {
                self.pending_verify_slot = Some(first_slot);
                self.pending_verify_positions = positions.to_vec();
            }
            let prev_len = self.slot_tokens[first_slot].len();
            self.slot_tokens[first_slot].extend_from_slice(tokens);
            let cur_len = self.slot_tokens[first_slot].len();
            if n == 1 || is_spec_verify {
                self.telemetry.decode_tokens =
                    self.telemetry.decode_tokens.saturating_add(n as u64);
            } else {
                self.telemetry.prefill_tokens =
                    self.telemetry.prefill_tokens.saturating_add(n as u64);
            }
            self.record_gpu_timings(&out.timings);
            if !is_spec_verify && n > 1 && should_checkpoint_prefix_len(prev_len, cur_len) {
                let _ = self.save_prefix_checkpoint(first_slot);
            }
            return Ok(out);
        }

        let all_unique_slots = n <= DECODE_BATCH_MAX && {
            let mut seen = [false; 64];
            let mut uniq = true;
            for &sl in slot_ids {
                if sl >= 64 || seen[sl] {
                    uniq = false;
                    break;
                }
                seen[sl] = true;
            }
            uniq
        };
        if all_unique_slots {
            let out = {
                let RuntimeBackend::Gpu(g) = &mut self.backend else {
                    return Err("step_batch GPU backend mismatch".to_string());
                };
                let auto_inject = g.df_weights.is_some();
                forward_batch_gpu_with_adapters(
                    &g.ptx,
                    Some(&g.ortho_ptx),
                    &g.weights,
                    g.df_weights.as_ref(),
                    &mut g.kv_pool,
                    &mut g.scratch,
                    &mut g.graphs,
                    g.cublas.as_ref(),
                    &self.cfg,
                    MuseBatchMode::MultiSlotDecode,
                    tokens,
                    positions,
                    slot_ids,
                    logit_rows,
                    &row_proj_scales,
                    &row_lora_scales,
                    g.use_int8_tc,
                    g.prefer_f16_tc_prefill,
                    head_mode,
                    inv_temps,
                    false,
                    auto_inject,
                    &g.stream,
                )?
            };
            for (&tok, &sl) in tokens.iter().zip(slot_ids.iter()) {
                self.slot_tokens[sl].push(tok);
            }
            self.telemetry.decode_tokens = self.telemetry.decode_tokens.saturating_add(n as u64);
            self.record_gpu_timings(&out.timings);
            return Ok(out);
        }

        let vocab = self.cfg.vocab_size;
        let mut logit_slots: Vec<Option<Vec<f32>>> = vec![None; logit_rows.len()];
        let mut combined_timings = MuseStepTimings::default();
        let mut i = 0usize;
        while i < n {
            let sl = slot_ids[i];
            let mut j = i + 1;
            while j < n && slot_ids[j] == sl {
                j += 1;
            }
            let mut local_lrs = Vec::new();
            let mut lr_map = Vec::new();
            for (idx, &gr) in logit_rows.iter().enumerate() {
                if gr >= i && gr < j {
                    local_lrs.push(gr - i);
                    lr_map.push(idx);
                }
            }
            let run_len = j - i;
            let mode = if run_len == 1 {
                MuseBatchMode::SingleSeqDecode { slot: sl }
            } else {
                MuseBatchMode::SingleSeqPrefill { slot: sl }
            };
            let out = {
                let RuntimeBackend::Gpu(g) = &mut self.backend else {
                    return Err("step_batch GPU backend mismatch".to_string());
                };
                forward_batch_gpu_with_adapters(
                    &g.ptx,
                    Some(&g.ortho_ptx),
                    &g.weights,
                    g.df_weights.as_ref(),
                    &mut g.kv_pool,
                    &mut g.scratch,
                    &mut g.graphs,
                    g.cublas.as_ref(),
                    &self.cfg,
                    mode,
                    &tokens[i..j],
                    &positions[i..j],
                    &slot_ids[i..j],
                    &local_lrs,
                    &row_proj_scales[i..j],
                    &row_lora_scales[i..j],
                    g.use_int8_tc,
                    g.prefer_f16_tc_prefill,
                    MuseHeadMode::FullLogits,
                    &[],
                    false,
                    g.df_weights.is_some(),
                    &g.stream,
                )?
            };
            for (k, &lr_idx) in lr_map.iter().enumerate() {
                logit_slots[lr_idx] = Some(out.logits[k * vocab..(k + 1) * vocab].to_vec());
            }
            self.slot_tokens[sl].extend_from_slice(&tokens[i..j]);
            self.telemetry.prefill_tokens = self
                .telemetry
                .prefill_tokens
                .saturating_add(run_len as u64);
            combined_timings.saturating_add_assign(&out.timings);
            self.record_gpu_timings(&out.timings);
            i = j;
        }
        let mut flat = Vec::with_capacity(logit_rows.len() * vocab);
        for slot_opt in logit_slots {
            let row = slot_opt
                .ok_or_else(|| "missing logit row in mixed Muse step_batch".to_string())?;
            flat.extend_from_slice(&row);
        }
        Ok(MuseGpuBatchOutput {
            logits: flat,
            argmax_tokens: Vec::new(),
            argmax_vals: Vec::new(),
            argmax_probs: Vec::new(),
            compact_rows: Vec::new(),
            checkpoints: BTreeMap::new(),
            timings: combined_timings,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n != positions.len() || n != seq_states.len() {
            return Err("MuseRuntime::step_batch_compact_with_z slice length mismatch".to_string());
        }
        if logit_rows.len() != row_sampling.len() {
            return Err(format!(
                "MuseRuntime::step_batch_compact_with_z logit_rows {} != row_sampling {}",
                logit_rows.len(),
                row_sampling.len()
            ));
        }
        let is_gpu = matches!(self.backend, RuntimeBackend::Gpu(_));
        if !is_gpu
            || logit_rows.is_empty()
            || logit_rows.len() > MAX_LOGIT_ROWS
            || (logit_rows.len() > 1 && n > PREFILL_CHUNK_MAX)
        {
            let flat = self.step_batch(tokens, positions, seq_states, phys_slots, logit_rows)?;
            let vocab = self.cfg.vocab_size;
            let mut out = Vec::with_capacity(logit_rows.len());
            for i in 0..logit_rows.len() {
                out.push(LogitRow::Full(flat[i * vocab..(i + 1) * vocab].to_vec()));
            }
            return Ok(out);
        }

        let mut slot_stack = [0usize; MAX_LOGIT_ROWS];
        let mut slot_heap = Vec::new();
        let slot_ids: &[usize] = if n <= MAX_LOGIT_ROWS {
            for (dst, s) in slot_stack.iter_mut().take(n).zip(seq_states.iter()) {
                *dst = s.swa_ring_id;
            }
            &slot_stack[..n]
        } else {
            slot_heap.extend(seq_states.iter().map(|s| s.swa_ring_id));
            &slot_heap
        };
        let all_greedy_no_pen = row_sampling
            .iter()
            .all(|sp| (sp.temperature <= 0.0 || sp.top_k == 1) && !sp.has_penalties());
        let wants_hist1024 = !all_greedy_no_pen
            && self.rt_cfg.hist1024_sampling
            && row_sampling.iter().any(|sp| {
                !sp.has_penalties()
                    && sp.temperature > 0.0
                    && ((sp.top_k == 0 && sp.top_p < 1.0)
                        || (sp.top_k > MUSE_LOGITS_TOPK_MAX && sp.top_k <= MUSE_HIST1024_MAX_CANDS))
            });
        let mut inv_stack = [0.0f32; MAX_LOGIT_ROWS];
        let (head_mode, inv_temps): (MuseHeadMode, &[f32]) = if all_greedy_no_pen {
            (MuseHeadMode::ArgmaxOnly, &[])
        } else if wants_hist1024 {
            let mut tp_stack = [1.0f32; MAX_LOGIT_ROWS];
            let mut tk_stack = [0u32; MAX_LOGIT_ROWS];
            for (idx, sp) in row_sampling.iter().enumerate() {
                if sp.has_penalties() || sp.temperature <= 0.0 || sp.top_k == 1 {
                    inv_stack[idx] = 0.0;
                    tp_stack[idx] = 1.0;
                    tk_stack[idx] = 1;
                } else {
                    inv_stack[idx] = 1.0 / sp.temperature.max(1e-5);
                    tp_stack[idx] = sp.top_p.clamp(1e-6, 1.0);
                    tk_stack[idx] = sp.top_k.min(u32::MAX as usize) as u32;
                }
            }
            if let RuntimeBackend::Gpu(g) = &mut self.backend {
                g.scratch.set_pending_hist1024_params(
                    &tp_stack[..row_sampling.len()],
                    &tk_stack[..row_sampling.len()],
                );
            }
            (MuseHeadMode::Hist1024, &inv_stack[..row_sampling.len()])
        } else {
            for (dst, sp) in inv_stack
                .iter_mut()
                .take(row_sampling.len())
                .zip(row_sampling.iter())
            {
                *dst = if sp.temperature <= 0.0 || sp.top_k == 1 {
                    0.0
                } else {
                    1.0 / sp.temperature.max(1e-5)
                };
            }
            (
                MuseHeadMode::CompactTopK64,
                &inv_stack[..row_sampling.len()],
            )
        };

        let out = self.step_batch_gpu_inner(
            tokens,
            positions,
            slot_ids,
            logit_rows,
            head_mode,
            inv_temps,
        )?;
        if out.compact_rows.len() == logit_rows.len() {
            let mut rows = Vec::with_capacity(logit_rows.len());
            for (row_idx, (cr, &sp)) in out
                .compact_rows
                .into_iter()
                .zip(row_sampling.iter())
                .enumerate()
            {
                if !sp.has_penalties() && compact_row_covers_top_p(&cr.pairs, sp, cr.sum_exp_all) {
                    if cr.sum_exp_all > 0.0 {
                        rows.push(LogitRow::CompactWithZ {
                            pairs: cr.pairs,
                            sum_exp_all: cr.sum_exp_all,
                        });
                    } else {
                        rows.push(LogitRow::Compact(cr.pairs));
                    }
                } else {
                    rows.push(LogitRow::Full(self.download_last_full_logits_row(row_idx)?));
                }
            }
            return Ok(rows);
        }

        let vocab = self.cfg.vocab_size;
        let mut rows = Vec::with_capacity(logit_rows.len());
        for i in 0..logit_rows.len() {
            rows.push(LogitRow::Full(
                out.logits[i * vocab..(i + 1) * vocab].to_vec(),
            ));
        }
        Ok(rows)
    }

    pub fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n != positions.len() || n != seq_states.len() {
            return Err("MuseRuntime::step_batch slice length mismatch".to_string());
        }
        let slot_ids: Vec<usize> = seq_states.iter().map(|s| s.swa_ring_id).collect();
        let first_slot = slot_ids[0];
        let all_same_slot = slot_ids.iter().all(|&s| s == first_slot);

        let is_gpu = matches!(self.backend, RuntimeBackend::Gpu(_));
        if is_gpu {
            let out = self.step_batch_gpu_inner(
                tokens,
                positions,
                &slot_ids,
                logit_rows,
                MuseHeadMode::FullLogits,
                &[],
            )?;
            return Ok(out.logits);
        }

        let row_lora_scales = self.resolve_row_lora_scales(&slot_ids)?;
        let RuntimeBackend::Cpu(c) = &mut self.backend else {
            return Err("step_batch CPU backend mismatch".to_string());
        };
        let target_model = MuseCpuModel::from_gguf(&c.gguf)?;
        let df_model = match c.dflash_gguf.as_ref() {
            Some(dm) => Some(DFlash2CpuModel::from_gguf(dm)?),
            None => None,
        };
        let tap_layers: &[usize] = self
            .df_cfg
            .as_ref()
            .map(|dc| dc.target_layers.as_slice())
            .unwrap_or(&[]);
        let is_spec_verify = all_same_slot && logit_rows.len() > 1 && n <= MAX_LOGIT_ROWS;
        if is_spec_verify {
            self.pending_verify_slot = Some(first_slot);
            self.pending_verify_positions = positions.to_vec();
            c.pending_verify_taps.clear();
        }

        let vocab = self.cfg.vocab_size;
        let mut out_logits = Vec::with_capacity(logit_rows.len() * vocab);
        for idx in 0..n {
            let sl = slot_ids[idx];
            let pos = usize::try_from(positions[idx])
                .map_err(|_| format!("negative position {}", positions[idx]))?;
            let fwd = forward_token_cpu_with_lora(
                &target_model,
                &mut c.slots[sl],
                tokens[idx],
                pos,
                tap_layers,
                false,
                self.cpu_lora.as_ref(),
                row_lora_scales[idx],
            )?;
            if is_spec_verify {
                c.pending_verify_taps.push(fwd.target_taps);
            } else if let Some(dfm) = df_model.as_ref() {
                if let Some(df_kv) = c.df_slots.get_mut(sl) {
                    dflash2_inject_cpu(dfm, df_kv, &fwd.target_taps, pos)?;
                }
            }
            self.slot_tokens[sl].push(tokens[idx]);
            if logit_rows.contains(&idx) {
                out_logits.extend_from_slice(&fwd.logits);
            }
        }
        if n == 1 || is_spec_verify {
            self.telemetry.decode_tokens =
                self.telemetry.decode_tokens.saturating_add(n as u64);
        } else {
            self.telemetry.prefill_tokens =
                self.telemetry.prefill_tokens.saturating_add(n as u64);
        }
        Ok(out_logits)
    }

    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[i32],
        max_tokens: usize,
        record_checkpoints: bool,
    ) -> Result<MuseGreedyRunResult, String> {
        if prompt_ids.is_empty() {
            return Err("generate_greedy requires non-empty prompt_ids".to_string());
        }
        let slot = 0usize;
        self.reset_slot(slot);
        let n_prompt = prompt_ids.len();
        let prompt_pos: Vec<i32> = (0..n_prompt).map(|i| i as i32).collect();
        let slot_ids = vec![slot; n_prompt];
        let last_row = [n_prompt - 1];

        let proj_scale = self.default_proj_scale;
        let lora_scale = self.default_lora_scale;
        let t_prefill = Instant::now();
        let (step0_logits, first_tok, checkpoints) = match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let out = forward_batch_gpu_with_adapters(
                    &g.ptx,
                    Some(&g.ortho_ptx),
                    &g.weights,
                    None,
                    &mut g.kv_pool,
                    &mut g.scratch,
                    &mut g.graphs,
                    g.cublas.as_ref(),
                    &self.cfg,
                    MuseBatchMode::SingleSeqPrefill { slot },
                    prompt_ids,
                    &prompt_pos,
                    &slot_ids,
                    &last_row,
                    &[proj_scale],
                    &[lora_scale],
                    g.use_int8_tc,
                    g.prefer_f16_tc_prefill,
                    MuseHeadMode::FullLogits,
                    &[],
                    record_checkpoints,
                    false,
                    &g.stream,
                )?;
                let tok0 = out
                    .argmax_tokens
                    .first()
                    .copied()
                    .ok_or_else(|| "prefill produced no argmax token".to_string())?;
                (out.logits, tok0, out.checkpoints)
            }
            RuntimeBackend::Cpu(c) => {
                let model = MuseCpuModel::from_gguf(&c.gguf)?;
                let mut last_logits = Vec::new();
                let mut ckpts: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                for (i, &tok) in prompt_ids.iter().enumerate() {
                    let out = forward_token_cpu_with_lora(
                        &model,
                        &mut c.slots[slot],
                        tok,
                        i,
                        &[],
                        record_checkpoints,
                        self.cpu_lora.as_ref(),
                        lora_scale,
                    )?;
                    if record_checkpoints {
                        for (k, v) in out.checkpoints {
                            if k == "result_norm" || k == "result_output" {
                                if i + 1 == n_prompt {
                                    ckpts.insert(k, v);
                                }
                            } else {
                                ckpts.entry(k).or_default().extend_from_slice(&v);
                            }
                        }
                    }
                    if i + 1 == n_prompt {
                        last_logits = out.logits;
                    }
                }
                let tok0 = argmax_logits(&last_logits)?;
                (last_logits, tok0, ckpts)
            }
        };
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut output_ids = Vec::with_capacity(max_tokens);
        if max_tokens == 0 {
            return Ok(MuseGreedyRunResult {
                output_ids,
                step0_logits,
                checkpoints,
                prefill_ms,
                decode_ms: 0.0,
            });
        }
        output_ids.push(first_tok);
        let mut cur_tok = first_tok;
        let mut cur_pos = n_prompt;

        let t_decode = Instant::now();
        while output_ids.len() < max_tokens {
            if self.cfg.is_stop_token(cur_tok) || cur_pos >= self.effective_max_context {
                break;
            }
            let next_tok = match &mut self.backend {
                RuntimeBackend::Gpu(g) => {
                    let out = forward_batch_gpu_with_adapters(
                        &g.ptx,
                        Some(&g.ortho_ptx),
                        &g.weights,
                        None,
                        &mut g.kv_pool,
                        &mut g.scratch,
                        &mut g.graphs,
                        g.cublas.as_ref(),
                        &self.cfg,
                        MuseBatchMode::SingleSeqDecode { slot },
                        &[cur_tok],
                        &[cur_pos as i32],
                        &[slot],
                        &[0],
                        &[proj_scale],
                        &[lora_scale],
                        g.use_int8_tc,
                        g.prefer_f16_tc_prefill,
                        MuseHeadMode::ArgmaxOnly,
                        &[],
                        false,
                        false,
                        &g.stream,
                    )?;
                    out.argmax_tokens
                        .first()
                        .copied()
                        .ok_or_else(|| "decode produced no argmax token".to_string())?
                }
                RuntimeBackend::Cpu(c) => {
                    let model = MuseCpuModel::from_gguf(&c.gguf)?;
                    let out = forward_token_cpu_with_lora(
                        &model,
                        &mut c.slots[slot],
                        cur_tok,
                        cur_pos,
                        &[],
                        false,
                        self.cpu_lora.as_ref(),
                        lora_scale,
                    )?;
                    argmax_logits(&out.logits)?
                }
            };
            output_ids.push(next_tok);
            cur_tok = next_tok;
            cur_pos += 1;
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        Ok(MuseGreedyRunResult {
            output_ids,
            step0_logits,
            checkpoints,
            prefill_ms,
            decode_ms,
        })
    }

    pub fn generate_greedy_dflash2(
        &mut self,
        prompt_ids: &[i32],
        max_tokens: usize,
        n_draft: usize,
    ) -> Result<MuseDFlash2GreedyRunResult, String> {
        if prompt_ids.is_empty() {
            return Err("generate_greedy_dflash2 requires non-empty prompt_ids".to_string());
        }
        let df_cfg = self
            .df_cfg
            .clone()
            .ok_or_else(|| "generate_greedy_dflash2 called without DFlash-2 model".to_string())?;
        let slot = 0usize;
        self.reset_slot(slot);
        let n_prompt = prompt_ids.len();
        let prompt_pos: Vec<i32> = (0..n_prompt).map(|i| i as i32).collect();
        let slot_ids = vec![slot; n_prompt];
        let last_row = [n_prompt - 1];

        let proj_scale = self.default_proj_scale;
        let lora_scale = self.default_lora_scale;
        let t_prefill = Instant::now();
        let (step0_logits, first_tok) = match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let out = forward_batch_gpu_with_adapters(
                    &g.ptx,
                    Some(&g.ortho_ptx),
                    &g.weights,
                    g.df_weights.as_ref(),
                    &mut g.kv_pool,
                    &mut g.scratch,
                    &mut g.graphs,
                    g.cublas.as_ref(),
                    &self.cfg,
                    MuseBatchMode::SingleSeqPrefill { slot },
                    prompt_ids,
                    &prompt_pos,
                    &slot_ids,
                    &last_row,
                    &[proj_scale],
                    &[lora_scale],
                    g.use_int8_tc,
                    g.prefer_f16_tc_prefill,
                    MuseHeadMode::FullLogits,
                    &[],
                    false,
                    true,
                    &g.stream,
                )?;
                let tok0 = out
                    .argmax_tokens
                    .first()
                    .copied()
                    .ok_or_else(|| "DFlash2 prefill produced no argmax token".to_string())?;
                (out.logits, tok0)
            }
            RuntimeBackend::Cpu(c) => {
                let target_model = MuseCpuModel::from_gguf(&c.gguf)?;
                let df_gguf = c
                    .dflash_gguf
                    .as_ref()
                    .ok_or_else(|| "missing CPU DFlash2 GGUF".to_string())?;
                let df_model = DFlash2CpuModel::from_gguf(df_gguf)?;
                let mut last_logits = Vec::new();
                for (i, &tok) in prompt_ids.iter().enumerate() {
                    let out = forward_token_cpu_with_lora(
                        &target_model,
                        &mut c.slots[slot],
                        tok,
                        i,
                        &df_cfg.target_layers,
                        false,
                        self.cpu_lora.as_ref(),
                        lora_scale,
                    )?;
                    dflash2_inject_cpu(&df_model, &mut c.df_slots[slot], &out.target_taps, i)?;
                    if i + 1 == n_prompt {
                        last_logits = out.logits;
                    }
                }
                let tok0 = argmax_logits(&last_logits)?;
                (last_logits, tok0)
            }
        };
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut output_ids = Vec::with_capacity(max_tokens);
        if max_tokens == 0 {
            return Ok(MuseDFlash2GreedyRunResult {
                output_ids,
                step0_logits,
                drafted_tokens: 0,
                accepted_tokens: 0,
                rounds: 0,
                prefill_ms,
                decode_ms: 0.0,
            });
        }
        output_ids.push(first_tok);
        let mut anchor = first_tok;
        let mut pos = n_prompt;
        let mut drafted_tokens = 0u64;
        let mut accepted_tokens = 0u64;
        let mut rounds = 0u64;

        let t_decode = Instant::now();
        while output_ids.len() < max_tokens {
            if self.cfg.is_stop_token(anchor) || pos >= self.effective_max_context {
                break;
            }
            let rem = max_tokens - output_ids.len();
            let ctx_rem = self.effective_max_context.saturating_sub(pos);
            let k = n_draft
                .min(df_cfg.max_draft_tokens())
                .min(MAX_LOGIT_ROWS - 1)
                .min(rem.saturating_sub(1))
                .min(ctx_rem.saturating_sub(1));

            if k == 0 {
                let next_tok = match &mut self.backend {
                    RuntimeBackend::Gpu(g) => {
                        let out = forward_batch_gpu_with_adapters(
                            &g.ptx,
                            Some(&g.ortho_ptx),
                            &g.weights,
                            g.df_weights.as_ref(),
                            &mut g.kv_pool,
                            &mut g.scratch,
                            &mut g.graphs,
                            g.cublas.as_ref(),
                            &self.cfg,
                            MuseBatchMode::SingleSeqDecode { slot },
                            &[anchor],
                            &[pos as i32],
                            &[slot],
                            &[0],
                            &[proj_scale],
                            &[lora_scale],
                            g.use_int8_tc,
                            g.prefer_f16_tc_prefill,
                            MuseHeadMode::ArgmaxOnly,
                            &[],
                            false,
                            true,
                            &g.stream,
                        )?;
                        out.argmax_tokens
                            .first()
                            .copied()
                            .ok_or_else(|| "DFlash2 tail decode missing argmax".to_string())?
                    }
                    RuntimeBackend::Cpu(c) => {
                        let target_model = MuseCpuModel::from_gguf(&c.gguf)?;
                        let df_gguf = c
                            .dflash_gguf
                            .as_ref()
                            .ok_or_else(|| "missing CPU DFlash2 GGUF".to_string())?;
                        let df_model = DFlash2CpuModel::from_gguf(df_gguf)?;
                        let out = forward_token_cpu_with_lora(
                            &target_model,
                            &mut c.slots[slot],
                            anchor,
                            pos,
                            &df_cfg.target_layers,
                            false,
                            self.cpu_lora.as_ref(),
                            lora_scale,
                        )?;
                        dflash2_inject_cpu(&df_model, &mut c.df_slots[slot], &out.target_taps, pos)?;
                        argmax_logits(&out.logits)?
                    }
                };
                output_ids.push(next_tok);
                anchor = next_tok;
                pos += 1;
                continue;
            }

            let draft_toks = match &mut self.backend {
                RuntimeBackend::Gpu(g) => {
                    let dfw = g
                        .df_weights
                        .as_ref()
                        .ok_or_else(|| "missing GPU DFlash2 weights".to_string())?;
                    let draft_out = dflash2_draft_gpu(
                        &g.ptx,
                        &g.weights,
                        dfw,
                        &g.kv_pool,
                        &mut g.scratch,
                        &mut g.graphs,
                        g.cublas.as_ref(),
                        g.use_int8_tc,
                        slot,
                        anchor,
                        g.use_queue_draft && rounds == 0 && pos == n_prompt,
                        pos,
                        k,
                        &g.stream,
                    )?;
                    draft_out.draft_tokens
                }
                RuntimeBackend::Cpu(c) => {
                    let target_model = MuseCpuModel::from_gguf(&c.gguf)?;
                    let df_gguf = c
                        .dflash_gguf
                        .as_ref()
                        .ok_or_else(|| "missing CPU DFlash2 GGUF".to_string())?;
                    let df_model = DFlash2CpuModel::from_gguf(df_gguf)?;
                    let out = dflash2_draft_block_cpu(
                        &target_model,
                        &df_model,
                        &c.df_slots[slot],
                        anchor,
                        pos,
                        k,
                    )?;
                    out.draft_tokens
                }
            };

            let n_ver = draft_toks.len() + 1;
            let mut ver_toks = Vec::with_capacity(n_ver);
            ver_toks.push(anchor);
            ver_toks.extend_from_slice(&draft_toks);
            let ver_pos: Vec<i32> = (0..n_ver).map(|i| (pos + i) as i32).collect();
            let ver_slots = vec![slot; n_ver];
            let ver_lrows: Vec<usize> = (0..n_ver).collect();

            let ver_res = match &mut self.backend {
                RuntimeBackend::Gpu(g) => {
                    let out = forward_batch_gpu_with_adapters(
                        &g.ptx,
                        Some(&g.ortho_ptx),
                        &g.weights,
                        g.df_weights.as_ref(),
                        &mut g.kv_pool,
                        &mut g.scratch,
                        &mut g.graphs,
                        g.cublas.as_ref(),
                        &self.cfg,
                        MuseBatchMode::SpecVerify { slot },
                        &ver_toks,
                        &ver_pos,
                        &ver_slots,
                        &ver_lrows,
                        &[proj_scale],
                        &[lora_scale],
                        g.use_int8_tc,
                        g.prefer_f16_tc_prefill,
                        MuseHeadMode::ArgmaxOnly,
                        &[],
                        false,
                        false,
                        &g.stream,
                    )?;
                    let res = verify_greedy_draft_block(&draft_toks, &out.argmax_tokens, pos)?;
                    g.kv_pool.rollback_slot(slot, res.target_committed_len);
                    let dfw = g
                        .df_weights
                        .as_ref()
                        .ok_or_else(|| "missing GPU DFlash2 weights".to_string())?;
                    dflash2_inject_from_taps_gpu(
                        &g.ptx,
                        dfw,
                        &mut g.kv_pool,
                        &g.scratch,
                        &mut g.graphs,
                        g.cublas.as_ref(),
                        g.use_int8_tc,
                        slot,
                        &ver_pos[..res.draft_inject_count],
                        &g.stream,
                    )?;
                    res
                }
                RuntimeBackend::Cpu(c) => {
                    let target_model = MuseCpuModel::from_gguf(&c.gguf)?;
                    let df_gguf = c
                        .dflash_gguf
                        .as_ref()
                        .ok_or_else(|| "missing CPU DFlash2 GGUF".to_string())?;
                    let df_model = DFlash2CpuModel::from_gguf(df_gguf)?;
                    let mut target_am = Vec::with_capacity(n_ver);
                    let mut taps = Vec::with_capacity(n_ver);
                    for i in 0..n_ver {
                        let out = forward_token_cpu_with_lora(
                            &target_model,
                            &mut c.slots[slot],
                            ver_toks[i],
                            pos + i,
                            &df_cfg.target_layers,
                            false,
                            self.cpu_lora.as_ref(),
                            lora_scale,
                        )?;
                        target_am.push(argmax_logits(&out.logits)?);
                        taps.push(out.target_taps);
                    }
                    let res = verify_greedy_draft_block(&draft_toks, &target_am, pos)?;
                    c.slots[slot].rollback_to(res.target_committed_len);
                    for (i, tp) in taps.iter().take(res.draft_inject_count).enumerate() {
                        dflash2_inject_cpu(&df_model, &mut c.df_slots[slot], tp, pos + i)?;
                    }
                    res
                }
            };

            rounds = rounds.saturating_add(1);
            drafted_tokens = drafted_tokens.saturating_add(draft_toks.len() as u64);
            accepted_tokens = accepted_tokens.saturating_add(ver_res.accepted_count as u64);

            let mut hit_stop = false;
            for &tok in &ver_res.emitted_tokens {
                if output_ids.len() >= max_tokens {
                    break;
                }
                output_ids.push(tok);
                if self.cfg.is_stop_token(tok) {
                    hit_stop = true;
                    break;
                }
            }
            anchor = ver_res.next_anchor_token;
            pos = ver_res.target_committed_len;
            if hit_stop {
                break;
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        Ok(MuseDFlash2GreedyRunResult {
            output_ids,
            step0_logits,
            drafted_tokens,
            accepted_tokens,
            rounds,
            prefill_ms,
            decode_ms,
        })
    }

    pub fn eval_teacher_forced_logits(&mut self, tokens: &[i32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let slot = 0usize;
        self.reset_slot(slot);
        let n = tokens.len();
        let positions: Vec<i32> = (0..n).map(|i| i as i32).collect();
        let slot_ids = vec![slot; n];
        let logit_rows: Vec<usize> = (0..n).collect();

        let proj_scale = self.default_proj_scale;
        let lora_scale = self.default_lora_scale;
        match &mut self.backend {
            RuntimeBackend::Gpu(g) => {
                let out = forward_batch_gpu_with_adapters(
                    &g.ptx,
                    Some(&g.ortho_ptx),
                    &g.weights,
                    None,
                    &mut g.kv_pool,
                    &mut g.scratch,
                    &mut g.graphs,
                    g.cublas.as_ref(),
                    &self.cfg,
                    MuseBatchMode::SingleSeqPrefill { slot },
                    tokens,
                    &positions,
                    &slot_ids,
                    &logit_rows,
                    &[proj_scale],
                    &[lora_scale],
                    g.use_int8_tc,
                    g.prefer_f16_tc_prefill,
                    MuseHeadMode::FullLogits,
                    &[],
                    false,
                    false,
                    &g.stream,
                )?;
                Ok(out.logits)
            }
            RuntimeBackend::Cpu(c) => {
                let model = MuseCpuModel::from_gguf(&c.gguf)?;
                let mut flat = Vec::with_capacity(n * self.cfg.vocab_size);
                for (i, &tok) in tokens.iter().enumerate() {
                    let out = forward_token_cpu_with_lora(
                        &model,
                        &mut c.slots[slot],
                        tok,
                        i,
                        &[],
                        false,
                        self.cpu_lora.as_ref(),
                        lora_scale,
                    )?;
                    flat.extend_from_slice(&out.logits);
                }
                Ok(flat)
            }
        }
    }
}
