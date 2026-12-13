pub mod arena;
pub mod imc_sched;
pub mod prefill;
pub mod spec_mtp;
pub mod trunk;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::GgufModel;
use ti_format::safetensors::{SafetensorsDtype, SafetensorsModel};
use ti_kv::SeqKvState;
use ti_moe::dax_throttle::{DaxThermalThrottle, DaxThrottleMode};
use ti_moe::profile::save_expert_profile;
use ti_moe::suffix::SuffixDraftConfig;
use ti_sched::{DraftCandidate, RunnerStepMetrics, SamplingParams};

use crate::config::{
    Glm53Config, Glm53RuntimeConfig, Glm53Track, GLM53_VRAM_HARD_CAP_MIB, GLM53_ZONE_A_CAP_MIB,
};
use crate::exl3_cpu::{
    apply_lowrank_residual_bf16, apply_suh_fwht128, eval_matrix_view_cpu, exl3_cpu_isa_label,
    exl3_fused_gate_up_silu_from_xrot_swizzled, exl3_fused_gate_up_silu_swizzled,
    exl3_linear_forward_swizzled,
};
use crate::exl3_loader::{
    Exl3KvBProj, Exl3LayerMlpTensors, Exl3ModelMap, Exlr8Manifest, Exlr8PlacementTier,
    Exlr8QhealOverlay, Glm53MatrixSpec, Glm53MatrixView,
};
use crate::exl3_math::decode_safetensors_vec_f32;
use crate::mla_dsa::LayerIndexerCache;
use crate::moe::route_sigmoid_bias;
use crate::quants::{
    apply_rope_interleaved_heads_f32, layernorm_f32, rmsnorm_f32, silu_f32,
};
use crate::runtime::{Glm53CpuModel, Glm53CpuState, Glm53CpuStateSnapshot};

pub use arena::{
    build_glm53_gpu_scratch_layout, parse_optane_temp_millic, read_optane_telemetry,
    HostEmbeddingTable, OptaneTelemetrySnapshot, ZoneAExpertView, ZoneASlotMeta,
    ZoneASwizzledArena, PHASE_DECODE, PHASE_MOE_RECON, PHASE_PREFILL,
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
    plan_prefill_chunks, Glm53PrefillPipeline, PrefillChunkPlan, GLM53_DEFAULT_ATTN_SUB_CHUNK,
    GLM53_DEFAULT_PREFILL_CHUNK,
};
pub use spec_mtp::{
    Glm53DraftSource, Glm53KvRollbackSnapshot, Glm53SpecConfig, Glm53SpecDecision,
    Glm53SpecGovernor, SpecVerifyPhase, GLM53_744B_MTP_DRAFT_PRIOR_MS, GLM53_744B_T1_PRIOR_MS,
    GLM53_744B_VERIFY_PRIOR_RATIOS, GLM53_MAX_MTP_K, GLM53_MAX_SUFFIX_K,
};
pub use trunk::{Glm53CudaKernels, Glm53GraphKey, Glm53KvPool};

const DEFAULT_GRAPH_CACHE_CAP: usize = 16;
const DEFAULT_H2D_STAGE_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_PROMOE_SLOTS: usize = 4;
const DEFAULT_VCACHE_BYTES: usize = 2_800 * 1024 * 1024;
const DEFAULT_PREFILL_STAGE_BYTES: usize = 16 * 1024 * 1024;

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
        if imc.concurrent_ddr_max > imc.total_workers {
            imc.concurrent_ddr_max = imc.total_workers;
        }
        if imc.burst_pool_max.saturating_add(imc.burst_pmem0_max) > imc.total_workers {
            imc.burst_pool_max = imc.total_workers.saturating_sub(1).max(1);
            imc.burst_pmem0_max = imc.total_workers.saturating_sub(imc.burst_pool_max);
            imc.concurrent_pool_max = imc.concurrent_pool_max.min(imc.burst_pool_max);
            imc.concurrent_pmem0_max = imc.concurrent_pmem0_max.min(imc.burst_pmem0_max);
        }
        let spec = Glm53SpecConfig {
            enable_suffix: runtime.enable_suffix_fallback,
            enable_mtp: runtime.enable_mtp,
            ..Glm53SpecConfig::default()
        };
        let zone_a_arena_bytes = runtime
            .zone_a_cap_mib
            .saturating_sub(4 * 1024)
            .max(64)
            .saturating_mul(1024 * 1024);
        let vram_cap_bytes = runtime.vram_cap_mib.saturating_mul(1024 * 1024);
        let vram_vcache_bytes = DEFAULT_VCACHE_BYTES.min(vram_cap_bytes / 2);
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
    pub optane_bytes_read: u64,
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
            optane_bytes_read: 0,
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

struct Exl3LoadedBackend {
    st: SafetensorsModel,
    map: Exl3ModelMap,
    manifest: Option<Exlr8Manifest>,
    qheal: Option<Exlr8QhealOverlay>,
    embedding: Option<HostEmbeddingTable>,
    zone_a_arena: Option<ZoneASwizzledArena>,
    output_norm: Vec<f32>,
    layer_norms: Vec<(Vec<f32>, Vec<f32>)>,
}

enum Glm53Backend {
    GgufCpu { model: Glm53CpuModel },
    Exl3Safetensors(Box<Exl3LoadedBackend>),
}

pub struct Glm53GpuRuntime {
    cfg: Glm53Config,
    gpu_cfg: Glm53GpuConfig,
    backend: Glm53Backend,
    cuda: Option<Glm53CudaKernels>,
    prefill: Option<Glm53PrefillPipeline>,
    kv_pool: Glm53KvPool,
    seq_states: BTreeMap<usize, Glm53CpuState>,
    seq_snapshots: BTreeMap<usize, Glm53CpuStateSnapshot>,
    seq_last_hidden: BTreeMap<usize, Vec<f32>>,
    imc: ImcScheduler,
    promoe: ProMoEPrefetcher,
    spec: Glm53SpecGovernor,
    dax: DaxThermalThrottle,
    worker_pool: Option<PinnedWorkerPool>,
    pending_step_metrics: RunnerStepMetrics,
    telemetry: Glm53Telemetry,
    expert_profile_counts: Vec<u64>,
    last_draft_p_hats: Vec<f32>,
}

const _: () = {
    const fn assert_send_static<T: Send + 'static>() {}
    assert_send_static::<Glm53GpuRuntime>();
};

fn decode_dense_spec_f32(
    st: &SafetensorsModel,
    spec: &crate::exl3_loader::DenseTensorSpec,
) -> Result<Vec<f32>, String> {
    let raw = st
        .tensor_bytes(&spec.key)
        .ok_or_else(|| format!("missing safetensors tensor {}", spec.key))?;
    let elems = raw.len() / spec.dtype.elem_bytes().max(1);
    let mut out = vec![0.0f32; elems];
    decode_safetensors_vec_f32(raw, spec.dtype, &mut out)?;
    Ok(out)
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

fn open_exl3_backend(
    source: &Glm53ModelSource,
    zone_a_cap_bytes: usize,
) -> Result<(Glm53Config, Exl3LoadedBackend), String> {
    let (manifest, qheal, model_dir, extra_dirs) = match source {
        Glm53ModelSource::Exlr8 {
            manifest_path,
            model_dir,
            extra_shard_dirs,
        } => {
            let is_st = manifest_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("safetensors"))
                .unwrap_or(false);
            let (m, q) = if is_st {
                let (m, q) = Exlr8Manifest::from_safetensors_manifest(manifest_path)?;
                (m, Some(q))
            } else {
                (Exlr8Manifest::from_file(manifest_path)?, None)
            };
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

    let st = if let Some(ref m) = manifest {
        let shards = m
            .resolve_shard_paths(&model_dir, &extra_dirs)
            .map_err(|e| format!("resolve EXLR8 shard paths: {e}"))?;
        if !shards.is_empty() {
            SafetensorsModel::open_shards(&shards)
                .map_err(|e| format!("open EXLR8 shards: {e}"))?
        } else if let Ok(layout) =
            crate::exl3_loader::Exlr8V4ReleaseLayout::discover(&model_dir, &extra_dirs)
        {
            let mut all_shards = Vec::new();
            if let Some(vf) = layout.vocab_file {
                all_shards.push(vf);
            }
            all_shards.extend(layout.dense_files.into_values());
            all_shards.extend(layout.expert_index_files.into_values());
            all_shards.extend(layout.expert_width_files.into_values());
            SafetensorsModel::open_shards(&all_shards)
                .map_err(|e| format!("open EXLR8 v4 layout shards: {e}"))?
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

    let map = Exl3ModelMap::from_safetensors(&st, &cfg, manifest.as_ref())?;
    let output_norm = decode_dense_spec_f32(&st, &map.output_norm)?;
    let mut layer_norms = Vec::with_capacity(map.layers.len());
    for l in &map.layers {
        let in_ln = decode_dense_spec_f32(&st, &l.input_layernorm)?;
        let post_ln = decode_dense_spec_f32(&st, &l.post_attention_layernorm)?;
        layer_norms.push((in_ln, post_ln));
    }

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

    let mut zone_a_needed = 0usize;
    for l in &map.layers {
        if let Exl3LayerMlpTensors::SparseMoE { experts, .. } = &l.mlp {
            for e in experts {
                if e.tier == Exlr8PlacementTier::ZoneA {
                    if let (
                        Glm53MatrixSpec::Trellis16x16(g),
                        Glm53MatrixSpec::Trellis16x16(u),
                        Glm53MatrixSpec::Trellis16x16(d),
                    ) = (&e.gate_proj, &e.up_proj, &e.down_proj)
                    {
                        zone_a_needed = zone_a_needed
                            .saturating_add(g.trellis_nbytes + u.trellis_nbytes + d.trellis_nbytes)
                            .saturating_add(192);
                    }
                }
            }
        }
    }

    let zone_a_arena = if zone_a_needed > 0 && zone_a_cap_bytes > 0 {
        let alloc_cap = zone_a_needed.min(zone_a_cap_bytes);
        let mut arena = ZoneASwizzledArena::new(alloc_cap)?;
        for l in &map.layers {
            if let Exl3LayerMlpTensors::SparseMoE {
                experts,
                shared_layer_suh,
                ..
            } = &l.mlp
            {
                let layer_suh = match shared_layer_suh {
                    Some(s) => Some(decode_dense_spec_f32(&st, s)?),
                    None => None,
                };
                for e in experts {
                    if e.tier != Exlr8PlacementTier::ZoneA {
                        continue;
                    }
                    let (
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
                    ) = (
                        e.gate_proj.resolve_view(&st)?,
                        e.up_proj.resolve_view(&st)?,
                        e.down_proj.resolve_view(&st)?,
                    )
                    else {
                        continue;
                    };
                    if g_cb != u_cb || g_cb != d_cb {
                        continue;
                    }
                    let need_bytes = g_raw.len() + u_raw.len() + d_raw.len() + 192;
                    if arena.remaining_bytes() < need_bytes {
                        break;
                    }
                    let suh_opt = if layer_suh.is_some() {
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
                        l.layer,
                        e.expert_id,
                        hidden_dim,
                        inter_dim,
                        g_cb,
                        g_raw,
                        g_bits,
                        u_raw,
                        u_bits,
                        d_raw,
                        d_bits,
                        suh_opt,
                        svh_g,
                        svh_u,
                        suh_d,
                        svh_d,
                    );
                }
            }
        }
        Some(arena)
    } else {
        None
    };

    Ok((
        cfg,
        Exl3LoadedBackend {
            st,
            map,
            manifest,
            qheal,
            embedding,
            zone_a_arena,
            output_norm,
            layer_norms,
        },
    ))
}

fn lookup_exl3_embedding_row(
    loaded: &Exl3LoadedBackend,
    cfg: &Glm53Config,
    tok: usize,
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
            let mut s_f32 = vec![0.0f32; groups];
            decode_safetensors_vec_f32(&scales[tok * s_row_b..(tok + 1) * s_row_b], scale_dtype, &mut s_f32)?;
            for g in 0..groups {
                let s = s_f32[g];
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
            crate::exl3_math::decode_mxfp8_row_scalar(row_q, row_e, out)
        }
        Glm53MatrixView::Fp8E4m3Block128 {
            weights,
            scale_inv,
            scale_dtype,
            ..
        } => {
            let s_rows = cfg.vocab_size.div_ceil(128);
            let s_cols = cfg.n_embd.div_ceil(128);
            let mut s_f32 = vec![0.0f32; s_rows * s_cols];
            decode_safetensors_vec_f32(scale_inv, scale_dtype, &mut s_f32)?;
            let row_q = &weights[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
            crate::exl3_math::decode_fp8_e4m3_block128_row_scalar(
                row_q,
                tok,
                cfg.n_embd,
                &s_f32,
                out,
            )
        }
        Glm53MatrixView::Trellis16x16 { .. } => {
            Err("Trellis16x16 token_embd row lookup unsupported".to_string())
        }
    }
}

fn eval_spec_matvec(
    st: &SafetensorsModel,
    spec: &Glm53MatrixSpec,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let view = spec.resolve_view(st)?;
    eval_matrix_view_cpu(&view, x, out)
}

fn eval_exl3_mla_dsa_layer(
    st: &SafetensorsModel,
    cfg: &Glm53Config,
    layer: &crate::exl3_loader::Exl3LayerTensors,
    kv_cache: &mut crate::mla_dsa::MlaLatentKvCache,
    idx_cache: &mut LayerIndexerCache,
    handoff: &mut crate::mla_dsa::IndexerHandoff,
    x: &[f32],
    pos: usize,
    out: &mut [f32],
) -> Result<usize, String> {
    let attn = &layer.attn;
    let mut qr_raw = vec![0.0f32; cfg.q_lora_rank];
    let mut qr = vec![0.0f32; cfg.q_lora_rank];
    eval_spec_matvec(st, &attn.q_a_proj, x, &mut qr_raw)?;
    let q_a_ln = decode_dense_spec_f32(st, &attn.q_a_layernorm)?;
    rmsnorm_f32(&qr_raw, &q_a_ln, cfg.rms_eps, &mut qr);

    let qk_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    let mut q_all = vec![0.0f32; cfg.n_head * qk_head_dim];
    eval_spec_matvec(st, &attn.q_b_proj, &qr, &mut q_all)?;

    let mut kv_raw = vec![0.0f32; cfg.kv_lora_rank + cfg.qk_rope_head_dim];
    eval_spec_matvec(st, &attn.kv_a_proj_with_mqa, x, &mut kv_raw)?;
    let kv_a_ln = decode_dense_spec_f32(st, &attn.kv_a_layernorm)?;
    let mut kv_cmpr = vec![0.0f32; cfg.kv_lora_rank];
    rmsnorm_f32(&kv_raw[..cfg.kv_lora_rank], &kv_a_ln, cfg.rms_eps, &mut kv_cmpr);
    let mut k_pe = kv_raw[cfg.kv_lora_rank..].to_vec();

    let q_pe = if cfg.qk_rope_head_dim > 0 {
        let mut buf = vec![0.0f32; cfg.n_head * cfg.qk_rope_head_dim];
        for h in 0..cfg.n_head {
            let src = &q_all[h * qk_head_dim + cfg.qk_nope_head_dim..(h + 1) * qk_head_dim];
            buf[h * cfg.qk_rope_head_dim..(h + 1) * cfg.qk_rope_head_dim].copy_from_slice(src);
        }
        apply_rope_interleaved_heads_f32(
            &mut buf,
            cfg.n_head,
            cfg.qk_rope_head_dim,
            cfg.qk_rope_head_dim,
            pos,
            cfg.rope_freq_base,
        );
        apply_rope_interleaved_heads_f32(
            &mut k_pe,
            1,
            cfg.qk_rope_head_dim,
            cfg.qk_rope_head_dim,
            pos,
            cfg.rope_freq_base,
        );
        buf
    } else {
        Vec::new()
    };

    kv_cache.push(&kv_cmpr, &k_pe)?;

    let selected: Vec<usize> = match (&attn.indexer, idx_cache) {
        (Some(iw), LayerIndexerCache::Full(fc)) => {
            let mut iq = vec![0.0f32; cfg.indexer_n_head * cfg.indexer_head_dim];
            eval_spec_matvec(st, &iw.attn_q_b, &qr, &mut iq)?;
            apply_rope_interleaved_heads_f32(
                &mut iq,
                cfg.indexer_n_head,
                cfg.indexer_head_dim,
                cfg.qk_rope_head_dim,
                pos,
                cfg.rope_freq_base,
            );
            let mut ik_raw = vec![0.0f32; cfg.indexer_head_dim];
            let mut ik = vec![0.0f32; cfg.indexer_head_dim];
            eval_spec_matvec(st, &iw.attn_k, x, &mut ik_raw)?;
            let kn_w = decode_dense_spec_f32(st, &iw.k_norm_weight)?;
            let kn_b = decode_dense_spec_f32(st, &iw.k_norm_bias)?;
            layernorm_f32(&ik_raw, &kn_w, &kn_b, cfg.ln_eps, &mut ik);
            apply_rope_interleaved_heads_f32(
                &mut ik,
                1,
                cfg.indexer_head_dim,
                cfg.qk_rope_head_dim,
                pos,
                cfg.rope_freq_base,
            );
            fc.push_token(&ik)?;
            let mut wp = vec![0.0f32; cfg.indexer_n_head];
            eval_spec_matvec(st, &iw.proj, x, &mut wp)?;
            let sel = fc.select_positions(&iq, &wp, cfg.indexer_n_head, cfg.indexer_top_k)?;
            handoff.record_full(layer.layer, sel.clone());
            sel
        }
        (None, LayerIndexerCache::None) => handoff.reuse_shared(layer.layer)?.to_vec(),
        _ => (0..kv_cache.seq_len).collect(),
    };

    let kv_b_head_stride = cfg.qk_nope_head_dim + cfg.v_head_dim;
    let mut sel_k_nope: Vec<Vec<f32>> = Vec::with_capacity(selected.len());
    let mut sel_v: Vec<Vec<f32>> = Vec::with_capacity(selected.len());
    match &attn.kv_b_proj {
        Exl3KvBProj::Unified(u_spec) => {
            let mut kv_exp = vec![0.0f32; cfg.n_head * kv_b_head_stride];
            for &t in &selected {
                let entry = kv_cache.entry_at(t);
                eval_spec_matvec(st, u_spec, &entry[..cfg.kv_lora_rank], &mut kv_exp)?;
                let mut kn = vec![0.0f32; cfg.n_head * cfg.qk_nope_head_dim];
                let mut vv = vec![0.0f32; cfg.n_head * cfg.v_head_dim];
                for h in 0..cfg.n_head {
                    let src_base = h * kv_b_head_stride;
                    kn[h * cfg.qk_nope_head_dim..(h + 1) * cfg.qk_nope_head_dim]
                        .copy_from_slice(&kv_exp[src_base..src_base + cfg.qk_nope_head_dim]);
                    vv[h * cfg.v_head_dim..(h + 1) * cfg.v_head_dim].copy_from_slice(
                        &kv_exp[src_base + cfg.qk_nope_head_dim..src_base + kv_b_head_stride],
                    );
                }
                sel_k_nope.push(kn);
                sel_v.push(vv);
            }
        }
        Exl3KvBProj::Split { k_b, v_b } => {
            for &t in &selected {
                let entry = kv_cache.entry_at(t);
                let mut kn = vec![0.0f32; cfg.n_head * cfg.qk_nope_head_dim];
                let mut vv = vec![0.0f32; cfg.n_head * cfg.v_head_dim];
                eval_spec_matvec(st, k_b, &entry[..cfg.kv_lora_rank], &mut kn)?;
                eval_spec_matvec(st, v_b, &entry[..cfg.kv_lora_rank], &mut vv)?;
                sel_k_nope.push(kn);
                sel_v.push(vv);
            }
        }
    }

    let kq_scale = 1.0f64 / (qk_head_dim as f64).sqrt();
    let mut concat_out = vec![0.0f32; cfg.n_head * cfg.v_head_dim];
    let mut scores = vec![0.0f64; selected.len()];
    for h in 0..cfg.n_head {
        let q_nope = &q_all[h * qk_head_dim..h * qk_head_dim + cfg.qk_nope_head_dim];
        let q_pe_h = if cfg.qk_rope_head_dim > 0 {
            &q_pe[h * cfg.qk_rope_head_dim..(h + 1) * cfg.qk_rope_head_dim]
        } else {
            &[]
        };
        let mut max_s = f64::NEG_INFINITY;
        for (si, &t) in selected.iter().enumerate() {
            let kn = &sel_k_nope[si][h * cfg.qk_nope_head_dim..(h + 1) * cfg.qk_nope_head_dim];
            let entry = kv_cache.entry_at(t);
            let mut dot = 0.0f64;
            for r in 0..cfg.qk_nope_head_dim {
                dot += (q_nope[r] as f64) * (kn[r] as f64);
            }
            for r in 0..cfg.qk_rope_head_dim {
                dot += (q_pe_h[r] as f64) * (entry[cfg.kv_lora_rank + r] as f64);
            }
            let sc = dot * kq_scale;
            scores[si] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum_e = 0.0f64;
        for sc in scores.iter_mut() {
            *sc = (*sc - max_s).exp();
            sum_e += *sc;
        }
        let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
        let dst = &mut concat_out[h * cfg.v_head_dim..(h + 1) * cfg.v_head_dim];
        for (si, &w_raw) in scores.iter().enumerate() {
            let wt = (w_raw * inv) as f32;
            let vv = &sel_v[si][h * cfg.v_head_dim..(h + 1) * cfg.v_head_dim];
            for d in 0..cfg.v_head_dim {
                dst[d] += wt * vv[d];
            }
        }
    }

    eval_spec_matvec(st, &attn.o_proj, &concat_out, out)?;
    Ok(selected.len())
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

        let (cfg, backend, zone_a_used, numa_bound) = match &gpu_cfg.source {
            Glm53ModelSource::Gguf { path } => {
                let gm = GgufModel::open(path)
                    .map_err(|e| format!("open GLM-5.3 GGUF {}: {e}", path.display()))?;
                let model = Glm53CpuModel::from_gguf(&gm)?;
                let c = model.cfg.clone();
                (c, Glm53Backend::GgufCpu { model }, 0usize, false)
            }
            Glm53ModelSource::Exlr8 { .. } | Glm53ModelSource::Exl3 { .. } => {
                let (c, loaded) = open_exl3_backend(&gpu_cfg.source, gpu_cfg.zone_a_arena_bytes)?;
                let za_used = loaded
                    .zone_a_arena
                    .as_ref()
                    .map(|a| a.used_bytes())
                    .unwrap_or(0);
                let bound = loaded
                    .zone_a_arena
                    .as_ref()
                    .map(|a| a.numa_node0_bound())
                    .unwrap_or(false);
                (
                    c,
                    Glm53Backend::Exl3Safetensors(Box::new(loaded)),
                    za_used,
                    bound,
                )
            }
        };

        let kv_pool = Glm53KvPool::new(
            &cfg,
            gpu_cfg.runtime.kv_quant,
            gpu_cfg.runtime.max_context,
            gpu_cfg.runtime.max_slots,
        )?;

        let (cuda, prefill, vram_used_bytes) = if use_gpu {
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
            let vram = kernels
                .vram_allocated_bytes()
                .saturating_add(pf.stage_bytes());
            let cap_bytes = gpu_cfg.runtime.vram_cap_mib.saturating_mul(1024 * 1024);
            if vram > cap_bytes {
                return Err(format!(
                    "GLM-5.3 GPU allocation {} MiB exceeds cap {} MiB",
                    vram >> 20,
                    gpu_cfg.runtime.vram_cap_mib
                ));
            }
            (Some(kernels), Some(pf), vram)
        } else {
            (None, None, 0usize)
        };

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
        let optane_snap = read_optane_telemetry();
        let telemetry = Glm53Telemetry {
            active_isa: exl3_cpu_isa_label(),
            gpu_active: cuda.is_some(),
            vram_used_bytes,
            zone_a_used_bytes: zone_a_used,
            zone_b_spill_bytes: 0,
            last_optane_temp_c: optane_snap.max_temp_c,
            dax_mode: dax.decide_now().mode,
            numa_node0_bound: numa_bound,
            ..Glm53Telemetry::default()
        };

        Ok(Self {
            cfg,
            gpu_cfg,
            backend,
            cuda,
            prefill,
            kv_pool,
            seq_states: BTreeMap::new(),
            seq_snapshots: BTreeMap::new(),
            seq_last_hidden: BTreeMap::new(),
            imc,
            promoe,
            spec,
            dax,
            worker_pool,
            pending_step_metrics: RunnerStepMetrics::default(),
            telemetry,
            expert_profile_counts: vec![0u64; profile_len],
            last_draft_p_hats: Vec::new(),
        })
    }

    #[inline]
    pub fn model_config(&self) -> &Glm53Config {
        &self.cfg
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
        self.cuda.as_ref()
    }

    #[inline]
    pub fn prefill_pipeline(&self) -> Option<&Glm53PrefillPipeline> {
        self.prefill.as_ref()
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
            Glm53Backend::GgufCpu { .. } => false,
        }
    }

    #[inline]
    pub fn manifest(&self) -> Option<&Exlr8Manifest> {
        match &self.backend {
            Glm53Backend::Exl3Safetensors(b) => b.manifest.as_ref(),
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
        let st = Glm53CpuState::new(&self.cfg)?;
        self.seq_states.insert(seq.swa_ring_id, st);
        self.seq_snapshots.remove(&seq.swa_ring_id);
        self.seq_last_hidden.remove(&seq.swa_ring_id);
        self.spec.begin_sequence();
        for &t in prompt_tokens {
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
        self.seq_last_hidden.remove(&id);
        self.kv_pool.free_seq(seq);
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
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        if !matches!(self.spec.phase(), SpecVerifyPhase::Idle) {
            let _ = self.spec.abort_verify();
        }
        let suffix_plan = self.spec.draft_suffix(
            history,
            anchor_tok,
            sampling.temperature,
            sampling.top_k,
        );

        let mut mtp_tokens = Vec::new();
        let mut mtp_confs = Vec::new();
        if self.gpu_cfg.spec.enable_mtp && self.gpu_cfg.spec.max_mtp_k > 0 {
            if let Glm53Backend::GgufCpu { ref model } = self.backend {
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
                                    let draft_ms = t0.elapsed().as_secs_f32() * 1000.0;
                                    self.spec.observe_draft_ms(draft_ms);
                                    let (best_id, conf) = top1_with_prob(&mtp_logits);
                                    mtp_tokens.push(best_id as i32);
                                    mtp_confs.push(conf);
                                }
                                let _ = st.rollback(&snap);
                            }
                        }
                    }
                }
            }
        }

        let dax_dec = self.dax.decide_now();
        let est_cold = [0usize; 8];
        let mut decision =
            self.spec
                .plan_draft(&suffix_plan, &mtp_tokens, &mtp_confs, &est_cold, dax_dec);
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
        self.spec.begin_verify(
            anchor_pos,
            decision.draft_tokens.len(),
            decision.source,
        )?;
        self.last_draft_p_hats = decision.draft_confs.clone();
        self.telemetry.spec_proposals = self.spec.proposals();
        self.telemetry.spec_drafted = self.spec.drafted_tokens();

        let mut out = Vec::with_capacity(decision.draft_tokens.len());
        for &tok in &decision.draft_tokens {
            out.push(DraftCandidate {
                token_id: tok,
                q_dist: vec![(tok, 1.0)],
            });
        }
        Ok(out)
    }

    pub fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        rollback_from: usize,
    ) -> Result<(), String> {
        let target_len = new_len.min(rollback_from.max(new_len));
        if seq.seq_len > target_len {
            self.kv_pool.rollback_reserved_positions(seq, target_len);
        }
        if let Some(st) = self.seq_states.get_mut(&seq.swa_ring_id) {
            if accepted_row == 0 {
                if let Some(snap) = self.seq_snapshots.get(&seq.swa_ring_id).cloned() {
                    st.rollback(&snap)?;
                }
            } else if st.seq_len > target_len {
                let snap = Glm53CpuStateSnapshot {
                    seq_len: target_len,
                    mtp_seq_len: target_len.min(st.mtp_seq_len),
                    kda: None,
                };
                st.rollback(&snap)?;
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
            return Err(format!(
                "Glm53GpuRuntime::step_batch len mismatch tokens={} positions={} seqs={}",
                tokens.len(),
                positions.len(),
                seq_states.len()
            ));
        }

        let is_prefill = tokens.len() > 1 && logit_rows.len() <= 1;
        let t_step = Instant::now();
        let mut step_optane_bytes = 0u64;
        let mut step_vram_hits = 0u64;
        let mut step_cpu_misses = 0u64;
        let mut all_logits: Vec<Option<Vec<f32>>> = vec![None; tokens.len()];

        for idx in 0..tokens.len() {
            let tok_i32 = tokens[idx];
            let pos_i32 = positions[idx];
            let tok = usize::try_from(tok_i32)
                .map_err(|_| format!("negative token id {tok_i32} in step_batch"))?;
            let pos = usize::try_from(pos_i32)
                .map_err(|_| format!("negative position {pos_i32} in step_batch"))?;
            if tok >= self.cfg.vocab_size {
                return Err(format!(
                    "token {tok} >= vocab_size {}",
                    self.cfg.vocab_size
                ));
            }
            let seq_id = seq_states[idx].swa_ring_id;
            if !self.seq_states.contains_key(&seq_id) {
                self.seq_states
                    .insert(seq_id, Glm53CpuState::new(&self.cfg)?);
            }
            let need_logits = logit_rows.contains(&idx);
            let (logits, h_normed, row_vram_hits, row_cpu_misses, row_optane_bytes) =
                self.forward_single_token(seq_id, tok, pos)?;
            step_vram_hits = step_vram_hits.saturating_add(row_vram_hits);
            step_cpu_misses = step_cpu_misses.saturating_add(row_cpu_misses);
            step_optane_bytes = step_optane_bytes.saturating_add(row_optane_bytes);
            self.seq_last_hidden.insert(seq_id, h_normed);
            self.spec.push_context_token(tok_i32);
            if need_logits {
                all_logits[idx] = Some(logits);
            }
        }

        let elapsed_us = t_step.elapsed().as_micros() as u64;
        let elapsed_ms = (elapsed_us as f32 / 1000.0).max(0.05);
        if tokens.len() == 1 {
            self.spec.observe_t1_ms(elapsed_ms);
        }
        let elapsed_ms_u32 = ((elapsed_us / 1000).max(1)).min(u32::MAX as u64) as u32;
        let optane_snap = read_optane_telemetry();
        let dax_dec = self.dax.observe_epoch(
            step_optane_bytes,
            elapsed_ms_u32,
            optane_snap.max_temp_c,
            optane_snap.media_all_ok,
        );
        self.telemetry.last_optane_temp_c = optane_snap.max_temp_c;
        self.telemetry.last_optane_read_mb_s = self.dax.window_read_mb_per_s();
        self.telemetry.dax_mode = dax_dec.mode;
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
        self.telemetry.imc_concurrent_dispatches = self.imc.concurrent_dispatches();
        self.telemetry.imc_burst_dispatches = self.imc.burst_dispatches();
        self.telemetry.promoe_hits = self.promoe.hits();
        self.telemetry.promoe_preempts = self.promoe.preempted();

        self.pending_step_metrics = RunnerStepMetrics {
            vram_hits: step_vram_hits,
            cpu_misses: step_cpu_misses,
            engram_us: 0,
            attn_router_us: elapsed_us / 4,
            cpu_moe_us: if self.cuda.is_some() {
                elapsed_us / 2
            } else {
                elapsed_us.saturating_sub(elapsed_us / 4)
            },
            gpu_moe_us: if self.cuda.is_some() {
                elapsed_us / 4
            } else {
                0
            },
            up_post_us: 0,
            head_us: 0,
            vcache_slots: 0,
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

    fn forward_single_token(
        &mut self,
        seq_id: usize,
        tok: usize,
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, u64, u64, u64), String> {
        let mut st = self
            .seq_states
            .remove(&seq_id)
            .ok_or_else(|| format!("missing sequence state for seq_id={seq_id}"))?;
        let res = match &self.backend {
            Glm53Backend::GgufCpu { model } => {
                let (logits, h_normed, tel) = model.forward_token(tok, pos, &mut st, None)?;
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
                    logits,
                    h_normed,
                    vram_hits,
                    zone_a_hits.saturating_add(optane_hits),
                    optane_bytes,
                ))
            }
            Glm53Backend::Exl3Safetensors(_) => self.forward_exl3_token(tok, pos, &mut st),
        };
        self.seq_states.insert(seq_id, st);
        res
    }

    fn forward_exl3_token(
        &mut self,
        tok: usize,
        pos: usize,
        st: &mut Glm53CpuState,
    ) -> Result<(Vec<f32>, Vec<f32>, u64, u64, u64), String> {
        let Glm53Backend::Exl3Safetensors(ref loaded) = self.backend else {
            return Err("forward_exl3_token called on non-EXL3 backend".to_string());
        };
        let n_embd = self.cfg.n_embd;
        let mut x = vec![0.0f32; n_embd];
        lookup_exl3_embedding_row(loaded, &self.cfg, tok, &mut x)?;
        let mut x_norm = vec![0.0f32; n_embd];
        let mut attn_out = vec![0.0f32; n_embd];
        let mut mlp_out = vec![0.0f32; n_embd];

        let mut vram_hits = 0u64;
        let mut cpu_misses = 0u64;
        let mut optane_bytes = 0u64;
        let dax_dec = self.dax.decide_now();

        for (il, layer) in loaded.map.layers.iter().enumerate() {
            let _ = self.promoe.begin_layer(il, dax_dec);
            let (ref in_ln, ref post_ln) = loaded.layer_norms[il];
            rmsnorm_f32(&x, in_ln, self.cfg.rms_eps, &mut x_norm);
            attn_out.fill(0.0);
            if let Some(ref mut kv_cache) = st.mla_kv[il] {
                let _ = eval_exl3_mla_dsa_layer(
                    &loaded.st,
                    &self.cfg,
                    layer,
                    kv_cache,
                    &mut st.idx_cache[il],
                    &mut st.handoff,
                    &x_norm,
                    pos,
                    &mut attn_out,
                )?;
            }
            for i in 0..n_embd {
                x[i] += attn_out[i];
            }

            rmsnorm_f32(&x, post_ln, self.cfg.rms_eps, &mut x_norm);
            mlp_out.fill(0.0);
            match &layer.mlp {
                Exl3LayerMlpTensors::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    let inter = gate_proj.out_features();
                    let mut g = vec![0.0f32; inter];
                    let mut u = vec![0.0f32; inter];
                    eval_spec_matvec(&loaded.st, gate_proj, &x_norm, &mut g)?;
                    eval_spec_matvec(&loaded.st, up_proj, &x_norm, &mut u)?;
                    for i in 0..inter {
                        g[i] = silu_f32(g[i]) * u[i];
                    }
                    eval_spec_matvec(&loaded.st, down_proj, &g, &mut mlp_out)?;
                }
                Exl3LayerMlpTensors::SparseMoE {
                    router,
                    router_bias,
                    shared_gate,
                    shared_up,
                    shared_down,
                    shared_layer_suh,
                    lowrank_a,
                    lowrank_b,
                    experts,
                } => {
                    let s_inter = shared_gate.out_features();
                    let mut sg = vec![0.0f32; s_inter];
                    let mut su = vec![0.0f32; s_inter];
                    eval_spec_matvec(&loaded.st, shared_gate, &x_norm, &mut sg)?;
                    eval_spec_matvec(&loaded.st, shared_up, &x_norm, &mut su)?;
                    for i in 0..s_inter {
                        sg[i] = silu_f32(sg[i]) * su[i];
                    }
                    eval_spec_matvec(&loaded.st, shared_down, &sg, &mut mlp_out)?;

                    let mut r_logits = vec![0.0f32; self.cfg.n_expert];
                    eval_spec_matvec(&loaded.st, router, &x_norm, &mut r_logits)?;
                    let bias_vec = match router_bias {
                        Some(b) => Some(decode_dense_spec_f32(&loaded.st, b)?),
                        None => None,
                    };
                    let topk = route_sigmoid_bias(
                        &r_logits,
                        bias_vec.as_deref(),
                        self.cfg.n_expert_used,
                        self.cfg.norm_topk_prob,
                        self.cfg.routed_scaling_factor,
                    )?;

                    let mut pend_ddr = 0u16;
                    let mut pend_pool = 0u16;
                    let mut pend_pmem0 = 0u16;
                    for &(eid, _) in &topk {
                        if let Some(exp) = experts.get(eid) {
                            match exp.tier {
                                Exlr8PlacementTier::Vram => {}
                                Exlr8PlacementTier::ZoneA => pend_ddr = pend_ddr.saturating_add(1),
                                Exlr8PlacementTier::OptanePool => {
                                    pend_pool = pend_pool.saturating_add(1)
                                }
                                Exlr8PlacementTier::OptanePmem0 => {
                                    pend_pmem0 = pend_pmem0.saturating_add(1)
                                }
                            }
                        }
                    }
                    let _ = self.imc.plan(pend_ddr, pend_pool, pend_pmem0, dax_dec);

                    let shared_xrot = match shared_layer_suh {
                        Some(s_spec) => {
                            let suh = decode_dense_spec_f32(&loaded.st, s_spec)?;
                            let mut xr = vec![0.0f32; n_embd];
                            apply_suh_fwht128(&x_norm, &suh, &mut xr)?;
                            Some(xr)
                        }
                        None => None,
                    };

                    let mut e_out = vec![0.0f32; n_embd];
                    for &(eid, weight) in &topk {
                        let p_idx = il * self.cfg.n_expert + eid;
                        if let Some(slot) = self.expert_profile_counts.get_mut(p_idx) {
                            *slot = slot.saturating_add(1);
                        }
                        let _ = self.promoe.consume_ready(il, eid);
                        e_out.fill(0.0);
                        if let Some(ref arena) = loaded.zone_a_arena {
                            if let Some(zv) = arena.get_expert(il, eid) {
                                let mut mid = vec![0.0f32; zv.inter_dim];
                                if let Some(ref xr) = shared_xrot {
                                    exl3_fused_gate_up_silu_from_xrot_swizzled(
                                        zv.gate_swizzled,
                                        zv.up_swizzled,
                                        zv.svh_gate,
                                        zv.svh_up,
                                        zv.hidden_dim,
                                        zv.inter_dim,
                                        zv.gate_bits,
                                        zv.up_bits,
                                        zv.codebook,
                                        xr,
                                        &mut mid,
                                    )?;
                                } else if let Some(suh) = zv.suh {
                                    exl3_fused_gate_up_silu_swizzled(
                                        zv.gate_swizzled,
                                        zv.up_swizzled,
                                        suh,
                                        zv.svh_gate,
                                        zv.svh_up,
                                        zv.hidden_dim,
                                        zv.inter_dim,
                                        zv.gate_bits,
                                        zv.up_bits,
                                        zv.codebook,
                                        &x_norm,
                                        &mut mid,
                                    )?;
                                } else {
                                    return Err(format!(
                                        "Zone-A expert layer={il} eid={eid} missing suh"
                                    ));
                                }
                                exl3_linear_forward_swizzled(
                                    zv.down_swizzled,
                                    zv.suh_down,
                                    zv.svh_down,
                                    zv.inter_dim,
                                    zv.hidden_dim,
                                    zv.down_bits,
                                    zv.codebook,
                                    &mid,
                                    &mut e_out,
                                )?;
                                self.telemetry.zone_a_hits =
                                    self.telemetry.zone_a_hits.saturating_add(1);
                                cpu_misses = cpu_misses.saturating_add(1);
                                for i in 0..n_embd {
                                    mlp_out[i] += weight * e_out[i];
                                }
                                continue;
                            }
                        }

                        let exp = experts.get(eid).ok_or_else(|| {
                            format!("missing expert spec layer={il} eid={eid}")
                        })?;
                        let inter = exp.gate_proj.out_features();
                        let mut eg = vec![0.0f32; inter];
                        let mut eu = vec![0.0f32; inter];
                        eval_spec_matvec(&loaded.st, &exp.gate_proj, &x_norm, &mut eg)?;
                        eval_spec_matvec(&loaded.st, &exp.up_proj, &x_norm, &mut eu)?;
                        for i in 0..inter {
                            eg[i] = silu_f32(eg[i]) * eu[i];
                        }
                        eval_spec_matvec(&loaded.st, &exp.down_proj, &eg, &mut e_out)?;
                        let exp_bytes = (exp.gate_proj.total_bytes()
                            + exp.up_proj.total_bytes()
                            + exp.down_proj.total_bytes()) as u64;
                        match exp.tier {
                            Exlr8PlacementTier::Vram => {
                                self.telemetry.vram_hits =
                                    self.telemetry.vram_hits.saturating_add(1);
                                vram_hits = vram_hits.saturating_add(1);
                            }
                            Exlr8PlacementTier::ZoneA => {
                                self.telemetry.zone_a_hits =
                                    self.telemetry.zone_a_hits.saturating_add(1);
                                cpu_misses = cpu_misses.saturating_add(1);
                            }
                            Exlr8PlacementTier::OptanePool => {
                                self.telemetry.optane_pool_hits =
                                    self.telemetry.optane_pool_hits.saturating_add(1);
                                self.telemetry.optane_bytes_read =
                                    self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                cpu_misses = cpu_misses.saturating_add(1);
                                optane_bytes = optane_bytes.saturating_add(exp_bytes);
                            }
                            Exlr8PlacementTier::OptanePmem0 => {
                                self.telemetry.optane_pmem0_hits =
                                    self.telemetry.optane_pmem0_hits.saturating_add(1);
                                self.telemetry.optane_bytes_read =
                                    self.telemetry.optane_bytes_read.saturating_add(exp_bytes);
                                cpu_misses = cpu_misses.saturating_add(1);
                                optane_bytes = optane_bytes.saturating_add(exp_bytes);
                            }
                        }
                        for i in 0..n_embd {
                            mlp_out[i] += weight * e_out[i];
                        }
                    }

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
                            apply_lowrank_residual_bf16(
                                &x_norm,
                                a_bytes,
                                b_bytes,
                                n_embd,
                                rank,
                                &mut mlp_out,
                            )?;
                        }
                    }
                }
            }
            for i in 0..n_embd {
                x[i] += mlp_out[i];
            }
        }

        let mut h_normed = vec![0.0f32; n_embd];
        rmsnorm_f32(&x, &loaded.output_norm, self.cfg.rms_eps, &mut h_normed);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        eval_spec_matvec(&loaded.st, &loaded.map.output, &h_normed, &mut logits)?;
        st.seq_len = pos + 1;
        Ok((logits, h_normed, vram_hits, cpu_misses, optane_bytes))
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
