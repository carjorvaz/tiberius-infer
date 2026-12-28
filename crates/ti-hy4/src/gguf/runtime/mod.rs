mod dfly21_exec;
mod forward;
mod init;
mod ops;
mod shared_ptx;
mod vcache;

use std::path::PathBuf;
use std::sync::Arc;

use ti_cpu::gguf_kquant::{KQuantMoeScratch, ZoneAKQuantArena, ZoneASlot};
use ti_cpu::PinnedWorkerPool;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaGraphExec, CudaPinnedBuffer, CudaStream,
    DeviceOrthoProjLayer, HostMappedMmap, LruGraphCache,
};
use ti_engram::GgufEngramReader;
use ti_format::gguf::{GgmlType, GgufModel};
use ti_format::ortho_proj::OrthoProjMode;
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{DraftCandidate, LogitRow, SamplingParams, SuffixDrafter};

use crate::attn::AttnPrecision;
use crate::dfly2::{DflyAdaptiveController, DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX};
use crate::gguf::config::{
    DFly21QuantMode, Hy4GgufConfig, Hy4GgufDecodeGraphKey, Hy4GgufRuntimeConfig, Hy4GgufTensorMap,
};
use crate::gguf::dfly21::DFly21Config;
use crate::gguf::engram_cache::{EngramCacheStats, EngramNode1Cache};
use crate::gguf::ptx::{Hy4gMoeFmt, Hy4gMoeGroupDesc};
use crate::gpu_runtime::{BatchTokenStep, Hy4PhaseTelemetry, ATTN_SUBCHUNK, DEFAULT_PREFILL_CHUNK};
use crate::profile::{save_expert_profile, StepProfile};

pub use self::vcache::{
    drafter_fits, GgufVramExpertLoc, Hy4GgufVcache, Hy4gPromotePlan,
    HY4G_MIN_HOT_EXPERTS_PER_LAYER_FOR_DRAFTER, HY4G_VRAM_RESERVE_BYTES,
    HY4G_VRAM_SAFE_PEAK_BYTES, HY4G_VRAM_WATCHDOG_CAP_BYTES,
};

pub const HY4G_MAX_BATCH: usize = ATTN_SUBCHUNK;
pub const HY4G_MAX_PREFILL_CHUNK: usize = 2048;
pub const HY4G_MAX_MOE_GROUPS: usize = 1024;
pub const HY4G_SPLIT_KV_MAX: usize = 8;
pub const HY4G_CUBLAS_MIN_M: usize = 64;

#[derive(Clone, Debug)]
pub struct Hy4GgufRuntimeOptions {
    pub threads: usize,
    pub vram_cap_mib: usize,
    pub zone_a_cap_mib: usize,
    pub vram_experts_mib: usize,
    pub vcache_frac: f32,
    pub vcache_decay: f32,
    pub vcache_hysteresis: f32,
    pub vcache_max_swaps: usize,
    pub max_kv_tokens: usize,
    pub kv_dtype: KvDtype,
    pub max_swa_slots: usize,
    pub dsa_kv_host: bool,
    pub use_cuda_graphs: bool,
    pub prefill_chunk: usize,
    pub draft_mode: DraftMode,
    pub dfly21_path: Option<PathBuf>,
    pub dfly21_quant: DFly21QuantMode,
    pub dfly_max_k: usize,
    pub dfly_conf_threshold: f32,
    pub expert_profile_path: Option<PathBuf>,
    pub record_profile_path: Option<PathBuf>,
    pub decensor_basis_path: Option<PathBuf>,
    pub decensor_strength: f32,
    pub router_steer_path: Option<PathBuf>,
    pub router_steer_strength: f32,
    pub hist1024_sampling: bool,
    pub hugetlb_1g: bool,
    pub deterministic: bool,
    pub strict_node0: bool,
    pub prec: AttnPrecision,
    pub engram_node1_cache_mb: usize,
    pub gpu_greedy_argmax: bool,
}

impl Default for Hy4GgufRuntimeOptions {
    fn default() -> Self {
        let env_cfg = Hy4GgufRuntimeConfig::from_env().unwrap_or_default();
        Self {
            threads: env_cfg.threads,
            vram_cap_mib: env_cfg.vram_cap_mib,
            zone_a_cap_mib: env_cfg.zone_a_cap_mib,
            vram_experts_mib: 0,
            vcache_frac: 0.25,
            vcache_decay: 0.992,
            vcache_hysteresis: 1.15,
            vcache_max_swaps: 0,
            max_kv_tokens: 32768,
            kv_dtype: KvDtype::Q8,
            max_swa_slots: 8,
            dsa_kv_host: false,
            use_cuda_graphs: true,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            draft_mode: DraftMode::Off,
            dfly21_path: None,
            dfly21_quant: env_cfg.dfly21_quant,
            dfly_max_k: DFLY_DEFAULT_MAX_K,
            dfly_conf_threshold: 0.30,
            expert_profile_path: None,
            record_profile_path: None,
            decensor_basis_path: None,
            decensor_strength: 0.0,
            router_steer_path: None,
            router_steer_strength: 0.0,
            hist1024_sampling: env_cfg.hist1024_sampling,
            hugetlb_1g: env_cfg.hugetlb_1g,
            deterministic: env_cfg.deterministic,
            strict_node0: env_cfg.strict_node0,
            prec: AttnPrecision {
                kv_q8: true,
                fp16_act: false,
            },
            engram_node1_cache_mb: env_cfg.engram_node1_cache_mb,
            gpu_greedy_argmax: env_cfg.gpu_greedy_argmax,
        }
    }
}

pub(super) struct Hy4GgufDecodeGraphSet {
    pub(super) attn_or_dense: Vec<Option<CudaGraphExec>>,
    pub(super) moe_part_a: Vec<Option<CudaGraphExec>>,
    pub(super) moe_part_b: Vec<Option<CudaGraphExec>>,
    pub(super) moe_part_c: Vec<Option<CudaGraphExec>>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GgufDevTensor {
    pub(super) ptr: CUdeviceptr,
    pub(super) ty: GgmlType,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) is_q8_soa: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct HcTripleDev {
    pub(super) fn_ptr: CUdeviceptr,
    pub(super) scale_ptr: CUdeviceptr,
    pub(super) base_ptr: CUdeviceptr,
    pub(super) norm_ptr: CUdeviceptr,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct IdxLayerDev {
    pub(super) attn_k: GgufDevTensor,
    pub(super) k_norm_ptr: CUdeviceptr,
    pub(super) comp_value_f32_ptr: CUdeviceptr,
    pub(super) comp_gate_f32_ptr: CUdeviceptr,
    pub(super) comp_ape_f32_ptr: CUdeviceptr,
    pub(super) comp_norm_f32_ptr: CUdeviceptr,
    pub(super) attn_q_b: GgufDevTensor,
    pub(super) proj: GgufDevTensor,
    pub(super) kpool_ptr: CUdeviceptr,
    pub(super) ivg_tail_ptr: CUdeviceptr,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct EngramLayerDev {
    pub(super) mod_idx: usize,
    pub(super) kv: GgufDevTensor,
    pub(super) kv_b_ptr: CUdeviceptr,
    pub(super) gate_ptr: CUdeviceptr,
    pub(super) lookup_norm_ptr: CUdeviceptr,
    pub(super) hc_scale_ptr: CUdeviceptr,
    pub(super) pre_gamma_ptr: CUdeviceptr,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LayerDevHandles {
    pub(super) is_swa: bool,
    pub(super) nh: usize,
    pub(super) theta: f32,
    pub(super) kv_cache_ptr: CUdeviceptr,
    pub(super) idx: Option<IdxLayerDev>,
    pub(super) engram: Option<EngramLayerDev>,
    pub(super) attn_hc: HcTripleDev,
    pub(super) q_a: GgufDevTensor,
    pub(super) q_a_norm_ptr: CUdeviceptr,
    pub(super) q_b: GgufDevTensor,
    pub(super) kv_a: GgufDevTensor,
    pub(super) kv_a_norm_ptr: CUdeviceptr,
    pub(super) k_b: GgufDevTensor,
    pub(super) v_b: GgufDevTensor,
    pub(super) linear_gate: GgufDevTensor,
    pub(super) sinks_ptr: CUdeviceptr,
    pub(super) o_proj: GgufDevTensor,
    pub(super) post_attn_norm_ptr: CUdeviceptr,
    pub(super) mlp_hc: HcTripleDev,
    pub(super) post_ffw_norm_ptr: CUdeviceptr,
    pub(super) dense_gate: Option<GgufDevTensor>,
    pub(super) dense_up: Option<GgufDevTensor>,
    pub(super) dense_down: Option<GgufDevTensor>,
    pub(super) router_gate: Option<GgufDevTensor>,
    pub(super) router_bias_ptr: CUdeviceptr,
    pub(super) routed_down: Option<GgufDevTensor>,
    pub(super) routed_up: Option<GgufDevTensor>,
    pub(super) sh_gate: Option<GgufDevTensor>,
    pub(super) sh_up: Option<GgufDevTensor>,
    pub(super) sh_down: Option<GgufDevTensor>,
    pub(super) moe_layer_idx: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct HeadDevHandles {
    pub(super) hc_head: HcTripleDev,
    pub(super) lm_head: GgufDevTensor,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ZoneAExpertLoc {
    pub(super) gate_slot: ZoneASlot,
    pub(super) up_slot: ZoneASlot,
    pub(super) down_slot: ZoneASlot,
    pub(super) gate_ty: GgmlType,
    pub(super) up_ty: GgmlType,
    pub(super) down_ty: GgmlType,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RawExpertHostRef {
    pub(super) gate_off: usize,
    pub(super) gate_len: usize,
    pub(super) gate_ty: GgmlType,
    pub(super) up_off: usize,
    pub(super) up_len: usize,
    pub(super) up_ty: GgmlType,
    pub(super) down_off: usize,
    pub(super) down_len: usize,
    pub(super) down_ty: GgmlType,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Dfly21LayerDev {
    pub(super) input_norm_ptr: CUdeviceptr,
    pub(super) post_attn_norm_ptr: CUdeviceptr,
    pub(super) post_proj_norm_ptr: CUdeviceptr,
    pub(super) q_a: GgufDevTensor,
    pub(super) q_a_norm_ptr: CUdeviceptr,
    pub(super) q_b: GgufDevTensor,
    pub(super) kv_a: GgufDevTensor,
    pub(super) kv_a_norm_ptr: CUdeviceptr,
    pub(super) k_b: GgufDevTensor,
    pub(super) v_b: GgufDevTensor,
    pub(super) linear_gate: GgufDevTensor,
    pub(super) sinks_ptr: CUdeviceptr,
    pub(super) o_proj: GgufDevTensor,
    pub(super) mlp_gate: GgufDevTensor,
    pub(super) mlp_up: GgufDevTensor,
    pub(super) mlp_down: GgufDevTensor,
    pub(super) target_kv_ptr: CUdeviceptr,
}

pub(super) struct Dfly21DevState {
    pub(super) cfg: DFly21Config,
    pub(super) _d_weights: CudaBuffer,
    pub(super) weight_bytes: usize,
    pub(super) mtp_eh_proj: GgufDevTensor,
    pub(super) mtp_enorm_ptr: CUdeviceptr,
    pub(super) mtp_hnorm_ptr: CUdeviceptr,
    pub(super) mtp_gate_ptr: CUdeviceptr,
    pub(super) mtp_gate1_ptr: CUdeviceptr,
    pub(super) mtp_gate2_ptr: CUdeviceptr,
    pub(super) layers: Vec<Dfly21LayerDev>,
    pub(super) final_norm_ptr: CUdeviceptr,
    pub(super) lc_embed_norm_ptr: CUdeviceptr,
    pub(super) lc_hidden_norm_ptr: CUdeviceptr,
    pub(super) lc_gate: GgufDevTensor,
    pub(super) lc_up: GgufDevTensor,
    pub(super) lc_down: GgufDevTensor,
    pub(super) lc_out: GgufDevTensor,
    pub(super) lc_slot_scale_host: Vec<f32>,
    pub(super) conf_proj_w_ptr: CUdeviceptr,
    pub(super) conf_proj_b: f32,
    pub(super) d_h: CudaBuffer,
    pub(super) d_cur: CudaBuffer,
    pub(super) d_q8_act: CudaBuffer,
    pub(super) d_q_a: CudaBuffer,
    pub(super) d_qr: CudaBuffer,
    pub(super) d_q_b: CudaBuffer,
    pub(super) d_kv_a: CudaBuffer,
    pub(super) d_draft_kv: CudaBuffer,
    pub(super) d_qa: CudaBuffer,
    pub(super) d_ctx: CudaBuffer,
    pub(super) d_gate: CudaBuffer,
    pub(super) d_o_out: CudaBuffer,
    pub(super) d_mlp_g: CudaBuffer,
    pub(super) d_mlp_u: CudaBuffer,
    pub(super) d_h_final: CudaBuffer,
    pub(super) d_target_h: CudaBuffer,
    pub(super) d_target_h_step: CudaBuffer,
    pub(super) d_base_logits: CudaBuffer,
    pub(super) d_lc_cat: CudaBuffer,
    pub(super) d_lc_g: CudaBuffer,
    pub(super) d_lc_u: CudaBuffer,
    pub(super) d_lc_low: CudaBuffer,
    pub(super) d_lc_conf: CudaBuffer,
    pub(super) d_draft_argmax: CudaBuffer,
    pub(super) d_anchor_pos: CudaBuffer,
    pub(super) d_draft_pos: CudaBuffer,
    pub(super) d_draft_phys: CudaBuffer,
    pub(super) d_part_acc: CudaBuffer,
    pub(super) d_part_m: CudaBuffer,
    pub(super) d_part_l: CudaBuffer,
    pub(super) h_conf_id: CudaPinnedBuffer,
    pub(super) has_hidden: Vec<bool>,
    pub(super) body_graphs: LruGraphCache<usize, CudaGraphExec>,
}

pub struct Hy4GgufRuntime {
    pub(super) cfg: Hy4GgufConfig,
    pub(super) tensors: Hy4GgufTensorMap,
    pub(super) gguf: GgufModel,
    pub(super) engram: Option<GgufEngramReader>,
    pub(super) engram_cache: Option<EngramNode1Cache>,
    pub(super) pool: PinnedWorkerPool,
    pub(super) kv_pool: PagedKvPool,
    pub(super) prec: AttnPrecision,
    pub(super) use_cuda_graphs: bool,
    pub(super) gpu_greedy_argmax: bool,
    pub(super) max_chunk: usize,
    pub(super) max_kv_tokens: usize,
    pub(super) hist1024_sampling: bool,
    pub(super) deterministic: bool,
    pub(super) total_vram_bytes: usize,
    pub(super) zone_a_used_bytes: usize,

    pub(super) cublas: Option<CublasHandle>,
    pub(super) stream: CudaStream,
    pub(super) stream_d2h: CudaStream,
    pub(super) stream_vprom: CudaStream,
    pub(super) ev_router_ready: CudaEvent,
    pub(super) ev_d2h_done: CudaEvent,
    pub(super) ev_zcpu_ready: CudaEvent,
    pub(super) ev_pcie_ready: [CudaEvent; 2],
    pub(super) ev_pcie_done: [CudaEvent; 2],
    pub(super) pcie_buf_in_use: [bool; 2],
    kernels: shared_ptx::SharedHy4Kernels,

    pub(super) _d_trunk: CudaBuffer,
    pub(super) layers: Vec<LayerDevHandles>,
    pub(super) head: HeadDevHandles,

    pub(super) _d_dsa_kv: Option<CudaBuffer>,
    pub(super) _d_dsa_kv_host: Option<HostMappedMmap>,
    pub(super) d_swa_kv: CudaBuffer,
    pub(super) swa_ring_cap: usize,
    pub(super) swa_layer_stride: usize,
    pub(super) swa_slot_bytes: usize,
    pub(super) d_swa_backup: CudaBuffer,
    pub(super) d_swa_backup_slots: CudaBuffer,
    pub(super) swa_snap_active: bool,
    pub(super) swa_snap_n_slots: usize,

    pub(super) gpu_indexer_enabled: bool,
    pub(super) idx_kpool_q8: bool,
    pub(super) idx_max_g: usize,
    pub(super) _d_idx_kpool: CudaBuffer,
    pub(super) _d_idx_ivg_tail: CudaBuffer,
    pub(super) d_idx_iq: CudaBuffer,
    pub(super) d_idx_iq_f16: CudaBuffer,
    pub(super) d_idx_hw: CudaBuffer,
    pub(super) d_idx_ik: CudaBuffer,
    pub(super) d_idx_scores: CudaBuffer,
    pub(super) d_idx_top_g: CudaBuffer,
    pub(super) d_dfly_top_g: CudaBuffer,
    pub(super) d_dfly_top_g_step: CudaBuffer,
    pub(super) d_dfly_top_g_pos: CudaBuffer,
    pub(super) dfly_top_g_pos: Vec<i32>,
    pub(super) dfly_top_g_stride: usize,
    pub(super) last_step_had_dfly_top_g: bool,

    pub(super) d_vram_experts: Option<CudaBuffer>,
    pub(super) vcache: Hy4GgufVcache,
    pub(super) zone_a_arena: Option<ZoneAKQuantArena>,
    pub(super) zone_a_experts: Vec<Option<ZoneAExpertLoc>>,
    pub(super) raw_experts: Vec<Option<RawExpertHostRef>>,
    pub(super) d_vprom_stage: Option<CudaBuffer>,
    pub(super) h_vprom_stage: Option<CudaPinnedBuffer>,
    pub(super) d_pcie_stage: [Option<CudaBuffer>; 2],
    pub(super) h_pcie_stage: [Option<CudaPinnedBuffer>; 2],
    pub(super) cpu_moe_scratch: KQuantMoeScratch,

    pub(super) embed_ty: GgmlType,
    pub(super) embed_row_bytes: usize,
    pub(super) embed_host_owned: Option<Vec<u8>>,
    pub(super) d_embed_stage: CudaBuffer,
    pub(super) h_embed_stage: CudaPinnedBuffer,

    pub(super) max_w_f16_elems: usize,
    pub(super) d_w_f16: CudaBuffer,
    pub(super) d_x_f16: CudaBuffer,
    pub(super) d_q8_act: CudaBuffer,

    pub(super) d_ids: CudaBuffer,
    pub(super) d_pos: CudaBuffer,
    pub(super) d_phys_dsa: CudaBuffer,
    pub(super) d_phys_swa: CudaBuffer,
    pub(super) d_block_tables: CudaBuffer,
    pub(super) d_swa_rings: CudaBuffer,
    pub(super) d_seq_lens: CudaBuffer,
    pub(super) bt_cap_rows: usize,
    pub(super) bt_shadow: Vec<Vec<u32>>,

    pub(super) d_x: CudaBuffer,
    pub(super) d_x_logits: CudaBuffer,
    pub(super) d_cur: CudaBuffer,
    pub(super) d_post: CudaBuffer,
    pub(super) d_q_a: CudaBuffer,
    pub(super) d_qr: CudaBuffer,
    pub(super) d_q_b: CudaBuffer,
    pub(super) d_gate: CudaBuffer,
    pub(super) d_kv_a: CudaBuffer,
    pub(super) d_qa: CudaBuffer,
    pub(super) d_ctx: CudaBuffer,
    pub(super) d_attn_part_acc: CudaBuffer,
    pub(super) d_attn_part_m: CudaBuffer,
    pub(super) d_attn_part_l: CudaBuffer,
    pub(super) d_o_proj: CudaBuffer,

    pub(super) d_eng_raw: CudaBuffer,
    pub(super) d_eng_valid: CudaBuffer,
    pub(super) d_eng_er: CudaBuffer,
    pub(super) d_eng_kv: CudaBuffer,

    pub(super) d_mlp_g: CudaBuffer,
    pub(super) d_mlp_u: CudaBuffer,
    pub(super) d_mlp_h: CudaBuffer,
    pub(super) d_router_logits: CudaBuffer,
    pub(super) d_eids: CudaBuffer,
    pub(super) d_ew: CudaBuffer,
    pub(super) d_z_in: CudaBuffer,
    pub(super) d_z_out: CudaBuffer,
    pub(super) d_z_cpu: CudaBuffer,
    pub(super) d_y_pairs: CudaBuffer,
    pub(super) d_pos_of: CudaBuffer,
    pub(super) d_moe_descs: CudaBuffer,
    pub(super) d_gpu_tok_idx: CudaBuffer,
    pub(super) d_gpu_tok_w: CudaBuffer,
    pub(super) d_logits: CudaBuffer,
    pub(super) d_argmax: CudaBuffer,
    pub(super) d_compact_scratch: CudaBuffer,

    pub(super) h_ids: CudaPinnedBuffer,
    pub(super) h_pos: CudaPinnedBuffer,
    pub(super) h_phys_dsa: CudaPinnedBuffer,
    pub(super) h_phys_swa: CudaPinnedBuffer,
    pub(super) h_block_tables: CudaPinnedBuffer,
    pub(super) h_swa_rings: CudaPinnedBuffer,
    pub(super) h_seq_lens: CudaPinnedBuffer,
    pub(super) h_eng_raw: CudaPinnedBuffer,
    pub(super) h_eng_valid: CudaPinnedBuffer,
    pub(super) h_eids: CudaPinnedBuffer,
    pub(super) h_ew: CudaPinnedBuffer,
    pub(super) h_z_in: CudaPinnedBuffer,
    pub(super) h_z_cpu: CudaPinnedBuffer,
    pub(super) h_pos_of: CudaPinnedBuffer,
    pub(super) h_moe_descs: CudaPinnedBuffer,
    pub(super) h_gpu_tok_idx: CudaPinnedBuffer,
    pub(super) h_gpu_tok_w: CudaPinnedBuffer,
    pub(super) h_compact_wire: CudaPinnedBuffer,
    pub(super) h_argmax: CudaPinnedBuffer,
    pub(super) decode_graphs: LruGraphCache<Hy4GgufDecodeGraphKey, Hy4GgufDecodeGraphSet>,
    pub(super) decode_graph_hits: u64,
    pub(super) decode_graph_captures: u64,

    pub(super) ortho_layers: Vec<Option<DeviceOrthoProjLayer>>,
    pub(super) ortho_half_space: bool,
    pub(super) default_proj_scale: f32,
    pub(super) batch_proj_scales: Vec<f32>,
    pub(super) batch_has_nonzero_proj_scale: bool,
    pub(super) d_proj_scales: CudaBuffer,

    pub(super) d_steer_bias: Option<CudaBuffer>,
    pub(super) default_steer_strength: f32,
    pub(super) batch_steer_strengths: Vec<f32>,
    pub(super) batch_has_nonzero_steer: bool,

    pub(super) scratch_eng_row_ids: Vec<u64>,
    pub(super) scratch_eng_valid_u8: Vec<u8>,
    pub(super) scratch_cpu_eids: Vec<i32>,
    pub(super) scratch_cpu_ew: Vec<f32>,
    pub(super) scratch_gpu_counts: Vec<usize>,
    pub(super) scratch_gpu_offsets: Vec<usize>,
    pub(super) scratch_gpu_cursor: Vec<usize>,
    pub(super) scratch_gpu_eids: Vec<usize>,
    pub(super) scratch_gpu_tok_idx: Vec<i32>,
    pub(super) scratch_gpu_tok_w: Vec<f32>,
    pub(super) scratch_gpu_pair_idx: Vec<usize>,
    pub(super) scratch_gpu_descs: Vec<(Hy4gMoeFmt, Hy4gMoeFmt, Hy4gMoeFmt, Hy4gMoeGroupDesc)>,
    pub(super) scratch_miss_counts: Vec<usize>,
    pub(super) scratch_miss_eids: Vec<usize>,
    pub(super) scratch_miss_ranked: Vec<(usize, usize)>,
    pub(super) scratch_pcie_mask: Vec<u8>,
    pub(super) scratch_pcie_eids: Vec<usize>,
    pub(super) scratch_pcie_offsets: Vec<usize>,
    pub(super) scratch_pcie_counts: Vec<usize>,
    pub(super) expert_counts: Vec<u64>,
    pub(super) record_profile_path: Option<PathBuf>,
    pub(super) last_profile: StepProfile,
    pub(super) total_profile: StepProfile,
    pub(super) telemetry: Hy4PhaseTelemetry,

    pub(super) dfly: Option<Dfly21DevState>,
    pub(super) dfly_max_k: usize,
    pub(super) dfly_conf_threshold: f32,
    pub(super) dfly_ctrl: Option<DflyAdaptiveController>,
    pub(super) batched_suffix: Vec<SuffixDrafter>,
    pub(super) dfly_last_confs: [f32; DFLY_KMAX],
    pub(super) dfly_last_n_confs: usize,
    pub(super) dfly_last_used_suffix: bool,
    pub(super) dfly_last_draft_ms: f32,
    pub(super) last_step_m: usize,
    pub(super) last_step_ms: f32,

    pub(super) ctx: CudaContext,
}

impl Drop for Hy4GgufRuntime {
    fn drop(&mut self) {
        self.pool.wait_bg();
        let _ = self.stream.synchronize();
        let _ = self.stream_d2h.synchronize();
        let _ = self.stream_vprom.synchronize();
        let _ = self.decode_graphs.clear_synced(&self.stream);
        if let Some(ref mut dfly) = self.dfly {
            let _ = dfly.body_graphs.clear_synced(&self.stream);
        }
        let _ = self.flush_expert_profile();
    }
}

impl Hy4GgufRuntime {
    pub fn set_cuda_ctx_current(&self) -> Result<(), String> {
        self.ctx.set_current()
    }

    #[inline]
    pub fn cfg(&self) -> &Hy4GgufConfig {
        &self.cfg
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    #[inline]
    pub fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    #[inline]
    pub fn swa_ring_cap(&self) -> usize {
        self.swa_ring_cap
    }

    #[inline]
    pub fn kv_budget_blocks(&self) -> usize {
        self.kv_pool.max_dsa_blocks
    }

    #[inline]
    pub fn max_context(&self) -> usize {
        self.max_kv_tokens
    }

    #[inline]
    pub fn max_chunk(&self) -> usize {
        self.max_chunk
    }

    #[inline]
    pub fn vram_used_bytes(&self) -> usize {
        self.total_vram_bytes
    }

    #[inline]
    pub fn zone_a_used_bytes(&self) -> usize {
        self.zone_a_used_bytes
    }

    #[inline]
    pub fn vram_expert_count(&self) -> usize {
        self.vcache.resident_count()
    }

    #[inline]
    pub fn has_engram(&self) -> bool {
        self.engram.is_some()
    }

    #[inline]
    pub fn has_dfly21(&self) -> bool {
        self.dfly.is_some()
    }

    #[inline]
    pub fn hist1024_sampling(&self) -> bool {
        self.hist1024_sampling
    }

    #[inline]
    pub fn set_hist1024_sampling(&mut self, enable: bool) {
        self.hist1024_sampling = enable;
    }

    #[inline]
    pub fn gpu_greedy_argmax(&self) -> bool {
        self.gpu_greedy_argmax
    }

    #[inline]
    pub fn set_gpu_greedy_argmax(&mut self, enable: bool) {
        self.gpu_greedy_argmax = enable;
    }

    #[inline]
    pub fn use_cuda_graphs(&self) -> bool {
        self.use_cuda_graphs
    }

    #[inline]
    pub fn set_use_cuda_graphs(&mut self, enable: bool) {
        self.use_cuda_graphs = enable;
    }

    #[inline]
    pub fn decode_graph_cache_len(&self) -> usize {
        self.decode_graphs.len()
    }

    #[inline]
    pub fn decode_graph_hits(&self) -> u64 {
        self.decode_graph_hits
    }

    #[inline]
    pub fn decode_graph_captures(&self) -> u64 {
        self.decode_graph_captures
    }

    #[inline]
    pub fn engram_cache_stats(&self) -> Option<EngramCacheStats> {
        self.engram_cache.as_ref().map(EngramNode1Cache::stats)
    }

    #[inline]
    pub fn phase_telemetry(&self) -> Hy4PhaseTelemetry {
        self.telemetry
    }

    #[inline]
    pub fn reset_phase_telemetry(&mut self) {
        self.telemetry = Hy4PhaseTelemetry::default();
    }

    pub fn take_step_metrics(&mut self) -> ti_sched::RunnerStepMetrics {
        let p = self.last_profile;
        self.last_profile = StepProfile::default();
        ti_sched::RunnerStepMetrics {
            vram_hits: p.vram_hits,
            cpu_misses: p.cpu_misses,
            vcache_slots: p.vcache_slots,
            vcache_promotes_total: p.vcache_promotes_total,
            engram_us: p.engram_us,
            attn_router_us: p.attn_router_us,
            cpu_moe_us: p.cpu_moe_us,
            gpu_moe_us: p.gpu_moe_us,
            up_post_us: p.up_post_us,
            head_us: p.head_us,
        }
    }

    pub fn set_record_profile_path(&mut self, path: Option<PathBuf>) {
        self.record_profile_path = path;
    }

    pub fn flush_expert_profile(&self) -> Result<(), String> {
        if let Some(ref p) = self.record_profile_path {
            save_expert_profile(p, &self.expert_counts)?;
        }
        Ok(())
    }

    pub fn set_batch_proj_scales(&mut self, scales: &[f32]) -> Result<(), String> {
        if scales.len() > self.max_chunk {
            return Err(format!(
                "set_batch_proj_scales len {} > max_chunk {}",
                scales.len(),
                self.max_chunk
            ));
        }
        self.batch_proj_scales.clear();
        self.batch_proj_scales.extend_from_slice(scales);
        self.batch_has_nonzero_proj_scale = scales.iter().any(|&s| s != 0.0);
        if self.batch_has_nonzero_proj_scale && !scales.is_empty() {
            self.d_proj_scales
                .upload_at_async(0, scales, &self.stream)?;
        }
        Ok(())
    }

    pub fn set_batch_steer_strengths(&mut self, strengths: &[f32]) -> Result<(), String> {
        if strengths.len() > self.max_chunk {
            return Err(format!(
                "set_batch_steer_strengths len {} > max_chunk {}",
                strengths.len(),
                self.max_chunk
            ));
        }
        self.batch_steer_strengths.clear();
        self.batch_steer_strengths.extend_from_slice(strengths);
        self.batch_has_nonzero_steer = strengths.iter().any(|&s| s != 0.0);
        Ok(())
    }

    pub fn allocate_seq_with_adapter(
        &mut self,
        prompt_tokens: &[i32],
        adapter_id: Option<u64>,
    ) -> Result<SeqKvState, String> {
        let (seq, swa_blocks) = self
            .kv_pool
            .allocate_seq_for_adapter(prompt_tokens, adapter_id.unwrap_or(0))?;
        self.on_seq_allocated(&seq, &swa_blocks)?;
        Ok(seq)
    }

    pub fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        let (seq, swa_blocks) = self.kv_pool.allocate_seq(prompt_tokens)?;
        self.on_seq_allocated(&seq, &swa_blocks)?;
        Ok(seq)
    }

    fn on_seq_allocated(
        &mut self,
        seq: &SeqKvState,
        swa_blocks: &[(usize, Arc<Vec<u8>>)],
    ) -> Result<(), String> {
        if let Some(ref mut dfly) = self.dfly {
            if seq.swa_ring_id < dfly.has_hidden.len() {
                dfly.has_hidden[seq.swa_ring_id] = false;
            }
        }
        if let Some(ref mut ctrl) = self.dfly_ctrl {
            ctrl.reset_slot(seq.swa_ring_id);
        }
        if seq.swa_ring_id < self.dfly_top_g_pos.len() {
            self.dfly_top_g_pos[seq.swa_ring_id] = -1;
        }
        if let Some(suf) = self.batched_suffix.get_mut(seq.swa_ring_id) {
            suf.reset();
        }
        if seq.cached_tokens > 0 && !swa_blocks.is_empty() {
            let ring_cap = self.swa_ring_cap.max(1);
            let sb = self.kv_pool.dtype.slot_bytes();
            let ring_bytes = ring_cap * sb;
            let blk_layer_bytes = KV_BLOCK_SIZE * sb;
            let n_swa = self.kv_pool.n_swa_layers;
            let blk_total_bytes = n_swa * blk_layer_bytes;
            if blk_total_bytes > 0 {
                for &(b, ref blob) in swa_blocks {
                    if blob.len() != blk_total_bytes {
                        continue;
                    }
                    let ring_off = ((b * KV_BLOCK_SIZE) % ring_cap) * sb;
                    for swa_i in 0..n_swa {
                        let dev_off =
                            swa_i * self.swa_layer_stride + seq.swa_ring_id * ring_bytes + ring_off;
                        let src = &blob[swa_i * blk_layer_bytes..(swa_i + 1) * blk_layer_bytes];
                        self.d_swa_kv.upload_at_async(dev_off, src, &self.stream)?;
                    }
                }
                self.stream.synchronize()?;
            }
        }
        Ok(())
    }

    pub fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    pub fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
        if seq.swa_ring_id < self.dfly_top_g_pos.len()
            && self.dfly_top_g_pos[seq.swa_ring_id] >= orig_len as i32
        {
            self.dfly_top_g_pos[seq.swa_ring_id] = -1;
        }
        if self.swa_snap_active {
            self.swa_snap_active = false;
            self.swa_snap_n_slots = 0;
        }
    }

    pub fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    pub fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let ring_cap = self.swa_ring_cap.max(1);
        let sb = self.kv_pool.dtype.slot_bytes();
        let ring_bytes = ring_cap * sb;
        let blk_layer_bytes = KV_BLOCK_SIZE * sb;
        let n_swa = self.kv_pool.n_swa_layers;
        let blk_total_bytes = n_swa * blk_layer_bytes;
        let in_window = self.kv_pool.missing_swa_blocks_in_window(seq, full_tokens);
        if in_window.is_empty() || blk_total_bytes == 0 {
            self.kv_pool.commit_prefix(seq, full_tokens, &[]);
            return;
        }
        let mut captured: Vec<(usize, Arc<Vec<u8>>)> = Vec::with_capacity(in_window.len());
        let mut ok = true;
        for &b in &in_window {
            let ring_off = ((b * KV_BLOCK_SIZE) % ring_cap) * sb;
            let mut blob = vec![0u8; blk_total_bytes];
            for swa_i in 0..n_swa {
                let dev_off =
                    swa_i * self.swa_layer_stride + seq.swa_ring_id * ring_bytes + ring_off;
                let dst = &mut blob[swa_i * blk_layer_bytes..(swa_i + 1) * blk_layer_bytes];
                if self
                    .d_swa_kv
                    .download_at_async(dev_off, dst, &self.stream)
                    .is_err()
                {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            captured.push((b, Arc::new(blob)));
        }
        if ok && self.stream.synchronize().is_ok() {
            self.kv_pool.commit_prefix(seq, full_tokens, &captured);
        } else {
            self.kv_pool.commit_prefix(seq, full_tokens, &[]);
        }
    }

    pub fn free_seq(&mut self, seq: SeqKvState) {
        let ring = seq.swa_ring_id;
        if let Some(ref mut dfly) = self.dfly {
            if ring < dfly.has_hidden.len() {
                dfly.has_hidden[ring] = false;
            }
        }
        if let Some(ref mut ctrl) = self.dfly_ctrl {
            ctrl.reset_slot(ring);
        }
        if ring < self.dfly_top_g_pos.len() {
            self.dfly_top_g_pos[ring] = -1;
        }
        if let Some(suf) = self.batched_suffix.get_mut(ring) {
            suf.reset();
        }
        self.kv_pool.free_seq(seq);
    }

    pub fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize, entropy_nats: f32) {
        if let Some(ref mut ctrl) = self.dfly_ctrl {
            let n_obs = self.dfly_last_n_confs.min(drafted);
            let confs = self.dfly_last_confs;
            let used_suffix = self.dfly_last_used_suffix;
            let verify_m = self.last_step_m.max(1);
            let verify_ms = self.last_step_ms;
            let draft_ms = self.dfly_last_draft_ms;
            ctrl.observe_step(
                drafted,
                accepted,
                &confs[..n_obs],
                verify_m,
                verify_ms,
                draft_ms,
                entropy_nats,
                used_suffix,
            );
        }
    }

    pub fn notify_decode_entropy(&mut self, _batch_m: usize, entropy_nats: f32) {
        if let Some(ref mut ctrl) = self.dfly_ctrl {
            ctrl.entropy_gate.observe_entropy(entropy_nats);
        }
    }
}

pub(super) fn ortho_mode_is_half_space(mode: OrthoProjMode) -> bool {
    matches!(mode, OrthoProjMode::HalfSpace)
}

impl ti_sched::ModelRunner for Hy4GgufRuntime {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.ctx.set_current()
    }

    fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    fn take_step_metrics(&mut self) -> ti_sched::RunnerStepMetrics {
        Hy4GgufRuntime::take_step_metrics(self)
    }

    fn flush_profile(&self) {
        let _ = self.flush_expert_profile();
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Hy4GgufRuntime::allocate_seq(self, prompt_tokens)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        Hy4GgufRuntime::reserve_positions(self, seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        Hy4GgufRuntime::rollback_reserved_positions(self, seq, orig_len);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        Hy4GgufRuntime::commit_prefix_dsa_only(self, seq, full_tokens);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        Hy4GgufRuntime::commit_prefix(self, seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        Hy4GgufRuntime::free_seq(self, seq);
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.draft_tokens_with_history(
            anchor_tok,
            anchor_pos,
            seq,
            &[],
            max_draft,
            sampling,
            rng_state,
        )
    }

    fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        Hy4GgufRuntime::draft_tokens_with_history(
            self, anchor_tok, anchor_pos, seq, history, max_draft, sampling, rng_state,
        )
    }

    fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        Hy4GgufRuntime::snapshot_swa_for_spec(self, swa_slots)
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        all_swa_slots: &[usize],
        rollback_from: usize,
    ) -> Result<(), String> {
        Hy4GgufRuntime::finish_spec_verify(
            self,
            seq,
            new_len,
            accepted_row,
            all_swa_slots,
            rollback_from,
        )
    }

    fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize, entropy_nats: f32) {
        Hy4GgufRuntime::notify_spec_outcome(self, drafted, accepted, entropy_nats);
    }

    fn notify_decode_entropy(&mut self, batch_m: usize, entropy_nats: f32) {
        Hy4GgufRuntime::notify_decode_entropy(self, batch_m, entropy_nats);
    }

    fn supports_compact_logits(&self) -> bool {
        true
    }

    fn supports_compact_logits_with_z(&self) -> bool {
        true
    }

    fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        row_margins: &[f32],
        row_min_counts: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        Hy4GgufRuntime::step_batch_compact_with_z(
            self,
            &batch,
            row_margins,
            row_min_counts,
            row_sampling,
        )
    }

    fn step_batch_compact(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        row_margins: &[f32],
        row_min_counts: &[usize],
    ) -> Result<Vec<LogitRow>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        Hy4GgufRuntime::step_batch_compact(self, &batch, row_margins, row_min_counts)
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        Hy4GgufRuntime::step_batch(self, &batch)
    }
}
