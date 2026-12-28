#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

use ti_cpu::gguf_kquant::{
    dequantize_row_any, r4_matrix_bytes, repack_kquant_to_r4_bytes, KQuantMoeScratch, KQuantR4Type,
    ZoneAKQuantArena, ZoneASlot,
};
use ti_cpu::PinnedWorkerPool;
use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CublasHandle, CudaBuffer, CudaContext, DeviceOrthoProjLayer, LruGraphCache};
use ti_engram::GgufEngramReader;
use ti_format::gguf::{GgmlType, GgufModel};
use ti_format::ortho_proj::OrthoProjBasis;
use ti_format::router_steer::RouterSteerBias;
use ti_kv::{PagedKvPool, KV_BLOCK_SIZE};
use ti_sched::SuffixDrafter;

use crate::dfly2::{DflyAdaptiveController, DraftMode, DFLY_KMAX};
use crate::gguf::config::{
    Hy4GgufConfig, Hy4GgufFfnTensors, Hy4GgufSource, Hy4GgufTensorMap, Hy4GgufTensorSpec,
    HY4G_DECODE_GRAPH_CACHE_CAP,
};
use crate::gguf::dfly21::DFly21Weights;
use crate::gguf::engram_cache::EngramNode1Cache;
use crate::gguf::ptx::{
    validate_smem_caps, Hy4gCompactLogitsScratchLayout, Hy4gCompactTopK64Wire,
    Hy4gHist1024ScratchLayout, Hy4gHist1024Wire, Hy4gMoeFmt, Hy4gMoeGroupDesc,
};
use crate::gpu_runtime::{Hy4PhaseTelemetry, MAX_LOGIT_ROWS};
use crate::profile::{load_expert_profile, StepProfile};

use super::shared_ptx::SharedHy4Kernels;
use super::{
    drafter_fits, ortho_mode_is_half_space, Dfly21DevState, EngramLayerDev, GgufDevTensor,
    GgufVramExpertLoc, HcTripleDev, HeadDevHandles, Hy4GgufRuntime, Hy4GgufRuntimeOptions,
    Hy4GgufVcache, IdxLayerDev, LayerDevHandles, RawExpertHostRef, ZoneAExpertLoc, HY4G_MAX_BATCH,
    HY4G_MAX_MOE_GROUPS, HY4G_MAX_PREFILL_CHUNK, HY4G_SPLIT_KV_MAX, HY4G_VRAM_RESERVE_BYTES,
    HY4G_VRAM_WATCHDOG_CAP_BYTES,
};

#[inline]
pub(super) fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[inline]
pub(super) fn read_gguf_slice_at(
    gguf: &GgufModel,
    name: &str,
    rel_off: usize,
    len: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    if dst.len() != len {
        return Err(format!(
            "read_gguf_slice_at('{name}'): dst len {} != {len}",
            dst.len()
        ));
    }
    if let Some(s) = gguf.tensor_bytes(name) {
        let end = rel_off
            .checked_add(len)
            .ok_or_else(|| format!("read_gguf_slice_at('{name}'): offset overflow"))?;
        if end > s.len() {
            return Err(format!(
                "read_gguf_slice_at('{name}'): range {rel_off}..{end} > {}",
                s.len()
            ));
        }
        dst.copy_from_slice(&s[rel_off..end]);
        return Ok(());
    }
    let (file, base_off, total_len) = gguf
        .tensor_file_loc(name)
        .ok_or_else(|| format!("missing GGUF tensor '{name}'"))?;
    let end = rel_off
        .checked_add(len)
        .ok_or_else(|| format!("read_gguf_slice_at('{name}'): offset overflow"))?;
    if end > total_len {
        return Err(format!(
            "read_gguf_slice_at('{name}'): range {rel_off}..{end} > {total_len}"
        ));
    }
    #[cfg(unix)]
    {
        file.read_exact_at(dst, base_off + rel_off as u64)
            .map_err(|e| format!("read_exact_at('{name}') failed: {e}"))?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (file, base_off);
        Err(format!(
            "non-mmap GGUF slice read unsupported on non-unix for '{name}'"
        ))
    }
}

enum TrunkPackEntry {
    Raw {
        name: String,
        rows: usize,
        cols: usize,
        off: usize,
        bytes: usize,
        repack_q8_soa: bool,
    },
    F32Vec {
        name: String,
        ty: GgmlType,
        nelems: usize,
        off: usize,
    },
}

struct TrunkPacker {
    offset: usize,
    entries: Vec<TrunkPackEntry>,
    max_w_f16_elems: usize,
}

impl TrunkPacker {
    fn new() -> Self {
        Self {
            offset: 0,
            entries: Vec::with_capacity(1024),
            max_w_f16_elems: 0,
        }
    }

    fn alloc_f32(&mut self, spec: &Hy4GgufTensorSpec, nelems: usize) -> usize {
        let off = align_up(self.offset, 256);
        let bytes = nelems.saturating_mul(4);
        self.offset = off.saturating_add(bytes);
        self.entries.push(TrunkPackEntry::F32Vec {
            name: spec.name.clone(),
            ty: spec.ggml_type,
            nelems,
            off,
        });
        off
    }

    fn alloc_matrix(
        &mut self,
        spec: &Hy4GgufTensorSpec,
        rows: usize,
        cols: usize,
        allow_q8_soa: bool,
        track_f16: bool,
    ) -> Result<(usize, bool), String> {
        let rb = spec
            .ggml_type
            .nbytes(cols)
            .map_err(|e| format!("matrix '{}' ({:?}): {e}", spec.name, spec.ggml_type))?;
        let bytes = rows
            .checked_mul(rb)
            .ok_or_else(|| format!("matrix '{}' byte overflow", spec.name))?;
        if bytes != spec.nbytes {
            return Err(format!(
                "matrix '{}' bytes {} != expected {bytes} ({rows}x{cols} {:?})",
                spec.name, spec.nbytes, spec.ggml_type
            ));
        }
        let repack_q8_soa =
            allow_q8_soa && spec.ggml_type == GgmlType::Q8_0 && rows >= 256 && cols % 32 == 0;
        let off = align_up(self.offset, 256);
        self.offset = off.saturating_add(bytes);
        if track_f16 {
            let elems = rows.saturating_mul(cols);
            if elems > self.max_w_f16_elems {
                self.max_w_f16_elems = elems;
            }
        }
        self.entries.push(TrunkPackEntry::Raw {
            name: spec.name.clone(),
            rows,
            cols,
            off,
            bytes,
            repack_q8_soa,
        });
        Ok((off, repack_q8_soa))
    }

    fn make_dev(
        base: CUdeviceptr,
        spec: &Hy4GgufTensorSpec,
        rows: usize,
        cols: usize,
        off: usize,
        is_q8_soa: bool,
    ) -> GgufDevTensor {
        GgufDevTensor {
            ptr: base + off as u64,
            ty: spec.ggml_type,
            rows,
            cols,
            is_q8_soa,
        }
    }
}

fn validate_gpu_arch_invariants(cfg: &Hy4GgufConfig) -> Result<(), String> {
    if cfg.hc_mult != 4 {
        return Err(format!(
            "Hy4GgufRuntime requires hc_mult=4 for sm75_mhc_attn (got {})",
            cfg.hc_mult
        ));
    }
    if cfg.kv_lora != 512
        || cfg.qk_rope != 64
        || cfg.qk_nope != 192
        || (cfg.v_head != 128 && cfg.v_head != 256)
    {
        return Err(format!(
            "Hy4GgufRuntime requires MLA dims (kv_lora=512, qk_rope=64, qk_nope=192, v_head=128|256), got ({}, {}, {}, {})",
            cfg.kv_lora, cfg.qk_rope, cfg.qk_nope, cfg.v_head
        ));
    }
    if cfg.is_indexer.iter().any(|&v| v)
        && (cfg.idx_dim != 128 || cfg.idx_kpool != 4 || cfg.idx_heads != 16)
    {
        return Err(format!(
            "Hy4GgufRuntime requires indexer dims (heads=16, dim=128, kpool=4), got ({}, {}, {})",
            cfg.idx_heads, cfg.idx_dim, cfg.idx_kpool
        ));
    }
    Ok(())
}

fn rank_experts_general(
    n_moe_layers: usize,
    n_experts: usize,
    profile_path: Option<&Path>,
) -> Vec<(usize, usize)> {
    let total = n_moe_layers.saturating_mul(n_experts);
    if let Some(p) = profile_path {
        if let Ok(counts) = load_expert_profile(p) {
            if counts.len() >= total {
                let mut pairs: Vec<(usize, usize, u64)> = Vec::with_capacity(total);
                for ml in 0..n_moe_layers {
                    for eid in 0..n_experts {
                        pairs.push((ml, eid, counts[ml * n_experts + eid]));
                    }
                }
                pairs.sort_unstable_by(|a, b| {
                    b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)).then_with(|| a.1.cmp(&b.1))
                });
                return pairs.into_iter().map(|(ml, eid, _)| (ml, eid)).collect();
            }
        }
    }
    let mut out = Vec::with_capacity(total);
    for eid in 0..n_experts {
        for ml in 0..n_moe_layers {
            out.push((ml, eid));
        }
    }
    out
}

impl Hy4GgufRuntime {
    pub fn open(
        gguf_path: &Path,
        engram_path: Option<&Path>,
        opts: Hy4GgufRuntimeOptions,
    ) -> Result<Self, String> {
        validate_smem_caps()?;
        let gguf = GgufModel::open(gguf_path)
            .map_err(|e| format!("failed to open Hy4 GGUF {}: {e}", gguf_path.display()))?;
        let cfg = Hy4GgufConfig::from_gguf(&gguf)?;
        validate_gpu_arch_invariants(&cfg)?;
        let tensors = Hy4GgufTensorMap::from_gguf(&gguf, &cfg)?;

        let engram = if let Some(ep) = engram_path {
            let reader = GgufEngramReader::open(ep)?;
            if reader.dim() != cfg.ple_dim {
                return Err(format!(
                    "Engram GGUF dim {} != model ple_dim {}",
                    reader.dim(),
                    cfg.ple_dim
                ));
            }
            if let Some(ref ecfg) = cfg.engram {
                if let Some(req_rows) = ecfg.total_rows {
                    if (reader.n_rows() as i64) < req_rows {
                        return Err(format!(
                            "Engram GGUF n_rows {} < required {req_rows}",
                            reader.n_rows()
                        ));
                    }
                }
            }
            Some(reader)
        } else {
            None
        };

        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let stream_d2h = ctx.new_stream()?;
        let stream_vprom = ctx.new_stream()?;
        let ev_router_ready = ctx.new_event()?;
        let ev_d2h_done = ctx.new_event()?;
        let ev_zcpu_ready = ctx.new_event()?;
        let ev_pcie_ready = [ctx.new_event()?, ctx.new_event()?];
        let ev_pcie_done = [ctx.new_event()?, ctx.new_event()?];
        let kernels = SharedHy4Kernels::load(&ctx)?;
        let cublas = match CublasHandle::new() {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("[ti-hy4-gguf] cuBLAS unavailable (GEMV fallback): {e}");
                None
            }
        };
        let pool = PinnedWorkerPool::new(opts.threads.max(1));

        let max_chunk = opts.prefill_chunk.clamp(1, HY4G_MAX_PREFILL_CHUNK);
        let max_nh = cfg.heads_per_layer.iter().copied().max().unwrap_or(16);
        let kv_row = cfg.kv_lora + cfg.qk_rope;
        let max_dsa_blocks = opts.max_kv_tokens.div_ceil(KV_BLOCK_SIZE).max(1);
        let max_swa_rings = opts.max_swa_slots.max(1);
        let mut kv_pool = PagedKvPool::new(
            cfg.is_swa.clone(),
            cfg.sliding_window,
            opts.kv_dtype,
            max_dsa_blocks,
            max_swa_rings,
        );
        kv_pool.set_require_swa_snapshots(true);
        let swa_ring_cap = align_up(cfg.sliding_window.max(768), KV_BLOCK_SIZE);
        kv_pool.set_swa_ring_cap(swa_ring_cap);

        let sb = opts.kv_dtype.slot_bytes();
        let dsa_layer_stride = max_dsa_blocks * KV_BLOCK_SIZE * sb;
        let swa_layer_stride = max_swa_rings * swa_ring_cap * sb;
        let dsa_kv_alloc_bytes = (kv_pool.n_dsa_layers * dsa_layer_stride).max(64);
        let (d_dsa_kv, d_dsa_kv_host, dsa_kv_base_ptr, dsa_kv_vram_bytes) = if opts.dsa_kv_host {
            let mapped = ctx.alloc_host_mapped_numa_preferred(dsa_kv_alloc_bytes, Some(1))?;
            let dptr = mapped.as_device_ptr();
            (None, Some(mapped), dptr, 0usize)
        } else {
            let buf = ctx.alloc_bytes(dsa_kv_alloc_bytes)?;
            let dptr = buf.as_device_ptr();
            let vbytes = buf.bytes();
            (Some(buf), None, dptr, vbytes)
        };
        let d_swa_kv = ctx.alloc_bytes((kv_pool.n_swa_layers * swa_layer_stride).max(64))?;

        let gpu_indexer_enabled = cfg.is_indexer.iter().any(|&v| v);
        let idx_kpool_q8 = gpu_indexer_enabled;
        let idx_max_g = if gpu_indexer_enabled {
            max_dsa_blocks * (KV_BLOCK_SIZE / cfg.idx_kpool)
        } else {
            0usize
        };
        let idx_kpool_grp_bytes = if idx_kpool_q8 { 136usize } else { cfg.idx_dim * 2 };
        let idx_kpool_layer_stride = idx_max_g * idx_kpool_grp_bytes;
        let idx_tail_layer_stride = max_swa_rings * 16 * (2 * cfg.idx_dim) * 4;
        let d_idx_kpool = ctx.alloc_bytes(if gpu_indexer_enabled {
            (kv_pool.n_dsa_layers * idx_kpool_layer_stride).max(64)
        } else {
            64
        })?;
        let d_idx_ivg_tail = ctx.alloc_bytes(if gpu_indexer_enabled {
            (kv_pool.n_dsa_layers * idx_tail_layer_stride).max(64)
        } else {
            64
        })?;

        let mut packer = TrunkPacker::new();
        let d = cfg.hidden;
        let hc = cfg.hc_mult;
        let hc_d = hc * d;

        let out_hc_fn_off = packer.alloc_f32(&tensors.output_hc_fn, hc_d * hc);
        let out_hc_scale_off = packer.alloc_f32(&tensors.output_hc_scale, 1);
        let out_hc_base_off = packer.alloc_f32(&tensors.output_hc_base, hc);
        let out_norm_off = packer.alloc_f32(&tensors.output_norm, d);
        let (lm_head_off, lm_head_soa) =
            packer.alloc_matrix(&tensors.output, cfg.vocab, d, false, false)?;

        struct LayerPackOffs {
            is_swa: bool,
            nh: usize,
            theta: f32,
            kv_cache_ptr: CUdeviceptr,
            attn_hc_offs: (usize, usize, usize, usize),
            q_a: (usize, bool),
            q_a_norm: usize,
            q_b: (usize, bool),
            kv_a: (usize, bool),
            kv_a_norm: usize,
            k_b: (usize, bool),
            v_b: (usize, bool),
            linear_gate: (usize, bool),
            sinks: usize,
            o_proj: (usize, bool),
            post_attn_norm: usize,
            mlp_hc_offs: (usize, usize, usize, usize),
            post_ffw_norm: usize,
            idx_offs: Option<(
                (usize, bool),
                usize,
                usize,
                usize,
                usize,
                usize,
                (usize, bool),
                (usize, bool),
                CUdeviceptr,
                CUdeviceptr,
            )>,
            engram_offs: Option<(usize, (usize, bool), usize, usize, usize, usize, usize)>,
            dense_offs: Option<((usize, bool), (usize, bool), (usize, bool))>,
            moe_offs: Option<(
                usize,
                (usize, bool),
                usize,
                (usize, bool),
                (usize, bool),
                (usize, bool),
                (usize, bool),
                (usize, bool),
            )>,
        }

        let mut layer_offs = Vec::with_capacity(cfg.n_layers);
        let mut dsa_i = 0usize;
        let mut swa_i = 0usize;
        let mut moe_i = 0usize;
        for il in 0..cfg.n_layers {
            let lt = &tensors.layers[il];
            let is_swa = cfg.is_swa[il];
            let nh = cfg.heads_at(il);
            let theta = cfg.rope_theta_at(il) as f32;
            let (kv_cache_ptr, dsa_slot_idx) = if is_swa {
                let p = d_swa_kv.as_device_ptr() + (swa_i * swa_layer_stride) as u64;
                swa_i += 1;
                (p, None)
            } else {
                let cur_dsa = dsa_i;
                let p = dsa_kv_base_ptr + (cur_dsa * dsa_layer_stride) as u64;
                dsa_i += 1;
                (p, Some(cur_dsa))
            };

            let attn_hc_offs = (
                packer.alloc_f32(&lt.hc_attn_fn, hc_d * 2 * hc),
                packer.alloc_f32(&lt.hc_attn_scale, 2),
                packer.alloc_f32(&lt.hc_attn_base, 2 * hc),
                packer.alloc_f32(&lt.attn_norm, d),
            );
            let q_a = packer.alloc_matrix(&lt.attn_q_a, cfg.q_lora, d, true, true)?;
            let q_a_norm = packer.alloc_f32(&lt.attn_q_a_norm, cfg.q_lora);
            let q_b = packer.alloc_matrix(&lt.attn_q_b, nh * cfg.qk_head, cfg.q_lora, true, true)?;
            let kv_a = packer.alloc_matrix(&lt.attn_kv_a_mqa, kv_row, d, true, true)?;
            let kv_a_norm = packer.alloc_f32(&lt.attn_kv_a_norm, cfg.kv_lora);
            let k_b_pair =
                packer.alloc_matrix(&lt.attn_k_b, nh * cfg.kv_lora, cfg.qk_nope, false, false)?;
            let v_b_pair =
                packer.alloc_matrix(&lt.attn_v_b, nh * cfg.v_head, cfg.kv_lora, false, false)?;
            let linear_gate =
                packer.alloc_matrix(&lt.attn_gate, nh * cfg.v_head, d, true, true)?;
            let sinks = packer.alloc_f32(&lt.attn_sinks, nh);
            let o_proj =
                packer.alloc_matrix(&lt.attn_output, d, nh * cfg.v_head, true, true)?;
            let post_attn_norm = packer.alloc_f32(&lt.post_attention_norm, d);

            let mlp_hc_offs = (
                packer.alloc_f32(&lt.hc_ffn_fn, hc_d * 2 * hc),
                packer.alloc_f32(&lt.hc_ffn_scale, 2),
                packer.alloc_f32(&lt.hc_ffn_base, 2 * hc),
                packer.alloc_f32(&lt.ffn_norm, d),
            );
            let post_ffw_norm = packer.alloc_f32(&lt.post_ffw_norm, d);

            let idx_offs = if let (Some(ref idx_t), Some(di)) = (&lt.indexer, dsa_slot_idx) {
                let attn_k = packer.alloc_matrix(&idx_t.attn_k, cfg.idx_dim, d, false, true)?;
                let k_norm = packer.alloc_f32(&idx_t.k_norm, cfg.idx_dim);
                let comp_v = packer.alloc_f32(&idx_t.comp_value, cfg.idx_dim * cfg.idx_dim);
                let comp_g = packer.alloc_f32(&idx_t.comp_gate, cfg.idx_dim * cfg.idx_dim);
                let comp_ape = packer.alloc_f32(&idx_t.comp_ape, cfg.idx_dim * cfg.idx_kpool);
                let comp_norm = packer.alloc_f32(&idx_t.comp_norm, cfg.idx_dim);
                let attn_q_b = packer.alloc_matrix(
                    &idx_t.attn_q_b,
                    cfg.idx_heads * cfg.idx_dim,
                    cfg.q_lora,
                    true,
                    true,
                )?;
                let proj = packer.alloc_matrix(&idx_t.proj, cfg.idx_heads, d, false, true)?;
                let kpool_ptr =
                    d_idx_kpool.as_device_ptr() + (di * idx_kpool_layer_stride) as u64;
                let ivg_tail_ptr =
                    d_idx_ivg_tail.as_device_ptr() + (di * idx_tail_layer_stride) as u64;
                Some((
                    attn_k,
                    k_norm,
                    comp_v,
                    comp_g,
                    comp_ape,
                    comp_norm,
                    attn_q_b,
                    proj,
                    kpool_ptr,
                    ivg_tail_ptr,
                ))
            } else {
                None
            };

            let engram_offs = if engram.is_some() {
                if let (Some(ref et), Some(mod_idx)) = (&lt.engram, cfg.engram_module_for_layer(il))
                {
                    let n_cols = cfg.engram.as_ref().map_or(0, |e| e.n_cols);
                    let ple_w = n_cols * cfg.ple_dim;
                    let kv = packer.alloc_matrix(&et.kv, d * (hc + 1), ple_w, true, true)?;
                    let kv_b = packer.alloc_f32(&et.kv_b, d * (hc + 1));
                    let gate = packer.alloc_f32(&et.gate, d * hc);
                    let lookup_norm = packer.alloc_f32(&et.lookup_norm, ple_w);
                    let hc_scale = packer.alloc_f32(&et.hc_scale, d * hc);
                    let pre_gamma = packer.alloc_f32(&et.pre_gamma, d);
                    Some((mod_idx, kv, kv_b, gate, lookup_norm, hc_scale, pre_gamma))
                } else {
                    None
                }
            } else {
                None
            };

            let (dense_offs, moe_offs) = match &lt.ffn {
                Hy4GgufFfnTensors::Dense { gate, up, down } => {
                    let dg = packer.alloc_matrix(gate, cfg.ff_dense, d, true, true)?;
                    let du = packer.alloc_matrix(up, cfg.ff_dense, d, true, true)?;
                    let dd = packer.alloc_matrix(down, d, cfg.ff_dense, true, true)?;
                    (Some((dg, du, dd)), None)
                }
                Hy4GgufFfnTensors::LatentMoe {
                    gate_inp,
                    exp_probs_b,
                    routed_down,
                    routed_up,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                    ..
                } => {
                    let cur_ml = moe_i;
                    moe_i += 1;
                    let rg = packer.alloc_matrix(gate_inp, cfg.n_experts, d, false, true)?;
                    let rb = packer.alloc_f32(exp_probs_b, cfg.n_experts);
                    let rd = packer.alloc_matrix(routed_down, cfg.latent_dim, d, true, true)?;
                    let ru = packer.alloc_matrix(routed_up, d, cfg.latent_dim, true, true)?;
                    let sg = packer.alloc_matrix(shexp_gate, cfg.latent_dim, d, true, true)?;
                    let su = packer.alloc_matrix(shexp_up, cfg.latent_dim, d, true, true)?;
                    let sd = packer.alloc_matrix(shexp_down, d, cfg.latent_dim, true, true)?;
                    (None, Some((cur_ml, rg, rb, rd, ru, sg, su, sd)))
                }
            };

            layer_offs.push(LayerPackOffs {
                is_swa,
                nh,
                theta,
                kv_cache_ptr,
                attn_hc_offs,
                q_a,
                q_a_norm,
                q_b,
                kv_a,
                kv_a_norm,
                k_b: k_b_pair,
                v_b: v_b_pair,
                linear_gate,
                sinks,
                o_proj,
                post_attn_norm,
                mlp_hc_offs,
                post_ffw_norm,
                idx_offs,
                engram_offs,
                dense_offs,
                moe_offs,
            });
        }

        let max_w_f16_elems = if cublas.is_some() {
            packer
                .max_w_f16_elems
                .max(cfg.ff_exp.saturating_mul(cfg.latent_dim))
                .max(1024)
        } else {
            1024
        };
        let d_w_f16 = ctx.alloc_bytes(max_w_f16_elems * 2)?;
        let d_trunk = ctx.alloc_bytes(packer.offset.max(64))?;
        let trunk_base = d_trunk.as_device_ptr();

        let mut f32_scratch: Vec<f32> = Vec::new();
        for entry in &packer.entries {
            match entry {
                TrunkPackEntry::F32Vec {
                    name,
                    ty,
                    nelems,
                    off,
                } => {
                    let raw = gguf.gguf_read_tensor_owned(name)?;
                    f32_scratch.resize(*nelems, 0.0f32);
                    dequantize_row_any(*ty, &raw, &mut f32_scratch)?;
                    d_trunk.upload_at_async(*off, &f32_scratch, &stream)?;
                    stream.synchronize()?;
                }
                TrunkPackEntry::Raw {
                    name,
                    rows,
                    cols,
                    off,
                    bytes,
                    repack_q8_soa,
                    ..
                } => {
                    let raw = gguf.gguf_read_tensor_owned(name)?;
                    if *repack_q8_soa && *bytes <= d_w_f16.bytes() {
                        d_w_f16.upload_at_async(0, &raw, &stream)?;
                        kernels.gguf.repack_q8_0_to_soa(
                            d_w_f16.as_device_ptr(),
                            trunk_base + *off as u64,
                            *rows,
                            *cols,
                            &stream,
                        )?;
                        stream.synchronize()?;
                    } else {
                        d_trunk.upload_at_async(*off, &raw, &stream)?;
                        stream.synchronize()?;
                    }
                }
            }
        }
        drop(f32_scratch);

        let head = HeadDevHandles {
            hc_head: HcTripleDev {
                fn_ptr: trunk_base + out_hc_fn_off as u64,
                scale_ptr: trunk_base + out_hc_scale_off as u64,
                base_ptr: trunk_base + out_hc_base_off as u64,
                norm_ptr: trunk_base + out_norm_off as u64,
            },
            lm_head: TrunkPacker::make_dev(
                trunk_base,
                &tensors.output,
                cfg.vocab,
                d,
                lm_head_off,
                lm_head_soa,
            ),
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for (il, lo) in layer_offs.iter().enumerate() {
            let lt = &tensors.layers[il];
            let nh = lo.nh;
            let can_soa = |flag: bool, bytes: usize| flag && bytes <= d_w_f16.bytes();
            let idx = if let (Some(ref idx_t), Some(io)) = (&lt.indexer, lo.idx_offs) {
                Some(IdxLayerDev {
                    attn_k: TrunkPacker::make_dev(
                        trunk_base,
                        &idx_t.attn_k,
                        cfg.idx_dim,
                        d,
                        io.0 .0,
                        can_soa(io.0 .1, idx_t.attn_k.nbytes),
                    ),
                    k_norm_ptr: trunk_base + io.1 as u64,
                    comp_value_f32_ptr: trunk_base + io.2 as u64,
                    comp_gate_f32_ptr: trunk_base + io.3 as u64,
                    comp_ape_f32_ptr: trunk_base + io.4 as u64,
                    comp_norm_f32_ptr: trunk_base + io.5 as u64,
                    attn_q_b: TrunkPacker::make_dev(
                        trunk_base,
                        &idx_t.attn_q_b,
                        cfg.idx_heads * cfg.idx_dim,
                        cfg.q_lora,
                        io.6 .0,
                        can_soa(io.6 .1, idx_t.attn_q_b.nbytes),
                    ),
                    proj: TrunkPacker::make_dev(
                        trunk_base,
                        &idx_t.proj,
                        cfg.idx_heads,
                        d,
                        io.7 .0,
                        can_soa(io.7 .1, idx_t.proj.nbytes),
                    ),
                    kpool_ptr: io.8,
                    ivg_tail_ptr: io.9,
                })
            } else {
                None
            };
            let engram_dev = if let (Some(ref et), Some(eo)) = (&lt.engram, lo.engram_offs) {
                let n_cols = cfg.engram.as_ref().map_or(0, |e| e.n_cols);
                let ple_w = n_cols * cfg.ple_dim;
                Some(EngramLayerDev {
                    mod_idx: eo.0,
                    kv: TrunkPacker::make_dev(
                        trunk_base,
                        &et.kv,
                        d * (hc + 1),
                        ple_w,
                        eo.1 .0,
                        can_soa(eo.1 .1, et.kv.nbytes),
                    ),
                    kv_b_ptr: trunk_base + eo.2 as u64,
                    gate_ptr: trunk_base + eo.3 as u64,
                    lookup_norm_ptr: trunk_base + eo.4 as u64,
                    hc_scale_ptr: trunk_base + eo.5 as u64,
                    pre_gamma_ptr: trunk_base + eo.6 as u64,
                })
            } else {
                None
            };

            let (
                dense_gate,
                dense_up,
                dense_down,
                router_gate,
                router_bias_ptr,
                routed_down,
                routed_up,
                sh_gate,
                sh_up,
                sh_down,
                moe_layer_idx,
            ) = match (&lt.ffn, lo.dense_offs, lo.moe_offs) {
                (
                    Hy4GgufFfnTensors::Dense { gate, up, down },
                    Some((dg, du, dd)),
                    None,
                ) => (
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        gate,
                        cfg.ff_dense,
                        d,
                        dg.0,
                        can_soa(dg.1, gate.nbytes),
                    )),
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        up,
                        cfg.ff_dense,
                        d,
                        du.0,
                        can_soa(du.1, up.nbytes),
                    )),
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        down,
                        d,
                        cfg.ff_dense,
                        dd.0,
                        can_soa(dd.1, down.nbytes),
                    )),
                    None,
                    0u64,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
                (
                    Hy4GgufFfnTensors::LatentMoe {
                        gate_inp,
                        routed_down: rd_s,
                        routed_up: ru_s,
                        shexp_gate: sg_s,
                        shexp_up: su_s,
                        shexp_down: sd_s,
                        ..
                    },
                    None,
                    Some((ml, rg, rb, rd, ru, sg, su, sd)),
                ) => (
                    None,
                    None,
                    None,
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        gate_inp,
                        cfg.n_experts,
                        d,
                        rg.0,
                        can_soa(rg.1, gate_inp.nbytes),
                    )),
                    trunk_base + rb as u64,
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        rd_s,
                        cfg.latent_dim,
                        d,
                        rd.0,
                        can_soa(rd.1, rd_s.nbytes),
                    )),
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        ru_s,
                        d,
                        cfg.latent_dim,
                        ru.0,
                        can_soa(ru.1, ru_s.nbytes),
                    )),
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        sg_s,
                        cfg.latent_dim,
                        d,
                        sg.0,
                        can_soa(sg.1, sg_s.nbytes),
                    )),
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        su_s,
                        cfg.latent_dim,
                        d,
                        su.0,
                        can_soa(su.1, su_s.nbytes),
                    )),
                    Some(TrunkPacker::make_dev(
                        trunk_base,
                        sd_s,
                        d,
                        cfg.latent_dim,
                        sd.0,
                        can_soa(sd.1, sd_s.nbytes),
                    )),
                    Some(ml),
                ),
                _ => return Err(format!("internal FFN pack mismatch at layer {il}")),
            };

            layers.push(LayerDevHandles {
                is_swa: lo.is_swa,
                nh,
                theta: lo.theta,
                kv_cache_ptr: lo.kv_cache_ptr,
                idx,
                engram: engram_dev,
                attn_hc: HcTripleDev {
                    fn_ptr: trunk_base + lo.attn_hc_offs.0 as u64,
                    scale_ptr: trunk_base + lo.attn_hc_offs.1 as u64,
                    base_ptr: trunk_base + lo.attn_hc_offs.2 as u64,
                    norm_ptr: trunk_base + lo.attn_hc_offs.3 as u64,
                },
                q_a: TrunkPacker::make_dev(
                    trunk_base,
                    &lt.attn_q_a,
                    cfg.q_lora,
                    d,
                    lo.q_a.0,
                    can_soa(lo.q_a.1, lt.attn_q_a.nbytes),
                ),
                q_a_norm_ptr: trunk_base + lo.q_a_norm as u64,
                q_b: TrunkPacker::make_dev(
                    trunk_base,
                    &lt.attn_q_b,
                    nh * cfg.qk_head,
                    cfg.q_lora,
                    lo.q_b.0,
                    can_soa(lo.q_b.1, lt.attn_q_b.nbytes),
                ),
                kv_a: TrunkPacker::make_dev(
                    trunk_base,
                    &lt.attn_kv_a_mqa,
                    kv_row,
                    d,
                    lo.kv_a.0,
                    can_soa(lo.kv_a.1, lt.attn_kv_a_mqa.nbytes),
                ),
                kv_a_norm_ptr: trunk_base + lo.kv_a_norm as u64,
                k_b: TrunkPacker::make_dev(
                    trunk_base,
                    &lt.attn_k_b,
                    nh * cfg.kv_lora,
                    cfg.qk_nope,
                    lo.k_b.0,
                    false,
                ),
                v_b: TrunkPacker::make_dev(
                    trunk_base,
                    &lt.attn_v_b,
                    nh * cfg.v_head,
                    cfg.kv_lora,
                    lo.v_b.0,
                    false,
                ),
                linear_gate: TrunkPacker::make_dev(
                    trunk_base,
                    &lt.attn_gate,
                    nh * cfg.v_head,
                    d,
                    lo.linear_gate.0,
                    can_soa(lo.linear_gate.1, lt.attn_gate.nbytes),
                ),
                sinks_ptr: trunk_base + lo.sinks as u64,
                o_proj: TrunkPacker::make_dev(
                    trunk_base,
                    &lt.attn_output,
                    d,
                    nh * cfg.v_head,
                    lo.o_proj.0,
                    can_soa(lo.o_proj.1, lt.attn_output.nbytes),
                ),
                post_attn_norm_ptr: trunk_base + lo.post_attn_norm as u64,
                mlp_hc: HcTripleDev {
                    fn_ptr: trunk_base + lo.mlp_hc_offs.0 as u64,
                    scale_ptr: trunk_base + lo.mlp_hc_offs.1 as u64,
                    base_ptr: trunk_base + lo.mlp_hc_offs.2 as u64,
                    norm_ptr: trunk_base + lo.mlp_hc_offs.3 as u64,
                },
                post_ffw_norm_ptr: trunk_base + lo.post_ffw_norm as u64,
                dense_gate,
                dense_up,
                dense_down,
                router_gate,
                router_bias_ptr,
                routed_down,
                routed_up,
                sh_gate,
                sh_up,
                sh_down,
                moe_layer_idx,
            });
        }

        let embed_ty = tensors.token_embd.ggml_type;
        let embed_row_bytes = embed_ty.nbytes(d).map_err(|e| e.to_string())?;
        let embed_host_owned = if gguf.tensor_bytes(&tensors.token_embd.name).is_none() {
            Some(gguf.gguf_read_tensor_owned(&tensors.token_embd.name)?)
        } else {
            None
        };
        let embed_stage_bytes = max_chunk.max(16) * embed_row_bytes;
        let d_embed_stage = ctx.alloc_bytes(embed_stage_bytes.max(64))?;
        let h_embed_stage = ctx.alloc_pinned_bytes(embed_stage_bytes.max(64))?;

        let sub = HY4G_MAX_BATCH.min(max_chunk);
        let max_k_dim = d
            .max(cfg.ff_dense)
            .max(max_nh * cfg.v_head)
            .max(cfg.q_lora)
            .max(cfg.latent_dim)
            .max(cfg.engram.as_ref().map_or(0, |e| e.n_cols * cfg.ple_dim));
        let q8_row_bytes = (max_k_dim / 32) * 40;
        let moe_q8_bytes = 16usize * cfg.top_k.max(1) * (cfg.ff_exp.max(32) / 32) * 40;
        let f16_x_elems = (sub * max_k_dim).max(max_chunk * cfg.latent_dim.max(cfg.ff_exp.max(1)));
        let d_x_f16 = ctx.alloc_bytes((f16_x_elems * 2).max(64))?;
        let d_q8_act = ctx.alloc_bytes((sub * q8_row_bytes).max(moe_q8_bytes).max(64))?;

        let bt_cap_rows = sub.max(max_swa_rings);
        let d_ids = ctx.alloc_bytes(max_chunk * 4)?;
        let d_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let d_phys_dsa = ctx.alloc_bytes(max_chunk * 4)?;
        let d_phys_swa = ctx.alloc_bytes(max_chunk * 4)?;
        let d_block_tables = ctx.alloc_bytes((bt_cap_rows * max_dsa_blocks * 4).max(64))?;
        let d_swa_rings = ctx.alloc_bytes(max_chunk * 4)?;
        let d_seq_lens = ctx.alloc_bytes(max_chunk * 4)?;

        let d_x = ctx.alloc_bytes(max_chunk * hc_d * 4)?;
        let d_x_logits = ctx.alloc_bytes(MAX_LOGIT_ROWS * hc_d * 4)?;
        let d_cur = ctx.alloc_bytes(sub * d * 4)?;
        let d_post = ctx.alloc_bytes(sub * hc * 4)?;
        let d_q_a = ctx.alloc_bytes(sub * cfg.q_lora * 4)?;
        let d_qr = ctx.alloc_bytes(sub * cfg.q_lora * 4)?;
        let d_q_b = ctx.alloc_bytes(sub * max_nh * cfg.qk_head.max(cfg.v_head) * 4)?;
        let d_gate = ctx.alloc_bytes(sub * max_nh * cfg.v_head * 4)?;
        let d_kv_a = ctx.alloc_bytes(sub * kv_row * 4)?;
        let d_qa = ctx.alloc_bytes(sub * max_nh * kv_row * 4)?;
        let d_ctx = ctx.alloc_bytes(sub * max_nh * cfg.kv_lora * 4)?;
        let d_attn_part_acc =
            ctx.alloc_bytes(sub * max_nh * HY4G_SPLIT_KV_MAX * cfg.kv_lora * 4)?;
        let d_attn_part_m = ctx.alloc_bytes(sub * max_nh * HY4G_SPLIT_KV_MAX * 4)?;
        let d_attn_part_l = ctx.alloc_bytes(sub * max_nh * HY4G_SPLIT_KV_MAX * 4)?;
        let d_o_proj = ctx.alloc_bytes(sub * d * 4)?;

        let n_eng_cols = cfg.engram.as_ref().map_or(1, |e| e.n_cols);
        let ple_w = n_eng_cols * cfg.ple_dim.max(1);
        let d_eng_raw = ctx.alloc_bytes(if engram.is_some() {
            (sub * ple_w * 4).max(64)
        } else {
            64
        })?;
        let d_eng_valid = ctx.alloc_bytes(if engram.is_some() {
            (sub * n_eng_cols * 4).max(64)
        } else {
            64
        })?;
        let d_eng_er = ctx.alloc_bytes(if engram.is_some() {
            (sub * ple_w * 4).max(64)
        } else {
            64
        })?;
        let d_eng_kv = ctx.alloc_bytes(if engram.is_some() {
            (sub * (hc + 1) * d * 4).max(64)
        } else {
            64
        })?;

        let mlp_inter = cfg.ff_dense.max(cfg.latent_dim).max(cfg.ff_exp);
        let moe_mid_elems = (16usize * cfg.top_k.max(1))
            .max(max_chunk)
            .saturating_mul(cfg.ff_exp.max(1));
        let d_mlp_g = ctx.alloc_bytes((sub * mlp_inter).max(moe_mid_elems) * 4)?;
        let d_mlp_u = ctx.alloc_bytes((sub * mlp_inter).max(max_chunk * cfg.ff_exp.max(1)) * 4)?;
        let d_mlp_h = ctx.alloc_bytes(sub * d * 4)?;
        let ne_alloc = cfg.n_experts.max(1);
        let topk_alloc = cfg.top_k.max(1);
        let lat_alloc = cfg.latent_dim.max(1);
        let d_router_logits = ctx.alloc_bytes(sub * ne_alloc * 4)?;
        let d_eids = ctx.alloc_bytes(max_chunk * topk_alloc * 4)?;
        let d_ew = ctx.alloc_bytes(max_chunk * topk_alloc * 4)?;
        let d_z_in = ctx.alloc_bytes(max_chunk * lat_alloc * 4)?;
        let d_z_out = ctx.alloc_bytes(max_chunk * lat_alloc * 4)?;
        let d_z_cpu = ctx.alloc_bytes(max_chunk * lat_alloc * 4)?;
        let d_y_pairs = ctx.alloc_bytes((16usize * topk_alloc).max(max_chunk) * lat_alloc * 4)?;
        let d_pos_of = ctx.alloc_bytes(sub * topk_alloc * 4)?;
        let d_moe_descs =
            ctx.alloc_bytes(HY4G_MAX_MOE_GROUPS * core::mem::size_of::<Hy4gMoeGroupDesc>())?;
        let d_gpu_tok_idx = ctx.alloc_bytes(max_chunk * topk_alloc * 4)?;
        let d_gpu_tok_w = ctx.alloc_bytes(max_chunk * topk_alloc * 4)?;

        let d_logits = ctx.alloc_bytes(MAX_LOGIT_ROWS * cfg.vocab * 4)?;
        let d_argmax = ctx.alloc_bytes(MAX_LOGIT_ROWS * 4)?;
        let compact_scratch_bytes = align_up(
            Hy4gCompactLogitsScratchLayout::for_max_rows(MAX_LOGIT_ROWS)
                .total_bytes
                .max(Hy4gHist1024ScratchLayout::for_max_rows(MAX_LOGIT_ROWS).total_bytes),
            256,
        );
        let wire_row_bytes = core::mem::size_of::<Hy4gCompactTopK64Wire>()
            .max(core::mem::size_of::<Hy4gHist1024Wire>());
        let compact_total_bytes =
            compact_scratch_bytes + align_up(MAX_LOGIT_ROWS * wire_row_bytes, 256) + 1024;
        let d_compact_scratch = ctx.alloc_bytes(compact_total_bytes.max(64))?;

        let n_top_groups = if gpu_indexer_enabled {
            (cfg.idx_topk / cfg.idx_kpool).saturating_sub(1).max(1)
        } else {
            1
        };
        let d_idx_iq = ctx.alloc_bytes(if gpu_indexer_enabled {
            sub * cfg.idx_heads * cfg.idx_dim * 4
        } else {
            64
        })?;
        let d_idx_iq_f16 = ctx.alloc_bytes(if gpu_indexer_enabled {
            sub * cfg.idx_heads * cfg.idx_dim * 2
        } else {
            64
        })?;
        let d_idx_hw = ctx.alloc_bytes(if gpu_indexer_enabled {
            sub * cfg.idx_heads * 4
        } else {
            64
        })?;
        let d_idx_ik = ctx.alloc_bytes(if gpu_indexer_enabled {
            sub * cfg.idx_dim * 4
        } else {
            64
        })?;
        let d_idx_scores = ctx.alloc_bytes(if gpu_indexer_enabled {
            (sub * idx_max_g * 4).max(64)
        } else {
            64
        })?;
        let d_idx_top_g = ctx.alloc_bytes(if gpu_indexer_enabled {
            sub * n_top_groups * 4
        } else {
            64
        })?;

        let dfly_top_g_stride = n_top_groups;
        let d_dfly_top_g = ctx.alloc_bytes(if gpu_indexer_enabled {
            (max_swa_rings * 5 * dfly_top_g_stride * 4).max(64)
        } else {
            64
        })?;
        let d_dfly_top_g_step = ctx.alloc_bytes(if gpu_indexer_enabled {
            (5 * MAX_LOGIT_ROWS * dfly_top_g_stride * 4).max(64)
        } else {
            64
        })?;
        let d_dfly_top_g_pos = ctx.alloc_bytes(64)?;

        let swa_backup_slots = 16usize;
        let d_swa_backup = ctx.alloc_bytes((kv_pool.n_swa_layers * swa_backup_slots * sb).max(64))?;
        let d_swa_backup_slots = ctx.alloc_bytes(swa_backup_slots * 4)?;

        let h_ids = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_pos = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_phys_dsa = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_phys_swa = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_block_tables = ctx.alloc_pinned_bytes((bt_cap_rows * max_dsa_blocks * 4).max(64))?;
        let h_swa_rings = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_seq_lens = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_eng_raw = ctx.alloc_pinned_bytes(if engram.is_some() {
            (sub * ple_w * 4).max(64)
        } else {
            64
        })?;
        let h_eng_valid = ctx.alloc_pinned_bytes(if engram.is_some() {
            (sub * n_eng_cols * 4).max(64)
        } else {
            64
        })?;
        let h_eids = ctx.alloc_pinned_bytes(max_chunk * topk_alloc * 4)?;
        let h_ew = ctx.alloc_pinned_bytes(max_chunk * topk_alloc * 4)?;
        let h_z_in = ctx.alloc_pinned_bytes(max_chunk * lat_alloc * 4)?;
        let h_z_cpu = ctx.alloc_pinned_bytes(max_chunk * lat_alloc * 4)?;
        let h_pos_of = ctx.alloc_pinned_bytes(sub * topk_alloc * 4)?;
        let h_moe_descs = ctx.alloc_pinned_bytes(
            HY4G_MAX_MOE_GROUPS * core::mem::size_of::<Hy4gMoeGroupDesc>(),
        )?;
        let h_gpu_tok_idx = ctx.alloc_pinned_bytes(max_chunk * topk_alloc * 4)?;
        let h_gpu_tok_w = ctx.alloc_pinned_bytes(max_chunk * topk_alloc * 4)?;
        let h_compact_wire = ctx.alloc_pinned_bytes(MAX_LOGIT_ROWS * wire_row_bytes)?;
        let h_argmax = ctx.alloc_pinned_bytes((MAX_LOGIT_ROWS * 4).max(64))?;
        let engram_cache = match &engram {
            Some(r) => EngramNode1Cache::from_mb(opts.engram_node1_cache_mb, r.row_bytes())?,
            None => None,
        };

        let mut ortho_layers: Vec<Option<DeviceOrthoProjLayer>> =
            (0..cfg.n_layers).map(|_| None).collect();
        let mut ortho_half_space = true;
        let mut default_proj_scale = opts.decensor_strength;
        let mut ortho_vram_bytes = 0usize;
        if let Some(ref bpath) = opts.decensor_basis_path {
            let basis = OrthoProjBasis::load_gguf(bpath)?;
            if basis.hidden_dim != cfg.hidden {
                return Err(format!(
                    "decensor basis hidden_dim {} != model hidden {}",
                    basis.hidden_dim, cfg.hidden
                ));
            }
            ortho_half_space = ortho_mode_is_half_space(basis.mode);
            if default_proj_scale == 0.0 && basis.default_strength != 0.0 {
                default_proj_scale = basis.default_strength;
            }
            for (&il, lb) in &basis.layers {
                if il < cfg.n_layers {
                    let th = if lb.thresholds.is_empty() {
                        None
                    } else {
                        Some(lb.thresholds.as_slice())
                    };
                    let dev = DeviceOrthoProjLayer::upload(
                        &ctx,
                        &stream,
                        &lb.basis,
                        th,
                        basis.hidden_dim,
                        lb.rank,
                    )?;
                    ortho_vram_bytes = ortho_vram_bytes.saturating_add(dev.vram_bytes());
                    ortho_layers[il] = Some(dev);
                }
            }
        }
        let d_proj_scales = ctx.alloc_bytes(max_chunk * 4)?;

        let mut d_steer_bias: Option<CudaBuffer> = None;
        let mut default_steer_strength = opts.router_steer_strength;
        if let Some(ref spath) = opts.router_steer_path {
            let steer = RouterSteerBias::load(spath)?;
            if steer.n_experts != cfg.n_experts {
                return Err(format!(
                    "router_steer n_experts {} != model n_experts {}",
                    steer.n_experts, cfg.n_experts
                ));
            }
            if default_steer_strength == 0.0 && steer.default_strength != 0.0 {
                default_steer_strength = steer.default_strength;
            }
            let n_moe = cfg.n_moe_layers();
            let mut flat = vec![0.0f32; n_moe * cfg.n_experts];
            for il in 0..cfg.n_layers {
                if let Some(ml) = layers[il].moe_layer_idx {
                    let src_layer = if steer.n_layers == cfg.n_layers {
                        il
                    } else if steer.n_layers == n_moe {
                        ml
                    } else {
                        continue;
                    };
                    let src_off = src_layer * cfg.n_experts;
                    flat[ml * cfg.n_experts..(ml + 1) * cfg.n_experts]
                        .copy_from_slice(&steer.bias[src_off..src_off + cfg.n_experts]);
                }
            }
            let buf = ctx.alloc_bytes((flat.len() * 4).max(64))?;
            buf.upload_at_async(0, &flat, &stream)?;
            stream.synchronize()?;
            d_steer_bias = Some(buf);
        }

        let mut fixed_vram_bytes = d_trunk.bytes()
            + dsa_kv_vram_bytes
            + d_swa_kv.bytes()
            + d_idx_kpool.bytes()
            + d_idx_ivg_tail.bytes()
            + d_w_f16.bytes()
            + d_x_f16.bytes()
            + d_q8_act.bytes()
            + d_embed_stage.bytes()
            + d_ids.bytes()
            + d_pos.bytes()
            + d_phys_dsa.bytes()
            + d_phys_swa.bytes()
            + d_block_tables.bytes()
            + d_swa_rings.bytes()
            + d_seq_lens.bytes()
            + d_x.bytes()
            + d_x_logits.bytes()
            + d_cur.bytes()
            + d_post.bytes()
            + d_q_a.bytes()
            + d_qr.bytes()
            + d_q_b.bytes()
            + d_gate.bytes()
            + d_kv_a.bytes()
            + d_qa.bytes()
            + d_ctx.bytes()
            + d_attn_part_acc.bytes()
            + d_attn_part_m.bytes()
            + d_attn_part_l.bytes()
            + d_o_proj.bytes()
            + d_eng_raw.bytes()
            + d_eng_valid.bytes()
            + d_eng_er.bytes()
            + d_eng_kv.bytes()
            + d_mlp_g.bytes()
            + d_mlp_u.bytes()
            + d_mlp_h.bytes()
            + d_router_logits.bytes()
            + d_eids.bytes()
            + d_ew.bytes()
            + d_z_in.bytes()
            + d_z_out.bytes()
            + d_z_cpu.bytes()
            + d_y_pairs.bytes()
            + d_pos_of.bytes()
            + d_moe_descs.bytes()
            + d_gpu_tok_idx.bytes()
            + d_gpu_tok_w.bytes()
            + d_logits.bytes()
            + d_argmax.bytes()
            + d_compact_scratch.bytes()
            + d_idx_iq.bytes()
            + d_idx_iq_f16.bytes()
            + d_idx_hw.bytes()
            + d_idx_ik.bytes()
            + d_idx_scores.bytes()
            + d_idx_top_g.bytes()
            + d_dfly_top_g.bytes()
            + d_dfly_top_g_step.bytes()
            + d_dfly_top_g_pos.bytes()
            + d_swa_backup.bytes()
            + d_swa_backup_slots.bytes()
            + d_proj_scales.bytes()
            + ortho_vram_bytes
            + d_steer_bias.as_ref().map_or(0, CudaBuffer::bytes);

        let vram_cap_bytes = opts
            .vram_cap_mib
            .saturating_mul(1024 * 1024)
            .min(HY4G_VRAM_WATCHDOG_CAP_BYTES);
        let n_moe_layers = cfg.n_moe_layers();

        let mut raw_experts: Vec<Option<RawExpertHostRef>> =
            vec![None; n_moe_layers.saturating_mul(cfg.n_experts)];
        let mut max_expert_slot_bytes = 0usize;
        let mut max_r4_expert_bytes = 0usize;
        let mut sum_expert_slot_bytes = 0usize;
        let mut count_expert_slots = 0usize;
        let mut moe_layer_gguf_idx = vec![0usize; n_moe_layers];

        for il in 0..cfg.n_layers {
            if let (
                Some(ml),
                Hy4GgufFfnTensors::LatentMoe {
                    exps_gate,
                    exps_up,
                    exps_down,
                    ..
                },
            ) = (layers[il].moe_layer_idx, &tensors.layers[il].ffn)
            {
                moe_layer_gguf_idx[ml] = il;
                let g_rb = exps_gate
                    .ggml_type
                    .nbytes(cfg.latent_dim)
                    .map_err(|e| e.to_string())?;
                let u_rb = exps_up
                    .ggml_type
                    .nbytes(cfg.latent_dim)
                    .map_err(|e| e.to_string())?;
                let d_rb = exps_down
                    .ggml_type
                    .nbytes(cfg.ff_exp)
                    .map_err(|e| e.to_string())?;
                let g_exp = cfg.ff_exp * g_rb;
                let u_exp = cfg.ff_exp * u_rb;
                let d_exp = cfg.latent_dim * d_rb;
                let slot_need = align_up(g_exp, 256) + align_up(u_exp, 256) + align_up(d_exp, 256);
                max_expert_slot_bytes = max_expert_slot_bytes.max(slot_need);
                sum_expert_slot_bytes = sum_expert_slot_bytes.saturating_add(slot_need);
                count_expert_slots += 1;
                if KQuantR4Type::from_ggml(exps_gate.ggml_type).is_some()
                    && KQuantR4Type::from_ggml(exps_up.ggml_type).is_some()
                    && KQuantR4Type::from_ggml(exps_down.ggml_type).is_some()
                {
                    let g_r4 = r4_matrix_bytes(exps_gate.ggml_type, cfg.ff_exp, cfg.latent_dim)?;
                    let u_r4 = r4_matrix_bytes(exps_up.ggml_type, cfg.ff_exp, cfg.latent_dim)?;
                    let d_r4 = r4_matrix_bytes(exps_down.ggml_type, cfg.latent_dim, cfg.ff_exp)?;
                    let r4_slot =
                        align_up(g_r4, 256) + align_up(u_r4, 256) + align_up(d_r4, 256);
                    max_r4_expert_bytes = max_r4_expert_bytes.max(r4_slot);
                }
                for eid in 0..cfg.n_experts {
                    raw_experts[ml * cfg.n_experts + eid] = Some(RawExpertHostRef {
                        gate_off: eid * g_exp,
                        gate_len: g_exp,
                        gate_ty: exps_gate.ggml_type,
                        up_off: eid * u_exp,
                        up_len: u_exp,
                        up_ty: exps_up.ggml_type,
                        down_off: eid * d_exp,
                        down_len: d_exp,
                        down_ty: exps_down.ggml_type,
                    });
                }
            }
        }
        let avg_expert_bytes = if count_expert_slots > 0 {
            sum_expert_slot_bytes / count_expert_slots
        } else {
            0
        };

        let pcie_stage_bytes = max_r4_expert_bytes.max(max_expert_slot_bytes);
        let (d_pcie_stage, mut h_pcie_stage) = if pcie_stage_bytes > 0 {
            let d0 = ctx.alloc_bytes(pcie_stage_bytes)?;
            let d1 = ctx.alloc_bytes(pcie_stage_bytes)?;
            let h0 = ctx.alloc_pinned_bytes(pcie_stage_bytes)?;
            let h1 = ctx.alloc_pinned_bytes(pcie_stage_bytes)?;
            fixed_vram_bytes = fixed_vram_bytes.saturating_add(d0.bytes() + d1.bytes());
            ([Some(d0), Some(d1)], [Some(h0), Some(h1)])
        } else {
            ([None, None], [None, None])
        };

        let mut free_vram = vram_cap_bytes.saturating_sub(
            fixed_vram_bytes.saturating_add(HY4G_VRAM_RESERVE_BYTES),
        );

        let mut dfly: Option<Dfly21DevState> = None;
        let mut dfly_ctrl: Option<DflyAdaptiveController> = None;
        if opts.draft_mode != DraftMode::Off {
            if let Some(ref dpath) = opts.dfly21_path {
                let dweights = DFly21Weights::load(dpath, opts.dfly21_quant, &cfg)?;
                let est_dfly_bytes = dweights
                    .estimated_vram_bytes()
                    .saturating_add(64usize * 1024 * 1024);
                if drafter_fits(free_vram, est_dfly_bytes, avg_expert_bytes, n_moe_layers) {
                    let dev = Dfly21DevState::upload(
                        &ctx,
                        &stream,
                        &dweights,
                        max_swa_rings,
                        &layers,
                        &cfg,
                    )?;
                    let used = dev.vram_bytes();
                    fixed_vram_bytes = fixed_vram_bytes.saturating_add(used);
                    free_vram = free_vram.saturating_sub(used);
                    let base_k = opts.dfly_max_k.clamp(1, dweights.cfg.max_draft_k().max(1));
                    let exp_k = dweights.cfg.max_draft_k().clamp(base_k, DFLY_KMAX);
                    dfly_ctrl = Some(DflyAdaptiveController::new(
                        base_k,
                        exp_k,
                        opts.dfly_conf_threshold,
                        opts.deterministic,
                    ));
                    dfly = Some(dev);
                } else {
                    eprintln!(
                        "[ti-hy4-gguf] drafter_fits=false (free={:.1} MiB, dfly={:.1} MiB, min_experts={}x{:.2} MiB); disabling DFly2.1",
                        free_vram as f64 / (1024.0 * 1024.0),
                        est_dfly_bytes as f64 / (1024.0 * 1024.0),
                        n_moe_layers * 8,
                        avg_expert_bytes as f64 / (1024.0 * 1024.0),
                    );
                }
            }
        }

        let requested_exp_bytes = if opts.vram_experts_mib > 0 {
            opts.vram_experts_mib.saturating_mul(1024 * 1024).min(free_vram)
        } else {
            free_vram
        };
        let total_experts_all = n_moe_layers.saturating_mul(cfg.n_experts);
        let max_vram_slots = if max_expert_slot_bytes > 0 {
            (requested_exp_bytes / max_expert_slot_bytes).min(total_experts_all)
        } else {
            0
        };
        let dyn_slot_count =
            if opts.deterministic || opts.vcache_max_swaps == 0 || max_vram_slots == 0 {
                0
            } else {
                ((max_vram_slots as f32) * opts.vcache_frac.clamp(0.0, 0.8)) as usize
            };
        let static_slot_count = max_vram_slots.saturating_sub(dyn_slot_count);

        let vram_exp_alloc_bytes = max_vram_slots.saturating_mul(max_expert_slot_bytes);
        let (d_vram_experts, vram_exp_base) = if vram_exp_alloc_bytes > 0 {
            let buf = ctx.alloc_bytes(vram_exp_alloc_bytes)?;
            let ptr = buf.as_device_ptr();
            fixed_vram_bytes = fixed_vram_bytes.saturating_add(buf.bytes());
            (Some(buf), ptr)
        } else {
            (None, 0u64)
        };
        let (d_vprom_stage, h_vprom_stage) = if max_expert_slot_bytes > 0 && dyn_slot_count > 0 {
            let db = ctx.alloc_bytes(max_expert_slot_bytes)?;
            let hb = ctx.alloc_pinned_bytes(max_expert_slot_bytes)?;
            fixed_vram_bytes = fixed_vram_bytes.saturating_add(db.bytes());
            (Some(db), Some(hb))
        } else {
            (None, None)
        };

        let mut vcache = Hy4GgufVcache::new(
            n_moe_layers,
            cfg.n_experts,
            vram_exp_base,
            vram_exp_alloc_bytes,
            opts.vcache_decay,
            opts.vcache_hysteresis,
            if opts.deterministic {
                0
            } else {
                opts.vcache_max_swaps
            },
        );

        let ranked = rank_experts_general(
            n_moe_layers,
            cfg.n_experts,
            opts.expert_profile_path.as_deref(),
        );
        let mut is_static_mask = vec![false; total_experts_all];

        if let (Some(ref d_exp_buf), Some(ref d_stage), Some(ref mut h_stage)) =
            (&d_vram_experts, &d_pcie_stage[0], &mut h_pcie_stage[0])
        {
            let mut slot_cursor = 0usize;
            for &(ml, eid) in ranked.iter().take(static_slot_count) {
                let idx = ml * cfg.n_experts + eid;
                let Some(eref) = raw_experts[idx] else {
                    continue;
                };
                let il = moe_layer_gguf_idx[ml];
                let Hy4GgufFfnTensors::LatentMoe {
                    exps_gate,
                    exps_up,
                    exps_down,
                    ..
                } = &tensors.layers[il].ffn
                else {
                    continue;
                };
                let base_off = slot_cursor * max_expert_slot_bytes;
                let g_rel = 0usize;
                let u_rel = align_up(eref.gate_len, 256);
                let d_rel = u_rel + align_up(eref.up_len, 256);
                let total_slot_len = d_rel + eref.down_len;
                let g_off = base_off + g_rel;
                let u_off = base_off + u_rel;
                let d_off = base_off + d_rel;

                let g_soa = Hy4gMoeFmt::supports_soa16(eref.gate_ty)
                    && cfg.ff_exp % 16 == 0
                    && cfg.latent_dim % 256 == 0;
                let u_soa = Hy4gMoeFmt::supports_soa16(eref.up_ty)
                    && cfg.ff_exp % 16 == 0
                    && cfg.latent_dim % 256 == 0;
                let d_soa = Hy4gMoeFmt::supports_soa16(eref.down_ty)
                    && cfg.latent_dim % 16 == 0
                    && cfg.ff_exp % 256 == 0;
                let all_soa = g_soa && u_soa && d_soa;

                let h_mut = h_stage.as_mut_slice();
                read_gguf_slice_at(
                    &gguf,
                    &exps_gate.name,
                    eref.gate_off,
                    eref.gate_len,
                    &mut h_mut[g_rel..g_rel + eref.gate_len],
                )?;
                read_gguf_slice_at(
                    &gguf,
                    &exps_up.name,
                    eref.up_off,
                    eref.up_len,
                    &mut h_mut[u_rel..u_rel + eref.up_len],
                )?;
                read_gguf_slice_at(
                    &gguf,
                    &exps_down.name,
                    eref.down_off,
                    eref.down_len,
                    &mut h_mut[d_rel..d_rel + eref.down_len],
                )?;
                let h_ro = h_stage.as_slice();
                if all_soa {
                    d_stage.upload_at_async(0, &h_ro[..total_slot_len], &stream)?;
                    kernels.gguf.repack_soa16(
                        eref.gate_ty,
                        d_stage.as_device_ptr() + g_rel as u64,
                        d_exp_buf.as_device_ptr() + g_off as u64,
                        cfg.ff_exp,
                        cfg.latent_dim,
                        &stream,
                    )?;
                    kernels.gguf.repack_soa16(
                        eref.up_ty,
                        d_stage.as_device_ptr() + u_rel as u64,
                        d_exp_buf.as_device_ptr() + u_off as u64,
                        cfg.ff_exp,
                        cfg.latent_dim,
                        &stream,
                    )?;
                    kernels.gguf.repack_soa16(
                        eref.down_ty,
                        d_stage.as_device_ptr() + d_rel as u64,
                        d_exp_buf.as_device_ptr() + d_off as u64,
                        cfg.latent_dim,
                        cfg.ff_exp,
                        &stream,
                    )?;
                } else {
                    d_exp_buf.upload_at_async(base_off, &h_ro[..total_slot_len], &stream)?;
                }
                stream.synchronize()?;

                vcache.insert_static(
                    ml,
                    eid,
                    GgufVramExpertLoc {
                        gate_ptr: vram_exp_base + g_off as u64,
                        up_ptr: vram_exp_base + u_off as u64,
                        down_ptr: vram_exp_base + d_off as u64,
                        gate_dt: eref.gate_ty,
                        up_dt: eref.up_ty,
                        down_dt: eref.down_ty,
                        is_soa16: all_soa,
                        is_static: true,
                        slot_idx: slot_cursor,
                    },
                );
                is_static_mask[idx] = true;
                slot_cursor += 1;
            }
            for ds in 0..dyn_slot_count {
                let base_off = (slot_cursor + ds) * max_expert_slot_bytes;
                vcache.add_dynamic_slot(base_off, max_expert_slot_bytes);
            }
        }

        let mut zone_a_experts: Vec<Option<ZoneAExpertLoc>> = vec![None; total_experts_all];
        let mut r4_total_bytes = 0usize;
        let mut r4_plan: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        for ml in 0..n_moe_layers {
            for eid in 0..cfg.n_experts {
                let idx = ml * cfg.n_experts + eid;
                if is_static_mask[idx] {
                    continue;
                }
                let Some(eref) = raw_experts[idx] else {
                    continue;
                };
                if KQuantR4Type::from_ggml(eref.gate_ty).is_none()
                    || KQuantR4Type::from_ggml(eref.up_ty).is_none()
                    || KQuantR4Type::from_ggml(eref.down_ty).is_none()
                {
                    continue;
                }
                let g_b = r4_matrix_bytes(eref.gate_ty, cfg.ff_exp, cfg.latent_dim)?;
                let u_b = r4_matrix_bytes(eref.up_ty, cfg.ff_exp, cfg.latent_dim)?;
                let d_b = r4_matrix_bytes(eref.down_ty, cfg.latent_dim, cfg.ff_exp)?;
                r4_total_bytes = align_up(r4_total_bytes, 64) + g_b;
                r4_total_bytes = align_up(r4_total_bytes, 64) + u_b;
                r4_total_bytes = align_up(r4_total_bytes, 64) + d_b;
                r4_plan.push((ml, eid, g_b, u_b, d_b));
            }
        }

        let zone_a_cap_bytes = opts.zone_a_cap_mib.saturating_mul(1024 * 1024);
        let (zone_a_arena, zone_a_used_bytes) = if r4_total_bytes > 0 {
            let cap = align_up(r4_total_bytes, 4096);
            if cap > zone_a_cap_bytes {
                return Err(format!(
                    "Zone-A _R4 expert footprint {:.2} GiB exceeds zone_a_cap {:.2} GiB",
                    cap as f64 / (1024.0 * 1024.0 * 1024.0),
                    zone_a_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                ));
            }
            let mut arena = ZoneAKQuantArena::new(
                cap,
                zone_a_cap_bytes,
                opts.strict_node0,
                opts.hugetlb_1g,
            )?;
            struct R4FillMeta<'a> {
                name: &'a str,
                rel_off: usize,
                raw_len: usize,
                ty: GgmlType,
                rows: usize,
                cols: usize,
            }
            let mut all_slots: Vec<ZoneASlot> = Vec::with_capacity(r4_plan.len() * 3);
            let mut all_meta: Vec<R4FillMeta<'_>> = Vec::with_capacity(r4_plan.len() * 3);
            for &(ml, eid, g_b, u_b, d_b) in &r4_plan {
                let gs = arena.alloc_slot(g_b)?;
                let us = arena.alloc_slot(u_b)?;
                let ds = arena.alloc_slot(d_b)?;
                let idx = ml * cfg.n_experts + eid;
                let eref = raw_experts[idx].ok_or_else(|| "missing raw expert".to_string())?;
                zone_a_experts[idx] = Some(ZoneAExpertLoc {
                    gate_slot: gs,
                    up_slot: us,
                    down_slot: ds,
                    gate_ty: eref.gate_ty,
                    up_ty: eref.up_ty,
                    down_ty: eref.down_ty,
                });
                let il = moe_layer_gguf_idx[ml];
                let Hy4GgufFfnTensors::LatentMoe {
                    exps_gate,
                    exps_up,
                    exps_down,
                    ..
                } = &tensors.layers[il].ffn
                else {
                    return Err(format!("expected LatentMoe at layer {il}"));
                };
                all_slots.push(gs);
                all_meta.push(R4FillMeta {
                    name: &exps_gate.name,
                    rel_off: eref.gate_off,
                    raw_len: eref.gate_len,
                    ty: eref.gate_ty,
                    rows: cfg.ff_exp,
                    cols: cfg.latent_dim,
                });
                all_slots.push(us);
                all_meta.push(R4FillMeta {
                    name: &exps_up.name,
                    rel_off: eref.up_off,
                    raw_len: eref.up_len,
                    ty: eref.up_ty,
                    rows: cfg.ff_exp,
                    cols: cfg.latent_dim,
                });
                all_slots.push(ds);
                all_meta.push(R4FillMeta {
                    name: &exps_down.name,
                    rel_off: eref.down_off,
                    raw_len: eref.down_len,
                    ty: eref.down_ty,
                    rows: cfg.latent_dim,
                    cols: cfg.ff_exp,
                });
            }
            arena.fill_disjoint_slots_parallel(Some(&pool), &all_slots, |job_idx, dst| {
                let meta = &all_meta[job_idx];
                if let Some(full) = gguf.tensor_bytes(meta.name) {
                    let end = meta
                        .rel_off
                        .checked_add(meta.raw_len)
                        .ok_or_else(|| format!("R4 mmap offset overflow for '{}'", meta.name))?;
                    if end > full.len() {
                        return Err(format!(
                            "R4 mmap range {}..{} > {} for '{}'",
                            meta.rel_off,
                            end,
                            full.len(),
                            meta.name
                        ));
                    }
                    repack_kquant_to_r4_bytes(
                        meta.ty,
                        &full[meta.rel_off..end],
                        meta.rows,
                        meta.cols,
                        dst,
                    )
                } else {
                    let mut raw = vec![0u8; meta.raw_len];
                    read_gguf_slice_at(&gguf, meta.name, meta.rel_off, meta.raw_len, &mut raw)?;
                    repack_kquant_to_r4_bytes(meta.ty, &raw, meta.rows, meta.cols, dst)
                }
            })?;
            let used = arena.used_bytes();
            (Some(arena), used)
        } else {
            (None, 0)
        };

        let mut cpu_moe_scratch = KQuantMoeScratch::new();
        cpu_moe_scratch.reserve(
            cfg.n_experts,
            max_chunk,
            cfg.top_k,
            cfg.latent_dim,
            cfg.ff_exp,
        );

        let dfly_top_g_pos = vec![-1i32; max_swa_rings];
        let batched_suffix = (0..max_swa_rings)
            .map(|_| SuffixDrafter::new(1024))
            .collect();

        Ok(Self {
            cfg,
            tensors,
            gguf,
            engram,
            engram_cache,
            pool,
            kv_pool,
            prec: opts.prec,
            use_cuda_graphs: opts.use_cuda_graphs,
            gpu_greedy_argmax: opts.gpu_greedy_argmax,
            max_chunk,
            max_kv_tokens: opts.max_kv_tokens,
            hist1024_sampling: opts.hist1024_sampling,
            deterministic: opts.deterministic,
            total_vram_bytes: fixed_vram_bytes,
            zone_a_used_bytes,
            cublas,
            stream,
            stream_d2h,
            stream_vprom,
            ev_router_ready,
            ev_d2h_done,
            ev_zcpu_ready,
            ev_pcie_ready,
            ev_pcie_done,
            pcie_buf_in_use: [false, false],
            kernels,
            _d_trunk: d_trunk,
            layers,
            head,
            _d_dsa_kv: d_dsa_kv,
            _d_dsa_kv_host: d_dsa_kv_host,
            d_swa_kv,
            swa_ring_cap,
            swa_layer_stride,
            swa_slot_bytes: sb,
            d_swa_backup,
            d_swa_backup_slots,
            swa_snap_active: false,
            swa_snap_n_slots: 0,
            gpu_indexer_enabled,
            idx_kpool_q8,
            idx_max_g,
            _d_idx_kpool: d_idx_kpool,
            _d_idx_ivg_tail: d_idx_ivg_tail,
            d_idx_iq,
            d_idx_iq_f16,
            d_idx_hw,
            d_idx_ik,
            d_idx_scores,
            d_idx_top_g,
            d_dfly_top_g,
            d_dfly_top_g_step,
            d_dfly_top_g_pos,
            dfly_top_g_pos,
            dfly_top_g_stride,
            last_step_had_dfly_top_g: false,
            d_vram_experts,
            vcache,
            zone_a_arena,
            zone_a_experts,
            raw_experts,
            d_vprom_stage,
            h_vprom_stage,
            d_pcie_stage,
            h_pcie_stage,
            cpu_moe_scratch,
            embed_ty,
            embed_row_bytes,
            embed_host_owned,
            d_embed_stage,
            h_embed_stage,
            max_w_f16_elems,
            d_w_f16,
            d_x_f16,
            d_q8_act,
            d_ids,
            d_pos,
            d_phys_dsa,
            d_phys_swa,
            d_block_tables,
            d_swa_rings,
            d_seq_lens,
            bt_cap_rows,
            bt_shadow: vec![Vec::new(); bt_cap_rows],
            d_x,
            d_x_logits,
            d_cur,
            d_post,
            d_q_a,
            d_qr,
            d_q_b,
            d_gate,
            d_kv_a,
            d_qa,
            d_ctx,
            d_attn_part_acc,
            d_attn_part_m,
            d_attn_part_l,
            d_o_proj,
            d_eng_raw,
            d_eng_valid,
            d_eng_er,
            d_eng_kv,
            d_mlp_g,
            d_mlp_u,
            d_mlp_h,
            d_router_logits,
            d_eids,
            d_ew,
            d_z_in,
            d_z_out,
            d_z_cpu,
            d_y_pairs,
            d_pos_of,
            d_moe_descs,
            d_gpu_tok_idx,
            d_gpu_tok_w,
            d_logits,
            d_argmax,
            d_compact_scratch,
            h_ids,
            h_pos,
            h_phys_dsa,
            h_phys_swa,
            h_block_tables,
            h_swa_rings,
            h_seq_lens,
            h_eng_raw,
            h_eng_valid,
            h_eids,
            h_ew,
            h_z_in,
            h_z_cpu,
            h_pos_of,
            h_moe_descs,
            h_gpu_tok_idx,
            h_gpu_tok_w,
            h_compact_wire,
            h_argmax,
            decode_graphs: LruGraphCache::new(HY4G_DECODE_GRAPH_CACHE_CAP),
            decode_graph_hits: 0,
            decode_graph_captures: 0,
            ortho_layers,
            ortho_half_space,
            default_proj_scale,
            batch_proj_scales: Vec::with_capacity(max_chunk),
            batch_has_nonzero_proj_scale: false,
            d_proj_scales,
            d_steer_bias,
            default_steer_strength,
            batch_steer_strengths: Vec::with_capacity(max_chunk),
            batch_has_nonzero_steer: false,
            scratch_eng_row_ids: vec![0u64; sub * n_eng_cols],
            scratch_eng_valid_u8: vec![0u8; sub * n_eng_cols],
            scratch_cpu_eids: vec![-1i32; max_chunk * topk_alloc],
            scratch_cpu_ew: vec![0.0f32; max_chunk * topk_alloc],
            scratch_gpu_counts: vec![0usize; ne_alloc],
            scratch_gpu_offsets: vec![0usize; ne_alloc],
            scratch_gpu_cursor: vec![0usize; ne_alloc],
            scratch_gpu_eids: Vec::with_capacity(ne_alloc),
            scratch_gpu_tok_idx: vec![0i32; max_chunk * topk_alloc],
            scratch_gpu_tok_w: vec![0.0f32; max_chunk * topk_alloc],
            scratch_gpu_pair_idx: vec![0usize; max_chunk * topk_alloc],
            scratch_gpu_descs: Vec::with_capacity(HY4G_MAX_MOE_GROUPS),
            scratch_miss_counts: vec![0usize; ne_alloc],
            scratch_miss_eids: Vec::with_capacity(ne_alloc),
            scratch_miss_ranked: Vec::with_capacity(ne_alloc),
            scratch_pcie_mask: vec![0u8; ne_alloc],
            scratch_pcie_eids: Vec::with_capacity(ne_alloc),
            scratch_pcie_offsets: Vec::with_capacity(ne_alloc),
            scratch_pcie_counts: Vec::with_capacity(ne_alloc),
            expert_counts: vec![0u64; total_experts_all],
            record_profile_path: opts.record_profile_path,
            last_profile: StepProfile::default(),
            total_profile: StepProfile::default(),
            telemetry: Hy4PhaseTelemetry::default(),
            dfly,
            dfly_max_k: opts.dfly_max_k.clamp(1, DFLY_KMAX),
            dfly_conf_threshold: opts.dfly_conf_threshold,
            dfly_ctrl,
            batched_suffix,
            dfly_last_confs: [0.0f32; DFLY_KMAX],
            dfly_last_n_confs: 0,
            dfly_last_used_suffix: false,
            dfly_last_draft_ms: 0.0,
            last_step_m: 1,
            last_step_ms: 0.0,
            ctx,
        })
    }
}
