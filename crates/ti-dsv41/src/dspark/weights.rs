use std::path::Path;
use ti_cuda::{CudaBuffer, CudaContext, CudaStream};
use ti_format::gguf::{GgmlType, GgufModel};
use crate::cpu_iq::repack_r4::madvise_willneed;
use crate::cpu_iq::Dsv41CpuPool;
use crate::kv::{DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};
use crate::moe::LayerMoERef;
use crate::vcache::{fadvise_dontneed_file, fadvise_sequential_file, madvise_dontneed};
use super::config::{Dspark1017Config, DsparkGgufManifest, DsparkRuntimeFlags, DsparkTensorSpec, DSPARK_BLOCK_SIZE, DSPARK_MAIN_HIDDEN_DIM, DSPARK_NUM_LAYERS};
use super::scheduler::PrunedDraftVocab;

pub fn repack_bf16_to_f16_into(raw: &[u8], out: &mut Vec<u8>) {
    debug_assert_eq!(raw.len() & 1, 0);
    let n_elems = raw.len() >> 1;
    out.resize(n_elems * 2, 0);
    for i in 0..n_elems {
        let bf = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        let f = f32::from_bits((bf as u32) << 16);
        let clamped = if f.is_finite() && f.abs() > 65_504.0 {
            65_504.0f32.copysign(f)
        } else {
            f
        };
        let hb = f32_to_f16(clamped).to_le_bytes();
        out[2 * i] = hb[0];
        out[2 * i + 1] = hb[1];
    }
}

fn repack_bf16_to_f16_into_par(raw: &[u8], out: &mut Vec<u8>, pool: &Dsv41CpuPool) {
    debug_assert_eq!(raw.len() & 1, 0);
    let n_elems = raw.len() >> 1;
    if n_elems < 65_536 {
        repack_bf16_to_f16_into(raw, out);
        return;
    }
    out.resize(n_elems * 2, 0);
    const CHUNK_ELEMS: usize = 16_384;
    let n_chunks = (n_elems + CHUNK_ELEMS - 1) / CHUNK_ELEMS;
    struct Ctx {
        src: usize,
        dst: usize,
        n_elems: usize,
    }
    let ctx = Ctx {
        src: raw.as_ptr() as usize,
        dst: out.as_mut_ptr() as usize,
        n_elems,
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let i0 = ci * CHUNK_ELEMS;
        let i1 = (i0 + CHUNK_ELEMS).min(c.n_elems);
        // SAFETY: each chunk owns disjoint 2-byte BF16 input and F16 output ranges within raw and out.
        unsafe {
            let sp = c.src as *const u8;
            let dp = c.dst as *mut u8;
            for i in i0..i1 {
                let lo = *sp.add(2 * i);
                let hi = *sp.add(2 * i + 1);
                let bf = u16::from_le_bytes([lo, hi]);
                let f = f32::from_bits((bf as u32) << 16);
                let clamped = if f.is_finite() && f.abs() > 65_504.0 {
                    65_504.0f32.copysign(f)
                } else {
                    f
                };
                let hb = f32_to_f16(clamped).to_le_bytes();
                *dp.add(2 * i) = hb[0];
                *dp.add(2 * i + 1) = hb[1];
            }
        }
    });
}

pub fn repack_q8_0_to_f16_into(raw: &[u8], out: &mut Vec<u8>) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    out.resize(n_blks * 64, 0);
    for b in 0..n_blks {
        let src = &raw[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
        let dst = &mut out[b * 64..(b + 1) * 64];
        for i in 0..32 {
            let h = f32_to_f16(d * ((src[2 + i] as i8) as f32));
            let hb = h.to_le_bytes();
            dst[2 * i] = hb[0];
            dst[2 * i + 1] = hb[1];
        }
    }
}

pub fn repack_q8_0_to_soa_into(raw: &[u8], out: &mut Vec<u8>) {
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

pub fn repack_q8_0_grouped_to_soa_into(raw: &[u8], n_groups: usize, out: &mut Vec<u8>) {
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

fn repack_q8_0_to_f16_into_par(raw: &[u8], out: &mut Vec<u8>, pool: &Dsv41CpuPool) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    if n_blks < 2048 {
        repack_q8_0_to_f16_into(raw, out);
        return;
    }
    out.resize(n_blks * 64, 0);
    const CHUNK_BLKS: usize = 512;
    let n_chunks = (n_blks + CHUNK_BLKS - 1) / CHUNK_BLKS;
    struct Ctx {
        src: usize,
        dst: usize,
        n_blks: usize,
    }
    let ctx = Ctx {
        src: raw.as_ptr() as usize,
        dst: out.as_mut_ptr() as usize,
        n_blks,
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let b0 = ci * CHUNK_BLKS;
        let b1 = (b0 + CHUNK_BLKS).min(c.n_blks);
        // SAFETY: each chunk owns disjoint 34-byte input blocks and 64-byte output blocks.
        unsafe {
            let sp = c.src as *const u8;
            let dp = c.dst as *mut u8;
            for b in b0..b1 {
                let src = core::slice::from_raw_parts(sp.add(b * 34), 34);
                let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
                let dst = core::slice::from_raw_parts_mut(dp.add(b * 64), 64);
                for i in 0..32 {
                    let h = f32_to_f16(d * ((src[2 + i] as i8) as f32));
                    let hb = h.to_le_bytes();
                    dst[2 * i] = hb[0];
                    dst[2 * i + 1] = hb[1];
                }
            }
        }
    });
}

pub(super) fn repack_q8_0_to_soa_into_par(raw: &[u8], out: &mut Vec<u8>, pool: &Dsv41CpuPool) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    if n_blks < 4096 {
        repack_q8_0_to_soa_into(raw, out);
        return;
    }
    out.resize(raw.len(), 0);
    const CHUNK_BLKS: usize = 2048;
    let n_chunks = (n_blks + CHUNK_BLKS - 1) / CHUNK_BLKS;
    struct Ctx {
        src: usize,
        qs_dst: usize,
        d_dst: usize,
        n_blks: usize,
    }
    let ctx = Ctx {
        src: raw.as_ptr() as usize,
        qs_dst: out.as_mut_ptr() as usize,
        d_dst: (out.as_mut_ptr() as usize) + n_blks * 32,
        n_blks,
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let b0 = ci * CHUNK_BLKS;
        let b1 = (b0 + CHUNK_BLKS).min(c.n_blks);
        // SAFETY: each chunk writes disjoint qs and d ranges within out.
        unsafe {
            let sp = c.src as *const u8;
            let qp = c.qs_dst as *mut u8;
            let dp = c.d_dst as *mut u8;
            for b in b0..b1 {
                let s = sp.add(b * 34);
                core::ptr::copy_nonoverlapping(s, dp.add(b * 2), 2);
                core::ptr::copy_nonoverlapping(s.add(2), qp.add(b * 32), 32);
            }
        }
    });
}

fn repack_q8_0_grouped_to_soa_into_par(
    raw: &[u8],
    n_groups: usize,
    out: &mut Vec<u8>,
    pool: &Dsv41CpuPool,
) {
    if raw.len() < 256 * 1024 || n_groups <= 1 {
        repack_q8_0_grouped_to_soa_into(raw, n_groups, out);
        return;
    }
    debug_assert!(raw.len() % n_groups == 0);
    let grp_bytes = raw.len() / n_groups;
    debug_assert_eq!(grp_bytes % 34, 0);
    let n_blks_g = grp_bytes / 34;
    out.resize(raw.len(), 0);
    struct Ctx {
        src: usize,
        dst: usize,
        grp_bytes: usize,
        n_blks_g: usize,
    }
    let ctx = Ctx {
        src: raw.as_ptr() as usize,
        dst: out.as_mut_ptr() as usize,
        grp_bytes,
        n_blks_g,
    };
    pool.parallel_for(n_groups, &ctx, |c, g| {
        // SAFETY: each group owns a disjoint grp_bytes span in raw and out.
        unsafe {
            let sp = (c.src as *const u8).add(g * c.grp_bytes);
            let qp = (c.dst as *mut u8).add(g * c.grp_bytes);
            let dp = qp.add(c.n_blks_g * 32);
            for b in 0..c.n_blks_g {
                let s = sp.add(b * 34);
                core::ptr::copy_nonoverlapping(s, dp.add(b * 2), 2);
                core::ptr::copy_nonoverlapping(s.add(2), qp.add(b * 32), 32);
            }
        }
    });
}

pub(super) fn prefault_slice_pages_par(slice: &[u8], pool: &Dsv41CpuPool) -> u64 {
    if slice.len() < 2 * 1024 * 1024 {
        return prefault_slice_pages(slice);
    }
    madvise_willneed(slice.as_ptr(), slice.len());
    const STRIPE: usize = 4 * 1024 * 1024;
    let n_chunks = (slice.len() + STRIPE - 1) / STRIPE;
    struct Ctx {
        ptr: usize,
        len: usize,
    }
    let ctx = Ctx {
        ptr: slice.as_ptr() as usize,
        len: slice.len(),
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let start = ci * STRIPE;
        let end = (start + STRIPE).min(c.len);
        // SAFETY: slice remains live across parallel_for and read_volatile stays within [start, end).
        unsafe {
            let p = c.ptr as *const u8;
            let mut sum = 0u64;
            let mut off = start;
            while off < end {
                sum = sum.wrapping_add(core::ptr::read_volatile(p.add(off)) as u64);
                off += 4096;
            }
            if end > start {
                sum = sum.wrapping_add(core::ptr::read_volatile(p.add(end - 1)) as u64);
            }
            std::hint::black_box(sum);
        }
    });
    0
}

#[inline(never)]
pub(super) fn prefault_slice_pages(slice: &[u8]) -> u64 {
    if slice.is_empty() {
        return 0;
    }
    madvise_willneed(slice.as_ptr(), slice.len());
    let mut sum = 0u64;
    let mut off = 0usize;
    while off < slice.len() {
        // SAFETY: off < slice.len() so slice.as_ptr().add(off) is in-bounds and readable.
        sum = sum.wrapping_add(unsafe { core::ptr::read_volatile(slice.as_ptr().add(off)) } as u64);
        off += 4096;
    }
    sum = sum.wrapping_add(
        // SAFETY: slice is non-empty so slice.len() - 1 is the valid last byte offset.
        unsafe { core::ptr::read_volatile(slice.as_ptr().add(slice.len() - 1)) } as u64,
    );
    std::hint::black_box(sum)
}

#[derive(Clone, Copy, Debug)]
pub struct DsparkDevTensor {
    pub buf_idx: usize,
    pub ty: GgmlType,
    pub nbytes: usize,
    pub is_q8_0_soa: bool,
}

pub struct DsparkDeviceLayer {
    pub attn_norm: DsparkDevTensor,
    pub attn_sinks: DsparkDevTensor,
    pub wq_a: DsparkDevTensor,
    pub attn_q_a_norm: DsparkDevTensor,
    pub wq_b: DsparkDevTensor,
    pub wkv: DsparkDevTensor,
    pub attn_kv_a_norm: DsparkDevTensor,
    pub wo_a: DsparkDevTensor,
    pub wo_b: DsparkDevTensor,
    pub hc_attn_fn: DsparkDevTensor,
    pub hc_attn_base: DsparkDevTensor,
    pub hc_attn_scale: DsparkDevTensor,
    pub hc_ffn_fn: DsparkDevTensor,
    pub hc_ffn_base: DsparkDevTensor,
    pub hc_ffn_scale: DsparkDevTensor,
    pub ffn_norm: DsparkDevTensor,
    pub ffn_gate_inp: DsparkDevTensor,
    pub exp_probs_b: DsparkDevTensor,
    pub ffn_gate_shexp: DsparkDevTensor,
    pub ffn_up_shexp: DsparkDevTensor,
    pub ffn_down_shexp: DsparkDevTensor,
    pub routed_cpu: LayerMoERef,
}

pub struct Dspark1017Model {
    pub cfg: Dspark1017Config,
    pub manifest: DsparkGgufManifest,
    pub gguf: GgufModel,
    pub weight_bufs: Vec<CudaBuffer>,
    pub fc: DsparkDevTensor,
    pub enc_output_norm: DsparkDevTensor,
    pub output_norm: DsparkDevTensor,
    pub markov_w2: DsparkDevTensor,
    pub conf_proj_dev: DsparkDevTensor,
    pub conf_proj_host: Vec<f32>,
    pub markov_w1_ty: GgmlType,
    markov_w1_owned: Option<Vec<u8>>,
    pub layers: Vec<DsparkDeviceLayer>,
    pub mtp_kv_rings: [CudaBuffer; DSPARK_NUM_LAYERS],
    pub main_hidden_scratch: CudaBuffer,
    pub committed_seq_len: usize,
    pub total_vram_bytes: usize,
}

impl Dspark1017Model {
    pub fn load(
        ctx: &CudaContext,
        stream: &CudaStream,
        gguf_path: &Path,
    ) -> Result<Self, String> {
        Self::load_with_pruned_vocab(ctx, stream, gguf_path, None)
    }

    pub fn load_with_pruned_vocab(
        ctx: &CudaContext,
        stream: &CudaStream,
        gguf_path: &Path,
        pruned_vocab: Option<&PrunedDraftVocab>,
    ) -> Result<Self, String> {
        Self::load_with_pruned_vocab_preloaded(
            ctx,
            stream,
            gguf_path,
            pruned_vocab,
            None,
            false,
            DsparkRuntimeFlags::from_env_or_default(),
        )
    }

    pub(crate) fn load_with_pruned_vocab_preloaded(
        ctx: &CudaContext,
        stream: &CudaStream,
        gguf_path: &Path,
        pruned_vocab: Option<&PrunedDraftVocab>,
        mut preloaded_non_moe: Option<std::collections::BTreeMap<String, Vec<u8>>>,
        markov_w1_warm: bool,
        flags: DsparkRuntimeFlags,
    ) -> Result<Self, String> {
        let gguf = GgufModel::open(gguf_path).map_err(|e| e.to_string())?;
        let cfg = Dspark1017Config::from_gguf(&gguf).map_err(|e| e.to_string())?;
        let manifest = DsparkGgufManifest::from_gguf(&gguf, &cfg).map_err(|e| e.to_string())?;
        if preloaded_non_moe.is_none() {
            if let Some((f, _, _)) = gguf.tensor_file_loc(&manifest.fc.name) {
                if let Ok(meta) = f.metadata() {
                    fadvise_sequential_file(f, 0, meta.len() as usize);
                }
            }
        }

        let use_q8_soa = flags.use_q8_0_soa;
        let use_woa_f16 = flags.use_woa_f16;
        let n_threads = flags.cpu_threads;
        let load_pool = Dsv41CpuPool::global(n_threads);
        let mut uploaded_mmap_ranges: Vec<(*const u8, usize, String)> = Vec::new();
        let mut weight_bufs = Vec::new();
        let mut total_vram_bytes = 0usize;
        struct SyncStagingGuard<'a> {
            _bufs: Vec<Vec<u8>>,
            stream: &'a CudaStream,
            pending_dma: bool,
        }
        impl Drop for SyncStagingGuard<'_> {
            fn drop(&mut self) {
                if self.pending_dma {
                    let _ = self.stream.synchronize();
                }
            }
        }
        let mut staging = SyncStagingGuard {
            _bufs: Vec::new(),
            stream,
            pending_dma: false,
        };
        let mut upload_raw = |bytes: &[u8],
                              owned_src: Option<Vec<u8>>,
                              ty: GgmlType,
                              soa_groups: usize,
                              promote_f16: bool|
         -> Result<DsparkDevTensor, String> {
            let slice: &[u8] = owned_src.as_deref().unwrap_or(bytes);
            if promote_f16 && ty == GgmlType::BF16 && (slice.len() & 1) == 0 {
                let mut staged = Vec::new();
                repack_bf16_to_f16_into_par(slice, &mut staged, load_pool);
                let buf = ctx.alloc_bytes(staged.len())?;
                // SAFETY: staged is retained in staging._bufs and staging Drop synchronizes stream before freeing.
                unsafe {
                    buf.upload_at_async_raw(0, staged.as_ptr(), staged.len(), stream)?;
                }
                staging.pending_dma = true;
                staging._bufs.push(staged);
                let idx = weight_bufs.len();
                let nbytes = buf.bytes();
                total_vram_bytes += nbytes;
                weight_bufs.push(buf);
                return Ok(DsparkDevTensor {
                    buf_idx: idx,
                    ty: GgmlType::F16,
                    nbytes,
                    is_q8_0_soa: false,
                });
            }
            if promote_f16 && ty == GgmlType::Q8_0 && slice.len() % 34 == 0 {
                let mut staged = Vec::new();
                repack_q8_0_to_f16_into_par(slice, &mut staged, load_pool);
                let buf = ctx.alloc_bytes(staged.len())?;
                // SAFETY: staged is retained in staging._bufs and staging Drop synchronizes stream before freeing.
                unsafe {
                    buf.upload_at_async_raw(0, staged.as_ptr(), staged.len(), stream)?;
                }
                staging.pending_dma = true;
                staging._bufs.push(staged);
                let idx = weight_bufs.len();
                let nbytes = buf.bytes();
                total_vram_bytes += nbytes;
                weight_bufs.push(buf);
                return Ok(DsparkDevTensor {
                    buf_idx: idx,
                    ty: GgmlType::F16,
                    nbytes,
                    is_q8_0_soa: false,
                });
            }
            let can_soa = use_q8_soa && ty == GgmlType::Q8_0 && slice.len() % 34 == 0 && {
                if soa_groups <= 1 {
                    true
                } else {
                    slice.len() % soa_groups == 0
                        && (slice.len() / soa_groups) % 34 == 0
                        && (slice.len() / soa_groups) % 16 == 0
                }
            };
            let buf = ctx.alloc_bytes(slice.len())?;
            let nbytes = slice.len();
            if can_soa {
                let mut staged = Vec::new();
                if soa_groups <= 1 {
                    repack_q8_0_to_soa_into_par(slice, &mut staged, load_pool);
                } else {
                    repack_q8_0_grouped_to_soa_into_par(slice, soa_groups, &mut staged, load_pool);
                }
                // SAFETY: staged is retained in staging._bufs and staging Drop synchronizes stream before freeing.
                unsafe {
                    buf.upload_at_async_raw(0, staged.as_ptr(), staged.len(), stream)?;
                }
                staging.pending_dma = true;
                staging._bufs.push(staged);
            } else if let Some(vec_src) = owned_src {
                // SAFETY: vec_src is retained in staging._bufs and staging Drop synchronizes stream before freeing.
                unsafe {
                    buf.upload_at_async_raw(0, vec_src.as_ptr(), vec_src.len(), stream)?;
                }
                staging.pending_dma = true;
                staging._bufs.push(vec_src);
            } else {
                // SAFETY: slice points into gguf mmap which outlives staging, and staging Drop synchronizes stream before gguf unmaps.
                unsafe {
                    buf.upload_at_async_raw(0, slice.as_ptr(), slice.len(), stream)?;
                }
                staging.pending_dma = true;
            }
            let idx = weight_bufs.len();
            total_vram_bytes += buf.bytes();
            weight_bufs.push(buf);
            Ok(DsparkDevTensor {
                buf_idx: idx,
                ty,
                nbytes,
                is_q8_0_soa: can_soa,
            })
        };

        let conf_proj_host: Vec<f32> = if let Some(raw) = preloaded_non_moe
            .as_ref()
            .and_then(|m| m.get(&manifest.conf_proj.name))
        {
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        } else {
            let conf_raw = gguf
                .tensor_bytes(&manifest.conf_proj.name)
                .ok_or("missing conf_proj bytes")?;
            conf_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let mut upload = |spec: &DsparkTensorSpec,
                          soa_groups: usize,
                          promote_f16: bool|
         -> Result<DsparkDevTensor, String> {
            if let Some(owned) = preloaded_non_moe.as_mut().and_then(|m| m.remove(&spec.name)) {
                return upload_raw(&[], Some(owned), spec.ggml_type, soa_groups, promote_f16);
            }
            let bytes = gguf
                .tensor_bytes(&spec.name)
                .ok_or_else(|| format!("tensor '{}' not mmap'd in DSpark GGUF", spec.name))?;
            uploaded_mmap_ranges.push((bytes.as_ptr(), bytes.len(), spec.name.clone()));
            upload_raw(bytes, None, spec.ggml_type, soa_groups, promote_f16)
        };

        let fc = upload(&manifest.fc, 1, false)?;
        let enc_output_norm = upload(&manifest.enc_output_norm, 1, false)?;
        let output_norm = upload(&manifest.output_norm, 1, false)?;
        let conf_proj_dev = upload(&manifest.conf_proj, 1, false)?;
        let markov_w1_ty = manifest.markov_w1.ggml_type;

        let mut layers = Vec::with_capacity(cfg.block_count);
        for lm in &manifest.layers {
            let gate_b = gguf
                .tensor_bytes(&lm.ffn_gate_exps.name)
                .ok_or("missing DSpark gate_exps")?;
            let up_b = gguf
                .tensor_bytes(&lm.ffn_up_exps.name)
                .ok_or("missing DSpark up_exps")?;
            let down_b = gguf
                .tensor_bytes(&lm.ffn_down_exps.name)
                .ok_or("missing DSpark down_exps")?;

            let routed_cpu = LayerMoERef {
                gate_ptr: gate_b.as_ptr(),
                gate_ty: lm.ffn_gate_exps.ggml_type,
                gate_mat_bytes: gate_b.len() / cfg.n_expert,
                gate_fd: -1,
                gate_file_off: 0,
                up_ptr: up_b.as_ptr(),
                up_ty: lm.ffn_up_exps.ggml_type,
                up_mat_bytes: up_b.len() / cfg.n_expert,
                up_fd: -1,
                up_file_off: 0,
                down_ptr: down_b.as_ptr(),
                down_ty: lm.ffn_down_exps.ggml_type,
                down_mat_bytes: down_b.len() / cfg.n_expert,
                down_fd: -1,
                down_file_off: 0,
            };

            layers.push(DsparkDeviceLayer {
                attn_norm: upload(&lm.attn_norm, 1, false)?,
                attn_sinks: upload(&lm.attn_sinks, 1, false)?,
                wq_a: upload(&lm.wq_a, 1, false)?,
                attn_q_a_norm: upload(&lm.attn_q_a_norm, 1, false)?,
                wq_b: upload(&lm.wq_b, 1, false)?,
                wkv: upload(&lm.wkv, 1, false)?,
                attn_kv_a_norm: upload(&lm.attn_kv_a_norm, 1, false)?,
                wo_a: upload(
                    &lm.wo_a,
                    cfg.o_group_count,
                    use_woa_f16 || lm.wo_a.ggml_type == GgmlType::BF16,
                )?,
                wo_b: upload(&lm.wo_b, 1, false)?,
                hc_attn_fn: upload(&lm.hc_attn_fn, 1, false)?,
                hc_attn_base: upload(&lm.hc_attn_base, 1, false)?,
                hc_attn_scale: upload(&lm.hc_attn_scale, 1, false)?,
                hc_ffn_fn: upload(&lm.hc_ffn_fn, 1, false)?,
                hc_ffn_base: upload(&lm.hc_ffn_base, 1, false)?,
                hc_ffn_scale: upload(&lm.hc_ffn_scale, 1, false)?,
                ffn_norm: upload(&lm.ffn_norm, 1, false)?,
                ffn_gate_inp: upload(&lm.ffn_gate_inp, 1, false)?,
                exp_probs_b: upload(&lm.exp_probs_b, 1, false)?,
                ffn_gate_shexp: upload(&lm.ffn_gate_shexp, 1, false)?,
                ffn_up_shexp: upload(&lm.ffn_up_shexp, 1, false)?,
                ffn_down_shexp: upload(&lm.ffn_down_shexp, 1, false)?,
                routed_cpu,
            });
        }

        let ring_bytes = cfg.sliding_window * DSV41_HEAD_DIM * 2;
        drop(upload);
        let markov_w1_owned = preloaded_non_moe
            .as_mut()
            .and_then(|m| m.remove(&manifest.markov_w1.name));
        if markov_w1_owned.is_none() {
            let mw1_bytes = gguf
                .tensor_bytes(&manifest.markov_w1.name)
                .ok_or("missing markov_w1 bytes in host RAM")?;
            if flags.prefault_mmap && !markov_w1_warm {
                let _ = prefault_slice_pages_par(mw1_bytes, load_pool);
            }
        }
        let markov_w2_pre = preloaded_non_moe
            .as_mut()
            .and_then(|m| m.remove(&manifest.markov_w2.name));
        let markov_w2 = if let Some(pv) = pruned_vocab {
            let row_bytes = manifest
                .markov_w2
                .ggml_type
                .nbytes(cfg.markov_rank)
                .map_err(|e| e.to_string())?;
            let pruned_bytes = if let Some(ref pre) = markov_w2_pre {
                pv.extract_pruned_rows(pre, row_bytes)?
            } else {
                let raw = gguf
                    .tensor_bytes(&manifest.markov_w2.name)
                    .ok_or_else(|| {
                        format!(
                            "tensor '{}' not mmap'd in DSpark GGUF",
                            manifest.markov_w2.name
                        )
                    })?;
                uploaded_mmap_ranges.push((raw.as_ptr(), raw.len(), manifest.markov_w2.name.clone()));
                pv.extract_pruned_rows(raw, row_bytes)?
            };
            upload_raw(&[], Some(pruned_bytes), manifest.markov_w2.ggml_type, 1, false)?
        } else if let Some(pre) = markov_w2_pre {
            upload_raw(&[], Some(pre), manifest.markov_w2.ggml_type, 1, false)?
        } else {
            let raw = gguf
                .tensor_bytes(&manifest.markov_w2.name)
                .ok_or_else(|| {
                    format!(
                        "tensor '{}' not mmap'd in DSpark GGUF",
                        manifest.markov_w2.name
                    )
                })?;
            uploaded_mmap_ranges.push((raw.as_ptr(), raw.len(), manifest.markov_w2.name.clone()));
            upload_raw(raw, None, manifest.markov_w2.ggml_type, 1, false)?
        };
        drop(upload_raw);
        drop(preloaded_non_moe);
        let mtp_kv_rings = [
            ctx.alloc_bytes(ring_bytes)?,
            ctx.alloc_bytes(ring_bytes)?,
            ctx.alloc_bytes(ring_bytes)?,
        ];
        total_vram_bytes += 3 * ring_bytes;

        let main_hidden_scratch = ctx.alloc_bytes(DSV41_MAX_SPEC_M * DSPARK_MAIN_HIDDEN_DIM * 4)?;
        total_vram_bytes += main_hidden_scratch.bytes();

        stream.synchronize()?;
        staging.pending_dma = false;
        drop(staging);
        for (ptr, len, name) in uploaded_mmap_ranges {
            madvise_dontneed(ptr, len);
            if let Some((f, off, nbytes)) = gguf.tensor_file_loc(&name) {
                fadvise_dontneed_file(f, off, nbytes);
            }
        }
        Ok(Self {
            cfg,
            manifest,
            gguf,
            weight_bufs,
            fc,
            enc_output_norm,
            output_norm,
            markov_w2,
            conf_proj_dev,
            conf_proj_host,
            markov_w1_ty,
            markov_w1_owned,
            layers,
            mtp_kv_rings,
            main_hidden_scratch,
            committed_seq_len: 0,
            total_vram_bytes,
        })
    }

    pub fn reset_kv(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.committed_seq_len = 0;
        for r in &self.mtp_kv_rings {
            r.memset_zero_async(0, r.bytes(), stream)?;
        }
        Ok(())
    }

    pub fn lookup_markov_embed_f32(&self, token_id: i32, out: &mut [f32]) -> Result<(), String> {
        let raw = match self.markov_w1_owned.as_deref() {
            Some(v) => v,
            None => self
                .gguf
                .tensor_bytes(&self.manifest.markov_w1.name)
                .ok_or("missing markov_w1 bytes")?,
        };
        decode_markov_row_f32(
            raw,
            self.manifest.markov_w1.ggml_type,
            self.cfg.markov_rank,
            self.cfg.vocab_size,
            token_id,
            out,
        )
    }
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}

#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e16 = exp - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e16 + 13);
        return sign | (m as u16);
    }
    let round = ((mant >> 12) & 1) as u16;
    sign | (((e16 as u16) << 10) + ((mant >> 13) as u16) + round)
}

pub fn decode_markov_row_f32(
    raw: &[u8],
    ty: GgmlType,
    rank: usize,
    vocab_size: usize,
    token_id: i32,
    out: &mut [f32],
) -> Result<(), String> {
    if token_id < 0 || (token_id as usize) >= vocab_size {
        return Err(format!(
            "markov_w1 token_id {token_id} out of range 0..{vocab_size}"
        ));
    }
    if out.len() < rank {
        return Err(format!("markov output slice {} < rank {rank}", out.len()));
    }
    let tid = token_id as usize;
    match ty {
        GgmlType::F16 => {
            let row_bytes = rank * 2;
            let base = tid * row_bytes;
            let slice = &raw[base..base + row_bytes];
            for i in 0..rank {
                out[i] = f16_to_f32(u16::from_le_bytes([slice[2 * i], slice[2 * i + 1]]));
            }
            Ok(())
        }
        GgmlType::BF16 => {
            let row_bytes = rank * 2;
            let base = tid * row_bytes;
            let slice = &raw[base..base + row_bytes];
            for i in 0..rank {
                let u = u16::from_le_bytes([slice[2 * i], slice[2 * i + 1]]) as u32;
                out[i] = f32::from_bits(u << 16);
            }
            Ok(())
        }
        GgmlType::F32 => {
            let row_bytes = rank * 4;
            let base = tid * row_bytes;
            let slice = &raw[base..base + row_bytes];
            for i in 0..rank {
                out[i] = f32::from_le_bytes([
                    slice[4 * i],
                    slice[4 * i + 1],
                    slice[4 * i + 2],
                    slice[4 * i + 3],
                ]);
            }
            Ok(())
        }
        other => Err(format!("unsupported CPU markov_w1 dtype {other:?}")),
    }
}

pub fn pool_mhc_mean(inp_hc: &[f32], hc: usize, d: usize, out: &mut [f32]) {
    debug_assert_eq!(inp_hc.len(), hc * d);
    debug_assert_eq!(out.len(), d);
    let inv = 1.0f32 / (hc as f32);
    out.fill(0.0);
    for c in 0..hc {
        let stream = &inp_hc[c * d..(c + 1) * d];
        for i in 0..d {
            out[i] += stream[i];
        }
    }
    for v in out.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn build_dspark_block_inputs(
    anchor_tok: i32,
    anchor_pos: usize,
    mask_token_id: i32,
) -> ([i32; DSPARK_BLOCK_SIZE], [i32; DSPARK_BLOCK_SIZE]) {
    let ids = [
        anchor_tok,
        mask_token_id,
        mask_token_id,
        mask_token_id,
        mask_token_id,
    ];
    let pos = [
        anchor_pos as i32,
        (anchor_pos + 1) as i32,
        (anchor_pos + 2) as i32,
        (anchor_pos + 3) as i32,
        (anchor_pos + 4) as i32,
    ];
    (ids, pos)
}

#[inline]
pub fn plan_dspark_kv_injection(
    start_pos: usize,
    n_committed: usize,
    sliding_window: usize,
) -> (usize, usize, usize) {
    let take = n_committed.min(sliding_window);
    let local_off = n_committed - take;
    let first_pos = start_pos + local_off;
    (local_off, first_pos, take)
}

#[inline]
pub fn eval_confidence_head(
    conf_proj: &[f32],
    h_collapsed_unnormed: &[f32],
    markov_e: &[f32],
) -> f32 {
    let d = h_collapsed_unnormed.len();
    let r = markov_e.len();
    debug_assert_eq!(conf_proj.len(), d + r);
    let mut acc = 0.0f64;
    for i in 0..d {
        acc += (conf_proj[i] as f64) * (h_collapsed_unnormed[i] as f64);
    }
    for j in 0..r {
        acc += (conf_proj[d + j] as f64) * (markov_e[j] as f64);
    }
    let logit = acc.clamp(-40.0, 40.0);
    (1.0 / (1.0 + (-logit).exp())) as f32
}
