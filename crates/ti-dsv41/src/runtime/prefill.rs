use std::ffi::c_void;
use std::time::Instant;

use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaPinnedBuffer, CudaStream, CUBLAS_OP_N, CUBLAS_OP_T,
    CUDA_R_16F, CUDA_R_32F,
};
use ti_format::gguf::GgmlType;
use ti_format::ortho_proj::{apply_ortho_proj_layer_f32, validate_proj_strength};

use crate::config::{plan_dsv41_yoco_prefill, DSV41_YOCO_SPLIT_LAYER};
use crate::cpu_iq::Dsv41CpuPool;
use crate::dspark::DSPARK_CAPTURE_MAX_M;
use crate::engram::{
    engram_hash_sequence, gather_engram_rows_f32_typed, gather_engram_rows_pread_typed,
};
use crate::kv::{Dsv41KvCache, DSV41_COMP_STRIDE, DSV41_HEAD_DIM, DSV41_IDX_DIM};
use crate::vcache::{
    should_protect_warm_decode_from_prefill_scan, VcacheR4DmaHooks, VramExpertLoc,
};

use super::cuda_graphs::{DecodeGraphTarget, GraphCaptureState};
use super::decode::{choose_prefill_pcie_take, Dsv41HeadOutput, Dsv41HeadReadout};
use super::{
    align256, div_ceil, pin_mut_slice, pin_slice, DevWeight, Dsv41Runtime, ATTN_SUBCHUNK,
    BLOCK_Q8_1_BYTES, FP16_STAGE_BYTES, GPU_MOE_MAX_M, IDX_SUBCHUNK,
};

const CPU_MOE_WAVE_PAIR_CAP: usize = 16_384;

#[inline]
const fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn parallel_copy_f32(pool: &Dsv41CpuPool, src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    debug_assert_eq!(n, dst.len());
    if n < 65_536 {
        dst.copy_from_slice(src);
        return;
    }
    const CHUNK: usize = 32_768;
    let n_chunks = n.div_ceil(CHUNK);
    struct Ctx {
        src: usize,
        dst: usize,
        n: usize,
    }
    let ctx = Ctx {
        src: src.as_ptr() as usize,
        dst: dst.as_mut_ptr() as usize,
        n,
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let off = ci * CHUNK;
        let len = (c.n - off).min(CHUNK);
        // SAFETY: each chunk ci owns a disjoint [off..off+len) slice in src and dst.
        unsafe {
            core::ptr::copy_nonoverlapping(
                (c.src as *const f32).add(off),
                (c.dst as *mut f32).add(off),
                len,
            );
        }
    });
}

fn parallel_copy_i32(pool: &Dsv41CpuPool, src: &[i32], dst: &mut [i32]) {
    let n = src.len();
    debug_assert_eq!(n, dst.len());
    if n < 65_536 {
        dst.copy_from_slice(src);
        return;
    }
    const CHUNK: usize = 32_768;
    let n_chunks = n.div_ceil(CHUNK);
    struct Ctx {
        src: usize,
        dst: usize,
        n: usize,
    }
    let ctx = Ctx {
        src: src.as_ptr() as usize,
        dst: dst.as_mut_ptr() as usize,
        n,
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let off = ci * CHUNK;
        let len = (c.n - off).min(CHUNK);
        // SAFETY: each chunk ci owns a disjoint [off..off+len) slice in src and dst.
        unsafe {
            core::ptr::copy_nonoverlapping(
                (c.src as *const i32).add(off),
                (c.dst as *mut i32).add(off),
                len,
            );
        }
    });
}

fn parallel_add_assign_f32(pool: &Dsv41CpuPool, dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    debug_assert_eq!(n, src.len());
    if n < 65_536 {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
        return;
    }
    const CHUNK: usize = 32_768;
    let n_chunks = n.div_ceil(CHUNK);
    struct Ctx {
        dst: usize,
        src: usize,
        n: usize,
    }
    let ctx = Ctx {
        dst: dst.as_mut_ptr() as usize,
        src: src.as_ptr() as usize,
        n,
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let off = ci * CHUNK;
        let len = (c.n - off).min(CHUNK);
        // SAFETY: each chunk ci owns a disjoint [off..off+len) range in dst and read-only src.
        unsafe {
            let dp = (c.dst as *mut f32).add(off);
            let sp = (c.src as *const f32).add(off);
            for i in 0..len {
                *dp.add(i) += *sp.add(i);
            }
        }
    });
}

struct Phase1SlotCapture<'a> {
    ev_attn_ready: &'a CudaEvent,
    ev_attn_d2h_done: &'a CudaEvent,
    attn_dst_ptr: *mut f32,
    slot_tok_off: usize,
}

#[derive(Clone, Copy)]
struct Phase1MetaLayout {
    off_attn_post: usize,
    off_attn_comb: usize,
    off_pre_prev: usize,
    off_ffn_post: usize,
    off_ffn_comb: usize,
    total_f32: usize,
}

impl Phase1MetaLayout {
    fn new(chunk_cap: usize, hc: usize) -> Self {
        let hc_n = chunk_cap.saturating_mul(hc);
        let hcc_n = chunk_cap.saturating_mul(hc).saturating_mul(hc);
        let off_attn_post = 0;
        let off_attn_comb = align64(off_attn_post + hc_n);
        let off_pre_prev = align64(off_attn_comb + hcc_n);
        let off_ffn_post = align64(off_pre_prev + hc_n);
        let off_ffn_comb = align64(off_ffn_post + hc_n);
        let total_f32 = align64(off_ffn_comb + hcc_n);
        Self {
            off_attn_post,
            off_attn_comb,
            off_pre_prev,
            off_ffn_post,
            off_ffn_comb,
            total_f32,
        }
    }
}

#[derive(Clone, Copy)]
struct Phase1IdxLayout {
    off_topk: usize,
    off_cand: usize,
    total_i32: usize,
}

impl Phase1IdxLayout {
    fn new(chunk_cap: usize, idx_top_k: usize, need_topk: bool, cand_top_k: usize, need_cand: bool) -> Self {
        let topk_n = if need_topk { chunk_cap.saturating_mul(idx_top_k) } else { 0 };
        let cand_n = if need_cand { chunk_cap.saturating_mul(cand_top_k) } else { 0 };
        let off_topk = 0;
        let off_cand = align64(off_topk + topk_n);
        let total_i32 = align64(off_cand + cand_n);
        Self {
            off_topk,
            off_cand,
            total_i32,
        }
    }
}

struct LayerMajorScratch {
    span_cur: Vec<f32>,
    span_inp: Vec<f32>,
    span_shexp: Vec<f32>,
    span_cpu_moe_out: Vec<f32>,
    span_cpu_wave_tmp: Vec<f32>,
    span_pre_prev: Vec<f32>,
    span_ffn_post: Vec<f32>,
    span_ffn_comb: Vec<f32>,
    span_topk_idx: Vec<i32>,
    span_cand_blocks: Vec<i32>,
    meta_layout: Phase1MetaLayout,
    idx_layout: Phase1IdxLayout,
    pin_inp_s0b: Option<CudaPinnedBuffer>,
    pin_inp_s1: Option<CudaPinnedBuffer>,
    pin_moe_out_s1: Option<CudaPinnedBuffer>,
    pin_meta_h2d: Option<[CudaPinnedBuffer; 2]>,
    pin_meta_d2h: Option<[CudaPinnedBuffer; 2]>,
    pin_idx_h2d: Option<[CudaPinnedBuffer; 2]>,
    pin_idx_d2h: Option<[CudaPinnedBuffer; 2]>,
    pin_phase2_idxs: Option<CudaPinnedBuffer>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerMajorSpan {
    pub offset: usize,
    pub len: usize,
    pub n_chunks: usize,
}

pub fn plan_layer_major_prefill_spans(
    total_tokens: usize,
    max_chunk: usize,
    span_tokens: usize,
) -> Vec<LayerMajorSpan> {
    if total_tokens == 0 {
        return Vec::new();
    }
    let chunk_cap = max_chunk.max(1);
    let span_cap = span_tokens.max(chunk_cap);
    let mut out = Vec::with_capacity(total_tokens.div_ceil(span_cap));
    let mut off = 0usize;
    while off < total_tokens {
        let len = (total_tokens - off).min(span_cap);
        out.push(LayerMajorSpan {
            offset: off,
            len,
            n_chunks: len.div_ceil(chunk_cap),
        });
        off += len;
    }
    out
}

pub fn parse_mem_available_mib(meminfo: &str) -> Option<usize> {
    for line in meminfo.lines() {
        let rest = match line.strip_prefix("MemAvailable:") {
            Some(r) => r.trim_start(),
            None => continue,
        };
        let num_tok = rest.split_ascii_whitespace().next()?;
        let kb = num_tok.parse::<usize>().ok()?;
        return Some(kb / 1024);
    }
    None
}

fn detect_avail_ram_mib() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| parse_mem_available_mib(&s))
        .unwrap_or(4_096)
}

pub fn plan_gpu_row_slabs(capacities: &[usize], needed_rows: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    if needed_rows == 0 {
        return out;
    }
    let mut covered = 0usize;
    for (idx, &cap) in capacities.iter().enumerate() {
        if covered >= needed_rows {
            break;
        }
        if cap == 0 {
            continue;
        }
        let take = cap.min(needed_rows - covered);
        out.push((idx, covered, take));
        covered += take;
    }
    out
}

pub fn split_cpu_moe_waves(pair_lens: &[usize], max_pairs_per_wave: usize) -> Vec<(usize, usize)> {
    let mut waves = Vec::new();
    if pair_lens.is_empty() {
        return waves;
    }
    let cap = max_pairs_per_wave.max(1);
    let mut w0 = 0usize;
    while w0 < pair_lens.len() {
        let mut w1 = w0 + 1;
        let mut acc = pair_lens[w0];
        while w1 < pair_lens.len() && acc.saturating_add(pair_lens[w1]) <= cap {
            acc = acc.saturating_add(pair_lens[w1]);
            w1 += 1;
        }
        waves.push((w0, w1));
        w0 = w1;
    }
    waves
}

#[inline]
fn hc_post_row_inplace(
    cur_row: &[f32],
    res_row: &mut [f32],
    post_row: &[f32],
    comb_row: &[f32],
    hc: usize,
    dim: usize,
) {
    if hc == 4 {
        let p0 = post_row[0];
        let p1 = post_row[1];
        let p2 = post_row[2];
        let p3 = post_row[3];
        let c00 = comb_row[0];
        let c01 = comb_row[1];
        let c02 = comb_row[2];
        let c03 = comb_row[3];
        let c10 = comb_row[4];
        let c11 = comb_row[5];
        let c12 = comb_row[6];
        let c13 = comb_row[7];
        let c20 = comb_row[8];
        let c21 = comb_row[9];
        let c22 = comb_row[10];
        let c23 = comb_row[11];
        let c30 = comb_row[12];
        let c31 = comb_row[13];
        let c32 = comb_row[14];
        let c33 = comb_row[15];
        let (r0_s, rem1) = res_row.split_at_mut(dim);
        let (r1_s, rem2) = rem1.split_at_mut(dim);
        let (r2_s, r3_s) = rem2.split_at_mut(dim);
        for j in 0..dim {
            let cv = cur_row[j];
            let r0 = r0_s[j];
            let r1 = r1_s[j];
            let r2 = r2_s[j];
            let r3 = r3_s[j];
            r0_s[j] = p0 * cv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
            r1_s[j] = p1 * cv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
            r2_s[j] = p2 * cv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
            r3_s[j] = p3 * cv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;
        }
        return;
    }
    let mut tmp = vec![0.0f32; hc];
    for j in 0..dim {
        let cv = cur_row[j];
        for dst in 0..hc {
            let mut acc = post_row[dst] * cv;
            for src in 0..hc {
                acc += comb_row[src * hc + dst] * res_row[src * dim + j];
            }
            tmp[dst] = acc;
        }
        for dst in 0..hc {
            res_row[dst * dim + j] = tmp[dst];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_hc_post_inplace(
    cur: &[f32],
    residual: &mut [f32],
    post: &[f32],
    comb: &[f32],
    nt: usize,
    hc: usize,
    dim: usize,
    pool: Option<&Dsv41CpuPool>,
) {
    if nt == 0 || hc == 0 || dim == 0 {
        return;
    }
    debug_assert!(cur.len() >= nt * dim);
    debug_assert!(residual.len() >= nt * hc * dim);
    debug_assert!(post.len() >= nt * hc);
    debug_assert!(comb.len() >= nt * hc * hc);
    if let Some(p) = pool {
        if nt >= 32 {
            struct HcPostCtx {
                cur_ptr: usize,
                res_ptr: usize,
                post_ptr: usize,
                comb_ptr: usize,
                hc: usize,
                dim: usize,
            }
            let ctx = HcPostCtx {
                cur_ptr: cur.as_ptr() as usize,
                res_ptr: residual.as_mut_ptr() as usize,
                post_ptr: post.as_ptr() as usize,
                comb_ptr: comb.as_ptr() as usize,
                hc,
                dim,
            };
            // SAFETY: each token index t in 0..nt accesses disjoint slices of residual and read-only cur/post/comb.
            p.parallel_for(nt, &ctx, |c, t| unsafe {
                let cur_row = core::slice::from_raw_parts(
                    (c.cur_ptr as *const f32).add(t * c.dim),
                    c.dim,
                );
                let res_row = core::slice::from_raw_parts_mut(
                    (c.res_ptr as *mut f32).add(t * c.hc * c.dim),
                    c.hc * c.dim,
                );
                let post_row = core::slice::from_raw_parts(
                    (c.post_ptr as *const f32).add(t * c.hc),
                    c.hc,
                );
                let comb_row = core::slice::from_raw_parts(
                    (c.comb_ptr as *const f32).add(t * c.hc * c.hc),
                    c.hc * c.hc,
                );
                hc_post_row_inplace(cur_row, res_row, post_row, comb_row, c.hc, c.dim);
            });
            return;
        }
    }
    for t in 0..nt {
        hc_post_row_inplace(
            &cur[t * dim..(t + 1) * dim],
            &mut residual[t * hc * dim..(t + 1) * hc * dim],
            &post[t * hc..(t + 1) * hc],
            &comb[t * hc * hc..(t + 1) * hc * hc],
            hc,
            dim,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn combine_and_hc_post_row_inplace(
    shexp_row: &[f32],
    gpu_row: Option<&[f32]>,
    cpu_row: Option<&[f32]>,
    res_row: &mut [f32],
    post_row: &[f32],
    comb_row: &[f32],
    hc: usize,
    dim: usize,
) {
    if hc == 4 {
        let p0 = post_row[0];
        let p1 = post_row[1];
        let p2 = post_row[2];
        let p3 = post_row[3];
        let c00 = comb_row[0];
        let c01 = comb_row[1];
        let c02 = comb_row[2];
        let c03 = comb_row[3];
        let c10 = comb_row[4];
        let c11 = comb_row[5];
        let c12 = comb_row[6];
        let c13 = comb_row[7];
        let c20 = comb_row[8];
        let c21 = comb_row[9];
        let c22 = comb_row[10];
        let c23 = comb_row[11];
        let c30 = comb_row[12];
        let c31 = comb_row[13];
        let c32 = comb_row[14];
        let c33 = comb_row[15];
        let (r0_s, rem1) = res_row.split_at_mut(dim);
        let (r1_s, rem2) = rem1.split_at_mut(dim);
        let (r2_s, r3_s) = rem2.split_at_mut(dim);
        match (gpu_row, cpu_row) {
            (Some(g), Some(c)) => {
                for j in 0..dim {
                    let cv = (shexp_row[j] + g[j]) + c[j];
                    let r0 = r0_s[j];
                    let r1 = r1_s[j];
                    let r2 = r2_s[j];
                    let r3 = r3_s[j];
                    r0_s[j] = p0 * cv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
                    r1_s[j] = p1 * cv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
                    r2_s[j] = p2 * cv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
                    r3_s[j] = p3 * cv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;
                }
            }
            (Some(g), None) => {
                for j in 0..dim {
                    let cv = shexp_row[j] + g[j];
                    let r0 = r0_s[j];
                    let r1 = r1_s[j];
                    let r2 = r2_s[j];
                    let r3 = r3_s[j];
                    r0_s[j] = p0 * cv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
                    r1_s[j] = p1 * cv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
                    r2_s[j] = p2 * cv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
                    r3_s[j] = p3 * cv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;
                }
            }
            (None, Some(c)) => {
                for j in 0..dim {
                    let cv = shexp_row[j] + c[j];
                    let r0 = r0_s[j];
                    let r1 = r1_s[j];
                    let r2 = r2_s[j];
                    let r3 = r3_s[j];
                    r0_s[j] = p0 * cv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
                    r1_s[j] = p1 * cv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
                    r2_s[j] = p2 * cv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
                    r3_s[j] = p3 * cv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;
                }
            }
            (None, None) => {
                for j in 0..dim {
                    let cv = shexp_row[j];
                    let r0 = r0_s[j];
                    let r1 = r1_s[j];
                    let r2 = r2_s[j];
                    let r3 = r3_s[j];
                    r0_s[j] = p0 * cv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
                    r1_s[j] = p1 * cv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
                    r2_s[j] = p2 * cv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
                    r3_s[j] = p3 * cv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;
                }
            }
        }
        return;
    }
    let mut tmp = vec![0.0f32; hc];
    for j in 0..dim {
        let mut cv = shexp_row[j];
        if let Some(g) = gpu_row {
            cv += g[j];
        }
        if let Some(c) = cpu_row {
            cv += c[j];
        }
        for dst in 0..hc {
            let mut acc = post_row[dst] * cv;
            for src in 0..hc {
                acc += comb_row[src * hc + dst] * res_row[src * dim + j];
            }
            tmp[dst] = acc;
        }
        for dst in 0..hc {
            res_row[dst * dim + j] = tmp[dst];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_combine_and_hc_post_inplace(
    shexp: &[f32],
    gpu_moe: Option<&[f32]>,
    cpu_moe: Option<&[f32]>,
    residual: &mut [f32],
    post: &[f32],
    comb: &[f32],
    nt: usize,
    hc: usize,
    dim: usize,
    pool: Option<&Dsv41CpuPool>,
) {
    if nt == 0 || hc == 0 || dim == 0 {
        return;
    }
    debug_assert!(shexp.len() >= nt * dim);
    debug_assert!(residual.len() >= nt * hc * dim);
    debug_assert!(post.len() >= nt * hc);
    debug_assert!(comb.len() >= nt * hc * hc);
    if let Some(p) = pool {
        if nt >= 32 {
            struct CombineHcCtx {
                sh_ptr: usize,
                gpu_ptr: usize,
                cpu_ptr: usize,
                res_ptr: usize,
                post_ptr: usize,
                comb_ptr: usize,
                hc: usize,
                dim: usize,
            }
            let ctx = CombineHcCtx {
                sh_ptr: shexp.as_ptr() as usize,
                gpu_ptr: gpu_moe.map_or(0, |s| s.as_ptr() as usize),
                cpu_ptr: cpu_moe.map_or(0, |s| s.as_ptr() as usize),
                res_ptr: residual.as_mut_ptr() as usize,
                post_ptr: post.as_ptr() as usize,
                comb_ptr: comb.as_ptr() as usize,
                hc,
                dim,
            };
            // SAFETY: each token t in 0..nt owns disjoint slices of residual and reads valid slices of shexp/gpu/cpu/post/comb.
            p.parallel_for(nt, &ctx, |c, t| unsafe {
                let sh_row = core::slice::from_raw_parts(
                    (c.sh_ptr as *const f32).add(t * c.dim),
                    c.dim,
                );
                let g_row = if c.gpu_ptr != 0 {
                    Some(core::slice::from_raw_parts(
                        (c.gpu_ptr as *const f32).add(t * c.dim),
                        c.dim,
                    ))
                } else {
                    None
                };
                let c_row = if c.cpu_ptr != 0 {
                    Some(core::slice::from_raw_parts(
                        (c.cpu_ptr as *const f32).add(t * c.dim),
                        c.dim,
                    ))
                } else {
                    None
                };
                let res_row = core::slice::from_raw_parts_mut(
                    (c.res_ptr as *mut f32).add(t * c.hc * c.dim),
                    c.hc * c.dim,
                );
                let post_row = core::slice::from_raw_parts(
                    (c.post_ptr as *const f32).add(t * c.hc),
                    c.hc,
                );
                let comb_row = core::slice::from_raw_parts(
                    (c.comb_ptr as *const f32).add(t * c.hc * c.hc),
                    c.hc * c.hc,
                );
                combine_and_hc_post_row_inplace(
                    sh_row, g_row, c_row, res_row, post_row, comb_row, c.hc, c.dim,
                );
            });
            return;
        }
    }
    for t in 0..nt {
        let g_row = gpu_moe.map(|g| &g[t * dim..(t + 1) * dim]);
        let c_row = cpu_moe.map(|c| &c[t * dim..(t + 1) * dim]);
        combine_and_hc_post_row_inplace(
            &shexp[t * dim..(t + 1) * dim],
            g_row,
            c_row,
            &mut residual[t * hc * dim..(t + 1) * hc * dim],
            &post[t * hc..(t + 1) * hc],
            &comb[t * hc * hc..(t + 1) * hc * hc],
            hc,
            dim,
        );
    }
}

#[derive(Clone, Copy)]
enum GpuSlabBuf {
    InpBufTail,
    CurF32,
    DevMoeOut,
    Q,
    AttnOut,
    HcFlat,
    TopkIdx,
    CandBlocks,
    IdxScores,
    DevLogits,
    IqBuf,
    Oa,
    ShexpGate,
    ShexpUp,
    Qr,
}

impl GpuSlabBuf {
    fn buffer<'a>(self, rt: &'a Dsv41Runtime) -> &'a CudaBuffer {
        match self {
            Self::InpBufTail => &rt.inp_buf,
            Self::CurF32 => &rt.cur_f32,
            Self::DevMoeOut => &rt.dev_moe_out,
            Self::Q => &rt.q,
            Self::AttnOut => &rt.attn_out,
            Self::HcFlat => &rt.hc_flat,
            Self::TopkIdx => &rt.topk_idx,
            Self::CandBlocks => &rt.cand_blocks,
            Self::IdxScores => &rt.idx_scores,
            Self::DevLogits => &rt.dev_logits,
            Self::IqBuf => &rt.iq_buf,
            Self::Oa => &rt.oa,
            Self::ShexpGate => &rt.shexp_gate,
            Self::ShexpUp => &rt.shexp_up,
            Self::Qr => &rt.qr,
        }
    }
}

#[derive(Clone, Copy)]
struct GpuRowSlab {
    buf: GpuSlabBuf,
    byte_off: usize,
    dev_ptr: u64,
    start_row: usize,
    n_rows: usize,
}

pub(super) struct PrefillProfileState {
    ev_sub: Vec<[CudaEvent; 6]>,
    ev_tail: Option<[CudaEvent; 4]>,
    ev_pool: Vec<CudaEvent>,
    spans: Vec<(u8, usize, usize)>,
    spans_used: usize,
    pre_ms: f64,
    idx_ms: f64,
    attn_ms: f64,
    post_ms: f64,
    sh_ms: f64,
    moe_gpu_ms: f64,
    cpu_add_ms: f64,
    ffn_ms: f64,
}

impl PrefillProfileState {
    pub(super) fn new(ctx: &CudaContext, enabled: bool, n_subchunks: usize) -> Result<Self, String> {
        let ev_sub = if enabled {
            let mut v = Vec::with_capacity(n_subchunks);
            for _ in 0..n_subchunks {
                v.push([
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                ]);
            }
            v
        } else {
            Vec::new()
        };
        let ev_tail = if enabled {
            Some([
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
            ])
        } else {
            None
        };
        Ok(Self {
            ev_sub,
            ev_tail,
            ev_pool: Vec::new(),
            spans: Vec::new(),
            spans_used: 0,
            pre_ms: 0.0,
            idx_ms: 0.0,
            attn_ms: 0.0,
            post_ms: 0.0,
            sh_ms: 0.0,
            moe_gpu_ms: 0.0,
            cpu_add_ms: 0.0,
            ffn_ms: 0.0,
        })
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.ev_tail.is_some()
    }

    pub(super) fn begin_span(
        &mut self,
        phase: u8,
        ctx: &CudaContext,
        stream: &CudaStream,
    ) -> Result<Option<usize>, String> {
        if self.ev_tail.is_none() {
            return Ok(None);
        }
        let sidx = self.spans_used;
        let e0 = sidx * 2;
        let e1 = e0 + 1;
        while self.ev_pool.len() <= e1 {
            self.ev_pool.push(ctx.new_event()?);
        }
        if sidx < self.spans.len() {
            self.spans[sidx] = (phase, e0, e1);
        } else {
            self.spans.push((phase, e0, e1));
        }
        self.spans_used = sidx + 1;
        self.ev_pool[e0].record(stream)?;
        Ok(Some(sidx))
    }

    pub(super) fn end_span(&self, token: Option<usize>, stream: &CudaStream) -> Result<(), String> {
        if let Some(sidx) = token {
            let (_, _, e1) = self.spans[sidx];
            self.ev_pool[e1].record(stream)?;
        }
        Ok(())
    }

    pub(super) fn record_sub(&self, sub_idx: usize, slot: usize, stream: &CudaStream) -> Result<(), String> {
        if !self.ev_sub.is_empty() {
            self.ev_sub[sub_idx][slot].record(stream)?;
        }
        Ok(())
    }

    pub(super) fn record_tail(&self, slot: usize, stream: &CudaStream) -> Result<(), String> {
        if let Some(ref ev) = self.ev_tail {
            ev[slot].record(stream)?;
        }
        Ok(())
    }

    pub(super) fn finish_layer(
        &mut self,
        n_subchunks: usize,
        hoist_shexp: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if let Some(ref ev) = self.ev_tail {
            ev[3].record(stream)?;
            stream.synchronize()?;
            if self.spans_used > 0 {
                for &(phase, e0, e1) in &self.spans[..self.spans_used] {
                    let ms = self.ev_pool[e1].elapsed_ms_since(&self.ev_pool[e0])? as f64;
                    match phase {
                        0 => self.pre_ms += ms,
                        1 => self.idx_ms += ms,
                        2 => self.attn_ms += ms,
                        3 => self.post_ms += ms,
                        4 => self.sh_ms += ms,
                        _ => {}
                    }
                }
                self.spans_used = 0;
            } else {
                for s in 0..n_subchunks {
                    self.pre_ms += self.ev_sub[s][1].elapsed_ms_since(&self.ev_sub[s][0])? as f64;
                    self.idx_ms += self.ev_sub[s][2].elapsed_ms_since(&self.ev_sub[s][1])? as f64;
                    self.attn_ms += self.ev_sub[s][3].elapsed_ms_since(&self.ev_sub[s][2])? as f64;
                    self.post_ms += self.ev_sub[s][4].elapsed_ms_since(&self.ev_sub[s][3])? as f64;
                    self.sh_ms += self.ev_sub[s][5].elapsed_ms_since(&self.ev_sub[s][4])? as f64;
                }
                if hoist_shexp {
                    self.sh_ms += ev[0].elapsed_ms_since(&self.ev_sub[n_subchunks - 1][5])? as f64;
                }
            }
            self.moe_gpu_ms += ev[1].elapsed_ms_since(&ev[0])? as f64;
            self.cpu_add_ms += ev[2].elapsed_ms_since(&ev[1])? as f64;
            self.ffn_ms += ev[3].elapsed_ms_since(&ev[2])? as f64;
        }
        Ok(())
    }

    pub(super) fn report(&self, nt: usize, start_pos: usize) {
        if self.ev_tail.is_some() {
            let tot = self.pre_ms
                + self.idx_ms
                + self.attn_ms
                + self.post_ms
                + self.sh_ms
                + self.moe_gpu_ms
                + self.cpu_add_ms
                + self.ffn_ms;
            eprintln!(
                "  [pf-gpu nt={nt} pos={start_pos}] tot={:.2}s | pre={:.2}s idx={:.2}s attn={:.2}s post={:.2}s sh={:.2}s | moe_gpu+pcie={:.2}s cpu_tail+add={:.2}s ffn_post={:.2}s",
                tot / 1000.0,
                self.pre_ms / 1000.0,
                self.idx_ms / 1000.0,
                self.attn_ms / 1000.0,
                self.post_ms / 1000.0,
                self.sh_ms / 1000.0,
                self.moe_gpu_ms / 1000.0,
                self.cpu_add_ms / 1000.0,
                self.ffn_ms / 1000.0
            );
        }
    }
}

impl Dsv41Runtime {
    pub(super) fn prefetch_engram_slot(
        &mut self,
        ei: usize,
        history: &[i32],
        start_pos: usize,
        nt: usize,
    ) -> Result<(), String> {
        let n_cols = self.cfg.ple_n_heads;
        let h_dim = self.cfg.ple_head_dim;
        self.ev_engram_ready[ei].synchronize()?;
        engram_hash_sequence(
            &self.cfg,
            ei,
            &history[..start_pos + nt],
            start_pos,
            &mut self.host_engram_ids[..nt * n_cols],
        );
        // SAFETY: ev_engram_ready[ei] just synchronized and pin_engram_rows[ei] holds >= nt * n_cols * h_dim f32s.
        let eng_out = unsafe { pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], nt * n_cols * h_dim) };
        let eng_ty = self.engram_ty.unwrap_or(GgmlType::IQ4_NL);
        if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
            gather_engram_rows_f32_typed(
                engram_tbl,
                eng_ty,
                h_dim,
                &self.host_engram_ids[..nt * n_cols],
                eng_out,
            )
            .map_err(|e| format!("engram gather failed: {e}"))?;
        } else if let Some((file, base_off, _)) = self.model.tensor_file_loc("per_layer_token_embd.weight") {
            gather_engram_rows_pread_typed(
                file,
                base_off,
                eng_ty,
                h_dim,
                &self.host_engram_ids[..nt * n_cols],
                eng_out,
                if nt >= 64 { Some(self.pool) } else { None },
            )
            .map_err(|e| format!("engram pread failed: {e}"))?;
        }
        self.engram_rows_dev[ei].upload_at_async(0, eng_out, &self.stream_pcie)?;
        self.record_engram_dax_bytes(nt * n_cols, h_dim);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add((nt * n_cols * h_dim * 4) as u64);
        self.ev_engram_ready[ei].record(&self.stream_pcie)?;
        Ok(())
    }

    pub(super) fn launch_engram_gpu(&self, il: usize, ei: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        self.launch_engram_gpu_at(il, ei, self.inp_buf.as_device_ptr(), sub0, sub_m)
    }

    pub(super) fn launch_engram_gpu_at(
        &self,
        il: usize,
        ei: usize,
        inp_base: u64,
        sub0: usize,
        sub_m: usize,
    ) -> Result<(), String> {
        let (ekv, egate) = match (self.layers[il].engram_kv, self.layers[il].engram_gate) {
            (Some(a), Some(b)) => (a, b),
            _ => return Ok(()),
        };
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        self.matmul(ekv, self.engram_rows_dev[ei].as_device_ptr(), self.engram_kv_proj.as_device_ptr(), sub_m, false)?;
        if self.lora_active {
            if let Some(ref pair) = self.layers[il].engram_kv_lora {
                pair.apply_f32(
                    &self.lora_ptx,
                    self.engram_rows_dev[ei].as_device_ptr(),
                    self.engram_kv_proj.as_device_ptr(),
                    self.lora_scales_ptr(sub0),
                    sub_m,
                    &self.stream,
                )?;
            }
        }
        let mut x = inp_base + (sub0 * hc * d * 4) as u64;
        let mut kvp = self.engram_kv_proj.as_device_ptr();
        let mut eg = self.weight_bufs[egate.buf_idx].as_device_ptr();
        let mut nt_i = sub_m as i32;
        let mut hc_i = hc as i32;
        let mut d_i = d as i32;
        let mut eps = self.cfg.rms_eps;
        // SAFETY: inp_buf, engram_kv_proj, and egate weight device pointers match k_engram_apply ABI.
        unsafe {
            self.kernels.engram_apply.launch(
                (hc as u32, sub_m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut kvp as *mut _ as *mut c_void,
                    &mut eg as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_layer_shexp_batched(&self, il: usize, nt: usize) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let mat_bytes = align256(ff_exp * d * 2);
        debug_assert!(mat_bytes * 3 <= FP16_STAGE_BYTES);

        let wg_f16 = self.w_f16_stage.as_device_ptr();
        let wu_f16 = wg_f16 + mat_bytes as u64;
        let wd_f16 = wu_f16 + mat_bytes as u64;
        self.dequant_weight_f16(lyr.ffn_gate_shexp, wg_f16)?;
        self.dequant_weight_f16(lyr.ffn_up_shexp, wu_f16)?;
        self.dequant_weight_f16(lyr.ffn_down_shexp, wd_f16)?;

        let xf_p = self.x_f16_stage.as_device_ptr();
        let clamp = self.cfg.swiglu_clamp_shexp[il];
        let mut s0 = 0usize;
        while s0 < nt {
            let sm = (nt - s0).min(ATTN_SUBCHUNK);
            let cur_ptr = self.cur_f32.as_device_ptr() + (s0 * d * 4) as u64;
            let out_ptr = self.dev_moe_out.as_device_ptr() + (s0 * d * 4) as u64;

            self.f32_to_f16(cur_ptr, xf_p, sm * d)?;
            self._cublas.gemm_f16_tn_f32(wg_f16, xf_p, self.shexp_gate.as_device_ptr(), sm, ff_exp, d, &self.stream)?;
            self._cublas.gemm_f16_tn_f32(wu_f16, xf_p, self.shexp_up.as_device_ptr(), sm, ff_exp, d, &self.stream)?;

            let n_swi = sm * ff_exp;
            let mut g_p = self.shexp_gate.as_device_ptr();
            let mut u_p = self.shexp_up.as_device_ptr();
            let mut o_p = xf_p;
            let mut n_i = n_swi as i32;
            let mut cl = clamp;
            // SAFETY: shexp_gate/shexp_up hold >= n_swi f32s and xf_p holds >= n_swi f16s.
            unsafe {
                self.kernels.swiglu_clamp_f16.launch(
                    (div_ceil((n_swi + 3) / 4, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g_p as *mut _ as *mut c_void,
                        &mut u_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut cl as *mut _ as *mut c_void,
                    ],
                )?;
            }

            self._cublas.gemm_f16_tn_f32(wd_f16, xf_p, out_ptr, sm, d, ff_exp, &self.stream)?;
            if self.lora_active {
                if let Some(ref pair) = lyr.ffn_down_shexp_lora {
                    pair.apply_f16(
                        &self.lora_ptx,
                        xf_p,
                        out_ptr,
                        self.lora_scales_ptr(s0),
                        sm,
                        &self.stream,
                    )?;
                }
            }
            s0 += sm;
        }
        Ok(())
    }

    pub(super) fn launch_iq_expert_m(
        &self,
        loc: VramExpertLoc,
        m_exp: usize,
        idxs_p: u64,
        wts_p: u64,
        clamp: f32,
        is_soa: bool,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let step = if m_exp <= 16 { 8 } else { GPU_MOE_MAX_M };
        for ch0 in (0..m_exp).step_by(step) {
            let sub_m = (m_exp - ch0).min(step);
            let sub_idxs = idxs_p + (ch0 * 4) as u64;
            let sub_wts = wts_p + (ch0 * 4) as u64;
            let (x_in_ptr, is_q8, x_pre_f16) = if sub_m <= 8 {
                let mut src_p = self.cur_f32.as_device_ptr();
                let mut dst_p = self.gpu_moe_x_tmp.as_device_ptr();
                let mut rp = sub_idxs;
                let mut m_i = sub_m as i32;
                let mut d_i = d as i32;
                // SAFETY: cur_f32, gpu_moe_x_tmp, and sub_idxs satisfy k_gather_rows_f32 ABI.
                unsafe {
                    self.kernels.gather_rows_f32.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut rp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                self.quantize_q8_1(self.gpu_moe_x_tmp.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
                (self.gpu_moe_q8_x.as_device_ptr(), true, false)
            } else {
                let mut src_p = self.cur_f32.as_device_ptr();
                let mut dst_p = self.x_f16_stage.as_device_ptr();
                let mut rp = sub_idxs;
                let mut m_i = sub_m as i32;
                let mut d_i = d as i32;
                // SAFETY: cur_f32, x_f16_stage (>= GPU_MOE_MAX_M * d f16s), and sub_idxs match k_gather_rows_f16 ABI.
                unsafe {
                    self.kernels.gather_rows_f16.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut rp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                (self.x_f16_stage.as_device_ptr(), false, true)
            };
            self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, x_in_ptr, is_q8, x_pre_f16, self.gpu_moe_gate.as_device_ptr(), sub_m, ff_exp, d, is_soa)?;
            self.matmul_iq_vram(loc.up_ty, loc.up_ptr, x_in_ptr, is_q8, x_pre_f16, self.gpu_moe_up.as_device_ptr(), sub_m, ff_exp, d, is_soa)?;
            let (mid_ptr, mid_is_q8, mid_pre_f16) = if sub_m <= 8 {
                let n_swi = sub_m * ff_exp;
                let mut g_p = self.gpu_moe_gate.as_device_ptr();
                let mut u_p = self.gpu_moe_up.as_device_ptr();
                let mut n_i = n_swi as i32;
                let mut cl = clamp;
                // SAFETY: gpu_moe_gate and gpu_moe_up hold >= n_swi f32 elements.
                unsafe {
                    self.kernels.swiglu_clamp.launch(
                        (div_ceil(n_swi, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g_p as *mut _ as *mut c_void,
                            &mut u_p as *mut _ as *mut c_void,
                            &mut g_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), sub_m, ff_exp)?;
                (self.gpu_moe_q8_mid.as_device_ptr(), true, false)
            } else {
                let n_swi = sub_m * ff_exp;
                let mut g_p = self.gpu_moe_gate.as_device_ptr();
                let mut u_p = self.gpu_moe_up.as_device_ptr();
                let mut o_p = self.x_f16_stage.as_device_ptr();
                let mut n_i = n_swi as i32;
                let mut cl = clamp;
                // SAFETY: gpu_moe_gate/up hold >= n_swi f32s and x_f16_stage holds >= n_swi f16s.
                unsafe {
                    self.kernels.swiglu_clamp_f16.launch(
                        (div_ceil((n_swi + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g_p as *mut _ as *mut c_void,
                            &mut u_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                (self.x_f16_stage.as_device_ptr(), false, true)
            };
            self.matmul_iq_vram(loc.down_ty, loc.down_ptr, mid_ptr, mid_is_q8, mid_pre_f16, self.gpu_moe_down.as_device_ptr(), sub_m, d, ff_exp, is_soa)?;
            {
                let mut dst_p = self.dev_moe_out.as_device_ptr();
                let mut src_p = self.gpu_moe_down.as_device_ptr();
                let mut tp = sub_idxs;
                let mut wp = sub_wts;
                let mut m_i = sub_m as i32;
                let mut d_i = d as i32;
                // SAFETY: dev_moe_out, gpu_moe_down, sub_idxs, and sub_wts satisfy k_weighted_add_rows ABI.
                unsafe {
                    self.kernels.weighted_add_rows.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut src_p as *mut _ as *mut c_void,
                            &mut tp as *mut _ as *mut c_void,
                            &mut wp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn stage_pcie_expert(
        &mut self,
        buf: usize,
        il: usize,
        eid: usize,
        repack_soa: bool,
    ) -> Result<(VramExpertLoc, bool), String> {
        let t_pcie = Instant::now();
        let (gate_ptr, up_ptr, down_ptr, gate_mat_bytes, up_mat_bytes, down_mat_bytes, gate_ty, up_ty, down_ty) = {
            let lr = &self.moe.layers[il];
            (
                lr.gate_ptr,
                lr.up_ptr,
                lr.down_ptr,
                lr.gate_mat_bytes,
                lr.up_mat_bytes,
                lr.down_mat_bytes,
                lr.gate_ty,
                lr.up_ty,
                lr.down_ty,
            )
        };
        let expert_bytes = (gate_mat_bytes + up_mat_bytes + down_mat_bytes) as u64;
        let up_off = align256(gate_mat_bytes);
        let down_off = up_off + align256(up_mat_bytes);
        let total = down_off + align256(down_mat_bytes);
        debug_assert!(total <= self.pcie_slot_stride);

        self.ev_pcie_h2d_done[buf].synchronize()?;
        self.stream_pcie.wait_event(&self.ev_pcie_done[buf])?;

        let dev_base = self.d_pcie_scratch[buf].as_device_ptr();
        let loc = VramExpertLoc {
            gate_ptr: dev_base,
            up_ptr: dev_base + up_off as u64,
            down_ptr: dev_base + down_off as u64,
            gate_ty,
            up_ty,
            down_ty,
        };

        let ff_exp = self.cfg.n_ff_exp;
        let d = self.cfg.n_embd;
        let r4_layout_ok = !(self.moe.r4_iq1m_nolut()
            && (gate_ty == GgmlType::IQ1_M
                || up_ty == GgmlType::IQ1_M
                || down_ty == GgmlType::IQ1_M));
        let aligned_dims = (ff_exp & 255) == 0 && (d & 255) == 0;
        let mut used_r4_dma = false;
        let mut pcie_bytes_xferred = total as u64;

        if self.opt_gpu_soa && self.runtime_cfg.vcache_r4_dma && r4_layout_ok && aligned_dims {
            if let (Some(ref stage), Some(r4)) = (
                self.d_pcie_r4_stage.as_ref(),
                self.moe.lookup_r4_ready(il, eid),
            ) {
                let hooks = VcacheR4DmaHooks {
                    repack_r4_iq1_m: &self.kernels.repack_r4_to_soa16_iq1_m,
                    repack_r4_iq2_xxs: &self.kernels.repack_r4_to_soa16_iq2_xxs,
                    repack_r4_iq2_xs: &self.kernels.repack_r4_to_soa16_iq2_xs,
                    repack_r4_iq2_s: &self.kernels.repack_r4_to_soa16_iq2_s,
                    repack_r4_iq3_xxs: &self.kernels.repack_r4_to_soa16_iq3_xxs,
                    repack_r4_iq3_s: &self.kernels.repack_r4_to_soa16_iq3_s,
                    repack_r4_q3_k: &self.kernels.repack_r4_to_soa16_q3_k,
                    repack_r4_mxfp4: &self.kernels.repack_r4_to_soa16_mxfp4,
                    ff_exp,
                    d,
                };
                let r4_up_off = align256(r4.gate_bytes);
                let r4_down_off = r4_up_off + align256(r4.up_bytes);
                let r4_total = r4_down_off + align256(r4.down_bytes);
                if r4.is_valid()
                    && hooks.func_for(gate_ty).is_some()
                    && hooks.func_for(up_ty).is_some()
                    && hooks.func_for(down_ty).is_some()
                    && r4_total <= stage.bytes()
                {
                    let r4_pinned = self.vcache.is_r4_ptr_pinned(r4.gate_ptr, r4.gate_bytes)
                        && self.vcache.is_r4_ptr_pinned(r4.up_ptr, r4.up_bytes)
                        && self.vcache.is_r4_ptr_pinned(r4.down_ptr, r4.down_bytes);
                    if r4_pinned {
                        // SAFETY: Zone-A _R4 slab is registered pinned host memory with eviction age >= 64 epochs, outliving stream_pcie DMA.
                        unsafe {
                            stage.upload_at_async_raw(0, r4.gate_ptr, r4.gate_bytes, &self.stream_pcie)?;
                            stage.upload_at_async_raw(r4_up_off, r4.up_ptr, r4.up_bytes, &self.stream_pcie)?;
                            stage.upload_at_async_raw(r4_down_off, r4.down_ptr, r4.down_bytes, &self.stream_pcie)?;
                        }
                        used_r4_dma = true;
                    } else if r4_total <= self.h_pcie_stage[buf].bytes() {
                        {
                            let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..r4_total];
                            // SAFETY: validated r4 gate pointer covers r4.gate_bytes and sl holds >= r4_total bytes.
                            unsafe {
                                core::ptr::copy_nonoverlapping(r4.gate_ptr, sl.as_mut_ptr(), r4.gate_bytes);
                            }
                        }
                        // SAFETY: h_pcie_stage[buf] is pinned host memory valid for r4.gate_bytes until ev_pcie_h2d_done[buf].
                        unsafe {
                            stage.upload_at_async_raw(0, self.h_pcie_stage[buf].as_ptr(), r4.gate_bytes, &self.stream_pcie)?;
                        }
                        {
                            let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..r4_total];
                            // SAFETY: validated r4 up pointer covers r4.up_bytes at disjoint offset r4_up_off inside sl.
                            unsafe {
                                core::ptr::copy_nonoverlapping(r4.up_ptr, sl[r4_up_off..].as_mut_ptr(), r4.up_bytes);
                            }
                        }
                        // SAFETY: disjoint up slice in pinned h_pcie_stage[buf] stays live until ev_pcie_h2d_done[buf].
                        unsafe {
                            let up_h_ptr = self.h_pcie_stage[buf].as_ptr().add(r4_up_off);
                            stage.upload_at_async_raw(r4_up_off, up_h_ptr, r4.up_bytes, &self.stream_pcie)?;
                        }
                        {
                            let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..r4_total];
                            // SAFETY: validated r4 down pointer covers r4.down_bytes at disjoint offset r4_down_off inside sl.
                            unsafe {
                                core::ptr::copy_nonoverlapping(r4.down_ptr, sl[r4_down_off..].as_mut_ptr(), r4.down_bytes);
                            }
                        }
                        // SAFETY: disjoint down slice in pinned h_pcie_stage[buf] stays live until ev_pcie_h2d_done[buf].
                        unsafe {
                            let down_h_ptr = self.h_pcie_stage[buf].as_ptr().add(r4_down_off);
                            stage.upload_at_async_raw(r4_down_off, down_h_ptr, r4.down_bytes, &self.stream_pcie)?;
                        }
                        used_r4_dma = true;
                    }
                    if used_r4_dma {
                        self.ev_pcie_h2d_done[buf].record(&self.stream_pcie)?;
                        let stage_dev = stage.as_device_ptr();
                        hooks.launch_r4_to_soa16(gate_ty, stage_dev, loc.gate_ptr, ff_exp, d, &self.stream_pcie)?;
                        hooks.launch_r4_to_soa16(up_ty, stage_dev + r4_up_off as u64, loc.up_ptr, ff_exp, d, &self.stream_pcie)?;
                        hooks.launch_r4_to_soa16(down_ty, stage_dev + r4_down_off as u64, loc.down_ptr, d, ff_exp, &self.stream_pcie)?;
                        pcie_bytes_xferred = (r4.gate_bytes + r4.up_bytes + r4.down_bytes) as u64;
                    }
                }
            }
        }

        if !used_r4_dma {
            {
                let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..total];
                // SAFETY: pinned staging buffer holds gate_mat_bytes <= total and eid lies within gate tensor.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        gate_ptr.add(eid * gate_mat_bytes),
                        sl.as_mut_ptr(),
                        gate_mat_bytes,
                    );
                }
            }
            // SAFETY: h_pcie_stage[buf] is pinned host memory valid for gate_mat_bytes until ev_pcie_h2d_done[buf].
            unsafe {
                self.d_pcie_scratch[buf].upload_at_async_raw(
                    0,
                    self.h_pcie_stage[buf].as_ptr(),
                    gate_mat_bytes,
                    &self.stream_pcie,
                )?;
            }
            {
                let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..total];
                // SAFETY: pinned staging buffer holds up_off + up_mat_bytes <= total and eid lies within up tensor.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        up_ptr.add(eid * up_mat_bytes),
                        sl[up_off..].as_mut_ptr(),
                        up_mat_bytes,
                    );
                }
            }
            // SAFETY: up_off + up_mat_bytes lies within pinned h_pcie_stage[buf] and d_pcie_scratch[buf], live until ev_pcie_h2d_done[buf].
            unsafe {
                let up_h_ptr = self.h_pcie_stage[buf].as_ptr().add(up_off);
                self.d_pcie_scratch[buf].upload_at_async_raw(
                    up_off,
                    up_h_ptr,
                    up_mat_bytes,
                    &self.stream_pcie,
                )?;
            }
            {
                let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..total];
                // SAFETY: pinned staging buffer holds down_off + down_mat_bytes <= total and eid lies within down tensor.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        down_ptr.add(eid * down_mat_bytes),
                        sl[down_off..].as_mut_ptr(),
                        down_mat_bytes,
                    );
                }
            }
            // SAFETY: down_off + down_mat_bytes lies within pinned h_pcie_stage[buf] and d_pcie_scratch[buf], live until ev_pcie_h2d_done[buf].
            unsafe {
                let down_h_ptr = self.h_pcie_stage[buf].as_ptr().add(down_off);
                self.d_pcie_scratch[buf].upload_at_async_raw(
                    down_off,
                    down_h_ptr,
                    down_mat_bytes,
                    &self.stream_pcie,
                )?;
            }
            self.ev_pcie_h2d_done[buf].record(&self.stream_pcie)?;

            if repack_soa && self.opt_gpu_soa {
                Self::launch_repack_expert_soa(
                    &self.kernels,
                    loc,
                    ff_exp,
                    d,
                    self.d_pcie_soa_scratch.as_ref(),
                    &self.stream_pcie,
                )?;
            }
        }
        self.ev_pcie_ready[buf].record(&self.stream_pcie)?;
        self.phase_telemetry.pcie_dma_us = self
            .phase_telemetry
            .pcie_dma_us
            .saturating_add(t_pcie.elapsed().as_micros() as u64);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add(pcie_bytes_xferred);
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(expert_bytes);
        if used_r4_dma {
            self.phase_telemetry.ddr4_bytes_moved = self
                .phase_telemetry
                .ddr4_bytes_moved
                .saturating_add(pcie_bytes_xferred);
        } else if self.moe.backing_is_dax() {
            self.phase_telemetry.optane_dax_bytes_moved = self
                .phase_telemetry
                .optane_dax_bytes_moved
                .saturating_add(expert_bytes);
        }
        Ok((loc, used_r4_dma || (repack_soa && self.opt_gpu_soa)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_comp_and_indexer(
        &mut self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        sub_idx: usize,
        ratio: usize,
        n_nope: usize,
        spec_mode: bool,
        cand_sub_max: &mut [usize],
        cur_q8_ready: bool,
    ) -> Result<(u64, u64, u64, usize), String> {
        let d = self.cfg.n_embd;
        let cur_q8_ptr =
            self.cur_q8_1.as_device_ptr() + (local_off * (d >> 5) * BLOCK_Q8_1_BYTES) as u64;
        let qr_ptr = self.qr.as_device_ptr() + (local_off * self.cfg.n_lora_q * 4) as u64;
        let use_q8 = cur_q8_ready && sub_m <= 8;
        let mut active_comp_cache: u64 = 0;
        let mut active_topk: u64 = 0;
        let mut active_n_vis: u64 = 0;
        let mut k_sel_layer = 0usize;

        if ratio != 0 {
            let kv_src_il = self.cfg.kv_src[il] as usize;
            let topk_src_il = self.cfg.topk_src[il] as usize;
            let kv_slot = Dsv41KvCache::comp_slot_for_src_layer(kv_src_il).ok_or("bad kv_src")?;

            if kv_src_il == il
                && !(il == DSV41_YOCO_SPLIT_LAYER && self.active_prefill_skip_l20_comp)
            {
                let lyr = &self.layers[il];
                let wkv = lyr.attn_comp_wkv.ok_or("missing attn_comp_wkv")?;
                let cnorm = lyr.attn_comp_norm.ok_or("missing attn_comp_norm")?;
                let ik_w = lyr.indexer_attn_k.ok_or("missing indexer_attn_k")?;
                let ik_n = lyr.indexer_k_norm.ok_or("missing indexer_k_norm")?;
                let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;

                if use_q8 {
                    self.matmul_q8_1(wkv, cur_q8_ptr, cur_ptr, self.comp_kv.as_device_ptr(), sub_m)?;
                } else {
                    self.matmul(wkv, cur_ptr, self.comp_kv.as_device_ptr(), sub_m, false)?;
                }

                let start_blocks = sub_pos / ratio;
                let end_blocks = (sub_pos + sub_m) / ratio;
                let n_out = end_blocks - start_blocks;

                if ratio == 2 {
                    let wgate = lyr.attn_comp_wgate.ok_or("missing attn_comp_wgate")?;
                    if use_q8 {
                        self.matmul_q8_1(wgate, cur_q8_ptr, cur_ptr, self.comp_score.as_device_ptr(), sub_m)?;
                    } else {
                        self.matmul(wgate, cur_ptr, self.comp_score.as_device_ptr(), sub_m, false)?;
                    }

                    if n_out > 0 {
                        let kv_ref = self.kv_slot(kv_slot_idx);
                        let mut st_kv = kv_ref.state_kv_r2[kv_slot].as_device_ptr();
                        let mut st_sc = kv_ref.state_score_r2[kv_slot].as_device_ptr();
                        let mut ch_kv = self.comp_kv.as_device_ptr();
                        let mut ch_sc = self.comp_score.as_device_ptr();
                        let mut cnorm_p = self.weight_bufs[cnorm.buf_idx].as_device_ptr();
                        let mut out_l = self.comp_latent.as_device_ptr();
                        let mut sp_i = sub_pos as i32;
                        let mut nt_i = sub_m as i32;
                        let mut hd_i = DSV41_HEAD_DIM as i32;
                        let mut eps = self.cfg.rms_eps;
                        // SAFETY: device pointers and dimensions match k_compress_r2_finish kernel ABI.
                        unsafe {
                            self.kernels.compress_r2_finish.launch(
                                (n_out as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut st_kv as *mut _ as *mut c_void,
                                    &mut st_sc as *mut _ as *mut c_void,
                                    &mut ch_kv as *mut _ as *mut c_void,
                                    &mut ch_sc as *mut _ as *mut c_void,
                                    &mut cnorm_p as *mut _ as *mut c_void,
                                    &mut out_l as *mut _ as *mut c_void,
                                    &mut sp_i as *mut _ as *mut c_void,
                                    &mut nt_i as *mut _ as *mut c_void,
                                    &mut hd_i as *mut _ as *mut c_void,
                                    &mut eps as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    }

                    if spec_mode {
                        let ckv_p = self.comp_kv.as_device_ptr();
                        let csc_p = self.comp_score.as_device_ptr();
                        if kv_slot_idx == 0 {
                            self.kv.stash_r2_candidates(kv_slot, ckv_p, csc_p, sub_m, &self.stream)?;
                        } else {
                            self.extra_kv[kv_slot_idx - 1].stash_r2_candidates(kv_slot, ckv_p, csc_p, sub_m, &self.stream)?;
                        }
                    } else if (sub_pos + sub_m) % 2 == 1 {
                        let off = (sub_m - 1) * DSV41_HEAD_DIM * 4;
                        let kv_ref = self.kv_slot(kv_slot_idx);
                        kv_ref.state_kv_r2[kv_slot].copy_from_dev_async(
                            0,
                            self.comp_kv.as_device_ptr() + off as u64,
                            DSV41_HEAD_DIM * 4,
                            &self.stream,
                        )?;
                        kv_ref.state_score_r2[kv_slot].copy_from_dev_async(
                            0,
                            self.comp_score.as_device_ptr() + off as u64,
                            DSV41_HEAD_DIM * 4,
                            &self.stream,
                        )?;
                    }
                } else if n_out > 0 {
                    self.rms_norm(
                        self.comp_kv.as_device_ptr(),
                        self.weight_bufs[cnorm.buf_idx].as_device_ptr(),
                        self.comp_latent.as_device_ptr(),
                        n_out,
                        DSV41_HEAD_DIM,
                    )?;
                }

                if n_out > 0 {
                    self.matmul(ik_w, self.comp_latent.as_device_ptr(), self.ik_buf.as_device_ptr(), n_out, false)?;
                    self.rms_norm(
                        self.ik_buf.as_device_ptr(),
                        self.weight_bufs[ik_n.buf_idx].as_device_ptr(),
                        self.ik_buf.as_device_ptr(),
                        n_out,
                        DSV41_IDX_DIM,
                    )?;

                    let comp_pos_dev = self.dev_comp_pos.as_device_ptr() + (sub0 * 4) as u64;
                    {
                        // SAFETY: sub0 + n_out <= max_chunk fits in pin_comp_pos and is disjoint across subchunks and runs.
                        let cp_sl = unsafe {
                            core::slice::from_raw_parts_mut(
                                (self.pin_comp_pos.as_mut_ptr() as *mut i32).add(sub0),
                                n_out,
                            )
                        };
                        for (b, slot) in cp_sl.iter_mut().enumerate() {
                            *slot = ((start_blocks + b) * ratio) as i32;
                        }
                        self.dev_comp_pos.upload_at_async(sub0 * 4, cp_sl, &self.stream)?;
                    }
                    self.apply_rope(
                        self.ik_buf.as_device_ptr(),
                        comp_pos_dev,
                        n_out,
                        1,
                        DSV41_IDX_DIM,
                        DSV41_IDX_DIM - self.cfg.n_rot,
                        true,
                        1.0,
                    )?;
                    self.apply_rope(
                        self.comp_latent.as_device_ptr(),
                        comp_pos_dev,
                        n_out,
                        1,
                        DSV41_HEAD_DIM,
                        n_nope,
                        true,
                        1.0,
                    )?;

                    let mut comp_p = self.comp_latent.as_device_ptr();
                    let mut ik_p = self.ik_buf.as_device_ptr();
                    let mut cc_p = self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                    let mut first_row = start_blocks as i32;
                    let mut n_blk_i = n_out as i32;
                    let mut hd_i = DSV41_HEAD_DIM as i32;
                    let mut id_i = DSV41_IDX_DIM as i32;
                    let mut st_i = DSV41_COMP_STRIDE as i32;
                    // SAFETY: device pointers and strides match k_pack_comp_cache_f16 kernel ABI.
                    unsafe {
                        self.kernels.pack_comp_cache_f16.launch(
                            (div_ceil(n_out * DSV41_COMP_STRIDE, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut comp_p as *mut _ as *mut c_void,
                                &mut ik_p as *mut _ as *mut c_void,
                                &mut cc_p as *mut _ as *mut c_void,
                                &mut first_row as *mut _ as *mut c_void,
                                &mut n_blk_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void,
                                &mut id_i as *mut _ as *mut c_void,
                                &mut st_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
            }

            let max_n_comp = (sub_pos + sub_m) / ratio;
            if max_n_comp > 0 {
                let n_vis_dev = if ratio == 2 {
                    self.dev_n_vis_r2.as_device_ptr() + (sub0 * 4) as u64
                } else {
                    self.dev_n_vis_r1.as_device_ptr() + (sub0 * 4) as u64
                };
                let topk_sub_ptr = self.topk_idx.as_device_ptr() + (sub0 * self.cfg.indexer_top_k * 4) as u64;
                let cand_sub_ptr = self.cand_blocks.as_device_ptr() + (sub0 * self.cfg.cand_topk_blocks * 4) as u64;

                if topk_src_il == il {
                    let pick_blk = self.cfg.cand_src == il as i32;
                    let n_blk_max = (max_n_comp + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size;
                    let skip_idx_score = self.opt_trunk
                        && max_n_comp <= self.cfg.indexer_top_k
                        && (!pick_blk || n_blk_max <= self.cfg.cand_topk_blocks);

                    if !skip_idx_score {
                        let lyr = &self.layers[il];
                        let iq_w = lyr.indexer_attn_q_b.ok_or("missing indexer_attn_q_b")?;
                        let iw_w = lyr.indexer_proj.ok_or("missing indexer_proj")?;
                        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
                        self.matmul(iq_w, qr_ptr, self.iq_buf.as_device_ptr(), sub_m, false)?;
                        self.apply_rope(
                            self.iq_buf.as_device_ptr(),
                            self.dev_pos.as_device_ptr() + (sub0 * 4) as u64,
                            sub_m,
                            self.cfg.indexer_head_count,
                            DSV41_IDX_DIM,
                            DSV41_IDX_DIM - self.cfg.n_rot,
                            true,
                            1.0,
                        )?;
                        if use_q8 {
                            self.matmul_q8_1(iw_w, cur_q8_ptr, cur_ptr, self.iw_buf.as_device_ptr(), sub_m)?;
                        } else {
                            self.matmul(iw_w, cur_ptr, self.iw_buf.as_device_ptr(), sub_m, false)?;
                        }
                        {
                            let mut ptr = self.iw_buf.as_device_ptr();
                            let mut s = 1.0f32 / ((self.cfg.indexer_head_count * DSV41_IDX_DIM) as f32).sqrt();
                            let mut n_i = (sub_m * self.cfg.indexer_head_count) as i32;
                            // SAFETY: iw_buf holds at least sub_m * indexer_head_count f32 elements.
                            unsafe {
                                self.kernels.scale_inplace.launch(
                                    (div_ceil(sub_m * self.cfg.indexer_head_count, 256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut ptr as *mut _ as *mut c_void,
                                        &mut s as *mut _ as *mut c_void,
                                        &mut n_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }

                        let prev_max = cand_sub_max[sub_idx];
                        let use_blk = self.cfg.cand_src >= 0 && (il as i32) > self.cfg.cand_src && prev_max > 0;
                        let n_cb_i: i32 = if use_blk {
                            let n_blk_prev = (prev_max + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size;
                            self.cfg.cand_topk_blocks.min(n_blk_prev) as i32
                        } else {
                            0
                        };
                        let cbs_i = self.cfg.cand_block_size as i32;
                        let n_cand_out = self.cfg.cand_topk_blocks.min(n_blk_max);
                        if pick_blk {
                            cand_sub_max[sub_idx] = max_n_comp;
                        }
                        let k_sel = max_n_comp.min(self.cfg.indexer_top_k);
                        let n_ih = self.cfg.indexer_head_count;
                        let mut idx_t0 = 0usize;
                        while idx_t0 < sub_m {
                            let idx_m = (sub_m - idx_t0).min(IDX_SUBCHUNK);
                            let nv_chunk = n_vis_dev + (idx_t0 * 4) as u64;
                            {
                                let mut iq_p = self.iq_buf.as_device_ptr()
                                    + (idx_t0 * n_ih * DSV41_IDX_DIM * 4) as u64;
                                let mut cc_p =
                                    self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                                let mut iw_p =
                                    self.iw_buf.as_device_ptr() + (idx_t0 * n_ih * 4) as u64;
                                let mut nv_p = nv_chunk;
                                let mut cb_ptr: u64 = if use_blk {
                                    cand_sub_ptr + (idx_t0 * (n_cb_i as usize) * 4) as u64
                                } else {
                                    0
                                };
                                let mut n_cb_arg = n_cb_i;
                                let mut cbs_arg = cbs_i;
                                let mut sc_p = self.idx_scores.as_device_ptr();
                                let mut nt_i = idx_m as i32;
                                let mut mc_i = max_n_comp as i32;
                                let mut nih_i = n_ih as i32;
                                let mut id_i = DSV41_IDX_DIM as i32;
                                let mut st_i = DSV41_COMP_STRIDE as i32;
                                let mut hd_i = DSV41_HEAD_DIM as i32;
                                let total_cand_keys = (n_cb_i as usize) * self.cfg.cand_block_size;
                                if idx_m >= 32
                                    && max_n_comp >= 128
                                    && n_ih <= 32
                                    && DSV41_IDX_DIM == 128
                                {
                                    let iq_f16_p = self.x_f16_stage.as_device_ptr();
                                    self.f32_to_f16(iq_p, iq_f16_p, idx_m * n_ih * DSV41_IDX_DIM)?;
                                    let tile_c =
                                        (FP16_STAGE_BYTES / (idx_m * n_ih * 4)).min(2048).max(64);
                                    let mut dots_p = self.w_f16_stage.as_device_ptr();
                                    let mut c0 = 0usize;
                                    while c0 < max_n_comp {
                                        let tile_n = (max_n_comp - c0).min(tile_c);
                                        let ik_tile_p = cc_p
                                            + ((c0 * DSV41_COMP_STRIDE + DSV41_HEAD_DIM) * 2)
                                                as u64;
                                        self._cublas.gemm_strided_batched_f16_in(
                                            CUBLAS_OP_T,
                                            CUBLAS_OP_N,
                                            tile_n,
                                            idx_m * n_ih,
                                            DSV41_IDX_DIM,
                                            1.0,
                                            ik_tile_p,
                                            DSV41_COMP_STRIDE,
                                            0,
                                            iq_f16_p,
                                            DSV41_IDX_DIM,
                                            0,
                                            0.0,
                                            dots_p,
                                            CUDA_R_32F,
                                            tile_n,
                                            0,
                                            1,
                                            &self.stream,
                                        )?;
                                        let mut c0_i = c0 as i32;
                                        let mut tn_i = tile_n as i32;
                                        // SAFETY: dots_p aliases w_f16_stage with >= idx_m * n_ih * tile_n f32 elements.
                                        unsafe {
                                            self.kernels.indexer_reduce_relu_w.launch(
                                                (div_ceil(tile_n, 64), idx_m as u32, 1),
                                                (64, 1, 1),
                                                0,
                                                &self.stream,
                                                &mut [
                                                    &mut dots_p as *mut _ as *mut c_void,
                                                    &mut iw_p as *mut _ as *mut c_void,
                                                    &mut nv_p as *mut _ as *mut c_void,
                                                    &mut cb_ptr as *mut _ as *mut c_void,
                                                    &mut n_cb_arg as *mut _ as *mut c_void,
                                                    &mut cbs_arg as *mut _ as *mut c_void,
                                                    &mut sc_p as *mut _ as *mut c_void,
                                                    &mut nt_i as *mut _ as *mut c_void,
                                                    &mut mc_i as *mut _ as *mut c_void,
                                                    &mut nih_i as *mut _ as *mut c_void,
                                                    &mut c0_i as *mut _ as *mut c_void,
                                                    &mut tn_i as *mut _ as *mut c_void,
                                                ],
                                            )?;
                                        }
                                        c0 += tile_n;
                                    }
                                } else if use_blk && total_cand_keys < max_n_comp {
                                    let mut n_tot_sc = (idx_m * max_n_comp) as i32;
                                    // SAFETY: sc_p holds idx_m * max_n_comp f32 elements and device pointers match indexer kernel ABI.
                                    unsafe {
                                        self.kernels.fill_neg_inf.launch(
                                            (div_ceil(idx_m * max_n_comp, 256), 1, 1),
                                            (256, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut sc_p as *mut _ as *mut c_void,
                                                &mut n_tot_sc as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                        if self.opt_trunk && DSV41_IDX_DIM == 128 {
                                            self.kernels.lightning_indexer_score_cand_fast.launch(
                                                (div_ceil(total_cand_keys, 4), idx_m as u32, 1),
                                                (128, 1, 1),
                                                0,
                                                &self.stream,
                                                &mut [
                                                    &mut iq_p as *mut _ as *mut c_void,
                                                    &mut cc_p as *mut _ as *mut c_void,
                                                    &mut iw_p as *mut _ as *mut c_void,
                                                    &mut nv_p as *mut _ as *mut c_void,
                                                    &mut cb_ptr as *mut _ as *mut c_void,
                                                    &mut n_cb_arg as *mut _ as *mut c_void,
                                                    &mut cbs_arg as *mut _ as *mut c_void,
                                                    &mut sc_p as *mut _ as *mut c_void,
                                                    &mut nt_i as *mut _ as *mut c_void,
                                                    &mut mc_i as *mut _ as *mut c_void,
                                                    &mut nih_i as *mut _ as *mut c_void,
                                                    &mut st_i as *mut _ as *mut c_void,
                                                    &mut hd_i as *mut _ as *mut c_void,
                                                ],
                                            )?;
                                        } else {
                                            self.kernels.lightning_indexer_score_cand.launch(
                                                (div_ceil(total_cand_keys, 64), idx_m as u32, 1),
                                                (64, 1, 1),
                                                0,
                                                &self.stream,
                                                &mut [
                                                    &mut iq_p as *mut _ as *mut c_void,
                                                    &mut cc_p as *mut _ as *mut c_void,
                                                    &mut iw_p as *mut _ as *mut c_void,
                                                    &mut nv_p as *mut _ as *mut c_void,
                                                    &mut cb_ptr as *mut _ as *mut c_void,
                                                    &mut n_cb_arg as *mut _ as *mut c_void,
                                                    &mut cbs_arg as *mut _ as *mut c_void,
                                                    &mut sc_p as *mut _ as *mut c_void,
                                                    &mut nt_i as *mut _ as *mut c_void,
                                                    &mut mc_i as *mut _ as *mut c_void,
                                                    &mut nih_i as *mut _ as *mut c_void,
                                                    &mut id_i as *mut _ as *mut c_void,
                                                    &mut st_i as *mut _ as *mut c_void,
                                                    &mut hd_i as *mut _ as *mut c_void,
                                                ],
                                            )?;
                                        }
                                    }
                                } else {
                                    // SAFETY: sc_p holds idx_m * max_n_comp f32 elements and device pointers match indexer kernel ABI.
                                    unsafe {
                                        if self.opt_trunk && DSV41_IDX_DIM == 128 {
                                            self.kernels.lightning_indexer_score_fast.launch(
                                                (div_ceil(max_n_comp, 4), idx_m as u32, 1),
                                                (128, 1, 1),
                                                0,
                                                &self.stream,
                                                &mut [
                                                    &mut iq_p as *mut _ as *mut c_void,
                                                    &mut cc_p as *mut _ as *mut c_void,
                                                    &mut iw_p as *mut _ as *mut c_void,
                                                    &mut nv_p as *mut _ as *mut c_void,
                                                    &mut cb_ptr as *mut _ as *mut c_void,
                                                    &mut n_cb_arg as *mut _ as *mut c_void,
                                                    &mut cbs_arg as *mut _ as *mut c_void,
                                                    &mut sc_p as *mut _ as *mut c_void,
                                                    &mut nt_i as *mut _ as *mut c_void,
                                                    &mut mc_i as *mut _ as *mut c_void,
                                                    &mut nih_i as *mut _ as *mut c_void,
                                                    &mut st_i as *mut _ as *mut c_void,
                                                    &mut hd_i as *mut _ as *mut c_void,
                                                ],
                                            )?;
                                        } else {
                                            self.kernels.lightning_indexer_score.launch(
                                                (div_ceil(max_n_comp, 64), idx_m as u32, 1),
                                                (64, 1, 1),
                                                0,
                                                &self.stream,
                                                &mut [
                                                    &mut iq_p as *mut _ as *mut c_void,
                                                    &mut cc_p as *mut _ as *mut c_void,
                                                    &mut iw_p as *mut _ as *mut c_void,
                                                    &mut nv_p as *mut _ as *mut c_void,
                                                    &mut cb_ptr as *mut _ as *mut c_void,
                                                    &mut n_cb_arg as *mut _ as *mut c_void,
                                                    &mut cbs_arg as *mut _ as *mut c_void,
                                                    &mut sc_p as *mut _ as *mut c_void,
                                                    &mut nt_i as *mut _ as *mut c_void,
                                                    &mut mc_i as *mut _ as *mut c_void,
                                                    &mut nih_i as *mut _ as *mut c_void,
                                                    &mut id_i as *mut _ as *mut c_void,
                                                    &mut st_i as *mut _ as *mut c_void,
                                                    &mut hd_i as *mut _ as *mut c_void,
                                                ],
                                            )?;
                                        }
                                    }
                                }
                            }

                            if pick_blk {
                                let bmax_row_bytes = n_blk_max.max(1) * 4;
                                assert!(bmax_row_bytes <= FP16_STAGE_BYTES);
                                let max_batch = (FP16_STAGE_BYTES / bmax_row_bytes).max(1);
                                let mut bmax_p = self.w_f16_stage.as_device_ptr();
                                let mut mc_i = max_n_comp as i32;
                                let mut bs_i = self.cfg.cand_block_size as i32;
                                let mut tkb_i = self.cfg.cand_topk_blocks as i32;
                                let mut nco_i = n_cand_out as i32;
                                let mut t0 = 0usize;
                                while t0 < idx_m {
                                    let bm = (idx_m - t0).min(max_batch);
                                    let mut sc_p = self.idx_scores.as_device_ptr()
                                        + (t0 * max_n_comp * 4) as u64;
                                    let mut nv_p = nv_chunk + (t0 * 4) as u64;
                                    let mut cb_out = cand_sub_ptr
                                        + ((idx_t0 + t0) * n_cand_out * 4) as u64;
                                    let mut nt_i = bm as i32;
                                    // SAFETY: bmax_p aliases w_f16_stage (unused here) with >= bm * n_blk_max f32 elements.
                                    unsafe {
                                        self.kernels.cand_pool_topk.launch(
                                            (bm as u32, 1, 1),
                                            (256, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut sc_p as *mut _ as *mut c_void,
                                                &mut nv_p as *mut _ as *mut c_void,
                                                &mut bmax_p as *mut _ as *mut c_void,
                                                &mut cb_out as *mut _ as *mut c_void,
                                                &mut nt_i as *mut _ as *mut c_void,
                                                &mut mc_i as *mut _ as *mut c_void,
                                                &mut bs_i as *mut _ as *mut c_void,
                                                &mut tkb_i as *mut _ as *mut c_void,
                                                &mut nco_i as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                    }
                                    t0 += bm;
                                }
                            }

                            let mut sc_p = self.idx_scores.as_device_ptr();
                            let mut nv_p = nv_chunk;
                            let mut tk_out = topk_sub_ptr + (idx_t0 * k_sel * 4) as u64;
                            let mut nt_i = idx_m as i32;
                            let mut mc_i = max_n_comp as i32;
                            let mut tk_i = k_sel as i32;
                            // SAFETY: idx_scores and topk_idx bounds match k_indexer_topk_sort ABI.
                            unsafe {
                                self.kernels.indexer_topk_sort.launch(
                                    (idx_m as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut sc_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut tk_out as *mut _ as *mut c_void,
                                        &mut nt_i as *mut _ as *mut c_void,
                                        &mut mc_i as *mut _ as *mut c_void,
                                        &mut tk_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                            idx_t0 += idx_m;
                        }
                    } else {
                        if pick_blk {
                            let n_cand_out = self.cfg.cand_topk_blocks.min(n_blk_max);
                            cand_sub_max[sub_idx] = max_n_comp;
                            let bmax_row_bytes = n_blk_max.max(1) * 4;
                            assert!(bmax_row_bytes <= FP16_STAGE_BYTES);
                            let max_batch = (FP16_STAGE_BYTES / bmax_row_bytes).max(1);
                            let mut bmax_p = self.w_f16_stage.as_device_ptr();
                            let mut mc_i = max_n_comp as i32;
                            let mut bs_i = self.cfg.cand_block_size as i32;
                            let mut tkb_i = self.cfg.cand_topk_blocks as i32;
                            let mut nco_i = n_cand_out as i32;
                            let mut t0 = 0usize;
                            while t0 < sub_m {
                                let bm = (sub_m - t0).min(max_batch);
                                let mut sc_p = self.idx_scores.as_device_ptr();
                                let mut nv_p = n_vis_dev + (t0 * 4) as u64;
                                let mut cb_out = cand_sub_ptr + (t0 * n_cand_out * 4) as u64;
                                let mut nt_i = bm as i32;
                                // SAFETY: skip_idx_score guarantees n_blk_vis <= top_k_blocks so scores is unread.
                                unsafe {
                                    self.kernels.cand_pool_topk.launch(
                                        (bm as u32, 1, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut [
                                            &mut sc_p as *mut _ as *mut c_void,
                                            &mut nv_p as *mut _ as *mut c_void,
                                            &mut bmax_p as *mut _ as *mut c_void,
                                            &mut cb_out as *mut _ as *mut c_void,
                                            &mut nt_i as *mut _ as *mut c_void,
                                            &mut mc_i as *mut _ as *mut c_void,
                                            &mut bs_i as *mut _ as *mut c_void,
                                            &mut tkb_i as *mut _ as *mut c_void,
                                            &mut nco_i as *mut _ as *mut c_void,
                                        ],
                                    )?;
                                }
                                t0 += bm;
                            }
                        }

                        let k_sel = max_n_comp.min(self.cfg.indexer_top_k);
                        let mut sc_p = self.idx_scores.as_device_ptr();
                        let mut nv_p = n_vis_dev;
                        let mut tk_out = topk_sub_ptr;
                        let mut nt_i = sub_m as i32;
                        let mut mc_i = max_n_comp as i32;
                        let mut tk_i = k_sel as i32;
                        // SAFETY: skip_idx_score guarantees max_n_comp <= indexer_top_k so scores is unread.
                        unsafe {
                            self.kernels.indexer_topk_sort.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut sc_p as *mut _ as *mut c_void,
                                    &mut nv_p as *mut _ as *mut c_void,
                                    &mut tk_out as *mut _ as *mut c_void,
                                    &mut nt_i as *mut _ as *mut c_void,
                                    &mut mc_i as *mut _ as *mut c_void,
                                    &mut tk_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    }
                }

                active_comp_cache = self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                active_topk = topk_sub_ptr;
                active_n_vis = n_vis_dev;
                k_sel_layer = max_n_comp.min(self.cfg.indexer_top_k);
            }
        }
        Ok((active_comp_cache, active_topk, active_n_vis, k_sel_layer))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attn_prefill_tc(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        self.run_layer_attn_prefill_tc_impl(
            il,
            kv_slot_idx,
            sub0,
            local_off,
            sub_m,
            sub_pos,
            active_comp_cache,
            active_topk,
            active_n_vis,
            k_sel_layer,
            kq_scale,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attn_prefill_tc_impl(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        kq_scale: f32,
        q_f16_base: Option<u64>,
    ) -> Result<(), String> {
        const ATTN_TC_B: usize = 64;
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let swa = self.cfg.sliding_window;
        let kv_ref = self.kv_slot(kv_slot_idx);
        let rrs = kv_ref.raw_ring_size;
        let has_comp_i: i32 = if active_comp_cache != 0 && active_topk != 0 && active_n_vis != 0 { 1 } else { 0 };
        let raw_valid_start = self.effective_raw_valid_start(il, kv_slot_idx);
        let mut b0 = 0usize;
        while b0 < sub_m {
            let b_cnt = (sub_m - b0).min(ATTN_TC_B);
            let q_f16_p = if let Some(qf_base) = q_f16_base {
                qf_base + (b0 * nh * hd * 2) as u64
            } else {
                let dst_p = self.x_f16_stage.as_device_ptr();
                let q_src_p = self.q.as_device_ptr() + ((local_off + b0) * nh * hd * 4) as u64;
                self.f32_to_f16(q_src_p, dst_p, b_cnt * nh * hd)?;
                dst_p
            };
            let out_dst_p = self.attn_out.as_device_ptr() + ((local_off + b0) * nh * hd * 4) as u64;
            let pos_b_p = self.dev_pos.as_device_ptr() + ((sub0 + b0) * 4) as u64;

            let span_start = (sub_pos + b0)
                .saturating_sub(swa.saturating_sub(1))
                .max((raw_valid_start as usize).min(sub_pos + b0));
            let span_end = sub_pos + b0 + b_cnt;
            let span_len = span_end - span_start;
            let span_stride_k = ((span_len + 7) & !7).max(8);
            let swa_kv_bytes = align256(span_stride_k * hd * 2);
            let swa_s_bytes = align256(b_cnt * nh * span_stride_k * 4);
            let swa_p_bytes = align256(b_cnt * nh * span_stride_k * 2);
            let use_shared_swa = has_comp_i == 0
                && b_cnt >= 2
                && (hd & 7) == 0
                && swa_kv_bytes + swa_s_bytes + swa_p_bytes <= FP16_STAGE_BYTES;

            if use_shared_swa {
                let kv_f16_p = self.w_f16_stage.as_device_ptr();
                let s_f32_p = kv_f16_p + swa_kv_bytes as u64;
                let p_f16_p = s_f32_p + swa_s_bytes as u64;
                {
                    let mut ring_p = kv_ref.raw_rings[il].as_device_ptr();
                    let mut kv_p = kv_f16_p;
                    let mut ss_i = span_start as i32;
                    let mut sl_i = span_len as i32;
                    let mut sk_i = span_stride_k as i32;
                    let mut hd_i = hd as i32;
                    let mut rrs_i = rrs as i32;
                    // SAFETY: raw_rings and w_f16_stage bounds match k_gather_raw_span_f16 ABI.
                    unsafe {
                        self.kernels.gather_raw_span_f16.launch(
                            (span_stride_k as u32, 1, 1),
                            (64, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut ring_p as *mut _ as *mut c_void,
                                &mut kv_p as *mut _ as *mut c_void,
                                &mut ss_i as *mut _ as *mut c_void,
                                &mut sl_i as *mut _ as *mut c_void,
                                &mut sk_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void,
                                &mut rrs_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    span_stride_k,
                    b_cnt * nh,
                    hd,
                    kq_scale,
                    kv_f16_p,
                    hd,
                    0,
                    q_f16_p,
                    hd,
                    0,
                    0.0,
                    s_f32_p,
                    CUDA_R_32F,
                    span_stride_k,
                    0,
                    1,
                    &self.stream,
                )?;
                {
                    let mut sp = s_f32_p;
                    let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
                    let mut pos_p = pos_b_p;
                    let mut pp = p_f16_p;
                    let mut b_i = b_cnt as i32;
                    let mut nh_i = nh as i32;
                    let mut swa_i = swa as i32;
                    let mut ss_i = span_start as i32;
                    let mut sl_i = span_len as i32;
                    let mut sk_i = span_stride_k as i32;
                    let mut rvs_i = raw_valid_start;
                    // SAFETY: score and prob slices inside w_f16_stage match k_attn_softmax_sinks_swa_f16 ABI.
                    unsafe {
                        self.kernels.attn_softmax_sinks_swa_f16.launch(
                            (nh as u32, b_cnt as u32, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut sp as *mut _ as *mut c_void,
                                &mut sinks_p as *mut _ as *mut c_void,
                                &mut pos_p as *mut _ as *mut c_void,
                                &mut pp as *mut _ as *mut c_void,
                                &mut b_i as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut swa_i as *mut _ as *mut c_void,
                                &mut ss_i as *mut _ as *mut c_void,
                                &mut sl_i as *mut _ as *mut c_void,
                                &mut sk_i as *mut _ as *mut c_void,
                                &mut rvs_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    hd,
                    b_cnt * nh,
                    span_stride_k,
                    1.0,
                    kv_f16_p,
                    hd,
                    0,
                    p_f16_p,
                    span_stride_k,
                    0,
                    0.0,
                    out_dst_p,
                    CUDA_R_32F,
                    hd,
                    0,
                    1,
                    &self.stream,
                )?;
                b0 += b_cnt;
                continue;
            }

            let max_raw = swa.min(sub_pos + b0 + b_cnt);
            let max_k = max_raw + if has_comp_i != 0 { k_sel_layer } else { 0 };
            let stride_k = ((max_k + 7) & !7).max(8);

            let kv_bytes = align256(b_cnt * stride_k * hd * 2);
            let s_bytes = align256(b_cnt * nh * stride_k * 4);
            let p_bytes = align256(b_cnt * nh * stride_k * 2);
            debug_assert!(kv_bytes + s_bytes + p_bytes <= FP16_STAGE_BYTES);

            let kv_f16_p = self.w_f16_stage.as_device_ptr();
            let s_f32_p = kv_f16_p + kv_bytes as u64;
            let p_f16_p = s_f32_p + s_bytes as u64;

            let tk_b_p = if has_comp_i != 0 { active_topk + (b0 * k_sel_layer * 4) as u64 } else { 0 };
            let nv_b_p = if has_comp_i != 0 { active_n_vis + (b0 * 4) as u64 } else { 0 };

            {
                let mut ring_p = kv_ref.raw_rings[il].as_device_ptr();
                let mut cc_p = active_comp_cache;
                let mut tk_p = tk_b_p;
                let mut nv_p = nv_b_p;
                let mut pos_p = pos_b_p;
                let mut kv_p = kv_f16_p;
                let mut b_i = b_cnt as i32;
                let mut hd_i = hd as i32;
                let mut swa_i = swa as i32;
                let mut rrs_i = rrs as i32;
                let mut cs_i = DSV41_COMP_STRIDE as i32;
                let mut ks_i = k_sel_layer as i32;
                let mut sk_i = stride_k as i32;
                let mut rvs_i = raw_valid_start;
                // SAFETY: raw_rings, comp_caches, topk, and w_f16_stage bounds match k_gather_attn_kv_f16 ABI.
                unsafe {
                    self.kernels.gather_attn_kv_f16.launch(
                        (stride_k as u32, b_cnt as u32, 1),
                        (64, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut ring_p as *mut _ as *mut c_void,
                            &mut cc_p as *mut _ as *mut c_void,
                            &mut tk_p as *mut _ as *mut c_void,
                            &mut nv_p as *mut _ as *mut c_void,
                            &mut pos_p as *mut _ as *mut c_void,
                            &mut kv_p as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut swa_i as *mut _ as *mut c_void,
                            &mut rrs_i as *mut _ as *mut c_void,
                            &mut cs_i as *mut _ as *mut c_void,
                            &mut ks_i as *mut _ as *mut c_void,
                            &mut sk_i as *mut _ as *mut c_void,
                            &mut rvs_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            self._cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                stride_k,
                nh,
                hd,
                kq_scale,
                kv_f16_p,
                hd,
                (stride_k * hd) as i64,
                q_f16_p,
                hd,
                (nh * hd) as i64,
                0.0,
                s_f32_p,
                CUDA_R_32F,
                stride_k,
                (nh * stride_k) as i64,
                b_cnt,
                &self.stream,
            )?;

            {
                let mut sp = s_f32_p;
                let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
                let mut tk_p = tk_b_p;
                let mut nv_p = nv_b_p;
                let mut pos_p = pos_b_p;
                let mut pp = p_f16_p;
                let mut b_i = b_cnt as i32;
                let mut nh_i = nh as i32;
                let mut swa_i = swa as i32;
                let mut ks_i = k_sel_layer as i32;
                let mut sk_i = stride_k as i32;
                let mut hc_i = has_comp_i;
                let mut rvs_i = raw_valid_start;
                // SAFETY: score and prob slices inside w_f16_stage match k_attn_softmax_sinks_f16 ABI.
                unsafe {
                    self.kernels.attn_softmax_sinks_f16.launch(
                        (nh as u32, b_cnt as u32, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut sp as *mut _ as *mut c_void,
                            &mut sinks_p as *mut _ as *mut c_void,
                            &mut tk_p as *mut _ as *mut c_void,
                            &mut nv_p as *mut _ as *mut c_void,
                            &mut pos_p as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut swa_i as *mut _ as *mut c_void,
                            &mut ks_i as *mut _ as *mut c_void,
                            &mut sk_i as *mut _ as *mut c_void,
                            &mut hc_i as *mut _ as *mut c_void,
                            &mut rvs_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            self._cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                hd,
                nh,
                stride_k,
                1.0,
                kv_f16_p,
                hd,
                (stride_k * hd) as i64,
                p_f16_p,
                stride_k,
                (nh * stride_k) as i64,
                0.0,
                out_dst_p,
                CUDA_R_32F,
                hd,
                (nh * hd) as i64,
                b_cnt,
                &self.stream,
            )?;

            b0 += b_cnt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attn_f16_fallback(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let kv_ref = self.kv_slot(kv_slot_idx);
        let mut q_p = self.q.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let mut ring_p = kv_ref.raw_rings[il].as_device_ptr();
        let mut cc_p = active_comp_cache;
        let mut tk_p = active_topk;
        let mut nv_p = active_n_vis;
        let mut pos_p = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
        let mut out_p = self.attn_out.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let mut nt_i = sub_m as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut swa_i = self.cfg.sliding_window as i32;
        let mut rrs_i = kv_ref.raw_ring_size as i32;
        let mut cs_i = DSV41_COMP_STRIDE as i32;
        let mut ks_i = k_sel_layer as i32;
        let mut kqs = kq_scale;
        let mut rvs_i = self.effective_raw_valid_start(il, kv_slot_idx);
        let attn_threads = if sub_pos + sub_m < 64 { 128u32 } else { 256u32 };
        // SAFETY: q, KV cache buffers, sinks, and attn_out satisfy k_dsv41_attn_f16 ABI.
        unsafe {
            self.kernels.dsv41_attn_f16.launch(
                (self.cfg.n_head as u32, sub_m as u32, 1),
                (attn_threads, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut ring_p as *mut _ as *mut c_void,
                    &mut cc_p as *mut _ as *mut c_void,
                    &mut tk_p as *mut _ as *mut c_void,
                    &mut nv_p as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut sinks_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut rrs_i as *mut _ as *mut c_void,
                    &mut cs_i as *mut _ as *mut c_void,
                    &mut ks_i as *mut _ as *mut c_void,
                    &mut kqs as *mut _ as *mut c_void,
                    &mut rvs_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        Ok(())
    }

    fn launch_pf20_d2d_copy(
        &mut self,
        il: usize,
        src: VramExpertLoc,
        dst: VramExpertLoc,
    ) -> Result<(), String> {
        let lr = &self.moe.layers[il];
        let gate_b = lr.gate_mat_bytes;
        let up_b = lr.up_mat_bytes;
        let down_b = lr.down_mat_bytes;
        // SAFETY: src is a valid SoA16-staged expert in d_pcie_scratch[buf] ready on self.stream, dst is a disjoint vcache slot whose prior consumer in layer il is already queued on self.stream, and ev_pcie_done[buf] is recorded immediately after.
        unsafe {
            self.stream.copy_dtod_raw_async(dst.gate_ptr, src.gate_ptr, gate_b)?;
            self.stream.copy_dtod_raw_async(dst.up_ptr, src.up_ptr, up_b)?;
            self.stream.copy_dtod_raw_async(dst.down_ptr, src.down_ptr, down_b)?;
        }
        let moved = ((gate_b + up_b + down_b) as u64).saturating_mul(2);
        self.phase_telemetry.vram_bytes_moved =
            self.phase_telemetry.vram_bytes_moved.saturating_add(moved);
        self.phase_telemetry.pf20_d2d_promotes =
            self.phase_telemetry.pf20_d2d_promotes.saturating_add(1);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_batched_general(
        &mut self,
        target: DecodeGraphTarget,
        il: usize,
        nt: usize,
        n_cpu: usize,
        cur_len: usize,
        defer_hc_ffn: bool,
        use_dg: bool,
        use_ddio: bool,
        cap: &mut GraphCaptureState,
        pf_prof: &PrefillProfileState,
    ) -> Result<(), String> {
        let expert_bytes = (self.moe.layers[il].gate_mat_bytes
            + self.moe.layers[il].up_mat_bytes
            + self.moe.layers[il].down_mat_bytes) as u64;
        let run_cpu_bg = n_cpu > 0 && !self.pcie_misses.is_empty();
        let r4_before = self.moe.r4_stats_snapshot();
        let t_cpu = Instant::now();
        if run_cpu_bg {
            let cur_sl: &[f32] = if use_ddio {
                &self.host_mailbox.host_ref().cur_f32[..cur_len]
            } else {
                // SAFETY: stream_d2h synchronized pin_cur and cur_len fits in allocated pinned host buffer.
                unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) }
            };
            // SAFETY: pin_moe_out is disjoint from pin_cur/host_mailbox and holds >= cur_len f32s.
            let moe_out_sl = unsafe {
                core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
            };
            // SAFETY: cur_sl, cpu_misses, and moe_out_sl remain live until wait_cpu_jobs_bg is called below.
            unsafe {
                self.moe.eval_cpu_jobs_bg(il, cur_sl, nt, &self.cpu_misses[..n_cpu], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
            }
        }

        let total_gpu_toks: usize = self.gpu_hits.iter().map(|&(_, eid)| self.exp_pairs[eid].len()).sum::<usize>()
            + self.pcie_misses.iter().map(|&eid| self.exp_pairs[eid].len()).sum::<usize>();

        let t_gpu_loop = Instant::now();
        let pcie_us_before = self.phase_telemetry.pcie_dma_us;
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add((self.gpu_hits.len() as u64).saturating_mul(expert_bytes));
        if total_gpu_toks > 0 {
            let mut off = 0usize;
            let mut gpu_spans: Vec<(VramExpertLoc, usize, usize)> = Vec::with_capacity(self.gpu_hits.len());
            let mut pcie_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(self.pcie_misses.len());
            {
                // SAFETY: pin_row_idxs holds >= total_gpu_toks i32 entries and is uniquely borrowed here.
                let row_idxs_sl = unsafe { core::slice::from_raw_parts_mut(self.pin_row_idxs.as_mut_ptr() as *mut i32, total_gpu_toks) };
                // SAFETY: pin_row_weights holds >= total_gpu_toks f32 entries and is disjoint from pin_row_idxs.
                let row_wts_sl = unsafe { core::slice::from_raw_parts_mut(self.pin_row_weights.as_mut_ptr() as *mut f32, total_gpu_toks) };
                for i in 0..self.gpu_hits.len() {
                    let (loc, eid) = self.gpu_hits[i];
                    let span_off = off;
                    for &(t, w) in &self.exp_pairs[eid] {
                        row_idxs_sl[off] = t as i32;
                        row_wts_sl[off] = w;
                        off += 1;
                    }
                    gpu_spans.push((loc, span_off, off - span_off));
                }
                for i in 0..self.pcie_misses.len() {
                    let eid = self.pcie_misses[i];
                    let span_off = off;
                    for &(t, w) in &self.exp_pairs[eid] {
                        row_idxs_sl[off] = t as i32;
                        row_wts_sl[off] = w;
                        off += 1;
                    }
                    pcie_spans.push((eid, span_off, off - span_off));
                }
                self.dev_row_idxs.upload_at_async(0, row_idxs_sl, &self.stream)?;
                self.dev_row_weights.upload_at_async(0, row_wts_sl, &self.stream)?;
                self.phase_telemetry.pcie_bytes_moved = self
                    .phase_telemetry
                    .pcie_bytes_moved
                    .saturating_add((total_gpu_toks * 8) as u64);
            }

            const PCIE_PREFETCH_DEPTH: usize = 3;
            let clamp = self.cfg.swiglu_clamp_exp[il];
            if pcie_spans.is_empty() {
                for &(loc, sp_off, m_exp) in &gpu_spans {
                    let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                    let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                    self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, clamp, self.opt_gpu_soa)?;
                }
            } else {
                let initial_gpu = gpu_spans.len().min(4);
                for &(loc, sp_off, m_exp) in &gpu_spans[..initial_gpu] {
                    let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                    let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                    self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, clamp, self.opt_gpu_soa)?;
                }

                let mut staged_locs: [Option<(VramExpertLoc, bool)>; 4] = [None; 4];
                let pre_stage = pcie_spans.len().min(PCIE_PREFETCH_DEPTH);
                for pi in 0..pre_stage {
                    let want_soa = self.opt_gpu_soa && pcie_spans[pi].2 <= 16;
                    let (loc, is_soa) = self.stage_pcie_expert(pi, il, pcie_spans[pi].0, want_soa)?;
                    staged_locs[pi] = Some((loc, is_soa));
                }
                let rem_gpu = gpu_spans.len() - initial_gpu;
                let n_pcie = pcie_spans.len();
                let mut gpu_cursor = 0usize;
                for step in 0..n_pcie {
                    while gpu_cursor * n_pcie < (step + 1) * rem_gpu {
                        let (loc, sp_off, m_exp) = gpu_spans[initial_gpu + gpu_cursor];
                        if m_exp > 0 {
                            let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                            let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                            self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, clamp, self.opt_gpu_soa)?;
                        }
                        gpu_cursor += 1;
                    }
                    let buf = step & 3;
                    self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                    let (eid, sp_off, m_exp) = pcie_spans[step];
                    let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                    let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                    if let Some((loc, is_soa)) = staged_locs[buf] {
                        self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, clamp, is_soa)?;
                        if nt >= 16
                            && is_soa
                            && self.opt_gpu_soa
                            && self.runtime_cfg.pf20_d2d
                            && !self.deterministic
                        {
                            let hyst = self.runtime_cfg.vcache_hysteresis.max(1.0);
                            if let Some(dst_loc) =
                                self.vcache.try_admit_d2d_soa16(il, eid, m_exp as u32, hyst)
                            {
                                for g in &mut gpu_spans[initial_gpu + gpu_cursor..] {
                                    if g.2 > 0 && g.0.gate_ptr == dst_loc.gate_ptr {
                                        let g_idxs_p = self.dev_row_idxs.as_device_ptr()
                                            + (g.1 * 4) as u64;
                                        let g_wts_p = self.dev_row_weights.as_device_ptr()
                                            + (g.1 * 4) as u64;
                                        self.launch_iq_expert_m(
                                            g.0,
                                            g.2,
                                            g_idxs_p,
                                            g_wts_p,
                                            clamp,
                                            self.opt_gpu_soa,
                                        )?;
                                        g.2 = 0;
                                    }
                                }
                                self.launch_pf20_d2d_copy(il, loc, dst_loc)?;
                            }
                        }
                    }
                    self.ev_pcie_done[buf].record(&self.stream)?;
                    if step + PCIE_PREFETCH_DEPTH < n_pcie {
                        let nb = (step + PCIE_PREFETCH_DEPTH) & 3;
                        let next_idx = step + PCIE_PREFETCH_DEPTH;
                        let want_soa = self.opt_gpu_soa && pcie_spans[next_idx].2 <= 16;
                        let (loc, is_soa) = self.stage_pcie_expert(nb, il, pcie_spans[next_idx].0, want_soa)?;
                        staged_locs[nb] = Some((loc, is_soa));
                    }
                }
                debug_assert_eq!(gpu_cursor, rem_gpu);
            }
        }
        let pcie_delta = self.phase_telemetry.pcie_dma_us.saturating_sub(pcie_us_before);
        let gpu_us = (t_gpu_loop.elapsed().as_micros() as u64).saturating_sub(pcie_delta);
        self.phase_telemetry.gpu_trunk_us = self
            .phase_telemetry
            .gpu_trunk_us
            .saturating_add(gpu_us);
        pf_prof.record_tail(1, &self.stream)?;
        if defer_hc_ffn {
            let t_hc = Instant::now();
            self.run_or_capture_hc_ffn(target, nt, il, use_dg, cap)?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_hc.elapsed().as_micros() as u64);
        }

        if n_cpu > 0 {
            let cpu_us = if run_cpu_bg {
                self.moe.wait_cpu_jobs_bg(self.pool);
                t_cpu.elapsed().as_micros() as u64
            } else {
                let t_fg = Instant::now();
                let cur_sl: &[f32] = if use_ddio {
                    &self.host_mailbox.host_ref().cur_f32[..cur_len]
                } else {
                    // SAFETY: pin_cur and pin_moe_out hold >= cur_len f32s and are disjoint pinned host buffers.
                    unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) }
                };
                // SAFETY: pin_moe_out holds >= cur_len f32s and is uniquely borrowed here.
                let moe_out_sl = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.pin_moe_out.as_mut_ptr() as *mut f32,
                        cur_len,
                    )
                };
                self.moe.eval_cpu_jobs(
                    il,
                    cur_sl,
                    nt,
                    &self.cpu_misses[..n_cpu],
                    self.cfg.swiglu_clamp_exp[il],
                    moe_out_sl,
                    self.pool,
                );
                t_fg.elapsed().as_micros() as u64
            };
            if self.profile_phases {
                self.stats.cpu_moe_us += cpu_us;
            }
            self.phase_telemetry.cpu_moe_us = self
                .phase_telemetry
                .cpu_moe_us
                .saturating_add(cpu_us);
            self.record_cpu_moe_tier_telemetry(il, n_cpu, cpu_us, r4_before);
            let t_h2d = Instant::now();
            // SAFETY: CPU MoE evaluation has completed and pin_moe_out holds >= cur_len initialized f32s.
            let moe_out_sl = unsafe { pin_slice::<f32>(&self.pin_moe_out, cur_len) };
            self.cur_f32.upload_at_async(0, moe_out_sl, &self.stream)?;
            self.phase_telemetry.pcie_dma_us = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_add(t_h2d.elapsed().as_micros() as u64);
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((cur_len * 4) as u64);
            let mut dst = self.dev_moe_out.as_device_ptr();
            let mut src = self.cur_f32.as_device_ptr();
            let mut n_i = cur_len as i32;
            // SAFETY: dev_moe_out and cur_f32 each hold >= cur_len f32 elements.
            unsafe {
                self.kernels.add_inplace.launch((div_ceil(cur_len, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst as *mut _ as *mut c_void, &mut src as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void])?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mixes_hoisted(
        &self,
        inp_base: u64,
        fn_f16_ptr: u64,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
    ) -> Result<(), String> {
        let hc = self.cfg.hc_mult;
        let hc_dim = hc * self.cfg.n_embd;
        let mut s0 = 0usize;
        while s0 < nt {
            let sm = (nt - s0).min(ATTN_SUBCHUNK);
            let inp_s = inp_base + (s0 * hc_dim * 4) as u64;
            self.rms_norm(inp_s, 0, self.hc_flat.as_device_ptr(), sm, hc_dim)?;
            self.f32_to_f16(
                self.hc_flat.as_device_ptr(),
                self.x_f16_stage.as_device_ptr(),
                sm * hc_dim,
            )?;
            self._cublas.gemm_f16_tn_f32(
                fn_f16_ptr,
                self.x_f16_stage.as_device_ptr(),
                self.hc_mixes.as_device_ptr(),
                sm,
                24,
                hc_dim,
                &self.stream,
            )?;
            let mut mixes = self.hc_mixes.as_device_ptr();
            let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
            let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
            let mut pre = pre_out + (s0 * hc * 4) as u64;
            let mut post = post_out + (s0 * hc * 4) as u64;
            let mut comb = comb_out + (s0 * hc * hc * 4) as u64;
            let mut nt_i = sm as i32;
            let mut iters = self.cfg.hc_sinkhorn_iters as i32;
            let mut eps = self.cfg.hc_eps;
            // SAFETY: device pointers and shapes match k_hc_mix_sinkhorn kernel ABI.
            unsafe {
                self.kernels.hc_mix_sinkhorn.launch(
                    (div_ceil(sm, 64), 1, 1),
                    (64, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut mixes as *mut _ as *mut c_void,
                        &mut scale as *mut _ as *mut c_void,
                        &mut base as *mut _ as *mut c_void,
                        &mut pre as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut iters as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ],
                )?;
            }
            s0 += sm;
        }
        Ok(())
    }

    pub(super) fn can_hoist_prefill_layer(&self, il: usize, nt: usize) -> bool {
        if nt <= ATTN_SUBCHUNK || self.cfg.hc_mult != 4 || (self.cfg.n_embd & 3) != 0 {
            return false;
        }
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let n_lora_q = self.cfg.n_lora_q;
        let n_ih = self.cfg.indexer_head_count;
        let idx_dim = DSV41_IDX_DIM;
        let ng = self.cfg.o_group_count;
        let out_g = self.cfg.o_lora_rank;
        let in_g = nh * hd / ng;
        let ff_exp = self.cfg.n_ff_exp;
        let n_exp = self.cfg.n_expert;
        let hc_dim = hc * d;
        let lyr = &self.layers[il];

        if lyr.hc_attn_fn.n_out != 24
            || lyr.hc_attn_fn.k_in != hc_dim
            || lyr.hc_ffn_fn.n_out != 24
            || lyr.hc_ffn_fn.k_in != hc_dim
            || !matches!(
                lyr.wo_a.ty,
                GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0 | GgmlType::BF16 | GgmlType::F32
            )
        {
            return false;
        }
        if ATTN_SUBCHUNK * hc_dim * 2 > self.x_f16_stage.bytes()
            || nt * hc * 4 > self.attn_pre.bytes()
            || nt * hc * 4 > self.attn_post.bytes()
            || nt * hc * hc * 4 > self.attn_comb.bytes()
            || align256(lyr.hc_attn_fn.n_out * lyr.hc_attn_fn.k_in * 2) > FP16_STAGE_BYTES
        {
            return false;
        }

        let stage1_w_bytes = align256(n_lora_q * d * 2)
            + align256(hd * d * 2)
            + 2 * align256(hd * d * 2)
            + align256(n_ih * d * 2);
        if stage1_w_bytes > FP16_STAGE_BYTES {
            return false;
        }

        let stage1_moe_bytes = align256(nt * n_lora_q * 4)
            + align256(nt * hd * 4)
            + align256(nt * n_ih * 4)
            + 3 * align256(nt * hd * 4)
            + align256(nt * idx_dim * 4);
        if stage1_moe_bytes > self.dev_moe_out.bytes() {
            return false;
        }

        let ratio = self.cfg.compress_ratios[il] as usize;
        if ratio != 0 && self.cfg.topk_src[il] as usize == il {
            let iq_w = match lyr.indexer_attn_q_b {
                Some(w) => w,
                None => return false,
            };
            if align256(iq_w.n_out * iq_w.k_in * 2) > FP16_STAGE_BYTES
                || nt * n_lora_q * 2 > self.x_f16_stage.bytes()
                || nt * n_ih * idx_dim * 4 > self.cur_f32.bytes()
            {
                return false;
            }
        }

        let f16_sub_bytes = ATTN_SUBCHUNK * nh * hd * 2;
        if (f16_sub_bytes & 255) != 0
            || align256(lyr.wq_b.n_out * lyr.wq_b.k_in * 2) > FP16_STAGE_BYTES
            || align256(ng * out_g * in_g * 2) > FP16_STAGE_BYTES
            || self.q.bytes() < 2 * f16_sub_bytes
            || self.attn_out.bytes() < (2 * ATTN_SUBCHUNK * ng * out_g * 4).max(ATTN_SUBCHUNK * nh * hd * 4)
            || nt * ng * out_g * 2 > self.cur_f32.bytes()
            || 4 * ATTN_SUBCHUNK * n_lora_q * 2 > self.x_f16_stage.bytes()
        {
            return false;
        }

        let stage3_w_bytes = align256(lyr.hc_ffn_fn.n_out * lyr.hc_ffn_fn.k_in * 2)
            + align256(n_exp * d * 2)
            + 3 * align256(ff_exp * d * 2);
        if align256(lyr.wo_b.n_out * lyr.wo_b.k_in * 2) > FP16_STAGE_BYTES
            || stage3_w_bytes > FP16_STAGE_BYTES
            || nt * hd * 2 > self.x_f16_stage.bytes()
            || self.x_f16_stage.bytes() < d * 2
            || self.x_f16_stage.bytes() < ff_exp * 2
            || self.q.bytes() < ff_exp * 4
            || self.attn_out.bytes() < ff_exp * 4
            || self.oa.bytes() < n_exp * 4
        {
            return false;
        }
        true
    }

    pub(super) fn run_layer20_comp_only_chunk(
        &mut self,
        kv_slot_idx: usize,
        nt: usize,
        start_pos: usize,
        inp_base_override: u64,
    ) -> Result<(), String> {
        let il = DSV41_YOCO_SPLIT_LAYER;
        if nt == 0 || il >= self.cfg.block_count {
            return Ok(());
        }
        let ratio = self.cfg.compress_ratios[il] as usize;
        if ratio == 0 || self.cfg.kv_src[il] as usize != il {
            return Ok(());
        }
        let t0_comp = Instant::now();
        let inp_base = if inp_base_override != 0 {
            inp_base_override
        } else {
            self.inp_buf.as_device_ptr()
        };
        let d = self.cfg.n_embd;
        let hd = DSV41_HEAD_DIM;
        let idx_dim = DSV41_IDX_DIM;
        let n_nope = hd - self.cfg.n_rot;
        let kv_slot = Dsv41KvCache::comp_slot_for_src_layer(il).ok_or("bad kv_src")?;

        let lyr = &self.layers[il];
        let attn_norm_ptr = self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr();
        let comp_wkv = lyr.attn_comp_wkv.ok_or("missing attn_comp_wkv")?;
        let comp_wgate = lyr.attn_comp_wgate;
        let cnorm = lyr.attn_comp_norm.ok_or("missing attn_comp_norm")?;
        let ik_w = lyr.indexer_attn_k.ok_or("missing indexer_attn_k")?;
        let ik_n = lyr.indexer_k_norm.ok_or("missing indexer_k_norm")?;

        let comp_kv_all_p = self.dev_moe_out.as_device_ptr();
        let comp_score_all_p = comp_kv_all_p + align256(nt * hd * 4) as u64;
        let comp_latent_all_p = comp_score_all_p + align256(nt * hd * 4) as u64;
        let ik_all_p = comp_latent_all_p + align256(nt * hd * 4) as u64;

        self.hc_pre(
            inp_base,
            self.pre_prev.as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            nt,
        )?;
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            attn_norm_ptr,
            self.cur_f32.as_device_ptr(),
            nt,
            d,
        )?;

        let comp_wkv_f16 = self.w_f16_stage.as_device_ptr();
        let comp_wgate_f16 = comp_wkv_f16 + align256(hd * d * 2) as u64;
        self.dequant_weight_f16(comp_wkv, comp_wkv_f16)?;
        if ratio == 2 {
            self.dequant_weight_f16(comp_wgate.ok_or("missing attn_comp_wgate")?, comp_wgate_f16)?;
        }

        let tile_m = (self.x_f16_stage.bytes() / (d * 2)).min(nt).min(1024).max(1);
        let mut t0 = 0usize;
        while t0 < nt {
            let tm = (nt - t0).min(tile_m);
            let cur_t = self.cur_f32.as_device_ptr() + (t0 * d * 4) as u64;
            let xf_p = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(cur_t, xf_p, tm * d)?;
            self._cublas.gemm_f16_tn_f32(
                comp_wkv_f16,
                xf_p,
                comp_kv_all_p + (t0 * hd * 4) as u64,
                tm,
                hd,
                d,
                &self.stream,
            )?;
            if ratio == 2 {
                self._cublas.gemm_f16_tn_f32(
                    comp_wgate_f16,
                    xf_p,
                    comp_score_all_p + (t0 * hd * 4) as u64,
                    tm,
                    hd,
                    d,
                    &self.stream,
                )?;
            }
            t0 += tm;
        }

        let start_blocks = start_pos / ratio;
        let end_blocks = (start_pos + nt) / ratio;
        let n_out = end_blocks - start_blocks;

        if ratio == 2 {
            if n_out > 0 {
                let kv_ref = self.kv_slot(kv_slot_idx);
                let mut st_kv = kv_ref.state_kv_r2[kv_slot].as_device_ptr();
                let mut st_sc = kv_ref.state_score_r2[kv_slot].as_device_ptr();
                let mut ch_kv = comp_kv_all_p;
                let mut ch_sc = comp_score_all_p;
                let mut cnorm_p = self.weight_bufs[cnorm.buf_idx].as_device_ptr();
                let mut out_l = comp_latent_all_p;
                let mut sp_i = start_pos as i32;
                let mut nt_i = nt as i32;
                let mut hd_i = hd as i32;
                let mut eps = self.cfg.rms_eps;
                // SAFETY: device pointers and shapes match k_compress_r2_finish kernel ABI.
                unsafe {
                    self.kernels.compress_r2_finish.launch(
                        (n_out as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut st_kv as *mut _ as *mut c_void,
                            &mut st_sc as *mut _ as *mut c_void,
                            &mut ch_kv as *mut _ as *mut c_void,
                            &mut ch_sc as *mut _ as *mut c_void,
                            &mut cnorm_p as *mut _ as *mut c_void,
                            &mut out_l as *mut _ as *mut c_void,
                            &mut sp_i as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            if (start_pos + nt) % 2 == 1 {
                let off = (nt - 1) * hd * 4;
                let kv_ref = self.kv_slot(kv_slot_idx);
                kv_ref.state_kv_r2[kv_slot].copy_from_dev_async(
                    0,
                    comp_kv_all_p + off as u64,
                    hd * 4,
                    &self.stream,
                )?;
                kv_ref.state_score_r2[kv_slot].copy_from_dev_async(
                    0,
                    comp_score_all_p + off as u64,
                    hd * 4,
                    &self.stream,
                )?;
            }
        } else if n_out > 0 {
            self.rms_norm(
                comp_kv_all_p,
                self.weight_bufs[cnorm.buf_idx].as_device_ptr(),
                comp_latent_all_p,
                n_out,
                hd,
            )?;
        }

        if n_out > 0 {
            self.matmul(ik_w, comp_latent_all_p, ik_all_p, n_out, false)?;
            self.rms_norm(
                ik_all_p,
                self.weight_bufs[ik_n.buf_idx].as_device_ptr(),
                ik_all_p,
                n_out,
                idx_dim,
            )?;
            self.stream.synchronize()?;
            {
                // SAFETY: stream synchronized before writing pin_comp_pos; n_out <= nt <= max_chunk.
                let cp_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_comp_pos, n_out) };
                for (b, slot) in cp_sl.iter_mut().enumerate() {
                    *slot = ((start_blocks + b) * ratio) as i32;
                }
                self.dev_comp_pos.upload_at_async(0, cp_sl, &self.stream)?;
            }
            self.apply_rope(
                ik_all_p,
                self.dev_comp_pos.as_device_ptr(),
                n_out,
                1,
                idx_dim,
                idx_dim - self.cfg.n_rot,
                true,
                1.0,
            )?;
            self.apply_rope(
                comp_latent_all_p,
                self.dev_comp_pos.as_device_ptr(),
                n_out,
                1,
                hd,
                n_nope,
                true,
                1.0,
            )?;
            let mut comp_p = comp_latent_all_p;
            let mut ik_p = ik_all_p;
            let mut cc_p = self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
            let mut first_row = start_blocks as i32;
            let mut n_blk_i = n_out as i32;
            let mut hd_i = hd as i32;
            let mut id_i = idx_dim as i32;
            let mut st_i = DSV41_COMP_STRIDE as i32;
            // SAFETY: device pointers and strides match k_pack_comp_cache_f16 ABI.
            unsafe {
                self.kernels.pack_comp_cache_f16.launch(
                    (div_ceil(n_out * DSV41_COMP_STRIDE, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut comp_p as *mut _ as *mut c_void,
                        &mut ik_p as *mut _ as *mut c_void,
                        &mut cc_p as *mut _ as *mut c_void,
                        &mut first_row as *mut _ as *mut c_void,
                        &mut n_blk_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut id_i as *mut _ as *mut c_void,
                        &mut st_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        let comp_us = t0_comp.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += comp_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(comp_us);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hoisted_prefill_layer(
        &mut self,
        il: usize,
        kv_slot_idx: usize,
        nt: usize,
        history: &[i32],
        start_pos: usize,
        dspark_active: bool,
        cand_sub_max: &mut [usize],
        pf_prof: &mut PrefillProfileState,
    ) -> Result<(), String> {
        self.run_hoisted_prefill_layer_ex(
            il,
            kv_slot_idx,
            nt,
            history,
            start_pos,
            dspark_active,
            cand_sub_max,
            pf_prof,
            0,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hoisted_prefill_layer_ex(
        &mut self,
        il: usize,
        kv_slot_idx: usize,
        nt: usize,
        history: &[i32],
        start_pos: usize,
        dspark_active: bool,
        cand_sub_max: &mut [usize],
        pf_prof: &mut PrefillProfileState,
        inp_base_override: u64,
        slot_cap: Option<Phase1SlotCapture<'_>>,
    ) -> Result<(), String> {
        let inp_base = if inp_base_override != 0 {
            inp_base_override
        } else {
            self.inp_buf.as_device_ptr()
        };
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let n_lora_q = self.cfg.n_lora_q;
        let n_ih = self.cfg.indexer_head_count;
        let idx_dim = DSV41_IDX_DIM;
        let ng = self.cfg.o_group_count;
        let out_g = self.cfg.o_lora_rank;
        let in_g = nh * hd / ng;
        let ff_exp = self.cfg.n_ff_exp;
        let n_exp = self.cfg.n_expert;
        let n_nope = hd - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let ratio = self.cfg.compress_ratios[il] as usize;
        let comp_rope = ratio != 0;
        let has_kv_src = ratio != 0
            && self.cfg.kv_src[il] as usize == il
            && !(il == DSV41_YOCO_SPLIT_LAYER && self.active_prefill_skip_l20_comp);
        let has_topk_src = ratio != 0 && self.cfg.topk_src[il] as usize == il;
        let pick_blk = has_topk_src && self.cfg.cand_src == il as i32;
        let total_comp_end = if ratio != 0 { (start_pos + nt) / ratio } else { 0 };
        let total_blk_end = if ratio != 0 {
            (total_comp_end + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size
        } else {
            0
        };
        let need_idx = has_topk_src
            && total_comp_end > 0
            && !(self.opt_trunk
                && total_comp_end <= self.cfg.indexer_top_k
                && (!pick_blk || total_blk_end <= self.cfg.cand_topk_blocks));

        if let Some(ei) = self.cfg.engram_index(il) {
            if let (Some(ekv), Some(egate)) = (self.layers[il].engram_kv, self.layers[il].engram_gate) {
                let te = Instant::now();
                let n_cols = self.cfg.ple_n_heads;
                let h_dim = self.cfg.ple_head_dim;
                let hoist_ekv = align256(ekv.n_out * ekv.k_in * 2) <= FP16_STAGE_BYTES
                    && ATTN_SUBCHUNK * ekv.k_in * 2 <= self.x_f16_stage.bytes();
                if hoist_ekv {
                    self.dequant_weight_f16(ekv, self.w_f16_stage.as_device_ptr())?;
                }
                let mut sub0 = 0usize;
                while sub0 < nt {
                    let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                    let sub_pos = start_pos + sub0;
                    engram_hash_sequence(
                        &self.cfg,
                        ei,
                        &history[..sub_pos + sub_m],
                        sub_pos,
                        &mut self.host_engram_ids[..sub_m * n_cols],
                    );
                    // SAFETY: pin_engram_rows[ei] holds max_chunk * n_cols * h_dim f32 values; subchunks are disjoint.
                    let eng_out = unsafe {
                        core::slice::from_raw_parts_mut(
                            (self.pin_engram_rows[ei].as_mut_ptr() as *mut f32)
                                .add(sub0 * n_cols * h_dim),
                            sub_m * n_cols * h_dim,
                        )
                    };
                    let eng_ty = self.engram_ty.unwrap_or(GgmlType::IQ4_NL);
                    if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
                        gather_engram_rows_f32_typed(
                            engram_tbl,
                            eng_ty,
                            h_dim,
                            &self.host_engram_ids[..sub_m * n_cols],
                            eng_out,
                        )
                        .map_err(|e| format!("engram gather failed: {e}"))?;
                    } else if let Some((file, base_off, _)) =
                        self.model.tensor_file_loc("per_layer_token_embd.weight")
                    {
                        gather_engram_rows_pread_typed(
                            file,
                            base_off,
                            eng_ty,
                            h_dim,
                            &self.host_engram_ids[..sub_m * n_cols],
                            eng_out,
                            if sub_m >= 64 { Some(self.pool) } else { None },
                        )
                        .map_err(|e| format!("engram pread failed: {e}"))?;
                    }
                    self.engram_rows_dev[ei].upload_at_async(0, eng_out, &self.stream)?;
                    self.record_engram_dax_bytes(sub_m * n_cols, h_dim);
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add((sub_m * n_cols * h_dim * 4) as u64);
                    if hoist_ekv {
                        self.f32_to_f16(
                            self.engram_rows_dev[ei].as_device_ptr(),
                            self.x_f16_stage.as_device_ptr(),
                            sub_m * ekv.k_in,
                        )?;
                        self._cublas.gemm_f16_tn_f32(
                            self.w_f16_stage.as_device_ptr(),
                            self.x_f16_stage.as_device_ptr(),
                            self.engram_kv_proj.as_device_ptr(),
                            sub_m,
                            ekv.n_out,
                            ekv.k_in,
                            &self.stream,
                        )?;
                        if self.lora_active {
                            if let Some(ref pair) = self.layers[il].engram_kv_lora {
                                pair.apply_f32(
                                    &self.lora_ptx,
                                    self.engram_rows_dev[ei].as_device_ptr(),
                                    self.engram_kv_proj.as_device_ptr(),
                                    self.lora_scales_ptr(sub0),
                                    sub_m,
                                    &self.stream,
                                )?;
                            }
                        }
                        let mut x = inp_base + (sub0 * hc * d * 4) as u64;
                        let mut kvp = self.engram_kv_proj.as_device_ptr();
                        let mut eg = self.weight_bufs[egate.buf_idx].as_device_ptr();
                        let mut nt_i = sub_m as i32;
                        let mut hc_i = hc as i32;
                        let mut d_i = d as i32;
                        let mut eps = self.cfg.rms_eps;
                        // SAFETY: device pointers and dimensions match k_engram_apply ABI.
                        unsafe {
                            self.kernels.engram_apply.launch(
                                (hc as u32, sub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut x as *mut _ as *mut c_void,
                                    &mut kvp as *mut _ as *mut c_void,
                                    &mut eg as *mut _ as *mut c_void,
                                    &mut nt_i as *mut _ as *mut c_void,
                                    &mut hc_i as *mut _ as *mut c_void,
                                    &mut d_i as *mut _ as *mut c_void,
                                    &mut eps as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    } else {
                        self.launch_engram_gpu_at(il, ei, inp_base, sub0, sub_m)?;
                    }
                    sub0 += sub_m;
                }
                let eng_us = te.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.engram_us += eng_us;
                }
                self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
            }
        }

        let sp_pre1 = pf_prof.begin_span(0, &self.ctx, &self.stream)?;
        let t_pre1 = Instant::now();
        if dspark_active && (37..=39).contains(&il) {
            let cap_n = nt.min(DSPARK_CAPTURE_MAX_M);
            let cap_off = nt - cap_n;
            let main_h_ptr = self
                .dspark_main_hidden
                .as_ref()
                .ok_or("dspark_main_hidden buffer missing")?
                .as_device_ptr();
            self.launch_pool_mhc_mean(
                inp_base + (cap_off * hc * d * 4) as u64,
                main_h_ptr,
                cap_n,
                il - 37,
            )?;
        }

        let lyr = &self.layers[il];
        let hc_attn_fn = lyr.hc_attn_fn;
        let hc_attn_scale = lyr.hc_attn_scale;
        let hc_attn_base = lyr.hc_attn_base;
        let attn_norm_ptr = self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr();
        let wq_a = lyr.wq_a;
        let wq_b = lyr.wq_b;
        let wkv = lyr.wkv;
        let attn_q_a_norm_ptr = self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr();
        let attn_kv_a_norm_ptr = self.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr();
        let wo_a = lyr.wo_a;
        let wo_b = lyr.wo_b;
        let hc_ffn_fn = lyr.hc_ffn_fn;
        let hc_ffn_scale = lyr.hc_ffn_scale;
        let hc_ffn_base = lyr.hc_ffn_base;
        let ffn_norm_ptr = self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr();
        let ffn_gate_inp = lyr.ffn_gate_inp;
        let exp_probs_b_ptr = self.weight_bufs[lyr.exp_probs_b.buf_idx].as_device_ptr();
        let wg_sh = lyr.ffn_gate_shexp;
        let wu_sh = lyr.ffn_up_shexp;
        let wd_sh = lyr.ffn_down_shexp;
        let comp_wkv = lyr.attn_comp_wkv;
        let comp_wgate = lyr.attn_comp_wgate;
        let comp_norm = lyr.attn_comp_norm;
        let ik_w_opt = lyr.indexer_attn_k;
        let ik_n_opt = lyr.indexer_k_norm;
        let iq_w_opt = lyr.indexer_attn_q_b;
        let iw_w_opt = lyr.indexer_proj;

        let qr_all_p = self.dev_moe_out.as_device_ptr();
        let kv_cur_all_p = qr_all_p + align256(nt * n_lora_q * 4) as u64;
        let iw_all_p = kv_cur_all_p + align256(nt * hd * 4) as u64;
        let comp_kv_all_p = iw_all_p + align256(nt * n_ih * 4) as u64;
        let comp_score_all_p = comp_kv_all_p + align256(nt * hd * 4) as u64;
        let comp_latent_all_p = comp_score_all_p + align256(nt * hd * 4) as u64;
        let ik_all_p = comp_latent_all_p + align256(nt * hd * 4) as u64;

        self.dequant_weight_f16(hc_attn_fn, self.w_f16_stage.as_device_ptr())?;
        self.hc_mixes_hoisted(
            inp_base,
            self.w_f16_stage.as_device_ptr(),
            hc_attn_scale,
            hc_attn_base,
            self.attn_pre.as_device_ptr(),
            self.attn_post.as_device_ptr(),
            self.attn_comb.as_device_ptr(),
            nt,
        )?;
        if il == 0 {
            self.hc_take0(inp_base, self.cur_f32.as_device_ptr(), nt)?;
        } else {
            self.hc_pre(
                inp_base,
                self.pre_prev.as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                nt,
            )?;
        }
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            attn_norm_ptr,
            self.cur_f32.as_device_ptr(),
            nt,
            d,
        )?;

        let wq_a_f16 = self.w_f16_stage.as_device_ptr();
        let wkv_f16 = wq_a_f16 + align256(n_lora_q * d * 2) as u64;
        let comp_wkv_f16 = wkv_f16 + align256(hd * d * 2) as u64;
        let comp_wgate_f16 = comp_wkv_f16 + align256(hd * d * 2) as u64;
        let iw_f16 = comp_wgate_f16 + align256(hd * d * 2) as u64;

        self.dequant_weight_f16(wq_a, wq_a_f16)?;
        self.dequant_weight_f16(wkv, wkv_f16)?;
        if has_kv_src {
            self.dequant_weight_f16(comp_wkv.ok_or("missing attn_comp_wkv")?, comp_wkv_f16)?;
            if ratio == 2 {
                self.dequant_weight_f16(comp_wgate.ok_or("missing attn_comp_wgate")?, comp_wgate_f16)?;
            }
        }
        if need_idx {
            self.dequant_weight_f16(iw_w_opt.ok_or("missing indexer_proj")?, iw_f16)?;
        }

        let s1_tile_m = (self.x_f16_stage.bytes() / (d * 2)).min(nt).min(1024).max(1);
        let mut t0 = 0usize;
        while t0 < nt {
            let tm = (nt - t0).min(s1_tile_m);
            let cur_t = self.cur_f32.as_device_ptr() + (t0 * d * 4) as u64;
            let xf_p = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(cur_t, xf_p, tm * d)?;
            self._cublas.gemm_f16_tn_f32(
                wq_a_f16,
                xf_p,
                qr_all_p + (t0 * n_lora_q * 4) as u64,
                tm,
                n_lora_q,
                d,
                &self.stream,
            )?;
            self._cublas.gemm_f16_tn_f32(
                wkv_f16,
                xf_p,
                kv_cur_all_p + (t0 * hd * 4) as u64,
                tm,
                hd,
                d,
                &self.stream,
            )?;
            if has_kv_src {
                self._cublas.gemm_f16_tn_f32(
                    comp_wkv_f16,
                    xf_p,
                    comp_kv_all_p + (t0 * hd * 4) as u64,
                    tm,
                    hd,
                    d,
                    &self.stream,
                )?;
                if ratio == 2 {
                    self._cublas.gemm_f16_tn_f32(
                        comp_wgate_f16,
                        xf_p,
                        comp_score_all_p + (t0 * hd * 4) as u64,
                        tm,
                        hd,
                        d,
                        &self.stream,
                    )?;
                }
            }
            if need_idx {
                self._cublas.gemm_f16_tn_f32(
                    iw_f16,
                    xf_p,
                    iw_all_p + (t0 * n_ih * 4) as u64,
                    tm,
                    n_ih,
                    d,
                    &self.stream,
                )?;
            }
            t0 += tm;
        }

        self.rms_norm(qr_all_p, attn_q_a_norm_ptr, qr_all_p, nt, n_lora_q)?;
        self.rms_norm(kv_cur_all_p, attn_kv_a_norm_ptr, kv_cur_all_p, nt, hd)?;
        self.apply_rope(
            kv_cur_all_p,
            self.dev_pos.as_device_ptr(),
            nt,
            1,
            hd,
            n_nope,
            comp_rope,
            1.0,
        )?;
        if need_idx {
            let mut ptr = iw_all_p;
            let mut s = 1.0f32 / ((n_ih * idx_dim) as f32).sqrt();
            let mut n_i = (nt * n_ih) as i32;
            // SAFETY: iw_all_p holds nt * n_ih f32 elements inside dev_moe_out.
            unsafe {
                self.kernels.scale_inplace.launch(
                    (div_ceil(nt * n_ih, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut ptr as *mut _ as *mut c_void,
                        &mut s as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        let pre1_us = t_pre1.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += pre1_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(pre1_us);
        pf_prof.end_span(sp_pre1, &self.stream)?;

        let sp_idx = pf_prof.begin_span(1, &self.ctx, &self.stream)?;
        let t_idx = Instant::now();
        if has_kv_src {
            let kv_slot = Dsv41KvCache::comp_slot_for_src_layer(il).ok_or("bad kv_src")?;
            let cnorm = comp_norm.ok_or("missing attn_comp_norm")?;
            let ik_w = ik_w_opt.ok_or("missing indexer_attn_k")?;
            let ik_n = ik_n_opt.ok_or("missing indexer_k_norm")?;
            let start_blocks = start_pos / ratio;
            let end_blocks = (start_pos + nt) / ratio;
            let n_out = end_blocks - start_blocks;

            if ratio == 2 {
                if n_out > 0 {
                    let kv_ref = self.kv_slot(kv_slot_idx);
                    let mut st_kv = kv_ref.state_kv_r2[kv_slot].as_device_ptr();
                    let mut st_sc = kv_ref.state_score_r2[kv_slot].as_device_ptr();
                    let mut ch_kv = comp_kv_all_p;
                    let mut ch_sc = comp_score_all_p;
                    let mut cnorm_p = self.weight_bufs[cnorm.buf_idx].as_device_ptr();
                    let mut out_l = comp_latent_all_p;
                    let mut sp_i = start_pos as i32;
                    let mut nt_i = nt as i32;
                    let mut hd_i = hd as i32;
                    let mut eps = self.cfg.rms_eps;
                    // SAFETY: device pointers and shapes match k_compress_r2_finish kernel ABI.
                    unsafe {
                        self.kernels.compress_r2_finish.launch(
                            (n_out as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut st_kv as *mut _ as *mut c_void,
                                &mut st_sc as *mut _ as *mut c_void,
                                &mut ch_kv as *mut _ as *mut c_void,
                                &mut ch_sc as *mut _ as *mut c_void,
                                &mut cnorm_p as *mut _ as *mut c_void,
                                &mut out_l as *mut _ as *mut c_void,
                                &mut sp_i as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                if (start_pos + nt) % 2 == 1 {
                    let off = (nt - 1) * hd * 4;
                    let kv_ref = self.kv_slot(kv_slot_idx);
                    kv_ref.state_kv_r2[kv_slot].copy_from_dev_async(
                        0,
                        comp_kv_all_p + off as u64,
                        hd * 4,
                        &self.stream,
                    )?;
                    kv_ref.state_score_r2[kv_slot].copy_from_dev_async(
                        0,
                        comp_score_all_p + off as u64,
                        hd * 4,
                        &self.stream,
                    )?;
                }
            } else if n_out > 0 {
                self.rms_norm(
                    comp_kv_all_p,
                    self.weight_bufs[cnorm.buf_idx].as_device_ptr(),
                    comp_latent_all_p,
                    n_out,
                    hd,
                )?;
            }

            if n_out > 0 {
                self.matmul(ik_w, comp_latent_all_p, ik_all_p, n_out, false)?;
                self.rms_norm(
                    ik_all_p,
                    self.weight_bufs[ik_n.buf_idx].as_device_ptr(),
                    ik_all_p,
                    n_out,
                    idx_dim,
                )?;
                {
                    let comp_pos_off = slot_cap.as_ref().map_or(0, |sc| sc.slot_tok_off);
                    // SAFETY: pin_comp_pos holds max_chunk i32 values and comp_pos_off + n_out <= max_chunk.
                    let cp_sl = unsafe {
                        core::slice::from_raw_parts_mut(
                            (self.pin_comp_pos.as_mut_ptr() as *mut i32).add(comp_pos_off),
                            n_out,
                        )
                    };
                    for (b, slot) in cp_sl.iter_mut().enumerate() {
                        *slot = ((start_blocks + b) * ratio) as i32;
                    }
                    self.dev_comp_pos.upload_at_async(0, cp_sl, &self.stream)?;
                }
                self.apply_rope(
                    ik_all_p,
                    self.dev_comp_pos.as_device_ptr(),
                    n_out,
                    1,
                    idx_dim,
                    idx_dim - self.cfg.n_rot,
                    true,
                    1.0,
                )?;
                self.apply_rope(
                    comp_latent_all_p,
                    self.dev_comp_pos.as_device_ptr(),
                    n_out,
                    1,
                    hd,
                    n_nope,
                    true,
                    1.0,
                )?;
                let mut comp_p = comp_latent_all_p;
                let mut ik_p = ik_all_p;
                let mut cc_p = self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                let mut first_row = start_blocks as i32;
                let mut n_blk_i = n_out as i32;
                let mut hd_i = hd as i32;
                let mut id_i = idx_dim as i32;
                let mut st_i = DSV41_COMP_STRIDE as i32;
                // SAFETY: device pointers and strides match k_pack_comp_cache_f16 ABI.
                unsafe {
                    self.kernels.pack_comp_cache_f16.launch(
                        (div_ceil(n_out * DSV41_COMP_STRIDE, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut comp_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut cc_p as *mut _ as *mut c_void,
                            &mut first_row as *mut _ as *mut c_void,
                            &mut n_blk_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut id_i as *mut _ as *mut c_void,
                            &mut st_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
        }

        if has_topk_src && total_comp_end > 0 {
            let kv_src_il = self.cfg.kv_src[il] as usize;
            let kv_slot = Dsv41KvCache::comp_slot_for_src_layer(kv_src_il).ok_or("bad kv_src")?;
            let iq_all_p = self.cur_f32.as_device_ptr();
            if need_idx {
                self.dequant_weight_f16(iq_w_opt.ok_or("missing indexer_attn_q_b")?, self.w_f16_stage.as_device_ptr())?;
                self.f32_to_f16(qr_all_p, self.x_f16_stage.as_device_ptr(), nt * n_lora_q)?;
                self._cublas.gemm_f16_tn_f32(
                    self.w_f16_stage.as_device_ptr(),
                    self.x_f16_stage.as_device_ptr(),
                    iq_all_p,
                    nt,
                    n_ih * idx_dim,
                    n_lora_q,
                    &self.stream,
                )?;
                self.apply_rope(
                    iq_all_p,
                    self.dev_pos.as_device_ptr(),
                    nt,
                    n_ih,
                    idx_dim,
                    idx_dim - self.cfg.n_rot,
                    true,
                    1.0,
                )?;
            }

            let mut sub0 = 0usize;
            while sub0 < nt {
                let sub_idx = sub0 / ATTN_SUBCHUNK;
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                let sub_pos = start_pos + sub0;
                let max_n_comp = (sub_pos + sub_m) / ratio;
                if max_n_comp > 0 {
                    let n_vis_dev = if ratio == 2 {
                        self.dev_n_vis_r2.as_device_ptr() + (sub0 * 4) as u64
                    } else {
                        self.dev_n_vis_r1.as_device_ptr() + (sub0 * 4) as u64
                    };
                    let topk_sub_ptr =
                        self.topk_idx.as_device_ptr() + (sub0 * self.cfg.indexer_top_k * 4) as u64;
                    let cand_sub_ptr = self.cand_blocks.as_device_ptr()
                        + (sub0 * self.cfg.cand_topk_blocks * 4) as u64;
                    let n_blk_max =
                        (max_n_comp + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size;
                    let skip_idx_score = self.opt_trunk
                        && max_n_comp <= self.cfg.indexer_top_k
                        && (!pick_blk || n_blk_max <= self.cfg.cand_topk_blocks);

                    if !skip_idx_score {
                        let prev_max = cand_sub_max[sub_idx];
                        let use_blk =
                            self.cfg.cand_src >= 0 && (il as i32) > self.cfg.cand_src && prev_max > 0;
                        let n_cb_i: i32 = if use_blk {
                            let n_blk_prev = (prev_max + self.cfg.cand_block_size - 1)
                                / self.cfg.cand_block_size;
                            self.cfg.cand_topk_blocks.min(n_blk_prev) as i32
                        } else {
                            0
                        };
                        let cbs_i = self.cfg.cand_block_size as i32;
                        let n_cand_out = self.cfg.cand_topk_blocks.min(n_blk_max);
                        if pick_blk {
                            cand_sub_max[sub_idx] = max_n_comp;
                        }
                        let k_sel = max_n_comp.min(self.cfg.indexer_top_k);
                        let mut idx_t0 = 0usize;
                        while idx_t0 < sub_m {
                            let idx_m = (sub_m - idx_t0).min(IDX_SUBCHUNK);
                            let nv_chunk = n_vis_dev + (idx_t0 * 4) as u64;
                            let mut cb_ptr: u64 = if use_blk {
                                cand_sub_ptr + (idx_t0 * (n_cb_i as usize) * 4) as u64
                            } else {
                                0
                            };
                            let mut n_cb_arg = n_cb_i;
                            let mut cbs_arg = cbs_i;
                            let mut iq_p =
                                iq_all_p + ((sub0 + idx_t0) * n_ih * idx_dim * 4) as u64;
                            let mut cc_p =
                                self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                            let mut iw_p = iw_all_p + ((sub0 + idx_t0) * n_ih * 4) as u64;
                            let mut nv_p = nv_chunk;
                            let mut sc_p = self.idx_scores.as_device_ptr();
                            let mut nt_i = idx_m as i32;
                            let mut mc_i = max_n_comp as i32;
                            let mut nih_i = n_ih as i32;
                            let mut id_i = idx_dim as i32;
                            let mut st_i = DSV41_COMP_STRIDE as i32;
                            let mut hd_i = hd as i32;
                            let total_cand_keys = (n_cb_i as usize) * self.cfg.cand_block_size;
                            if idx_m >= 32 && max_n_comp >= 128 && n_ih <= 32 && idx_dim == 128 {
                                let iq_f16_p = self.x_f16_stage.as_device_ptr();
                                self.f32_to_f16(iq_p, iq_f16_p, idx_m * n_ih * idx_dim)?;
                                let tile_c =
                                    (FP16_STAGE_BYTES / (idx_m * n_ih * 4)).min(2048).max(64);
                                let mut dots_p = self.w_f16_stage.as_device_ptr();
                                let mut c0 = 0usize;
                                while c0 < max_n_comp {
                                    let tile_n = (max_n_comp - c0).min(tile_c);
                                    let ik_tile_p =
                                        cc_p + ((c0 * DSV41_COMP_STRIDE + hd) * 2) as u64;
                                    self._cublas.gemm_strided_batched_f16_in(
                                        CUBLAS_OP_T,
                                        CUBLAS_OP_N,
                                        tile_n,
                                        idx_m * n_ih,
                                        idx_dim,
                                        1.0,
                                        ik_tile_p,
                                        DSV41_COMP_STRIDE,
                                        0,
                                        iq_f16_p,
                                        idx_dim,
                                        0,
                                        0.0,
                                        dots_p,
                                        CUDA_R_32F,
                                        tile_n,
                                        0,
                                        1,
                                        &self.stream,
                                    )?;
                                    let mut c0_i = c0 as i32;
                                    let mut tn_i = tile_n as i32;
                                    // SAFETY: dots_p aliases w_f16_stage with >= idx_m * n_ih * tile_n f32 elements.
                                    unsafe {
                                        self.kernels.indexer_reduce_relu_w.launch(
                                            (div_ceil(tile_n, 64), idx_m as u32, 1),
                                            (64, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut dots_p as *mut _ as *mut c_void,
                                                &mut iw_p as *mut _ as *mut c_void,
                                                &mut nv_p as *mut _ as *mut c_void,
                                                &mut cb_ptr as *mut _ as *mut c_void,
                                                &mut n_cb_arg as *mut _ as *mut c_void,
                                                &mut cbs_arg as *mut _ as *mut c_void,
                                                &mut sc_p as *mut _ as *mut c_void,
                                                &mut nt_i as *mut _ as *mut c_void,
                                                &mut mc_i as *mut _ as *mut c_void,
                                                &mut nih_i as *mut _ as *mut c_void,
                                                &mut c0_i as *mut _ as *mut c_void,
                                                &mut tn_i as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                    }
                                    c0 += tile_n;
                                }
                            } else if use_blk && total_cand_keys < max_n_comp {
                                let mut n_tot_sc = (idx_m * max_n_comp) as i32;
                                // SAFETY: sc_p holds idx_m * max_n_comp f32 elements; kernel ABI matches.
                                unsafe {
                                    self.kernels.fill_neg_inf.launch(
                                        (div_ceil(idx_m * max_n_comp, 256), 1, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut [
                                            &mut sc_p as *mut _ as *mut c_void,
                                            &mut n_tot_sc as *mut _ as *mut c_void,
                                        ],
                                    )?;
                                    if self.opt_trunk && idx_dim == 128 {
                                        self.kernels.lightning_indexer_score_cand_fast.launch(
                                            (div_ceil(total_cand_keys, 4), idx_m as u32, 1),
                                            (128, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut iq_p as *mut _ as *mut c_void,
                                                &mut cc_p as *mut _ as *mut c_void,
                                                &mut iw_p as *mut _ as *mut c_void,
                                                &mut nv_p as *mut _ as *mut c_void,
                                                &mut cb_ptr as *mut _ as *mut c_void,
                                                &mut n_cb_arg as *mut _ as *mut c_void,
                                                &mut cbs_arg as *mut _ as *mut c_void,
                                                &mut sc_p as *mut _ as *mut c_void,
                                                &mut nt_i as *mut _ as *mut c_void,
                                                &mut mc_i as *mut _ as *mut c_void,
                                                &mut nih_i as *mut _ as *mut c_void,
                                                &mut st_i as *mut _ as *mut c_void,
                                                &mut hd_i as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                    } else {
                                        self.kernels.lightning_indexer_score_cand.launch(
                                            (div_ceil(total_cand_keys, 64), idx_m as u32, 1),
                                            (64, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut iq_p as *mut _ as *mut c_void,
                                                &mut cc_p as *mut _ as *mut c_void,
                                                &mut iw_p as *mut _ as *mut c_void,
                                                &mut nv_p as *mut _ as *mut c_void,
                                                &mut cb_ptr as *mut _ as *mut c_void,
                                                &mut n_cb_arg as *mut _ as *mut c_void,
                                                &mut cbs_arg as *mut _ as *mut c_void,
                                                &mut sc_p as *mut _ as *mut c_void,
                                                &mut nt_i as *mut _ as *mut c_void,
                                                &mut mc_i as *mut _ as *mut c_void,
                                                &mut nih_i as *mut _ as *mut c_void,
                                                &mut id_i as *mut _ as *mut c_void,
                                                &mut st_i as *mut _ as *mut c_void,
                                                &mut hd_i as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                    }
                                }
                            } else {
                                // SAFETY: sc_p holds idx_m * max_n_comp f32 elements; kernel ABI matches.
                                unsafe {
                                    if self.opt_trunk && idx_dim == 128 {
                                        self.kernels.lightning_indexer_score_fast.launch(
                                            (div_ceil(max_n_comp, 4), idx_m as u32, 1),
                                            (128, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut iq_p as *mut _ as *mut c_void,
                                                &mut cc_p as *mut _ as *mut c_void,
                                                &mut iw_p as *mut _ as *mut c_void,
                                                &mut nv_p as *mut _ as *mut c_void,
                                                &mut cb_ptr as *mut _ as *mut c_void,
                                                &mut n_cb_arg as *mut _ as *mut c_void,
                                                &mut cbs_arg as *mut _ as *mut c_void,
                                                &mut sc_p as *mut _ as *mut c_void,
                                                &mut nt_i as *mut _ as *mut c_void,
                                                &mut mc_i as *mut _ as *mut c_void,
                                                &mut nih_i as *mut _ as *mut c_void,
                                                &mut st_i as *mut _ as *mut c_void,
                                                &mut hd_i as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                    } else {
                                        self.kernels.lightning_indexer_score.launch(
                                            (div_ceil(max_n_comp, 64), idx_m as u32, 1),
                                            (64, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut iq_p as *mut _ as *mut c_void,
                                                &mut cc_p as *mut _ as *mut c_void,
                                                &mut iw_p as *mut _ as *mut c_void,
                                                &mut nv_p as *mut _ as *mut c_void,
                                                &mut cb_ptr as *mut _ as *mut c_void,
                                                &mut n_cb_arg as *mut _ as *mut c_void,
                                                &mut cbs_arg as *mut _ as *mut c_void,
                                                &mut sc_p as *mut _ as *mut c_void,
                                                &mut nt_i as *mut _ as *mut c_void,
                                                &mut mc_i as *mut _ as *mut c_void,
                                                &mut nih_i as *mut _ as *mut c_void,
                                                &mut id_i as *mut _ as *mut c_void,
                                                &mut st_i as *mut _ as *mut c_void,
                                                &mut hd_i as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                    }
                                }
                            }

                            if pick_blk {
                                let bmax_row_bytes = n_blk_max.max(1) * 4;
                                assert!(bmax_row_bytes <= FP16_STAGE_BYTES);
                                let max_batch = (FP16_STAGE_BYTES / bmax_row_bytes).max(1);
                                let mut bmax_p = self.w_f16_stage.as_device_ptr();
                                let mut mc_i = max_n_comp as i32;
                                let mut bs_i = self.cfg.cand_block_size as i32;
                                let mut tkb_i = self.cfg.cand_topk_blocks as i32;
                                let mut nco_i = n_cand_out as i32;
                                let mut b_t0 = 0usize;
                                while b_t0 < idx_m {
                                    let bm = (idx_m - b_t0).min(max_batch);
                                    let mut sc_p = self.idx_scores.as_device_ptr()
                                        + (b_t0 * max_n_comp * 4) as u64;
                                    let mut nv_p = nv_chunk + (b_t0 * 4) as u64;
                                    let mut cb_out = cand_sub_ptr
                                        + ((idx_t0 + b_t0) * n_cand_out * 4) as u64;
                                    let mut nt_i = bm as i32;
                                    // SAFETY: bmax_p aliases w_f16_stage with >= bm * n_blk_max f32 elements.
                                    unsafe {
                                        self.kernels.cand_pool_topk.launch(
                                            (bm as u32, 1, 1),
                                            (256, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut sc_p as *mut _ as *mut c_void,
                                                &mut nv_p as *mut _ as *mut c_void,
                                                &mut bmax_p as *mut _ as *mut c_void,
                                                &mut cb_out as *mut _ as *mut c_void,
                                                &mut nt_i as *mut _ as *mut c_void,
                                                &mut mc_i as *mut _ as *mut c_void,
                                                &mut bs_i as *mut _ as *mut c_void,
                                                &mut tkb_i as *mut _ as *mut c_void,
                                                &mut nco_i as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                    }
                                    b_t0 += bm;
                                }
                            }

                            let mut sc_p = self.idx_scores.as_device_ptr();
                            let mut nv_p = nv_chunk;
                            let mut tk_out = topk_sub_ptr + (idx_t0 * k_sel * 4) as u64;
                            let mut nt_i = idx_m as i32;
                            let mut mc_i = max_n_comp as i32;
                            let mut tk_i = k_sel as i32;
                            // SAFETY: idx_scores and topk_idx bounds match k_indexer_topk_sort ABI.
                            unsafe {
                                self.kernels.indexer_topk_sort.launch(
                                    (idx_m as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut sc_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut tk_out as *mut _ as *mut c_void,
                                        &mut nt_i as *mut _ as *mut c_void,
                                        &mut mc_i as *mut _ as *mut c_void,
                                        &mut tk_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                            idx_t0 += idx_m;
                        }
                    } else {
                        if pick_blk {
                            let n_cand_out = self.cfg.cand_topk_blocks.min(n_blk_max);
                            cand_sub_max[sub_idx] = max_n_comp;
                            let bmax_row_bytes = n_blk_max.max(1) * 4;
                            assert!(bmax_row_bytes <= FP16_STAGE_BYTES);
                            let max_batch = (FP16_STAGE_BYTES / bmax_row_bytes).max(1);
                            let mut bmax_p = self.w_f16_stage.as_device_ptr();
                            let mut mc_i = max_n_comp as i32;
                            let mut bs_i = self.cfg.cand_block_size as i32;
                            let mut tkb_i = self.cfg.cand_topk_blocks as i32;
                            let mut nco_i = n_cand_out as i32;
                            let mut b_t0 = 0usize;
                            while b_t0 < sub_m {
                                let bm = (sub_m - b_t0).min(max_batch);
                                let mut sc_p = self.idx_scores.as_device_ptr();
                                let mut nv_p = n_vis_dev + (b_t0 * 4) as u64;
                                let mut cb_out = cand_sub_ptr + (b_t0 * n_cand_out * 4) as u64;
                                let mut nt_i = bm as i32;
                                // SAFETY: skip_idx_score guarantees n_blk_vis <= top_k_blocks so scores is unread.
                                unsafe {
                                    self.kernels.cand_pool_topk.launch(
                                        (bm as u32, 1, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut [
                                            &mut sc_p as *mut _ as *mut c_void,
                                            &mut nv_p as *mut _ as *mut c_void,
                                            &mut bmax_p as *mut _ as *mut c_void,
                                            &mut cb_out as *mut _ as *mut c_void,
                                            &mut nt_i as *mut _ as *mut c_void,
                                            &mut mc_i as *mut _ as *mut c_void,
                                            &mut bs_i as *mut _ as *mut c_void,
                                            &mut tkb_i as *mut _ as *mut c_void,
                                            &mut nco_i as *mut _ as *mut c_void,
                                        ],
                                    )?;
                                }
                                b_t0 += bm;
                            }
                        }

                        let k_sel = max_n_comp.min(self.cfg.indexer_top_k);
                        let mut sc_p = self.idx_scores.as_device_ptr();
                        let mut nv_p = n_vis_dev;
                        let mut tk_out = topk_sub_ptr;
                        let mut nt_i = sub_m as i32;
                        let mut mc_i = max_n_comp as i32;
                        let mut tk_i = k_sel as i32;
                        // SAFETY: skip_idx_score guarantees max_n_comp <= indexer_top_k so scores is unread.
                        unsafe {
                            self.kernels.indexer_topk_sort.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut sc_p as *mut _ as *mut c_void,
                                    &mut nv_p as *mut _ as *mut c_void,
                                    &mut tk_out as *mut _ as *mut c_void,
                                    &mut nt_i as *mut _ as *mut c_void,
                                    &mut mc_i as *mut _ as *mut c_void,
                                    &mut tk_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    }
                }
                sub0 += sub_m;
            }
        }
        let idx_us = t_idx.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.attn_us += idx_us;
        }
        self.phase_telemetry.kv_attn_us = self.phase_telemetry.kv_attn_us.saturating_add(idx_us);
        pf_prof.end_span(sp_idx, &self.stream)?;

        let f16_sub_bytes = ATTN_SUBCHUNK * nh * hd * 2;
        let mut slot_ptrs = [0u64; 4];
        slot_ptrs[0] = self.q.as_device_ptr();
        slot_ptrs[1] = slot_ptrs[0] + f16_sub_bytes as u64;
        let mut macro_subs = 2usize;
        if self.idx_scores.bytes() >= f16_sub_bytes {
            slot_ptrs[2] = self.idx_scores.as_device_ptr();
            macro_subs = 3;
            if self.idx_scores.bytes() >= 2 * f16_sub_bytes {
                slot_ptrs[3] = slot_ptrs[2] + f16_sub_bytes as u64;
                macro_subs = 4;
            }
        }

        let oa_f16_all_p = self.cur_f32.as_device_ptr();
        let n_subchunks = (nt + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;
        let kv_slot_opt = if ratio != 0 {
            Some(Dsv41KvCache::comp_slot_for_src_layer(self.cfg.kv_src[il] as usize).ok_or("bad kv_src")?)
        } else {
            None
        };
        let raw_ring_ptr = self.kv_slot(kv_slot_idx).raw_rings[il].as_device_ptr();
        let raw_ring_size = self.kv_slot(kv_slot_idx).raw_ring_size;
        let comp_cache_ptr = kv_slot_opt
            .map(|ks| self.kv_slot(kv_slot_idx).comp_caches[ks].as_device_ptr())
            .unwrap_or(0);

        let mut macro_sub0 = 0usize;
        while macro_sub0 < n_subchunks {
            let m_subs = (n_subchunks - macro_sub0).min(macro_subs);
            let macro_tok0 = macro_sub0 * ATTN_SUBCHUNK;
            let macro_toks = (nt - macro_tok0).min(m_subs * ATTN_SUBCHUNK);

            let sp_wqb = pf_prof.begin_span(0, &self.ctx, &self.stream)?;
            let t_wqb = Instant::now();
            self.dequant_weight_f16(wq_b, self.w_f16_stage.as_device_ptr())?;
            self.f32_to_f16(
                qr_all_p + (macro_tok0 * n_lora_q * 4) as u64,
                self.x_f16_stage.as_device_ptr(),
                macro_toks * n_lora_q,
            )?;
            for s in 0..m_subs {
                let sub0 = (macro_sub0 + s) * ATTN_SUBCHUNK;
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                let qr_f16_s =
                    self.x_f16_stage.as_device_ptr() + (s * ATTN_SUBCHUNK * n_lora_q * 2) as u64;
                self._cublas.gemm_f16_tn_f32(
                    self.w_f16_stage.as_device_ptr(),
                    qr_f16_s,
                    self.attn_out.as_device_ptr(),
                    sub_m,
                    nh * hd,
                    n_lora_q,
                    &self.stream,
                )?;
                self.apply_rope_to_f16(
                    self.attn_out.as_device_ptr(),
                    slot_ptrs[s],
                    self.dev_pos.as_device_ptr() + (sub0 * 4) as u64,
                    sub_m,
                    nh,
                    hd,
                    n_nope,
                    comp_rope,
                    1.0,
                )?;
            }
            let wqb_us = t_wqb.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += wqb_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(wqb_us);
            pf_prof.end_span(sp_wqb, &self.stream)?;

            for s in 0..m_subs {
                let sub0 = (macro_sub0 + s) * ATTN_SUBCHUNK;
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                let sub_pos = start_pos + sub0;

                let sp_at = pf_prof.begin_span(2, &self.ctx, &self.stream)?;
                let t_at = Instant::now();
                {
                    let mut kv_p = kv_cur_all_p + (sub0 * hd * 4) as u64;
                    let mut ring_p = raw_ring_ptr;
                    let mut pos_p = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
                    let mut nt_i = sub_m as i32;
                    let mut hd_i = hd as i32;
                    let mut rs_i = raw_ring_size as i32;
                    // SAFETY: kv_cur_all_p and raw_rings bounds match k_kv_write_raw_f16 ABI.
                    unsafe {
                        self.kernels.kv_write_raw_f16.launch(
                            (div_ceil(sub_m * hd, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut kv_p as *mut _ as *mut c_void,
                                &mut ring_p as *mut _ as *mut c_void,
                                &mut pos_p as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void,
                                &mut rs_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                let max_n_comp = if ratio != 0 { (sub_pos + sub_m) / ratio } else { 0 };
                let (active_cc, active_tk, active_nv, k_sel_layer) = if max_n_comp > 0 {
                    let nv_dev = if ratio == 2 {
                        self.dev_n_vis_r2.as_device_ptr() + (sub0 * 4) as u64
                    } else {
                        self.dev_n_vis_r1.as_device_ptr() + (sub0 * 4) as u64
                    };
                    (
                        comp_cache_ptr,
                        self.topk_idx.as_device_ptr() + (sub0 * self.cfg.indexer_top_k * 4) as u64,
                        nv_dev,
                        max_n_comp.min(self.cfg.indexer_top_k),
                    )
                } else {
                    (0u64, 0u64, 0u64, 0usize)
                };

                self.run_layer_attn_prefill_tc_impl(
                    il,
                    kv_slot_idx,
                    sub0,
                    0,
                    sub_m,
                    sub_pos,
                    active_cc,
                    active_tk,
                    active_nv,
                    k_sel_layer,
                    kq_scale,
                    Some(slot_ptrs[s]),
                )?;
                let raw_kv_rows = (sub_pos + sub_m).min(self.cfg.sliding_window) as u64;
                let kv_read_bytes = raw_kv_rows
                    .saturating_mul((hd * 2) as u64)
                    .saturating_add((k_sel_layer as u64).saturating_mul((DSV41_COMP_STRIDE * 2) as u64));
                self.phase_telemetry.vram_bytes_moved = self
                    .phase_telemetry
                    .vram_bytes_moved
                    .saturating_add(kv_read_bytes);
                let at_us = t_at.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.attn_us += at_us;
                }
                self.phase_telemetry.kv_attn_us = self.phase_telemetry.kv_attn_us.saturating_add(at_us);
                pf_prof.end_span(sp_at, &self.stream)?;

                let sp_ir = pf_prof.begin_span(3, &self.ctx, &self.stream)?;
                let t_ir = Instant::now();
                self.apply_rope_to_f16(
                    self.attn_out.as_device_ptr(),
                    slot_ptrs[s],
                    self.dev_pos.as_device_ptr() + (sub0 * 4) as u64,
                    sub_m,
                    nh,
                    hd,
                    n_nope,
                    comp_rope,
                    -1.0,
                )?;
                let ir_us = t_ir.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.trunk_us += ir_us;
                }
                self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(ir_us);
                pf_prof.end_span(sp_ir, &self.stream)?;
            }

            let sp_woa = pf_prof.begin_span(3, &self.ctx, &self.stream)?;
            let t_woa = Instant::now();
            self.dequant_wo_a_f16(wo_a, self.w_f16_stage.as_device_ptr())?;
            for pair in 0..2 {
                let s_start = pair * 2;
                if s_start >= m_subs {
                    break;
                }
                let s_end = (s_start + 2).min(m_subs);
                let pair_tok0 = (macro_sub0 + s_start) * ATTN_SUBCHUNK;
                let pair_m = (nt - pair_tok0).min((s_end - s_start) * ATTN_SUBCHUNK);
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    out_g,
                    pair_m,
                    in_g,
                    1.0,
                    self.w_f16_stage.as_device_ptr(),
                    in_g,
                    (out_g * in_g) as i64,
                    slot_ptrs[s_start],
                    ng * in_g,
                    in_g as i64,
                    0.0,
                    oa_f16_all_p + (pair_tok0 * ng * out_g * 2) as u64,
                    CUDA_R_16F,
                    ng * out_g,
                    out_g as i64,
                    ng,
                    &self.stream,
                )?;
            }
            let woa_us = t_woa.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += woa_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(woa_us);
            pf_prof.end_span(sp_woa, &self.stream)?;

            macro_sub0 += m_subs;
        }

        let sp_wob = pf_prof.begin_span(3, &self.ctx, &self.stream)?;
        let t_wob = Instant::now();
        self.dequant_weight_f16(wo_b, self.w_f16_stage.as_device_ptr())?;
        self._cublas.gemm_f16_tn_f32(
            self.w_f16_stage.as_device_ptr(),
            oa_f16_all_p,
            self.dev_moe_out.as_device_ptr(),
            nt,
            d,
            ng * out_g,
            &self.stream,
        )?;
        if self.lora_active {
            if let Some(ref pair) = self.layers[il].wo_b_lora {
                pair.apply_f16(
                    &self.lora_ptx,
                    oa_f16_all_p,
                    self.dev_moe_out.as_device_ptr(),
                    self.lora_scales_ptr(0),
                    nt,
                    &self.stream,
                )?;
            }
        }

        if let Some(ref sc) = slot_cap {
            sc.ev_attn_ready.record(&self.stream)?;
            self.stream_d2h.wait_event(sc.ev_attn_ready)?;
            let attn_elems = nt * d;
            // SAFETY: sc.attn_dst_ptr points to a quiescent pinned slot buffer holding >= nt * d f32s.
            let attn_dst = unsafe { core::slice::from_raw_parts_mut(sc.attn_dst_ptr, attn_elems) };
            self.dev_moe_out.download_at_async(0, attn_dst, &self.stream_d2h)?;
            sc.ev_attn_d2h_done.record(&self.stream_d2h)?;
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((attn_elems * 4) as u64);
        }

        let hc_ffn_f16_p = self.w_f16_stage.as_device_ptr();
        let gate_inp_f16_p = hc_ffn_f16_p + align256(hc_ffn_fn.n_out * hc_ffn_fn.k_in * 2) as u64;
        let wg_sh_f16_p = gate_inp_f16_p + align256(n_exp * d * 2) as u64;
        let wu_sh_f16_p = wg_sh_f16_p + align256(ff_exp * d * 2) as u64;
        let wd_sh_f16_p = wu_sh_f16_p + align256(ff_exp * d * 2) as u64;
        self.dequant_weight_f16(hc_ffn_fn, hc_ffn_f16_p)?;
        self.dequant_weight_f16(ffn_gate_inp, gate_inp_f16_p)?;
        let wob_us = t_wob.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += wob_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(wob_us);
        pf_prof.end_span(sp_wob, &self.stream)?;

        let sp_shw = pf_prof.begin_span(4, &self.ctx, &self.stream)?;
        let t_shw = Instant::now();
        self.dequant_weight_f16(wg_sh, wg_sh_f16_p)?;
        self.dequant_weight_f16(wu_sh, wu_sh_f16_p)?;
        self.dequant_weight_f16(wd_sh, wd_sh_f16_p)?;
        let shw_us = t_shw.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += shw_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(shw_us);
        pf_prof.end_span(sp_shw, &self.stream)?;

        let s3_tile_m = 1024usize
            .min(self.x_f16_stage.bytes() / (d * 2))
            .min(self.x_f16_stage.bytes() / (ff_exp * 2))
            .min(self.q.bytes() / (ff_exp * 4))
            .min(self.attn_out.bytes() / (ff_exp * 4))
            .min(self.oa.bytes() / (n_exp * 4))
            .max(1);
        let clamp_sh = self.cfg.swiglu_clamp_shexp[il];
        let mut s3_t0 = 0usize;
        while s3_t0 < nt {
            let tm = (nt - s3_t0).min(s3_tile_m);
            let inp_t = inp_base + (s3_t0 * hc * d * 4) as u64;
            let cur_t = self.cur_f32.as_device_ptr() + (s3_t0 * d * 4) as u64;
            let out_t = self.dev_moe_out.as_device_ptr() + (s3_t0 * d * 4) as u64;
            let attn_pre_t = self.attn_pre.as_device_ptr() + (s3_t0 * hc * 4) as u64;
            let attn_post_t = self.attn_post.as_device_ptr() + (s3_t0 * hc * 4) as u64;
            let attn_comb_t = self.attn_comb.as_device_ptr() + (s3_t0 * hc * hc * 4) as u64;
            let pre_prev_t = self.pre_prev.as_device_ptr() + (s3_t0 * hc * 4) as u64;
            let ffn_post_t = self.ffn_post.as_device_ptr() + (s3_t0 * hc * 4) as u64;
            let ffn_comb_t = self.ffn_comb.as_device_ptr() + (s3_t0 * hc * hc * 4) as u64;

            let sp_post = pf_prof.begin_span(3, &self.ctx, &self.stream)?;
            let t_post = Instant::now();
            {
                let mut cur = out_t;
                let mut res = inp_t;
                let mut post = attn_post_t;
                let mut comb = attn_comb_t;
                let mut nt_i = tm as i32;
                let mut d_i = d as i32;
                // SAFETY: device pointers and shapes match k_hc_post_inplace ABI.
                unsafe {
                    self.kernels.hc_post_inplace.launch(
                        (div_ceil(tm * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut cur as *mut _ as *mut c_void,
                            &mut res as *mut _ as *mut c_void,
                            &mut post as *mut _ as *mut c_void,
                            &mut comb as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.hc_mixes_hoisted(
                inp_t,
                hc_ffn_f16_p,
                hc_ffn_scale,
                hc_ffn_base,
                pre_prev_t,
                ffn_post_t,
                ffn_comb_t,
                tm,
            )?;
            self.hc_pre(inp_t, attn_pre_t, cur_t, tm)?;
            self.rms_norm(cur_t, ffn_norm_ptr, cur_t, tm, d)?;

            let xf_p = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(cur_t, xf_p, tm * d)?;
            self._cublas.gemm_f16_tn_f32(
                gate_inp_f16_p,
                xf_p,
                self.oa.as_device_ptr(),
                tm,
                n_exp,
                d,
                &self.stream,
            )?;
            if self.cassette_active {
                if let Some(ref cb_buf) = self.layers[il].cassette_bias {
                    self.compact_shortlist_ptx.add_cassette_bias_f32(
                        self.oa.as_device_ptr(),
                        cb_buf.as_device_ptr(),
                        self.cassette_betas_ptr(s3_t0),
                        tm,
                        n_exp,
                        &self.stream,
                    )?;
                }
            }
            {
                let mut l_p = self.oa.as_device_ptr();
                let mut b_p = exp_probs_b_ptr;
                let mut ids_p =
                    self.dev_topk_ids.as_device_ptr() + (s3_t0 * self.cfg.n_expert_used * 4) as u64;
                let mut w_p = self.dev_topk_weights.as_device_ptr()
                    + (s3_t0 * self.cfg.n_expert_used * 4) as u64;
                let mut nt_i = tm as i32;
                let mut ne_i = n_exp as i32;
                let mut tk_i = self.cfg.n_expert_used as i32;
                let mut ws = if self.cfg.n_expert_used > 1 {
                    self.cfg.expert_weights_scale
                } else {
                    1.0
                };
                // SAFETY: oa holds tm * n_exp logits and topk buffers hold nt * n_expert_used entries.
                unsafe {
                    if self.opt_trunk && n_exp <= 512 && self.cfg.n_expert_used <= 32 {
                        let (gx, bx) = if tm == 1 {
                            (1u32, 32u32)
                        } else {
                            (div_ceil(tm, 4), 128u32)
                        };
                        self.kernels.moe_route_warp.launch(
                            (gx, 1, 1),
                            (bx, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut l_p as *mut _ as *mut c_void,
                                &mut b_p as *mut _ as *mut c_void,
                                &mut ids_p as *mut _ as *mut c_void,
                                &mut w_p as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut ne_i as *mut _ as *mut c_void,
                                &mut tk_i as *mut _ as *mut c_void,
                                &mut ws as *mut _ as *mut c_void,
                            ],
                        )?;
                    } else {
                        self.kernels.moe_route.launch(
                            (tm as u32, 1, 1),
                            (32, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut l_p as *mut _ as *mut c_void,
                                &mut b_p as *mut _ as *mut c_void,
                                &mut ids_p as *mut _ as *mut c_void,
                                &mut w_p as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut ne_i as *mut _ as *mut c_void,
                                &mut tk_i as *mut _ as *mut c_void,
                                &mut ws as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
            }
            self.ev_router_ready.record(&self.stream)?;
            self.stream_d2h.wait_event(&self.ev_router_ready)?;
            let slot_tok_off = slot_cap.as_ref().map_or(0, |sc| sc.slot_tok_off);
            let dev_ids_off = s3_t0 * self.cfg.n_expert_used;
            let host_ids_off = (slot_tok_off + s3_t0) * self.cfg.n_expert_used;
            let ids_n = tm * self.cfg.n_expert_used;
            let dev_cur_off = s3_t0 * d;
            let host_cur_off = (slot_tok_off + s3_t0) * d;
            let cur_n = tm * d;
            // SAFETY: pinned host slices cover disjoint [slot_tok_off+s3_t0..+tm] ranges within allocated buffers.
            unsafe {
                let id_sl = core::slice::from_raw_parts_mut(
                    (self.pin_ids.as_mut_ptr() as *mut u32).add(host_ids_off),
                    ids_n,
                );
                let w_sl = core::slice::from_raw_parts_mut(
                    (self.pin_weights.as_mut_ptr() as *mut f32).add(host_ids_off),
                    ids_n,
                );
                let c_sl = core::slice::from_raw_parts_mut(
                    (self.pin_cur.as_mut_ptr() as *mut f32).add(host_cur_off),
                    cur_n,
                );
                self.dev_topk_ids.download_at_async(dev_ids_off * 4, id_sl, &self.stream_d2h)?;
                self.dev_topk_weights.download_at_async(dev_ids_off * 4, w_sl, &self.stream_d2h)?;
                self.cur_f32.download_at_async(dev_cur_off * 4, c_sl, &self.stream_d2h)?;
            }
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((ids_n * 8 + cur_n * 4) as u64);
            let post_us = t_post.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += post_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(post_us);
            pf_prof.end_span(sp_post, &self.stream)?;

            let sp_sh = pf_prof.begin_span(4, &self.ctx, &self.stream)?;
            let t_sh = Instant::now();
            let sh_g_p = self.q.as_device_ptr();
            let sh_u_p = self.attn_out.as_device_ptr();
            self._cublas.gemm_f16_tn_f32(wg_sh_f16_p, xf_p, sh_g_p, tm, ff_exp, d, &self.stream)?;
            self._cublas.gemm_f16_tn_f32(wu_sh_f16_p, xf_p, sh_u_p, tm, ff_exp, d, &self.stream)?;
            {
                let n_swi = tm * ff_exp;
                let mut g_p = sh_g_p;
                let mut u_p = sh_u_p;
                let mut o_p = xf_p;
                let mut n_i = n_swi as i32;
                let mut cl = clamp_sh;
                // SAFETY: q/attn_out hold >= n_swi f32s and x_f16_stage holds >= n_swi f16s.
                unsafe {
                    self.kernels.swiglu_clamp_f16.launch(
                        (div_ceil((n_swi + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g_p as *mut _ as *mut c_void,
                            &mut u_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            if s3_t0 == 0 {
                if let Some(ref sc) = slot_cap {
                    self.stream.wait_event(sc.ev_attn_d2h_done)?;
                }
            }
            self._cublas.gemm_f16_tn_f32(wd_sh_f16_p, xf_p, out_t, tm, d, ff_exp, &self.stream)?;
            if self.lora_active {
                if let Some(ref pair) = self.layers[il].ffn_down_shexp_lora {
                    pair.apply_f16(
                        &self.lora_ptx,
                        xf_p,
                        out_t,
                        self.lora_scales_ptr(s3_t0),
                        tm,
                        &self.stream,
                    )?;
                }
            }
            let sh_us = t_sh.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += sh_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sh_us);
            pf_prof.end_span(sp_sh, &self.stream)?;

            s3_t0 += tm;
        }
        Ok(())
    }

    pub fn layer_major_prefill_enabled(&self) -> bool {
        self.runtime_cfg.layer_major_prefill
    }

    pub fn set_layer_major_prefill(&mut self, enabled: bool) -> bool {
        let prev = self.runtime_cfg.layer_major_prefill;
        self.runtime_cfg.layer_major_prefill = enabled;
        prev
    }

    fn max_gpu_layer_major_span_rows(&self) -> usize {
        let row_bytes = self.cfg.n_embd.saturating_mul(4);
        if row_bytes == 0 {
            return self.max_chunk;
        }
        let inp_rows = self.inp_buf.bytes() / row_bytes;
        let idx_cap = self.max_chunk.saturating_mul(self.cfg.n_expert_used.max(1));
        let fixed_cap = self.cur_f32.bytes() / row_bytes
            + self.dev_moe_out.bytes() / row_bytes
            + self.q.bytes() / row_bytes
            + self.attn_out.bytes() / row_bytes
            + self.hc_flat.bytes() / row_bytes
            + self.topk_idx.bytes() / row_bytes
            + self.cand_blocks.bytes() / row_bytes
            + self.idx_scores.bytes() / row_bytes
            + self.dev_logits.bytes() / row_bytes
            + self.iq_buf.bytes() / row_bytes
            + self.oa.bytes() / row_bytes
            + self.shexp_gate.bytes() / row_bytes
            + self.shexp_up.bytes() / row_bytes
            + self.qr.bytes() / row_bytes;
        let max_with_tail = inp_rows.min(fixed_cap.saturating_add(inp_rows) / 2);
        let max_rows = if fixed_cap >= inp_rows {
            inp_rows
        } else {
            max_with_tail.max(fixed_cap.min(inp_rows))
        };
        max_rows.min(idx_cap).max(self.max_chunk)
    }

    pub fn effective_layer_major_span_tokens(&self) -> usize {
        let avail_mib = detect_avail_ram_mib();
        let cfg_span = self.runtime_cfg.effective_prefill_span_tokens(avail_mib);
        cfg_span.min(self.max_gpu_layer_major_span_rows()).max(self.max_chunk)
    }

    fn build_gpu_out_slabs(&self, span_len: usize) -> Result<Vec<GpuRowSlab>, String> {
        let row_bytes = self.cfg.n_embd * 4;
        let inp_rows = self.inp_buf.bytes() / row_bytes;
        if span_len > inp_rows {
            return Err(format!(
                "layer-major span_len ({span_len}) exceeds inp_buf capacity ({inp_rows} rows)"
            ));
        }
        let inp_tail_rows = inp_rows - span_len;
        if inp_tail_rows >= span_len {
            let byte_off = span_len * row_bytes;
            return Ok(vec![GpuRowSlab {
                buf: GpuSlabBuf::InpBufTail,
                byte_off,
                dev_ptr: self.inp_buf.as_device_ptr() + byte_off as u64,
                start_row: 0,
                n_rows: span_len,
            }]);
        }
        let candidates: [(GpuSlabBuf, usize, usize); 15] = [
            (GpuSlabBuf::InpBufTail, span_len * row_bytes, inp_tail_rows),
            (GpuSlabBuf::CurF32, 0, self.cur_f32.bytes() / row_bytes),
            (GpuSlabBuf::DevMoeOut, 0, self.dev_moe_out.bytes() / row_bytes),
            (GpuSlabBuf::Q, 0, self.q.bytes() / row_bytes),
            (GpuSlabBuf::AttnOut, 0, self.attn_out.bytes() / row_bytes),
            (GpuSlabBuf::HcFlat, 0, self.hc_flat.bytes() / row_bytes),
            (GpuSlabBuf::TopkIdx, 0, self.topk_idx.bytes() / row_bytes),
            (GpuSlabBuf::CandBlocks, 0, self.cand_blocks.bytes() / row_bytes),
            (GpuSlabBuf::IdxScores, 0, self.idx_scores.bytes() / row_bytes),
            (GpuSlabBuf::DevLogits, 0, self.dev_logits.bytes() / row_bytes),
            (GpuSlabBuf::IqBuf, 0, self.iq_buf.bytes() / row_bytes),
            (GpuSlabBuf::Oa, 0, self.oa.bytes() / row_bytes),
            (GpuSlabBuf::ShexpGate, 0, self.shexp_gate.bytes() / row_bytes),
            (GpuSlabBuf::ShexpUp, 0, self.shexp_up.bytes() / row_bytes),
            (GpuSlabBuf::Qr, 0, self.qr.bytes() / row_bytes),
        ];
        let mut caps = [0usize; 15];
        for (i, &(_, _, cap)) in candidates.iter().enumerate() {
            caps[i] = cap;
        }
        let plan = plan_gpu_row_slabs(&caps, span_len);
        let mut slabs = Vec::with_capacity(plan.len());
        let mut covered = 0usize;
        for (idx, start_row, n_rows) in plan {
            let (buf_kind, byte_off, _) = candidates[idx];
            let dev_ptr = buf_kind.buffer(self).as_device_ptr() + byte_off as u64;
            slabs.push(GpuRowSlab {
                buf: buf_kind,
                byte_off,
                dev_ptr,
                start_row,
                n_rows,
            });
            covered += n_rows;
        }
        if covered < span_len {
            return Err(format!(
                "layer-major GPU row slab capacity ({covered}) < span_len ({span_len})"
            ));
        }
        Ok(slabs)
    }

    fn upload_f32_to_inp_via_pin_emb(
        &mut self,
        dst_byte_off: usize,
        src: &[f32],
        use_pcie_stream: bool,
        ev_pin_emb_done: &CudaEvent,
        pin_emb_busy: &mut bool,
    ) -> Result<(), String> {
        let total_bytes = src.len().saturating_mul(4);
        if dst_byte_off.saturating_add(total_bytes) > self.inp_buf.bytes() {
            return Err(format!(
                "upload_f32_to_inp_via_pin_emb out of bounds: off={dst_byte_off} len={total_bytes} cap={}",
                self.inp_buf.bytes()
            ));
        }
        let pin_cap = self.pin_emb.bytes() / 4;
        if pin_cap == 0 {
            return Err("pin_emb buffer is empty".to_string());
        }
        let mut off = 0usize;
        while off < src.len() {
            if *pin_emb_busy {
                ev_pin_emb_done.synchronize()?;
                *pin_emb_busy = false;
            }
            let take = (src.len() - off).min(pin_cap);
            {
                let pool = self.pool;
                // SAFETY: ev_pin_emb_done synchronized above so pin_emb is quiescent and take <= pin_cap.
                let dst_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, take) };
                parallel_copy_f32(pool, &src[off..off + take], dst_sl);
                let stream = if use_pcie_stream { &self.stream_pcie } else { &self.stream };
                self.inp_buf.upload_at_async(dst_byte_off + off * 4, dst_sl, stream)?;
                ev_pin_emb_done.record(stream)?;
            }
            *pin_emb_busy = true;
            off += take;
        }
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add(total_bytes as u64);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_phase1_inp_slot(
        &mut self,
        slot: usize,
        dst_byte_off: usize,
        src_off_elems: usize,
        src_len_elems: usize,
        scratch: &mut LayerMajorScratch,
        ev_pin_emb_done: &CudaEvent,
        pin_emb_busy: &mut bool,
    ) -> Result<(), String> {
        let src = &scratch.span_inp[src_off_elems..src_off_elems + src_len_elems];
        let total_bytes = src.len().saturating_mul(4);
        if dst_byte_off.saturating_add(total_bytes) > self.inp_buf.bytes() {
            return Err(format!(
                "upload_phase1_inp_slot out of bounds: off={dst_byte_off} len={total_bytes} cap={}",
                self.inp_buf.bytes()
            ));
        }
        if slot == 1 {
            if let Some(ref mut s1) = scratch.pin_inp_s1 {
                if total_bytes <= s1.bytes() {
                    let pool = self.pool;
                    // SAFETY: caller synchronized ev_inp_h2d[1] before reusing pin_inp_s1 and total_bytes <= s1.bytes().
                    let dst_sl = unsafe { pin_mut_slice::<f32>(s1, src.len()) };
                    parallel_copy_f32(pool, src, dst_sl);
                    self.inp_buf
                        .upload_at_async(dst_byte_off, dst_sl, &self.stream_pcie)?;
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add(total_bytes as u64);
                    return Ok(());
                }
            }
        } else if let Some(ref mut s0b) = scratch.pin_inp_s0b {
            let cap0 = self.pin_emb.bytes() / 4;
            let cap1 = s0b.bytes() / 4;
            if src.len() <= cap0.saturating_add(cap1) {
                if *pin_emb_busy {
                    ev_pin_emb_done.synchronize()?;
                    *pin_emb_busy = false;
                }
                let first = src.len().min(cap0);
                let pool = self.pool;
                {
                    // SAFETY: pin_emb is quiescent (ev_inp_h2d[0]/ev_pin_emb_done synchronized) and first <= cap0.
                    let dst0 = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, first) };
                    parallel_copy_f32(pool, &src[..first], dst0);
                    self.inp_buf
                        .upload_at_async(dst_byte_off, dst0, &self.stream_pcie)?;
                }
                if first < src.len() {
                    let rem = src.len() - first;
                    // SAFETY: pin_inp_s0b is quiescent (ev_inp_h2d[0] synchronized) and rem <= cap1.
                    let dst1 = unsafe { pin_mut_slice::<f32>(s0b, rem) };
                    parallel_copy_f32(pool, &src[first..], dst1);
                    self.inp_buf.upload_at_async(
                        dst_byte_off + first * 4,
                        dst1,
                        &self.stream_pcie,
                    )?;
                }
                self.phase_telemetry.pcie_bytes_moved = self
                    .phase_telemetry
                    .pcie_bytes_moved
                    .saturating_add(total_bytes as u64);
                return Ok(());
            }
        }
        self.upload_f32_to_inp_via_pin_emb(
            dst_byte_off,
            src,
            true,
            ev_pin_emb_done,
            pin_emb_busy,
        )
    }

    fn download_inp_to_f32_via_pin_emb(
        &mut self,
        src_byte_off: usize,
        dst: &mut [f32],
        ev_pin_emb_done: &CudaEvent,
        pin_emb_busy: &mut bool,
    ) -> Result<(), String> {
        let total_bytes = dst.len().saturating_mul(4);
        if src_byte_off.saturating_add(total_bytes) > self.inp_buf.bytes() {
            return Err(format!(
                "download_inp_to_f32_via_pin_emb out of bounds: off={src_byte_off} len={total_bytes} cap={}",
                self.inp_buf.bytes()
            ));
        }
        let pin_cap = self.pin_emb.bytes() / 4;
        if pin_cap == 0 {
            return Err("pin_emb buffer is empty".to_string());
        }
        if *pin_emb_busy {
            ev_pin_emb_done.synchronize()?;
            *pin_emb_busy = false;
        }
        let mut off = 0usize;
        while off < dst.len() {
            let take = (dst.len() - off).min(pin_cap);
            {
                // SAFETY: pin_emb is quiescent and take <= pin_cap; stream.synchronize follows before host read.
                let pin_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, take) };
                self.inp_buf
                    .download_at_async(src_byte_off + off * 4, pin_sl, &self.stream)?;
            }
            self.stream.synchronize()?;
            let pool = self.pool;
            // SAFETY: stream.synchronize completed download of take f32s into pin_emb.
            let pin_sl = unsafe { pin_slice::<f32>(&self.pin_emb, take) };
            parallel_copy_f32(pool, pin_sl, &mut dst[off..off + take]);
            off += take;
        }
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add(total_bytes as u64);
        Ok(())
    }

    fn upload_span_cur_burst(
        &mut self,
        span_cur_elems: usize,
        scratch: &mut LayerMajorScratch,
        ev_pin_cur_done: &CudaEvent,
    ) -> Result<(), String> {
        let span_cur = &scratch.span_cur[..span_cur_elems];
        let total_bytes = span_cur.len().saturating_mul(4);
        if total_bytes > self.inp_buf.bytes() {
            return Err(format!(
                "upload_span_cur_burst: {total_bytes} B > inp_buf {} B",
                self.inp_buf.bytes()
            ));
        }
        let cap_emb = self.pin_emb.bytes() / 4;
        let cap_cur = self.pin_cur.bytes() / 4;
        let cap_s0b = scratch.pin_inp_s0b.as_ref().map_or(0, |b| b.bytes() / 4);
        let cap_s1 = scratch.pin_inp_s1.as_ref().map_or(0, |b| b.bytes() / 4);
        let total_pin_cap = cap_emb
            .saturating_add(cap_cur)
            .saturating_add(cap_s0b)
            .saturating_add(cap_s1);
        if span_cur.len() <= total_pin_cap {
            let pool = self.pool;
            let mut off = 0usize;
            if off < span_cur.len() && cap_emb > 0 {
                let take = (span_cur.len() - off).min(cap_emb);
                // SAFETY: Phase 1 streams synchronized so pin_emb is quiescent and stays unused throughout Phase 2.
                let dst = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, take) };
                parallel_copy_f32(pool, &span_cur[off..off + take], dst);
                self.inp_buf.upload_at_async(off * 4, dst, &self.stream)?;
                off += take;
            }
            if off < span_cur.len() && cap_cur > 0 {
                let take = (span_cur.len() - off).min(cap_cur);
                // SAFETY: Phase 1 streams synchronized so pin_cur is quiescent and stays unused throughout Phase 2.
                let dst = unsafe { pin_mut_slice::<f32>(&mut self.pin_cur, take) };
                parallel_copy_f32(pool, &span_cur[off..off + take], dst);
                self.inp_buf.upload_at_async(off * 4, dst, &self.stream)?;
                off += take;
            }
            if off < span_cur.len() {
                if let Some(ref mut s0b) = scratch.pin_inp_s0b {
                    let take = (span_cur.len() - off).min(cap_s0b);
                    if take > 0 {
                        // SAFETY: Phase 1 streams synchronized so pin_inp_s0b is quiescent and unused during Phase 2.
                        let dst = unsafe { pin_mut_slice::<f32>(s0b, take) };
                        parallel_copy_f32(pool, &span_cur[off..off + take], dst);
                        self.inp_buf.upload_at_async(off * 4, dst, &self.stream)?;
                        off += take;
                    }
                }
            }
            if off < span_cur.len() {
                if let Some(ref mut s1) = scratch.pin_inp_s1 {
                    let take = (span_cur.len() - off).min(cap_s1);
                    if take > 0 {
                        // SAFETY: Phase 1 streams synchronized so pin_inp_s1 is quiescent and unused during Phase 2.
                        let dst = unsafe { pin_mut_slice::<f32>(s1, take) };
                        parallel_copy_f32(pool, &span_cur[off..off + take], dst);
                        self.inp_buf.upload_at_async(off * 4, dst, &self.stream)?;
                        off += take;
                    }
                }
            }
            if off == span_cur.len() {
                ev_pin_cur_done.record(&self.stream)?;
                self.phase_telemetry.pcie_bytes_moved = self
                    .phase_telemetry
                    .pcie_bytes_moved
                    .saturating_add(total_bytes as u64);
                return Ok(());
            }
        }
        let pin_cap = self.pin_cur.bytes() / 4;
        if pin_cap == 0 {
            return Err("pin_cur buffer is empty".to_string());
        }
        let mut off = 0usize;
        while off < span_cur.len() {
            if off > 0 {
                ev_pin_cur_done.synchronize()?;
            }
            let take = (span_cur.len() - off).min(pin_cap);
            {
                let pool = self.pool;
                // SAFETY: pin_cur is quiescent (prior stripe synchronized) and take <= pin_cap.
                let dst_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_cur, take) };
                parallel_copy_f32(pool, &span_cur[off..off + take], dst_sl);
                self.inp_buf.upload_at_async(off * 4, dst_sl, &self.stream)?;
                ev_pin_cur_done.record(&self.stream)?;
            }
            off += take;
        }
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add(total_bytes as u64);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dequant_iq_matrix_f16(
        &self,
        ty: GgmlType,
        w_ptr: u64,
        wf_ptr: u64,
        n_out: usize,
        k_in: usize,
        is_soa: bool,
    ) -> Result<(), String> {
        let mut wp = w_ptr;
        let mut wf = wf_ptr;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;
        let mut ks = self.d_ksigns_iq2xs.as_device_ptr();
        let nb = k_in >> 8;
        if is_soa {
            let n_tile_blks = (n_out >> 4) * nb;
            if matches!(ty, GgmlType::Q3_K | GgmlType::MXFP4) {
                let func = if ty == GgmlType::Q3_K {
                    &self.kernels.dequant_q3_k_soa16_f16
                } else {
                    &self.kernels.dequant_mxfp4_soa16_f16
                };
                // SAFETY: SoA16 Q3_K/MXFP4 weight and wf_ptr destination slice satisfy SoA16 dequant kernel ABI.
                unsafe {
                    func.launch(
                        (div_ceil(n_tile_blks, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            } else {
                let (func, mut gr) = match ty {
                    GgmlType::IQ2_XXS => (&self.kernels.dequant_iq2_xxs_soa16_f16, self.d_iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.kernels.dequant_iq2_xs_soa16_f16, self.d_iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.kernels.dequant_iq2_s_soa16_f16, self.d_iq2s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.kernels.dequant_iq3_xxs_soa16_f16, self.d_iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ3_S => (&self.kernels.dequant_iq3_s_soa16_f16, self.d_iq3s_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.kernels.dequant_iq1_m_soa16_f16, self.d_iq1s_grid.as_device_ptr()),
                    other => return Err(format!("unsupported SoA16 IQ type {other:?}")),
                };
                // SAFETY: SoA16 IQ weight, wf_ptr destination, and lookup grid satisfy SoA16 dequant kernel ABI.
                unsafe {
                    func.launch(
                        (div_ceil(n_tile_blks, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
        } else {
            match ty {
                GgmlType::IQ2_XXS => unsafe {
                    // SAFETY: IQ2_XXS weight, wf_ptr destination, and lookup tables satisfy dequant kernel ABI.
                    let mut gr = self.d_iq2xxs_grid.as_device_ptr();
                    self.kernels.dequant_iq2_xxs_f16.launch(
                        (div_ceil(n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ2_XS => unsafe {
                    // SAFETY: IQ2_XS weight, wf_ptr destination, and lookup tables satisfy dequant kernel ABI.
                    let mut gr = self.d_iq2xs_grid.as_device_ptr();
                    self.kernels.dequant_iq2_xs_f16.launch(
                        (div_ceil(n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ2_S => unsafe {
                    // SAFETY: IQ2_S weight, wf_ptr destination, and lookup grid satisfy dequant kernel ABI.
                    let mut gr = self.d_iq2s_grid.as_device_ptr();
                    self.kernels.dequant_iq2_s_f16.launch(
                        (div_ceil(n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ3_XXS => unsafe {
                    // SAFETY: IQ3_XXS weight, wf_ptr destination, and lookup tables satisfy dequant kernel ABI.
                    let mut gr = self.d_iq3xxs_grid.as_device_ptr();
                    self.kernels.dequant_iq3_xxs_f16.launch(
                        (div_ceil(n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ3_S => unsafe {
                    // SAFETY: IQ3_S weight, wf_ptr destination, and lookup grid satisfy dequant kernel ABI.
                    let mut gr = self.d_iq3s_grid.as_device_ptr();
                    self.kernels.dequant_iq3_s_f16.launch(
                        (div_ceil(n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::Q3_K => unsafe {
                    // SAFETY: Q3_K weight and wf_ptr destination satisfy k_dequant_q3_k_f16 ABI.
                    self.kernels.dequant_q3_k_f16.launch(
                        (div_ceil(n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::MXFP4 => unsafe {
                    // SAFETY: MXFP4 weight and wf_ptr destination satisfy k_dequant_mxfp4_f16 ABI.
                    self.kernels.dequant_mxfp4_f16.launch(
                        (div_ceil(n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ1_M => unsafe {
                    // SAFETY: IQ1_M weight, wf_ptr destination, and lookup grid satisfy k_dequant_iq1_m_f16 ABI.
                    let mut gr = self.d_iq1s_grid.as_device_ptr();
                    self.kernels.dequant_iq1_m_f16.launch(
                        (div_ceil(n_out * nb, 16), 1, 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                other => Err(format!("unsupported IQ type {other:?}")),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_iq_expert_m_span(
        &self,
        loc: VramExpertLoc,
        pairs: &[(usize, f32)],
        src_base: u64,
        out_slabs: &[GpuRowSlab],
        global_idxs_p: u64,
        local_idxs_p: u64,
        wts_p: u64,
        clamp: f32,
        is_soa: bool,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let m_exp = pairs.len();
        let mat_f16_stride = align256(ff_exp * d * 2);
        let hoist_dequant = m_exp > GPU_MOE_MAX_M
            && mat_f16_stride.saturating_mul(3) <= FP16_STAGE_BYTES
            && GPU_MOE_MAX_M.saturating_mul(d.max(ff_exp)).saturating_mul(2)
                <= self.x_f16_stage.bytes();
        let (wg_f16, wu_f16, wd_f16) = if hoist_dequant {
            let base = self.w_f16_stage.as_device_ptr();
            let wg = base;
            let wu = base + mat_f16_stride as u64;
            let wd = wu + mat_f16_stride as u64;
            self.dequant_iq_matrix_f16(loc.gate_ty, loc.gate_ptr, wg, ff_exp, d, is_soa)?;
            self.dequant_iq_matrix_f16(loc.up_ty, loc.up_ptr, wu, ff_exp, d, is_soa)?;
            self.dequant_iq_matrix_f16(loc.down_ty, loc.down_ptr, wd, d, ff_exp, is_soa)?;
            (wg, wu, wd)
        } else {
            (0, 0, 0)
        };
        let step = if m_exp <= 16 { 8 } else { GPU_MOE_MAX_M };
        for ch0 in (0..m_exp).step_by(step) {
            let sub_m = (m_exp - ch0).min(step);
            let sub_gidxs = global_idxs_p + (ch0 * 4) as u64;
            let sub_lidxs = local_idxs_p + (ch0 * 4) as u64;
            let sub_wts = wts_p + (ch0 * 4) as u64;
            if hoist_dequant {
                let mut src_p = src_base;
                let mut dst_p = self.x_f16_stage.as_device_ptr();
                let mut rp = sub_gidxs;
                let mut m_i = sub_m as i32;
                let mut d_i = d as i32;
                // SAFETY: src_base holds span_len * d f32s; x_f16_stage and sub_gidxs match k_gather_rows_f16 ABI.
                unsafe {
                    self.kernels.gather_rows_f16.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut rp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                let xf = self.x_f16_stage.as_device_ptr();
                self._cublas.gemm_f16_tn_f32(
                    wg_f16,
                    xf,
                    self.gpu_moe_gate.as_device_ptr(),
                    sub_m,
                    ff_exp,
                    d,
                    &self.stream,
                )?;
                self._cublas.gemm_f16_tn_f32(
                    wu_f16,
                    xf,
                    self.gpu_moe_up.as_device_ptr(),
                    sub_m,
                    ff_exp,
                    d,
                    &self.stream,
                )?;
                let n_swi = sub_m * ff_exp;
                let mut g_p = self.gpu_moe_gate.as_device_ptr();
                let mut u_p = self.gpu_moe_up.as_device_ptr();
                let mut o_p = xf;
                let mut n_i = n_swi as i32;
                let mut cl = clamp;
                // SAFETY: gpu_moe_gate/up hold >= n_swi f32s and x_f16_stage holds >= n_swi f16s.
                unsafe {
                    self.kernels.swiglu_clamp_f16.launch(
                        (div_ceil((n_swi + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g_p as *mut _ as *mut c_void,
                            &mut u_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                self._cublas.gemm_f16_tn_f32(
                    wd_f16,
                    xf,
                    self.gpu_moe_down.as_device_ptr(),
                    sub_m,
                    d,
                    ff_exp,
                    &self.stream,
                )?;
            } else {
                let (x_in_ptr, is_q8, x_pre_f16) = if sub_m <= 8 {
                    let mut src_p = src_base;
                    let mut dst_p = self.gpu_moe_x_tmp.as_device_ptr();
                    let mut rp = sub_gidxs;
                    let mut m_i = sub_m as i32;
                    let mut d_i = d as i32;
                    // SAFETY: src_base holds span_len * d f32s; gpu_moe_x_tmp and sub_gidxs match k_gather_rows_f32 ABI.
                    unsafe {
                        self.kernels.gather_rows_f32.launch(
                            (div_ceil(sub_m * (d / 4), 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut src_p as *mut _ as *mut c_void,
                                &mut dst_p as *mut _ as *mut c_void,
                                &mut rp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut d_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    self.quantize_q8_1(
                        self.gpu_moe_x_tmp.as_device_ptr(),
                        self.gpu_moe_q8_x.as_device_ptr(),
                        sub_m,
                        d,
                    )?;
                    (self.gpu_moe_q8_x.as_device_ptr(), true, false)
                } else {
                    let mut src_p = src_base;
                    let mut dst_p = self.x_f16_stage.as_device_ptr();
                    let mut rp = sub_gidxs;
                    let mut m_i = sub_m as i32;
                    let mut d_i = d as i32;
                    // SAFETY: src_base holds span_len * d f32s; x_f16_stage and sub_gidxs match k_gather_rows_f16 ABI.
                    unsafe {
                        self.kernels.gather_rows_f16.launch(
                            (div_ceil(sub_m * (d / 4), 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut src_p as *mut _ as *mut c_void,
                                &mut dst_p as *mut _ as *mut c_void,
                                &mut rp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut d_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    (self.x_f16_stage.as_device_ptr(), false, true)
                };
                self.matmul_iq_vram(
                    loc.gate_ty,
                    loc.gate_ptr,
                    x_in_ptr,
                    is_q8,
                    x_pre_f16,
                    self.gpu_moe_gate.as_device_ptr(),
                    sub_m,
                    ff_exp,
                    d,
                    is_soa,
                )?;
                self.matmul_iq_vram(
                    loc.up_ty,
                    loc.up_ptr,
                    x_in_ptr,
                    is_q8,
                    x_pre_f16,
                    self.gpu_moe_up.as_device_ptr(),
                    sub_m,
                    ff_exp,
                    d,
                    is_soa,
                )?;
                let (mid_ptr, mid_is_q8, mid_pre_f16) = if sub_m <= 8 {
                    let n_swi = sub_m * ff_exp;
                    let mut g_p = self.gpu_moe_gate.as_device_ptr();
                    let mut u_p = self.gpu_moe_up.as_device_ptr();
                    let mut n_i = n_swi as i32;
                    let mut cl = clamp;
                    // SAFETY: gpu_moe_gate and gpu_moe_up hold >= n_swi f32 elements.
                    unsafe {
                        self.kernels.swiglu_clamp.launch(
                            (div_ceil(n_swi, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut g_p as *mut _ as *mut c_void,
                                &mut u_p as *mut _ as *mut c_void,
                                &mut g_p as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut cl as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    self.quantize_q8_1(
                        self.gpu_moe_gate.as_device_ptr(),
                        self.gpu_moe_q8_mid.as_device_ptr(),
                        sub_m,
                        ff_exp,
                    )?;
                    (self.gpu_moe_q8_mid.as_device_ptr(), true, false)
                } else {
                    let n_swi = sub_m * ff_exp;
                    let mut g_p = self.gpu_moe_gate.as_device_ptr();
                    let mut u_p = self.gpu_moe_up.as_device_ptr();
                    let mut o_p = self.x_f16_stage.as_device_ptr();
                    let mut n_i = n_swi as i32;
                    let mut cl = clamp;
                    // SAFETY: gpu_moe_gate/up hold >= n_swi f32s and x_f16_stage holds >= n_swi f16s.
                    unsafe {
                        self.kernels.swiglu_clamp_f16.launch(
                            (div_ceil((n_swi + 3) / 4, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut g_p as *mut _ as *mut c_void,
                                &mut u_p as *mut _ as *mut c_void,
                                &mut o_p as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut cl as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    (self.x_f16_stage.as_device_ptr(), false, true)
                };
                self.matmul_iq_vram(
                    loc.down_ty,
                    loc.down_ptr,
                    mid_ptr,
                    mid_is_q8,
                    mid_pre_f16,
                    self.gpu_moe_down.as_device_ptr(),
                    sub_m,
                    d,
                    ff_exp,
                    is_soa,
                )?;
            }
            let mut r0 = 0usize;
            let mut s_hint = 0usize;
            while r0 < sub_m {
                let tok0 = pairs[ch0 + r0].0;
                while s_hint + 1 < out_slabs.len()
                    && tok0 >= out_slabs[s_hint].start_row + out_slabs[s_hint].n_rows
                {
                    s_hint += 1;
                }
                let slab = out_slabs[s_hint];
                let slab_end = slab.start_row + slab.n_rows;
                let mut r1 = r0 + 1;
                while r1 < sub_m && pairs[ch0 + r1].0 < slab_end {
                    r1 += 1;
                }
                let run_m = r1 - r0;
                let mut dst_p = slab.dev_ptr;
                let mut src_p = self.gpu_moe_down.as_device_ptr() + (r0 * d * 4) as u64;
                let mut tp = sub_lidxs + (r0 * 4) as u64;
                let mut wp = sub_wts + (r0 * 4) as u64;
                let mut m_i = run_m as i32;
                let mut d_i = d as i32;
                // SAFETY: slab.dev_ptr holds slab.n_rows * d f32s and sub_lidxs holds local indices in 0..slab.n_rows.
                unsafe {
                    self.kernels.weighted_add_rows.launch(
                        (div_ceil(run_m * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut src_p as *mut _ as *mut c_void,
                            &mut tp as *mut _ as *mut c_void,
                            &mut wp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                r0 = r1;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_phase1_non_hoisted(
        &mut self,
        il: usize,
        kv_slot_idx: usize,
        c_len: usize,
        c_pos: usize,
        history: &[i32],
        cand_sub_max: &mut [usize],
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let ratio = self.cfg.compress_ratios[il] as usize;
        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (DSV41_HEAD_DIM as f32).sqrt();
        let dg_target = DecodeGraphTarget::SingleSlot(kv_slot_idx);
        let mut cap = GraphCaptureState::new(false, self.cfg.block_count, false);
        let hoist_shexp = c_len > ATTN_SUBCHUNK && align256(ff_exp * d * 2) * 3 <= FP16_STAGE_BYTES;

        let mut sub0 = 0usize;
        while sub0 < c_len {
            let sub_idx = sub0 / ATTN_SUBCHUNK;
            let sub_m = (c_len - sub0).min(ATTN_SUBCHUNK);
            let sub_pos = c_pos + sub0;

            if let Some(ei) = self.cfg.engram_index(il) {
                if self.layers[il].engram_kv.is_some() && self.layers[il].engram_gate.is_some() {
                    let te = Instant::now();
                    let n_cols = self.cfg.ple_n_heads;
                    let h_dim = self.cfg.ple_head_dim;
                    engram_hash_sequence(
                        &self.cfg,
                        ei,
                        &history[..sub_pos + sub_m],
                        sub_pos,
                        &mut self.host_engram_ids[..sub_m * n_cols],
                    );
                    {
                        // SAFETY: pin_engram_rows[ei] holds max_chunk * n_cols * h_dim f32 values.
                        let eng_out = unsafe {
                            pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], sub_m * n_cols * h_dim)
                        };
                        let eng_ty = self.engram_ty.unwrap_or(GgmlType::IQ4_NL);
                        if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
                            gather_engram_rows_f32_typed(
                                engram_tbl,
                                eng_ty,
                                h_dim,
                                &self.host_engram_ids[..sub_m * n_cols],
                                eng_out,
                            )
                            .map_err(|e| format!("engram gather failed: {e}"))?;
                        } else if let Some((file, base_off, _)) =
                            self.model.tensor_file_loc("per_layer_token_embd.weight")
                        {
                            gather_engram_rows_pread_typed(
                                file,
                                base_off,
                                eng_ty,
                                h_dim,
                                &self.host_engram_ids[..sub_m * n_cols],
                                eng_out,
                                if sub_m >= 64 { Some(self.pool) } else { None },
                            )
                            .map_err(|e| format!("engram pread failed: {e}"))?;
                        }
                        self.engram_rows_dev[ei].upload_at_async(0, eng_out, &self.stream)?;
                        self.record_engram_dax_bytes(sub_m * n_cols, h_dim);
                        self.phase_telemetry.pcie_bytes_moved = self
                            .phase_telemetry
                            .pcie_bytes_moved
                            .saturating_add((sub_m * n_cols * h_dim * 4) as u64);
                    }
                    self.launch_engram_gpu(il, ei, sub0, sub_m)?;
                    let eng_us = te.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.engram_us += eng_us;
                    }
                    self.phase_telemetry.engram_us =
                        self.phase_telemetry.engram_us.saturating_add(eng_us);
                }
            }

            let t_tr = Instant::now();
            self.run_or_capture_pre_attn(
                dg_target,
                c_len,
                il,
                sub0,
                sub_m,
                false,
                false,
                &mut cap,
            )?;
            let tr_us = t_tr.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += tr_us;
            }
            self.phase_telemetry.gpu_trunk_us =
                self.phase_telemetry.gpu_trunk_us.saturating_add(tr_us);

            let t_attn = Instant::now();
            let (active_comp_cache, active_topk, active_n_vis, k_sel_layer) = self
                .run_layer_comp_and_indexer(
                    il,
                    kv_slot_idx,
                    sub0,
                    0,
                    sub_m,
                    sub_pos,
                    sub_idx,
                    ratio,
                    n_nope,
                    false,
                    cand_sub_max,
                    self.use_trunk_q8_1 && sub_m <= 8,
                )?;
            if sub_m >= 32 {
                self.run_layer_attn_prefill_tc(
                    il,
                    kv_slot_idx,
                    sub0,
                    0,
                    sub_m,
                    sub_pos,
                    active_comp_cache,
                    active_topk,
                    active_n_vis,
                    k_sel_layer,
                    kq_scale,
                )?;
            } else if self.opt_attn && sub_m <= 8 {
                self.launch_attn_mqa(
                    il,
                    kv_slot_idx,
                    sub0,
                    0,
                    sub_m,
                    sub_pos,
                    active_comp_cache,
                    active_topk,
                    active_n_vis,
                    k_sel_layer,
                    self.use_trunk_q8_1,
                )?;
            } else {
                self.run_layer_attn_f16_fallback(
                    il,
                    kv_slot_idx,
                    sub0,
                    0,
                    sub_m,
                    sub_pos,
                    active_comp_cache,
                    active_topk,
                    active_n_vis,
                    k_sel_layer,
                    kq_scale,
                )?;
            }
            let raw_kv_rows = (sub_pos + sub_m).min(self.cfg.sliding_window) as u64;
            let kv_read_bytes = raw_kv_rows
                .saturating_mul((DSV41_HEAD_DIM * 2) as u64)
                .saturating_add((k_sel_layer as u64).saturating_mul((DSV41_COMP_STRIDE * 2) as u64));
            self.phase_telemetry.vram_bytes_moved = self
                .phase_telemetry
                .vram_bytes_moved
                .saturating_add(kv_read_bytes);
            let attn_us = t_attn.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.attn_us += attn_us;
            }
            self.phase_telemetry.kv_attn_us =
                self.phase_telemetry.kv_attn_us.saturating_add(attn_us);

            let t_post = Instant::now();
            self.run_or_capture_post_attn(
                dg_target,
                c_len,
                il,
                sub0,
                sub_m,
                false,
                false,
                false,
                &mut cap,
            )?;
            self.ev_router_ready.record(&self.stream)?;
            self.stream_d2h.wait_event(&self.ev_router_ready)?;
            let ids_off = sub0 * self.cfg.n_expert_used;
            let ids_n = sub_m * self.cfg.n_expert_used;
            let cur_off = sub0 * d;
            let cur_n = sub_m * d;
            // SAFETY: pinned D2H buffers are sized for max_chunk tokens and slices are disjoint per subchunk.
            unsafe {
                let id_sl = core::slice::from_raw_parts_mut(
                    (self.pin_ids.as_mut_ptr() as *mut u32).add(ids_off),
                    ids_n,
                );
                let w_sl = core::slice::from_raw_parts_mut(
                    (self.pin_weights.as_mut_ptr() as *mut f32).add(ids_off),
                    ids_n,
                );
                let c_sl = core::slice::from_raw_parts_mut(
                    (self.pin_cur.as_mut_ptr() as *mut f32).add(cur_off),
                    cur_n,
                );
                self.dev_topk_ids.download_at_async(ids_off * 4, id_sl, &self.stream_d2h)?;
                self.dev_topk_weights.download_at_async(ids_off * 4, w_sl, &self.stream_d2h)?;
                self.cur_f32.download_at_async(cur_off * 4, c_sl, &self.stream_d2h)?;
            }
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((ids_n * 8 + cur_n * 4) as u64);
            if !hoist_shexp {
                self.run_or_capture_shexp(dg_target, c_len, il, sub0, sub_m, false, &mut cap)?;
            }
            let post_us = t_post.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += post_us;
            }
            self.phase_telemetry.gpu_trunk_us =
                self.phase_telemetry.gpu_trunk_us.saturating_add(post_us);
            sub0 += sub_m;
        }
        if hoist_shexp {
            let t_sh = Instant::now();
            self.launch_layer_shexp_batched(il, c_len)?;
            let sh_us = t_sh.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += sh_us;
            }
            self.phase_telemetry.gpu_trunk_us =
                self.phase_telemetry.gpu_trunk_us.saturating_add(sh_us);
        }
        Ok(())
    }

    fn alloc_layer_major_scratch(&self, max_span_len: usize) -> LayerMajorScratch {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let n_layers = self.cfg.block_count;
        let k_used = self.cfg.n_expert_used;
        let idx_top_k = self.cfg.indexer_top_k;
        let cand_top_k = self.cfg.cand_topk_blocks;
        let half_chunk = self.max_chunk / 2;
        let can_ping_pong = half_chunk > ATTN_SUBCHUNK
            && hc == 4
            && (d & 3) == 0
            && self.inp_buf.bytes() >= 2 * half_chunk * hc * d * 4
            && self.pin_moe_out.bytes() >= 2 * half_chunk * d * 4;
        let chunk_cap = if can_ping_pong { half_chunk } else { self.max_chunk };
        let slot_bytes = half_chunk * hc * d * 4;

        let need_any_topk_save = idx_top_k > 0
            && (0..n_layers).any(|l| {
                self.cfg.compress_ratios[l] != 0 && self.cfg.topk_src[l] as usize != l
            });
        let need_any_cand_save = self.cfg.cand_src >= 0
            && cand_top_k > 0
            && (0..n_layers).any(|l| {
                self.cfg.compress_ratios[l] != 0
                    && self.cfg.topk_src[l] as usize == l
                    && (l as i32) > self.cfg.cand_src
            });

        let meta_layout = Phase1MetaLayout::new(chunk_cap, hc);
        let idx_layout = Phase1IdxLayout::new(
            chunk_cap,
            idx_top_k,
            need_any_topk_save,
            cand_top_k,
            need_any_cand_save,
        );

        let pin_inp_s0b = if can_ping_pong && slot_bytes > self.pin_emb.bytes() {
            self.ctx
                .alloc_pinned_bytes(slot_bytes - self.pin_emb.bytes())
                .ok()
        } else {
            None
        };
        let pin_inp_s1 = if can_ping_pong {
            self.ctx.alloc_pinned_bytes(slot_bytes).ok()
        } else {
            None
        };
        let pin_moe_out_s1 = if can_ping_pong {
            self.ctx.alloc_pinned_bytes(2 * half_chunk * d * 4).ok()
        } else {
            None
        };
        let meta_h2d_bytes = (chunk_cap * hc * 4).max(256);
        let pin_meta_h2d = match (
            self.ctx.alloc_pinned_bytes(meta_h2d_bytes),
            self.ctx.alloc_pinned_bytes(meta_h2d_bytes),
        ) {
            (Ok(a), Ok(b)) => Some([a, b]),
            _ => None,
        };
        let meta_d2h_bytes = (meta_layout.total_f32 * 4).max(256);
        let pin_meta_d2h = match (
            self.ctx.alloc_pinned_bytes(meta_d2h_bytes),
            self.ctx.alloc_pinned_bytes(meta_d2h_bytes),
        ) {
            (Ok(a), Ok(b)) => Some([a, b]),
            _ => None,
        };
        let (pin_idx_h2d, pin_idx_d2h) = if idx_layout.total_i32 > 0 {
            let idx_bytes = idx_layout.total_i32 * 4;
            let h2d = match (
                self.ctx.alloc_pinned_bytes(idx_bytes),
                self.ctx.alloc_pinned_bytes(idx_bytes),
            ) {
                (Ok(a), Ok(b)) => Some([a, b]),
                _ => None,
            };
            let d2h = match (
                self.ctx.alloc_pinned_bytes(idx_bytes),
                self.ctx.alloc_pinned_bytes(idx_bytes),
            ) {
                (Ok(a), Ok(b)) => Some([a, b]),
                _ => None,
            };
            (h2d, d2h)
        } else {
            (None, None)
        };
        let p2_stride = align256(max_span_len.saturating_mul(k_used.max(1)).saturating_mul(4));
        let pin_phase2_idxs = if p2_stride > 0
            && p2_stride.saturating_mul(3) <= self.engram_kv_proj.bytes()
        {
            self.ctx.alloc_pinned_bytes(p2_stride * 3).ok()
        } else {
            None
        };

        LayerMajorScratch {
            span_cur: vec![0.0f32; max_span_len * d],
            span_inp: vec![0.0f32; max_span_len * hc * d],
            span_shexp: vec![0.0f32; max_span_len * d],
            span_cpu_moe_out: Vec::new(),
            span_cpu_wave_tmp: Vec::new(),
            span_pre_prev: vec![0.0f32; max_span_len * hc],
            span_ffn_post: vec![0.0f32; max_span_len * hc],
            span_ffn_comb: vec![0.0f32; max_span_len * hc * hc],
            span_topk_idx: if need_any_topk_save {
                vec![0i32; max_span_len * idx_top_k]
            } else {
                Vec::new()
            },
            span_cand_blocks: if need_any_cand_save {
                vec![0i32; max_span_len * cand_top_k]
            } else {
                Vec::new()
            },
            meta_layout,
            idx_layout,
            pin_inp_s0b,
            pin_inp_s1,
            pin_moe_out_s1,
            pin_meta_h2d,
            pin_meta_d2h,
            pin_idx_h2d,
            pin_idx_d2h,
            pin_phase2_idxs,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn drain_pp_chunk_d2h(
        &mut self,
        c_off: usize,
        c_len: usize,
        slot: usize,
        half_chunk: usize,
        need_save_topk: bool,
        need_save_cand: bool,
        scratch: &mut LayerMajorScratch,
        ev_d2h_done: &[CudaEvent; 2],
    ) -> Result<(), String> {
        ev_d2h_done[slot].synchronize()?;
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let k_used = self.cfg.n_expert_used;
        let idx_top_k = self.cfg.indexer_top_k;
        let cand_top_k = self.cfg.cand_topk_blocks;
        let slot_tok_off = slot * half_chunk;
        let pool = self.pool;

        {
            // SAFETY: ev_d2h_done[slot] completed DMA into pin_cur[slot_tok_off..+c_len].
            let cur_sl = unsafe {
                core::slice::from_raw_parts(
                    (self.pin_cur.as_ptr() as *const f32).add(slot_tok_off * d),
                    c_len * d,
                )
            };
            parallel_copy_f32(pool, cur_sl, &mut scratch.span_cur[c_off * d..(c_off + c_len) * d]);
        }

        let moe_base_ptr = if slot == 0 {
            self.pin_moe_out.as_ptr() as *const f32
        } else {
            scratch
                .pin_moe_out_s1
                .as_ref()
                .ok_or("pin_moe_out_s1 missing in ping-pong drain")?
                .as_ptr() as *const f32
        };
        {
            // SAFETY: second half of slot moe buffer holds c_len * d shexp f32s after ev_d2h_done[slot].
            let shexp_sl = unsafe {
                core::slice::from_raw_parts(moe_base_ptr.add(half_chunk * d), c_len * d)
            };
            parallel_copy_f32(
                pool,
                shexp_sl,
                &mut scratch.span_shexp[c_off * d..(c_off + c_len) * d],
            );
        }

        let ml = scratch.meta_layout;
        let meta_base_ptr = scratch
            .pin_meta_d2h
            .as_ref()
            .ok_or("pin_meta_d2h missing in ping-pong drain")?[slot]
            .as_ptr() as *const f32;
        {
            // SAFETY: ev_d2h_done[slot] completed DMA into all disjoint slices of pin_meta_d2h[slot] and attn_out.
            let (attn_sl, attn_post_sl, attn_comb_sl, pre_prev_sl, ffn_post_sl, ffn_comb_sl) =
                unsafe {
                    (
                        core::slice::from_raw_parts(moe_base_ptr, c_len * d),
                        core::slice::from_raw_parts(meta_base_ptr.add(ml.off_attn_post), c_len * hc),
                        core::slice::from_raw_parts(
                            meta_base_ptr.add(ml.off_attn_comb),
                            c_len * hc * hc,
                        ),
                        core::slice::from_raw_parts(meta_base_ptr.add(ml.off_pre_prev), c_len * hc),
                        core::slice::from_raw_parts(meta_base_ptr.add(ml.off_ffn_post), c_len * hc),
                        core::slice::from_raw_parts(
                            meta_base_ptr.add(ml.off_ffn_comb),
                            c_len * hc * hc,
                        ),
                    )
                };
            scratch.span_pre_prev[c_off * hc..(c_off + c_len) * hc].copy_from_slice(pre_prev_sl);
            scratch.span_ffn_post[c_off * hc..(c_off + c_len) * hc].copy_from_slice(ffn_post_sl);
            scratch.span_ffn_comb[c_off * hc * hc..(c_off + c_len) * hc * hc]
                .copy_from_slice(ffn_comb_sl);
            cpu_hc_post_inplace(
                attn_sl,
                &mut scratch.span_inp[c_off * hc * d..(c_off + c_len) * hc * d],
                attn_post_sl,
                attn_comb_sl,
                c_len,
                hc,
                d,
                Some(pool),
            );
        }

        if need_save_topk && !scratch.span_topk_idx.is_empty() {
            let il_lay = scratch.idx_layout;
            let idx_base = scratch
                .pin_idx_d2h
                .as_ref()
                .ok_or("pin_idx_d2h missing in ping-pong drain")?[slot]
                .as_ptr() as *const i32;
            // SAFETY: ev_d2h_done[slot] completed DMA of topk_idx into pin_idx_d2h[slot].
            let src = unsafe {
                core::slice::from_raw_parts(idx_base.add(il_lay.off_topk), c_len * idx_top_k)
            };
            parallel_copy_i32(
                pool,
                src,
                &mut scratch.span_topk_idx[c_off * idx_top_k..(c_off + c_len) * idx_top_k],
            );
        }
        if need_save_cand && !scratch.span_cand_blocks.is_empty() {
            let il_lay = scratch.idx_layout;
            let idx_base = scratch
                .pin_idx_d2h
                .as_ref()
                .ok_or("pin_idx_d2h missing in ping-pong drain")?[slot]
                .as_ptr() as *const i32;
            // SAFETY: ev_d2h_done[slot] completed DMA of cand_blocks into pin_idx_d2h[slot].
            let src = unsafe {
                core::slice::from_raw_parts(idx_base.add(il_lay.off_cand), c_len * cand_top_k)
            };
            parallel_copy_i32(
                pool,
                src,
                &mut scratch.span_cand_blocks[c_off * cand_top_k..(c_off + c_len) * cand_top_k],
            );
        }

        let ids_len = c_len * k_used;
        // SAFETY: ev_d2h_done[slot] completed DMA into pin_ids and pin_weights at slot_tok_off.
        let (ids_sl, wts_sl) = unsafe {
            (
                core::slice::from_raw_parts(
                    (self.pin_ids.as_ptr() as *const u32).add(slot_tok_off * k_used),
                    ids_len,
                ),
                core::slice::from_raw_parts(
                    (self.pin_weights.as_ptr() as *const f32).add(slot_tok_off * k_used),
                    ids_len,
                ),
            )
        };
        for t in 0..c_len {
            let g_tok = c_off + t;
            for k in 0..k_used {
                let idx = t * k_used + k;
                let eid = ids_sl[idx] as usize;
                self.access_eids.push(eid);
                self.exp_pairs[eid].push((g_tok, wts_sl[idx]));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_ffn_stripe_d2h(
        &self,
        out_slabs: &[GpuRowSlab],
        r0: usize,
        take: usize,
        dst_ptr: *mut f32,
        ev_done: &CudaEvent,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let row_bytes = d * 4;
        let r1 = r0 + take;
        for slab in out_slabs {
            let slab_end = slab.start_row + slab.n_rows;
            if slab_end <= r0 || slab.start_row >= r1 {
                continue;
            }
            let ov_lo = r0.max(slab.start_row);
            let ov_hi = r1.min(slab_end);
            let cnt = ov_hi - ov_lo;
            let slab_row_off = ov_lo - slab.start_row;
            let dst_row_off = ov_lo - r0;
            // SAFETY: dst_ptr covers take * d f32s in a quiescent pinned buffer and disjoint [ov_lo..ov_hi) ranges partition [r0..r1).
            let dst_sl = unsafe {
                core::slice::from_raw_parts_mut(dst_ptr.add(dst_row_off * d), cnt * d)
            };
            slab.buf.buffer(self).download_at_async(
                slab.byte_off + slab_row_off * row_bytes,
                dst_sl,
                &self.stream_d2h,
            )?;
        }
        ev_done.record(&self.stream_d2h)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_phase2_gpu_moe_list(
        &mut self,
        il: usize,
        src_base: u64,
        out_slabs: &[GpuRowSlab],
        g_base: u64,
        l_base: u64,
        w_base: u64,
        gpu_spans: &[(VramExpertLoc, usize, usize)],
        pcie_spans: &[(usize, usize, usize)],
        clamp: f32,
    ) -> Result<(), String> {
        const PCIE_PREFETCH_DEPTH: usize = 3;
        if pcie_spans.is_empty() {
            for &(loc, eid, sp_off) in gpu_spans {
                let g_p = g_base + (sp_off * 4) as u64;
                let l_p = l_base + (sp_off * 4) as u64;
                let w_p = w_base + (sp_off * 4) as u64;
                self.launch_iq_expert_m_span(
                    loc,
                    &self.exp_pairs[eid],
                    src_base,
                    out_slabs,
                    g_p,
                    l_p,
                    w_p,
                    clamp,
                    self.opt_gpu_soa,
                )?;
            }
            return Ok(());
        }
        let initial_gpu = gpu_spans.len().min(4);
        for &(loc, eid, sp_off) in &gpu_spans[..initial_gpu] {
            let g_p = g_base + (sp_off * 4) as u64;
            let l_p = l_base + (sp_off * 4) as u64;
            let w_p = w_base + (sp_off * 4) as u64;
            self.launch_iq_expert_m_span(
                loc,
                &self.exp_pairs[eid],
                src_base,
                out_slabs,
                g_p,
                l_p,
                w_p,
                clamp,
                self.opt_gpu_soa,
            )?;
        }
        let mut staged_locs: [Option<(VramExpertLoc, bool)>; 4] = [None; 4];
        let pre_stage = pcie_spans.len().min(PCIE_PREFETCH_DEPTH);
        for pi in 0..pre_stage {
            let want_soa = self.opt_gpu_soa && pcie_spans[pi].2 <= 16;
            let (loc, is_soa) = self.stage_pcie_expert(pi, il, pcie_spans[pi].0, want_soa)?;
            staged_locs[pi] = Some((loc, is_soa));
        }
        let rem_gpu = gpu_spans.len() - initial_gpu;
        let n_pcie = pcie_spans.len();
        let mut gpu_cursor = 0usize;
        let mut gpu_done = vec![false; rem_gpu];
        for step in 0..n_pcie {
            while gpu_cursor * n_pcie < (step + 1) * rem_gpu {
                if !gpu_done[gpu_cursor] {
                    let (loc, eid, sp_off) = gpu_spans[initial_gpu + gpu_cursor];
                    let g_p = g_base + (sp_off * 4) as u64;
                    let l_p = l_base + (sp_off * 4) as u64;
                    let w_p = w_base + (sp_off * 4) as u64;
                    self.launch_iq_expert_m_span(
                        loc,
                        &self.exp_pairs[eid],
                        src_base,
                        out_slabs,
                        g_p,
                        l_p,
                        w_p,
                        clamp,
                        self.opt_gpu_soa,
                    )?;
                    gpu_done[gpu_cursor] = true;
                }
                gpu_cursor += 1;
            }
            let buf = step & 3;
            self.stream.wait_event(&self.ev_pcie_ready[buf])?;
            let (eid, sp_off, m_exp) = pcie_spans[step];
            let g_p = g_base + (sp_off * 4) as u64;
            let l_p = l_base + (sp_off * 4) as u64;
            let w_p = w_base + (sp_off * 4) as u64;
            if let Some((loc, is_soa)) = staged_locs[buf] {
                self.launch_iq_expert_m_span(
                    loc,
                    &self.exp_pairs[eid],
                    src_base,
                    out_slabs,
                    g_p,
                    l_p,
                    w_p,
                    clamp,
                    is_soa,
                )?;
                if is_soa
                    && self.opt_gpu_soa
                    && self.runtime_cfg.pf20_d2d
                    && !self.deterministic
                {
                    let hyst = self.runtime_cfg.vcache_hysteresis.max(1.0);
                    if let Some(dst_loc) =
                        self.vcache.try_admit_d2d_soa16(il, eid, m_exp as u32, hyst)
                    {
                        for j in gpu_cursor..rem_gpu {
                            if !gpu_done[j] && gpu_spans[initial_gpu + j].0.gate_ptr == dst_loc.gate_ptr {
                                let (g_loc, g_eid, g_sp_off) = gpu_spans[initial_gpu + j];
                                let gg_p = g_base + (g_sp_off * 4) as u64;
                                let gl_p = l_base + (g_sp_off * 4) as u64;
                                let gw_p = w_base + (g_sp_off * 4) as u64;
                                self.launch_iq_expert_m_span(
                                    g_loc,
                                    &self.exp_pairs[g_eid],
                                    src_base,
                                    out_slabs,
                                    gg_p,
                                    gl_p,
                                    gw_p,
                                    clamp,
                                    self.opt_gpu_soa,
                                )?;
                                gpu_done[j] = true;
                            }
                        }
                        self.launch_pf20_d2d_copy(il, loc, dst_loc)?;
                    }
                }
            }
            self.ev_pcie_done[buf].record(&self.stream)?;
            if step + PCIE_PREFETCH_DEPTH < n_pcie {
                let nb = (step + PCIE_PREFETCH_DEPTH) & 3;
                let next_idx = step + PCIE_PREFETCH_DEPTH;
                let want_soa = self.opt_gpu_soa && pcie_spans[next_idx].2 <= 16;
                let (loc, is_soa) =
                    self.stage_pcie_expert(nb, il, pcie_spans[next_idx].0, want_soa)?;
                staged_locs[nb] = Some((loc, is_soa));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_single_span_layer_major(
        &mut self,
        kv_slot_idx: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
        readout: Dsv41HeadReadout<'_>,
        scratch: &mut LayerMajorScratch,
    ) -> Result<Option<Dsv41HeadOutput>, String> {
        let span_len = tokens.len();
        if span_len == 0 {
            return Err("forward_single_span_layer_major: empty token slice".to_string());
        }
        if start_pos != self.kv_slot(kv_slot_idx).seq_len {
            return Err(format!(
                "forward_single_span_layer_major: start_pos ({start_pos}) != kv.seq_len ({})",
                self.kv_slot(kv_slot_idx).seq_len
            ));
        }
        if start_pos.saturating_add(span_len) > self.max_ctx {
            return Err(format!(
                "forward_single_span_layer_major: start_pos + span_len ({}) > max_ctx ({})",
                start_pos + span_len,
                self.max_ctx
            ));
        }
        if history.len() < start_pos + span_len {
            return Err(format!(
                "forward_single_span_layer_major: history.len() ({}) < start_pos + span_len ({})",
                history.len(),
                start_pos + span_len
            ));
        }
        for &tid in tokens {
            if tid < 0 || (tid as usize) >= self.vocab_size {
                return Err(format!(
                    "forward_single_span_layer_major: token_id {tid} out of range 0..{}",
                    self.vocab_size
                ));
            }
        }

        let t_step = Instant::now();
        let prev_telem = self.phase_telemetry;
        self.sync_dax_thermal_before_step();
        self.poll_vcache_and_repack()?;
        if span_len >= 16
            && self.runtime_cfg.vcache_r4_dma
            && self.runtime_cfg.vcache_r4_pin_mib > 0
            && self.vcache.enabled
        {
            let _ = self.vcache.try_register_r4_slabs_capped(
                &self.ctx,
                &self.moe,
                self.runtime_cfg.vcache_r4_pin_mib.saturating_mul(1024 * 1024),
            );
        }

        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let n_layers = self.cfg.block_count;
        let n_expert = self.cfg.n_expert;
        let k_used = self.cfg.n_expert_used;
        let idx_top_k = self.cfg.indexer_top_k;
        let cand_top_k = self.cfg.cand_topk_blocks;
        let dg_target = DecodeGraphTarget::SingleSlot(kv_slot_idx);
        let mut span_lora_scales = if self.lora_pair_count > 0
            && self.pending_row_lora_scales.len() == span_len
        {
            core::mem::take(&mut self.pending_row_lora_scales)
        } else {
            Vec::new()
        };
        let mut span_proj_scales = if self.ortho_proj_active_layers > 0
            && self.pending_row_proj_scales.len() == span_len
        {
            let v = core::mem::take(&mut self.pending_row_proj_scales);
            for &s in &v {
                let _ = validate_proj_strength(s)?;
            }
            v
        } else {
            self.pending_row_proj_scales.clear();
            Vec::new()
        };
        let mut span_cassette_betas = if self.cassette_active_layers > 0
            && self.pending_row_cassette_betas.len() == span_len
        {
            core::mem::take(&mut self.pending_row_cassette_betas)
        } else {
            self.pending_row_cassette_betas.clear();
            Vec::new()
        };

        let half_chunk = self.max_chunk / 2;
        let can_ping_pong = half_chunk > ATTN_SUBCHUNK
            && hc == 4
            && (d & 3) == 0
            && self.inp_buf.bytes() >= 2 * half_chunk * hc * d * 4
            && self.pin_moe_out.bytes() >= 2 * half_chunk * d * 4;
        let can_true_pp = can_ping_pong
            && scratch.pin_moe_out_s1.is_some()
            && scratch.pin_meta_h2d.is_some()
            && scratch.pin_meta_d2h.is_some()
            && (scratch.idx_layout.total_i32 == 0
                || (scratch.pin_idx_h2d.is_some() && scratch.pin_idx_d2h.is_some()));
        let chunk_cap = if can_ping_pong { half_chunk } else { self.max_chunk };
        let mut chunk_ranges: Vec<(usize, usize)> = Vec::with_capacity(span_len.div_ceil(chunk_cap));
        {
            let mut off = 0usize;
            while off < span_len {
                let len = (span_len - off).min(chunk_cap);
                chunk_ranges.push((off, len));
                off += len;
            }
        }
        let mut n_chunks = chunk_ranges.len();
        let slot_bytes = half_chunk * hc * d * 4;

        let mut out_slabs = self.build_gpu_out_slabs(span_len)?;

        Self::dequant_token_embd_rows(
            &self.model,
            self.token_embd_ty,
            d,
            tokens,
            &mut scratch.span_cur[..span_len * d],
        )?;
        if span_len >= 64 {
            struct HcInitCtx {
                src_ptr: usize,
                dst_ptr: usize,
                hc: usize,
                d: usize,
            }
            let ictx = HcInitCtx {
                src_ptr: scratch.span_cur.as_ptr() as usize,
                dst_ptr: scratch.span_inp.as_mut_ptr() as usize,
                hc,
                d,
            };
            // SAFETY: each token index t in 0..span_len writes a disjoint hc * d slice in span_inp.
            self.pool.parallel_for(span_len, &ictx, |c, t| unsafe {
                let src = core::slice::from_raw_parts((c.src_ptr as *const f32).add(t * c.d), c.d);
                let dst = core::slice::from_raw_parts_mut(
                    (c.dst_ptr as *mut f32).add(t * c.hc * c.d),
                    c.hc * c.d,
                );
                for h in 0..c.hc {
                    dst[h * c.d..(h + 1) * c.d].copy_from_slice(src);
                }
            });
        } else {
            for t in 0..span_len {
                let src = &scratch.span_cur[t * d..(t + 1) * d];
                for h in 0..hc {
                    scratch.span_inp[(t * hc + h) * d..(t * hc + h + 1) * d].copy_from_slice(src);
                }
            }
        }

        let need_any_topk_save = !scratch.span_topk_idx.is_empty();
        let need_any_cand_save = !scratch.span_cand_blocks.is_empty();
        let mut span_cand_sub_max: Vec<Vec<usize>> = chunk_ranges
            .iter()
            .map(|&(_, len)| vec![0usize; len.div_ceil(ATTN_SUBCHUNK)])
            .collect();

        let mut span_cap_n = span_len.min(DSPARK_CAPTURE_MAX_M);
        let mut span_cap_start = span_len - span_cap_n;
        let dspark_active = kv_slot_idx == 0
            && hc == 4
            && (d & 3) == 0
            && self
                .dspark_main_hidden
                .as_ref()
                .is_some_and(|b| b.bytes() >= span_cap_n * 3 * d * 4);

        let ev_inp_h2d = [self.ctx.new_event()?, self.ctx.new_event()?];
        let ev_chunk_gpu_done = [self.ctx.new_event()?, self.ctx.new_event()?];
        let ev_d2h_done = [self.ctx.new_event()?, self.ctx.new_event()?];
        let ev_attn_ready = [self.ctx.new_event()?, self.ctx.new_event()?];
        let ev_attn_d2h_done = [self.ctx.new_event()?, self.ctx.new_event()?];
        let ev_ffn_d2h = [self.ctx.new_event()?, self.ctx.new_event()?];
        let ev_pin_emb_done = self.ctx.new_event()?;
        let ev_pin_cur_done = self.ctx.new_event()?;
        let ev_moe_done = self.ctx.new_event()?;
        let ev_lora_done = self.ctx.new_event()?;
        let ev_cassette_done = self.ctx.new_event()?;
        let mut pin_emb_busy = false;
        let mut lora_in_flight = false;
        let mut cassette_in_flight = false;

        let mut pf_prof = PrefillProfileState::new(&self.ctx, false, 0)?;
        let do_prefill_hot_promote = span_len >= 64
            && self.runtime_cfg.prefill_hot_promote
            && !self.deterministic
            && self.vcache.enabled;
        if do_prefill_hot_promote {
            self.prefill_prompt_counts.fill(0);
        }

        let trunk_approx_bytes = self
            .trunk_non_shexp_vram_bytes
            .saturating_add(self.trunk_shexp_vram_bytes)
            .saturating_mul(n_chunks as u64);
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(trunk_approx_bytes);

        let idx_cap = self.max_chunk * k_used.max(1);
        let ml = scratch.meta_layout;
        let il_lay = scratch.idx_layout;

        let yoco_known_end = self
            .active_prompt_end_pos
            .or(if return_logits { Some(start_pos + span_len) } else { None });
        let yoco_plan = if yoco_known_end.is_some()
            && self.extract_last_tok_residuals.is_none()
            && (self.cfg.cand_src < 0 || self.cfg.cand_src as usize >= DSV41_YOCO_SPLIT_LAYER)
            && self.cfg.kv_src.get(DSV41_YOCO_SPLIT_LAYER).copied() == Some(DSV41_YOCO_SPLIT_LAYER as i32)
            && self.cfg.topk_src.get(DSV41_YOCO_SPLIT_LAYER).copied() == Some(DSV41_YOCO_SPLIT_LAYER as i32)
            && self.cfg.engram_index(DSV41_YOCO_SPLIT_LAYER).is_none()
        {
            let prompt_end = yoco_known_end.unwrap_or(start_pos + span_len);
            let prompt_len = prompt_end.saturating_sub(start_pos);
            let plan = plan_dsv41_yoco_prefill(
                start_pos,
                prompt_len,
                n_layers,
                self.cfg.sliding_window,
                self.runtime_cfg.ced_exact_tail_shed,
                self.runtime_cfg.yoco_prefill_keep,
                false,
                false,
                if dspark_active { DSPARK_CAPTURE_MAX_M } else { 0 },
            )?;
            if plan.is_active() && prompt_end >= start_pos + span_len {
                Some(plan)
            } else {
                None
            }
        } else {
            None
        };

        let mut active_span_len = span_len;
        let mut active_start_pos = start_pos;
        self.active_prefill_raw_valid_start = 0;
        self.active_prefill_skip_l20_comp = false;

        let layer_loop_res: Result<(), String> = (|| {
        for il in 0..n_layers {
            if let Some(plan) = yoco_plan {
                if il == DSV41_YOCO_SPLIT_LAYER {
                    let req_start = plan.layer_required_start(il, n_layers);
                    self.active_prefill_raw_valid_start = req_start;
                    if req_start > active_start_pos {
                        for &(c_off, c_len) in &chunk_ranges {
                            let c_pos = active_start_pos + c_off;
                            let src_sl = &scratch.span_inp[c_off * hc * d..(c_off + c_len) * hc * d];
                            self.upload_f32_to_inp_via_pin_emb(
                                0,
                                src_sl,
                                false,
                                &ev_pin_emb_done,
                                &mut pin_emb_busy,
                            )?;
                            if let Some(ref mut pm) = scratch.pin_meta_h2d {
                                // SAFETY: pin_meta_h2d[0] holds >= c_len * hc f32s and prior layer streams synchronized.
                                let dst_pre = unsafe { pin_mut_slice::<f32>(&mut pm[0], c_len * hc) };
                                dst_pre.copy_from_slice(
                                    &scratch.span_pre_prev[c_off * hc..(c_off + c_len) * hc],
                                );
                                self.pre_prev.upload_at_async(0, dst_pre, &self.stream)?;
                            } else {
                                self.pre_prev.upload_at_async(
                                    0,
                                    &scratch.span_pre_prev[c_off * hc..(c_off + c_len) * hc],
                                    &self.stream,
                                )?;
                            }
                            self.run_layer20_comp_only_chunk(kv_slot_idx, c_len, c_pos, 0)?;
                        }
                        if pin_emb_busy {
                            ev_pin_emb_done.synchronize()?;
                            pin_emb_busy = false;
                        }
                        self.stream.synchronize()?;
                        match plan.layer_active_slice(il, n_layers, active_start_pos, active_span_len) {
                            None => {
                                self.ced_yoco_skipped_layers = self
                                    .ced_yoco_skipped_layers
                                    .saturating_add((n_layers - il) as u64);
                                if plan.is_yoco_compact() {
                                    let kv_mut = self.kv_slot_mut(kv_slot_idx);
                                    kv_mut.consumer_raw_valid_start = kv_mut
                                        .consumer_raw_valid_start
                                        .max(active_start_pos + active_span_len);
                                }
                                active_span_len = 0;
                                break;
                            }
                            Some((drop_off, keep_m)) => {
                                if drop_off > 0 {
                                    scratch
                                        .span_inp
                                        .copy_within(drop_off * hc * d..active_span_len * hc * d, 0);
                                    scratch
                                        .span_pre_prev
                                        .copy_within(drop_off * hc..active_span_len * hc, 0);
                                    if span_lora_scales.len() == active_span_len {
                                        span_lora_scales.copy_within(drop_off..active_span_len, 0);
                                        span_lora_scales.truncate(keep_m);
                                    }
                                    if span_proj_scales.len() == active_span_len {
                                        span_proj_scales.copy_within(drop_off..active_span_len, 0);
                                        span_proj_scales.truncate(keep_m);
                                    }
                                    if span_cassette_betas.len() == active_span_len {
                                        span_cassette_betas.copy_within(drop_off..active_span_len, 0);
                                        span_cassette_betas.truncate(keep_m);
                                    }
                                    active_start_pos += drop_off;
                                    active_span_len = keep_m;
                                    span_cap_n = active_span_len.min(DSPARK_CAPTURE_MAX_M);
                                    span_cap_start = active_span_len - span_cap_n;
                                    chunk_ranges.clear();
                                    let mut off = 0usize;
                                    while off < active_span_len {
                                        let len = (active_span_len - off).min(chunk_cap);
                                        chunk_ranges.push((off, len));
                                        off += len;
                                    }
                                    n_chunks = chunk_ranges.len();
                                    span_cand_sub_max = chunk_ranges
                                        .iter()
                                        .map(|&(_, len)| vec![0usize; len.div_ceil(ATTN_SUBCHUNK)])
                                        .collect();
                                    out_slabs = self.build_gpu_out_slabs(active_span_len)?;
                                    self.active_prefill_skip_l20_comp = true;
                                    if plan.is_yoco_compact() {
                                        let kv_mut = self.kv_slot_mut(kv_slot_idx);
                                        kv_mut.consumer_raw_valid_start = kv_mut
                                            .consumer_raw_valid_start
                                            .max(plan.consumer_valid_start);
                                    }
                                }
                            }
                        }
                    }
                } else if il > DSV41_YOCO_SPLIT_LAYER {
                    self.active_prefill_skip_l20_comp = false;
                    let req_start = plan.layer_required_start(il, n_layers);
                    self.active_prefill_raw_valid_start = req_start;
                    match plan.layer_active_slice(il, n_layers, active_start_pos, active_span_len) {
                        None => {
                            self.ced_yoco_skipped_layers = self
                                .ced_yoco_skipped_layers
                                .saturating_add((n_layers - il) as u64);
                            active_span_len = 0;
                            break;
                        }
                        Some((drop_off, _keep_m)) => {
                            let mut drop_chunks = 0usize;
                            while drop_chunks + 1 < chunk_ranges.len()
                                && chunk_ranges[drop_chunks].0 + chunk_ranges[drop_chunks].1 <= drop_off
                            {
                                drop_chunks += 1;
                            }
                            if drop_chunks > 0 {
                                let drop_rows = chunk_ranges[drop_chunks].0;
                                let keep_aligned = active_span_len - drop_rows;
                                scratch
                                    .span_inp
                                    .copy_within(drop_rows * hc * d..active_span_len * hc * d, 0);
                                scratch
                                    .span_pre_prev
                                    .copy_within(drop_rows * hc..active_span_len * hc, 0);
                                if !scratch.span_topk_idx.is_empty() {
                                    scratch.span_topk_idx.copy_within(
                                        drop_rows * idx_top_k..active_span_len * idx_top_k,
                                        0,
                                    );
                                }
                                if !scratch.span_cand_blocks.is_empty() {
                                    scratch.span_cand_blocks.copy_within(
                                        drop_rows * cand_top_k..active_span_len * cand_top_k,
                                        0,
                                    );
                                }
                                if span_lora_scales.len() == active_span_len {
                                    span_lora_scales.copy_within(drop_rows..active_span_len, 0);
                                    span_lora_scales.truncate(keep_aligned);
                                }
                                if span_proj_scales.len() == active_span_len {
                                    span_proj_scales.copy_within(drop_rows..active_span_len, 0);
                                    span_proj_scales.truncate(keep_aligned);
                                }
                                if span_cassette_betas.len() == active_span_len {
                                    span_cassette_betas.copy_within(drop_rows..active_span_len, 0);
                                    span_cassette_betas.truncate(keep_aligned);
                                }
                                span_cand_sub_max.drain(0..drop_chunks);
                                chunk_ranges.drain(0..drop_chunks);
                                for cr in &mut chunk_ranges {
                                    cr.0 -= drop_rows;
                                }
                                n_chunks = chunk_ranges.len();
                                active_start_pos += drop_rows;
                                active_span_len = keep_aligned;
                                span_cap_n = active_span_len.min(DSPARK_CAPTURE_MAX_M);
                                span_cap_start = active_span_len - span_cap_n;
                                out_slabs = self.build_gpu_out_slabs(active_span_len)?;
                            }
                        }
                    }
                }
            }
            let ratio = self.cfg.compress_ratios[il] as usize;
            let has_topk_src = ratio != 0 && self.cfg.topk_src[il] as usize == il;
            let reuses_prev_topk = ratio != 0 && self.cfg.topk_src[il] as usize != il;
            let pick_blk = has_topk_src && self.cfg.cand_src == il as i32;
            let uses_prev_cand =
                has_topk_src && self.cfg.cand_src >= 0 && (il as i32) > self.cfg.cand_src;
            let need_save_topk = has_topk_src
                && need_any_topk_save
                && ((il + 1)..n_layers).any(|l| {
                    self.cfg.compress_ratios[l] != 0 && self.cfg.topk_src[l] as usize == il
                });
            let need_save_cand = pick_blk && need_any_cand_save;
            let is_engram_layer = self.cfg.engram_index(il).is_some()
                && self.layers[il].engram_kv.is_some()
                && self.layers[il].engram_gate.is_some();

            self.access_eids.clear();
            self.gpu_hits.clear();
            self.pcie_misses.clear();
            for ep in &mut self.exp_pairs {
                ep.clear();
            }

            let mut slot_in_use = [false; 2];
            let mut slot_preloaded = [false; 2];
            let mut h2d_in_flight = [false; 2];
            let mut pending_post: Option<(usize, usize, usize)> = None;

            let c0_is_pp = can_true_pp
                && !is_engram_layer
                && !self.debug_stats
                && self.can_hoist_prefill_layer(il, chunk_ranges[0].1);
            if c0_is_pp {
                let (c0_off, c0_len) = chunk_ranges[0];
                self.upload_phase1_inp_slot(
                    0,
                    0,
                    c0_off * hc * d,
                    c0_len * hc * d,
                    scratch,
                    &ev_pin_emb_done,
                    &mut pin_emb_busy,
                )?;
                ev_inp_h2d[0].record(&self.stream_pcie)?;
                h2d_in_flight[0] = true;
                slot_preloaded[0] = true;
            }

            for c in 0..n_chunks {
                let (c_off, c_len) = chunk_ranges[c];
                let c_pos = active_start_pos + c_off;
                let use_hoisted = !self.debug_stats && self.can_hoist_prefill_layer(il, c_len);
                let is_pp = can_true_pp && !is_engram_layer && use_hoisted;

                if is_pp {
                    let slot = c & 1;
                    let other = slot ^ 1;
                    let slot_tok_off = slot * half_chunk;
                    let inp_slot_ptr = self.inp_buf.as_device_ptr() + (slot * slot_bytes) as u64;
                    if !slot_preloaded[slot] {
                        if h2d_in_flight[slot] {
                            ev_inp_h2d[slot].synchronize()?;
                            h2d_in_flight[slot] = false;
                        }
                        if slot_in_use[slot] {
                            self.stream_pcie.wait_event(&ev_chunk_gpu_done[slot])?;
                        }
                        self.upload_phase1_inp_slot(
                            slot,
                            slot * slot_bytes,
                            c_off * hc * d,
                            c_len * hc * d,
                            scratch,
                            &ev_pin_emb_done,
                            &mut pin_emb_busy,
                        )?;
                        ev_inp_h2d[slot].record(&self.stream_pcie)?;
                        h2d_in_flight[slot] = true;
                    }
                    slot_preloaded[slot] = false;
                    self.stream.wait_event(&ev_inp_h2d[slot])?;

                    if self.lora_pair_count > 0 {
                        if lora_in_flight {
                            ev_lora_done.synchronize()?;
                            lora_in_flight = false;
                        }
                        if span_lora_scales.len() == active_span_len {
                            self.pending_row_lora_scales.clear();
                            self.pending_row_lora_scales
                                .extend_from_slice(&span_lora_scales[c_off..c_off + c_len]);
                        }
                        if self.prepare_lora_scales_for_batch(c_len)? {
                            ev_lora_done.record(&self.stream)?;
                            lora_in_flight = true;
                        }
                    }
                    if self.cassette_active_layers > 0 {
                        if cassette_in_flight {
                            ev_cassette_done.synchronize()?;
                            cassette_in_flight = false;
                        }
                        if span_cassette_betas.len() == active_span_len {
                            self.pending_row_cassette_betas.clear();
                            self.pending_row_cassette_betas
                                .extend_from_slice(&span_cassette_betas[c_off..c_off + c_len]);
                        }
                        if self.prepare_cassette_betas_for_batch(c_len)? {
                            ev_cassette_done.record(&self.stream)?;
                            cassette_in_flight = true;
                        }
                    }
                    {
                        // SAFETY: pin_pos/pin_n_vis_* hold 2*half_chunk i32s; slot's prior GPU use drained before reuse.
                        let (pos_sl, r2_sl, r1_sl) = unsafe {
                            (
                                core::slice::from_raw_parts_mut(
                                    (self.pin_pos.as_mut_ptr() as *mut i32).add(slot_tok_off),
                                    c_len,
                                ),
                                core::slice::from_raw_parts_mut(
                                    (self.pin_n_vis_r2.as_mut_ptr() as *mut i32).add(slot_tok_off),
                                    c_len,
                                ),
                                core::slice::from_raw_parts_mut(
                                    (self.pin_n_vis_r1.as_mut_ptr() as *mut i32).add(slot_tok_off),
                                    c_len,
                                ),
                            )
                        };
                        for i in 0..c_len {
                            let p = (c_pos + i) as i32;
                            pos_sl[i] = p;
                            r2_sl[i] = (p + 1) / 2;
                            r1_sl[i] = p + 1;
                        }
                        self.dev_pos.upload_at_async(0, pos_sl, &self.stream)?;
                        self.dev_n_vis_r2.upload_at_async(0, r2_sl, &self.stream)?;
                        self.dev_n_vis_r1.upload_at_async(0, r1_sl, &self.stream)?;
                    }
                    if il > 0 {
                        let pin_m = &mut scratch
                            .pin_meta_h2d
                            .as_mut()
                            .ok_or("pin_meta_h2d missing")?[slot];
                        // SAFETY: pin_meta_h2d[slot] holds >= c_len * hc f32s and prior slot GPU use drained.
                        let dst_pre = unsafe { pin_mut_slice::<f32>(pin_m, c_len * hc) };
                        dst_pre
                            .copy_from_slice(&scratch.span_pre_prev[c_off * hc..(c_off + c_len) * hc]);
                        self.pre_prev.upload_at_async(0, dst_pre, &self.stream)?;
                    }
                    if reuses_prev_topk && !scratch.span_topk_idx.is_empty() {
                        let pin_i = &mut scratch
                            .pin_idx_h2d
                            .as_mut()
                            .ok_or("pin_idx_h2d missing")?[slot];
                        let n_tk = c_len * idx_top_k;
                        // SAFETY: pin_idx_h2d[slot] holds off_topk + n_tk i32s and prior slot GPU use drained.
                        let dst_tk = unsafe {
                            core::slice::from_raw_parts_mut(
                                (pin_i.as_mut_ptr() as *mut i32).add(il_lay.off_topk),
                                n_tk,
                            )
                        };
                        parallel_copy_i32(
                            self.pool,
                            &scratch.span_topk_idx[c_off * idx_top_k..(c_off + c_len) * idx_top_k],
                            dst_tk,
                        );
                        self.topk_idx.upload_at_async(0, dst_tk, &self.stream)?;
                        self.phase_telemetry.pcie_bytes_moved = self
                            .phase_telemetry
                            .pcie_bytes_moved
                            .saturating_add((n_tk * 4) as u64);
                    }
                    if uses_prev_cand && !scratch.span_cand_blocks.is_empty() {
                        let pin_i = &mut scratch
                            .pin_idx_h2d
                            .as_mut()
                            .ok_or("pin_idx_h2d missing")?[slot];
                        let n_cb = c_len * cand_top_k;
                        // SAFETY: pin_idx_h2d[slot] holds off_cand + n_cb i32s disjoint from off_topk.
                        let dst_cb = unsafe {
                            core::slice::from_raw_parts_mut(
                                (pin_i.as_mut_ptr() as *mut i32).add(il_lay.off_cand),
                                n_cb,
                            )
                        };
                        parallel_copy_i32(
                            self.pool,
                            &scratch.span_cand_blocks
                                [c_off * cand_top_k..(c_off + c_len) * cand_top_k],
                            dst_cb,
                        );
                        self.cand_blocks.upload_at_async(0, dst_cb, &self.stream)?;
                        self.phase_telemetry.pcie_bytes_moved = self
                            .phase_telemetry
                            .pcie_bytes_moved
                            .saturating_add((n_cb * 4) as u64);
                    }
                    if dspark_active && (37..=39).contains(&il) {
                        let ov_lo = c_off.max(span_cap_start);
                        let ov_hi = (c_off + c_len).min(active_span_len);
                        if ov_lo < ov_hi {
                            let local_src_off = ov_lo - c_off;
                            let dst_tok_off = ov_lo - span_cap_start;
                            let ov_n = ov_hi - ov_lo;
                            let main_h_ptr = self
                                .dspark_main_hidden
                                .as_ref()
                                .ok_or("dspark_main_hidden buffer missing")?
                                .as_device_ptr();
                            self.launch_pool_mhc_mean(
                                inp_slot_ptr + (local_src_off * hc * d * 4) as u64,
                                main_h_ptr + (dst_tok_off * 3 * d * 4) as u64,
                                ov_n,
                                il - 37,
                            )?;
                        }
                    }

                    let attn_dst_ptr = if slot == 0 {
                        self.pin_moe_out.as_mut_ptr() as *mut f32
                    } else {
                        scratch
                            .pin_moe_out_s1
                            .as_mut()
                            .ok_or("pin_moe_out_s1 missing")?
                            .as_mut_ptr() as *mut f32
                    };
                    self.run_hoisted_prefill_layer_ex(
                        il,
                        kv_slot_idx,
                        c_len,
                        history,
                        c_pos,
                        false,
                        &mut span_cand_sub_max[c],
                        &mut pf_prof,
                        inp_slot_ptr,
                        Some(Phase1SlotCapture {
                            ev_attn_ready: &ev_attn_ready[slot],
                            ev_attn_d2h_done: &ev_attn_d2h_done[slot],
                            attn_dst_ptr,
                            slot_tok_off,
                        }),
                    )?;
                    ev_chunk_gpu_done[slot].record(&self.stream)?;
                    slot_in_use[slot] = true;

                    self.stream_d2h.wait_event(&ev_chunk_gpu_done[slot])?;
                    {
                        let shexp_base = if slot == 0 {
                            self.pin_moe_out.as_mut_ptr() as *mut f32
                        } else {
                            scratch
                                .pin_moe_out_s1
                                .as_mut()
                                .ok_or("pin_moe_out_s1 missing")?
                                .as_mut_ptr() as *mut f32
                        };
                        // SAFETY: second half of slot moe buffer [half_chunk*d..] is disjoint from attn_out [0..half_chunk*d].
                        let shexp_dst = unsafe {
                            core::slice::from_raw_parts_mut(shexp_base.add(half_chunk * d), c_len * d)
                        };
                        self.dev_moe_out
                            .download_at_async(0, shexp_dst, &self.stream_d2h)?;
                    }
                    {
                        let m_base = scratch
                            .pin_meta_d2h
                            .as_mut()
                            .ok_or("pin_meta_d2h missing")?[slot]
                            .as_mut_ptr() as *mut f32;
                        // SAFETY: disjoint non-overlapping slices within pin_meta_d2h[slot] sized for meta_layout.
                        let (ap, ac, pp, fp, fc) = unsafe {
                            (
                                core::slice::from_raw_parts_mut(
                                    m_base.add(ml.off_attn_post),
                                    c_len * hc,
                                ),
                                core::slice::from_raw_parts_mut(
                                    m_base.add(ml.off_attn_comb),
                                    c_len * hc * hc,
                                ),
                                core::slice::from_raw_parts_mut(
                                    m_base.add(ml.off_pre_prev),
                                    c_len * hc,
                                ),
                                core::slice::from_raw_parts_mut(
                                    m_base.add(ml.off_ffn_post),
                                    c_len * hc,
                                ),
                                core::slice::from_raw_parts_mut(
                                    m_base.add(ml.off_ffn_comb),
                                    c_len * hc * hc,
                                ),
                            )
                        };
                        self.attn_post.download_at_async(0, ap, &self.stream_d2h)?;
                        self.attn_comb.download_at_async(0, ac, &self.stream_d2h)?;
                        self.pre_prev.download_at_async(0, pp, &self.stream_d2h)?;
                        self.ffn_post.download_at_async(0, fp, &self.stream_d2h)?;
                        self.ffn_comb.download_at_async(0, fc, &self.stream_d2h)?;
                    }
                    if need_save_topk && !scratch.span_topk_idx.is_empty() {
                        let i_base = scratch
                            .pin_idx_d2h
                            .as_mut()
                            .ok_or("pin_idx_d2h missing")?[slot]
                            .as_mut_ptr() as *mut i32;
                        let n_tk = c_len * idx_top_k;
                        // SAFETY: pin_idx_d2h[slot] holds off_topk + n_tk i32s and is quiescent.
                        let dst_tk = unsafe {
                            core::slice::from_raw_parts_mut(i_base.add(il_lay.off_topk), n_tk)
                        };
                        self.topk_idx.download_at_async(0, dst_tk, &self.stream_d2h)?;
                        self.phase_telemetry.pcie_bytes_moved = self
                            .phase_telemetry
                            .pcie_bytes_moved
                            .saturating_add((n_tk * 4) as u64);
                    }
                    if need_save_cand && !scratch.span_cand_blocks.is_empty() {
                        let i_base = scratch
                            .pin_idx_d2h
                            .as_mut()
                            .ok_or("pin_idx_d2h missing")?[slot]
                            .as_mut_ptr() as *mut i32;
                        let n_cb = c_len * cand_top_k;
                        // SAFETY: pin_idx_d2h[slot] holds off_cand + n_cb i32s disjoint from off_topk.
                        let dst_cb = unsafe {
                            core::slice::from_raw_parts_mut(i_base.add(il_lay.off_cand), n_cb)
                        };
                        self.cand_blocks
                            .download_at_async(0, dst_cb, &self.stream_d2h)?;
                        self.phase_telemetry.pcie_bytes_moved = self
                            .phase_telemetry
                            .pcie_bytes_moved
                            .saturating_add((n_cb * 4) as u64);
                    }
                    ev_d2h_done[slot].record(&self.stream_d2h)?;
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add((c_len * d * 4) as u64);

                    if c + 1 < n_chunks {
                        let (next_off, next_len) = chunk_ranges[c + 1];
                        let next_is_pp = can_true_pp
                            && !is_engram_layer
                            && !self.debug_stats
                            && self.can_hoist_prefill_layer(il, next_len);
                        if next_is_pp {
                            if h2d_in_flight[other] {
                                ev_inp_h2d[other].synchronize()?;
                                h2d_in_flight[other] = false;
                            }
                            if slot_in_use[other] {
                                self.stream_pcie.wait_event(&ev_chunk_gpu_done[other])?;
                            }
                            self.upload_phase1_inp_slot(
                                other,
                                other * slot_bytes,
                                next_off * hc * d,
                                next_len * hc * d,
                                scratch,
                                &ev_pin_emb_done,
                                &mut pin_emb_busy,
                            )?;
                            ev_inp_h2d[other].record(&self.stream_pcie)?;
                            h2d_in_flight[other] = true;
                            slot_preloaded[other] = true;
                        }
                    }

                    if let Some((p_off, p_len, p_slot)) = pending_post.take() {
                        self.drain_pp_chunk_d2h(
                            p_off,
                            p_len,
                            p_slot,
                            half_chunk,
                            need_save_topk,
                            need_save_cand,
                            scratch,
                            &ev_d2h_done,
                        )?;
                    }
                    pending_post = Some((c_off, c_len, slot));
                } else {
                    if let Some((p_off, p_len, p_slot)) = pending_post.take() {
                        self.drain_pp_chunk_d2h(
                            p_off,
                            p_len,
                            p_slot,
                            half_chunk,
                            need_save_topk,
                            need_save_cand,
                            scratch,
                            &ev_d2h_done,
                        )?;
                    }
                    if slot_in_use[0]
                        || slot_in_use[1]
                        || slot_preloaded[0]
                        || slot_preloaded[1]
                        || h2d_in_flight[0]
                        || h2d_in_flight[1]
                    {
                        self.stream.synchronize()?;
                        self.stream_pcie.synchronize()?;
                        self.stream_d2h.synchronize()?;
                        slot_in_use = [false; 2];
                        slot_preloaded = [false; 2];
                        h2d_in_flight = [false; 2];
                    }
                    let src_sl = &scratch.span_inp[c_off * hc * d..(c_off + c_len) * hc * d];
                    self.upload_f32_to_inp_via_pin_emb(
                        0,
                        src_sl,
                        false,
                        &ev_pin_emb_done,
                        &mut pin_emb_busy,
                    )?;
                    if self.lora_pair_count > 0 {
                        if lora_in_flight {
                            ev_lora_done.synchronize()?;
                            lora_in_flight = false;
                        }
                        if span_lora_scales.len() == active_span_len {
                            self.pending_row_lora_scales.clear();
                            self.pending_row_lora_scales
                                .extend_from_slice(&span_lora_scales[c_off..c_off + c_len]);
                        }
                        if self.prepare_lora_scales_for_batch(c_len)? {
                            ev_lora_done.record(&self.stream)?;
                            lora_in_flight = true;
                        }
                    }
                    if self.cassette_active_layers > 0 {
                        if cassette_in_flight {
                            ev_cassette_done.synchronize()?;
                            cassette_in_flight = false;
                        }
                        if span_cassette_betas.len() == active_span_len {
                            self.pending_row_cassette_betas.clear();
                            self.pending_row_cassette_betas
                                .extend_from_slice(&span_cassette_betas[c_off..c_off + c_len]);
                        }
                        if self.prepare_cassette_betas_for_batch(c_len)? {
                            ev_cassette_done.record(&self.stream)?;
                            cassette_in_flight = true;
                        }
                    }
                    {
                        // SAFETY: pin_pos/pin_n_vis_* hold max_chunk i32s and c_len <= max_chunk.
                        let pos_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_pos, c_len) };
                        // SAFETY: pin_n_vis_r2 holds max_chunk i32s and is disjoint from pin_pos.
                        let r2_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r2, c_len) };
                        // SAFETY: pin_n_vis_r1 holds max_chunk i32s and is disjoint from pin_pos/r2.
                        let r1_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r1, c_len) };
                        for i in 0..c_len {
                            let p = (c_pos + i) as i32;
                            pos_sl[i] = p;
                            r2_sl[i] = (p + 1) / 2;
                            r1_sl[i] = p + 1;
                        }
                        self.dev_pos.upload_at_async(0, pos_sl, &self.stream)?;
                        self.dev_n_vis_r2.upload_at_async(0, r2_sl, &self.stream)?;
                        self.dev_n_vis_r1.upload_at_async(0, r1_sl, &self.stream)?;
                    }
                    if il > 0 {
                        if let Some(ref mut pm) = scratch.pin_meta_h2d {
                            // SAFETY: pin_meta_h2d[0] holds >= c_len * hc f32s and prior chunk synced.
                            let dst_pre = unsafe { pin_mut_slice::<f32>(&mut pm[0], c_len * hc) };
                            dst_pre.copy_from_slice(
                                &scratch.span_pre_prev[c_off * hc..(c_off + c_len) * hc],
                            );
                            self.pre_prev.upload_at_async(0, dst_pre, &self.stream)?;
                        } else {
                            self.pre_prev.upload_at_async(
                                0,
                                &scratch.span_pre_prev[c_off * hc..(c_off + c_len) * hc],
                                &self.stream,
                            )?;
                        }
                    }
                    if reuses_prev_topk && !scratch.span_topk_idx.is_empty() {
                        if let Some(ref mut pi) = scratch.pin_idx_h2d {
                            let n_tk = c_len * idx_top_k;
                            // SAFETY: pin_idx_h2d[0] holds off_topk + n_tk i32s and prior chunk synced.
                            let dst_tk = unsafe {
                                core::slice::from_raw_parts_mut(
                                    (pi[0].as_mut_ptr() as *mut i32).add(il_lay.off_topk),
                                    n_tk,
                                )
                            };
                            parallel_copy_i32(
                                self.pool,
                                &scratch.span_topk_idx
                                    [c_off * idx_top_k..(c_off + c_len) * idx_top_k],
                                dst_tk,
                            );
                            self.topk_idx.upload_at_async(0, dst_tk, &self.stream)?;
                        } else {
                            self.topk_idx.upload_at_async(
                                0,
                                &scratch.span_topk_idx
                                    [c_off * idx_top_k..(c_off + c_len) * idx_top_k],
                                &self.stream,
                            )?;
                        }
                    }
                    if uses_prev_cand && !scratch.span_cand_blocks.is_empty() {
                        if let Some(ref mut pi) = scratch.pin_idx_h2d {
                            let n_cb = c_len * cand_top_k;
                            // SAFETY: pin_idx_h2d[0] holds off_cand + n_cb i32s disjoint from off_topk.
                            let dst_cb = unsafe {
                                core::slice::from_raw_parts_mut(
                                    (pi[0].as_mut_ptr() as *mut i32).add(il_lay.off_cand),
                                    n_cb,
                                )
                            };
                            parallel_copy_i32(
                                self.pool,
                                &scratch.span_cand_blocks
                                    [c_off * cand_top_k..(c_off + c_len) * cand_top_k],
                                dst_cb,
                            );
                            self.cand_blocks.upload_at_async(0, dst_cb, &self.stream)?;
                        } else {
                            self.cand_blocks.upload_at_async(
                                0,
                                &scratch.span_cand_blocks
                                    [c_off * cand_top_k..(c_off + c_len) * cand_top_k],
                                &self.stream,
                            )?;
                        }
                    }
                    if dspark_active && (37..=39).contains(&il) {
                        let ov_lo = c_off.max(span_cap_start);
                        let ov_hi = (c_off + c_len).min(active_span_len);
                        if ov_lo < ov_hi {
                            let local_src_off = ov_lo - c_off;
                            let dst_tok_off = ov_lo - span_cap_start;
                            let ov_n = ov_hi - ov_lo;
                            let main_h_ptr = self
                                .dspark_main_hidden
                                .as_ref()
                                .ok_or("dspark_main_hidden buffer missing")?
                                .as_device_ptr();
                            self.launch_pool_mhc_mean(
                                self.inp_buf.as_device_ptr() + (local_src_off * hc * d * 4) as u64,
                                main_h_ptr + (dst_tok_off * 3 * d * 4) as u64,
                                ov_n,
                                il - 37,
                            )?;
                        }
                    }

                    if use_hoisted {
                        self.run_hoisted_prefill_layer_ex(
                            il,
                            kv_slot_idx,
                            c_len,
                            history,
                            c_pos,
                            false,
                            &mut span_cand_sub_max[c],
                            &mut pf_prof,
                            0,
                            None,
                        )?;
                    } else {
                        self.run_layer_phase1_non_hoisted(
                            il,
                            kv_slot_idx,
                            c_len,
                            c_pos,
                            history,
                            &mut span_cand_sub_max[c],
                        )?;
                    }
                    ev_chunk_gpu_done[0].record(&self.stream)?;
                    self.stream_d2h.wait_event(&ev_chunk_gpu_done[0])?;
                    {
                        // SAFETY: pin_moe_out holds max_chunk * d f32s and c_len <= max_chunk.
                        let shexp_dst =
                            unsafe { pin_mut_slice::<f32>(&mut self.pin_moe_out, c_len * d) };
                        self.dev_moe_out
                            .download_at_async(0, shexp_dst, &self.stream_d2h)?;
                    }
                    let used_pin_meta = if let Some(ref mut pm) = scratch.pin_meta_d2h {
                        let m_base = pm[0].as_mut_ptr() as *mut f32;
                        // SAFETY: disjoint non-overlapping slices within pin_meta_d2h[0].
                        let (pp, fp, fc) = unsafe {
                            (
                                core::slice::from_raw_parts_mut(
                                    m_base.add(ml.off_pre_prev),
                                    c_len * hc,
                                ),
                                core::slice::from_raw_parts_mut(
                                    m_base.add(ml.off_ffn_post),
                                    c_len * hc,
                                ),
                                core::slice::from_raw_parts_mut(
                                    m_base.add(ml.off_ffn_comb),
                                    c_len * hc * hc,
                                ),
                            )
                        };
                        self.pre_prev.download_at_async(0, pp, &self.stream_d2h)?;
                        self.ffn_post.download_at_async(0, fp, &self.stream_d2h)?;
                        self.ffn_comb.download_at_async(0, fc, &self.stream_d2h)?;
                        true
                    } else {
                        self.pre_prev.download_at_async(
                            0,
                            &mut scratch.span_pre_prev[c_off * hc..(c_off + c_len) * hc],
                            &self.stream_d2h,
                        )?;
                        self.ffn_post.download_at_async(
                            0,
                            &mut scratch.span_ffn_post[c_off * hc..(c_off + c_len) * hc],
                            &self.stream_d2h,
                        )?;
                        self.ffn_comb.download_at_async(
                            0,
                            &mut scratch.span_ffn_comb[c_off * hc * hc..(c_off + c_len) * hc * hc],
                            &self.stream_d2h,
                        )?;
                        false
                    };
                    let used_pin_topk = if need_save_topk && !scratch.span_topk_idx.is_empty() {
                        if let Some(ref mut pi) = scratch.pin_idx_d2h {
                            let n_tk = c_len * idx_top_k;
                            // SAFETY: pin_idx_d2h[0] holds off_topk + n_tk i32s.
                            let dst_tk = unsafe {
                                core::slice::from_raw_parts_mut(
                                    (pi[0].as_mut_ptr() as *mut i32).add(il_lay.off_topk),
                                    n_tk,
                                )
                            };
                            self.topk_idx.download_at_async(0, dst_tk, &self.stream_d2h)?;
                            true
                        } else {
                            self.topk_idx.download_at_async(
                                0,
                                &mut scratch.span_topk_idx
                                    [c_off * idx_top_k..(c_off + c_len) * idx_top_k],
                                &self.stream_d2h,
                            )?;
                            false
                        }
                    } else {
                        false
                    };
                    let used_pin_cand = if need_save_cand && !scratch.span_cand_blocks.is_empty() {
                        if let Some(ref mut pi) = scratch.pin_idx_d2h {
                            let n_cb = c_len * cand_top_k;
                            // SAFETY: pin_idx_d2h[0] holds off_cand + n_cb i32s disjoint from off_topk.
                            let dst_cb = unsafe {
                                core::slice::from_raw_parts_mut(
                                    (pi[0].as_mut_ptr() as *mut i32).add(il_lay.off_cand),
                                    n_cb,
                                )
                            };
                            self.cand_blocks
                                .download_at_async(0, dst_cb, &self.stream_d2h)?;
                            true
                        } else {
                            self.cand_blocks.download_at_async(
                                0,
                                &mut scratch.span_cand_blocks
                                    [c_off * cand_top_k..(c_off + c_len) * cand_top_k],
                                &self.stream_d2h,
                            )?;
                            false
                        }
                    } else {
                        false
                    };
                    ev_d2h_done[0].record(&self.stream_d2h)?;
                    ev_d2h_done[0].synchronize()?;
                    self.download_inp_to_f32_via_pin_emb(
                        0,
                        &mut scratch.span_inp[c_off * hc * d..(c_off + c_len) * hc * d],
                        &ev_pin_emb_done,
                        &mut pin_emb_busy,
                    )?;
                    let pool = self.pool;
                    if used_pin_meta {
                        if let Some(ref pm) = scratch.pin_meta_d2h {
                            let m_base = pm[0].as_ptr() as *const f32;
                            // SAFETY: ev_d2h_done[0] completed DMA into pin_meta_d2h[0].
                            let (pp, fp, fc) = unsafe {
                                (
                                    core::slice::from_raw_parts(
                                        m_base.add(ml.off_pre_prev),
                                        c_len * hc,
                                    ),
                                    core::slice::from_raw_parts(
                                        m_base.add(ml.off_ffn_post),
                                        c_len * hc,
                                    ),
                                    core::slice::from_raw_parts(
                                        m_base.add(ml.off_ffn_comb),
                                        c_len * hc * hc,
                                    ),
                                )
                            };
                            scratch.span_pre_prev[c_off * hc..(c_off + c_len) * hc]
                                .copy_from_slice(pp);
                            scratch.span_ffn_post[c_off * hc..(c_off + c_len) * hc]
                                .copy_from_slice(fp);
                            scratch.span_ffn_comb[c_off * hc * hc..(c_off + c_len) * hc * hc]
                                .copy_from_slice(fc);
                        }
                    }
                    if used_pin_topk {
                        if let Some(ref pi) = scratch.pin_idx_d2h {
                            let n_tk = c_len * idx_top_k;
                            // SAFETY: ev_d2h_done[0] completed DMA into pin_idx_d2h[0].
                            let src = unsafe {
                                core::slice::from_raw_parts(
                                    (pi[0].as_ptr() as *const i32).add(il_lay.off_topk),
                                    n_tk,
                                )
                            };
                            parallel_copy_i32(
                                pool,
                                src,
                                &mut scratch.span_topk_idx
                                    [c_off * idx_top_k..(c_off + c_len) * idx_top_k],
                            );
                        }
                    }
                    if used_pin_cand {
                        if let Some(ref pi) = scratch.pin_idx_d2h {
                            let n_cb = c_len * cand_top_k;
                            // SAFETY: ev_d2h_done[0] completed DMA into pin_idx_d2h[0].
                            let src = unsafe {
                                core::slice::from_raw_parts(
                                    (pi[0].as_ptr() as *const i32).add(il_lay.off_cand),
                                    n_cb,
                                )
                            };
                            parallel_copy_i32(
                                pool,
                                src,
                                &mut scratch.span_cand_blocks
                                    [c_off * cand_top_k..(c_off + c_len) * cand_top_k],
                            );
                        }
                    }
                    {
                        // SAFETY: ev_d2h_done[0] synchronized completed DMA into pin_cur and pin_moe_out.
                        let cur_sl = unsafe { pin_slice::<f32>(&self.pin_cur, c_len * d) };
                        parallel_copy_f32(
                            pool,
                            cur_sl,
                            &mut scratch.span_cur[c_off * d..(c_off + c_len) * d],
                        );
                        // SAFETY: pin_moe_out holds c_len * d shexp f32s after ev_d2h_done[0].
                        let shexp_sl = unsafe { pin_slice::<f32>(&self.pin_moe_out, c_len * d) };
                        parallel_copy_f32(
                            pool,
                            shexp_sl,
                            &mut scratch.span_shexp[c_off * d..(c_off + c_len) * d],
                        );
                    }
                    {
                        let ids_len = c_len * k_used;
                        // SAFETY: ev_d2h_done[0] synchronized completed DMA into pin_ids and pin_weights.
                        let ids_sl = unsafe { pin_slice::<u32>(&self.pin_ids, ids_len) };
                        // SAFETY: ev_d2h_done[0] synchronized completed DMA into pin_weights.
                        let wts_sl = unsafe { pin_slice::<f32>(&self.pin_weights, ids_len) };
                        for t in 0..c_len {
                            let g_tok = c_off + t;
                            for k in 0..k_used {
                                let idx = t * k_used + k;
                                let eid = ids_sl[idx] as usize;
                                self.access_eids.push(eid);
                                self.exp_pairs[eid].push((g_tok, wts_sl[idx]));
                            }
                        }
                    }
                }
            }
            if let Some((p_off, p_len, p_slot)) = pending_post.take() {
                self.drain_pp_chunk_d2h(
                    p_off,
                    p_len,
                    p_slot,
                    half_chunk,
                    need_save_topk,
                    need_save_cand,
                    scratch,
                    &ev_d2h_done,
                )?;
            }
            for s in 0..2 {
                if h2d_in_flight[s] {
                    ev_inp_h2d[s].synchronize()?;
                    h2d_in_flight[s] = false;
                }
            }
            if pin_emb_busy {
                ev_pin_emb_done.synchronize()?;
                pin_emb_busy = false;
            }
            if lora_in_flight {
                ev_lora_done.synchronize()?;
                lora_in_flight = false;
            }
            if cassette_in_flight {
                ev_cassette_done.synchronize()?;
                cassette_in_flight = false;
            }
            self.stream.synchronize()?;

            let t_moe = Instant::now();
            self.sync_soa_repack_on_main_stream()?;
            let mut n_cpu = 0usize;
            let mut layer_vcache_hits = 0u64;
            let mut layer_vcache_misses = 0u64;
            for eid in 0..n_expert {
                if self.exp_pairs[eid].is_empty() {
                    continue;
                }
                let pair_cnt = self.exp_pairs[eid].len() as u64;
                if let Some(loc) = self.vcache.lookup(il, eid, &self.moe) {
                    self.gpu_hits.push((loc, eid));
                    layer_vcache_hits = layer_vcache_hits.saturating_add(pair_cnt);
                } else {
                    self.pcie_misses.push(eid);
                    layer_vcache_misses = layer_vcache_misses.saturating_add(pair_cnt);
                }
            }
            self.phase_telemetry.vcache_hits =
                self.phase_telemetry.vcache_hits.saturating_add(layer_vcache_hits);
            self.phase_telemetry.vcache_misses =
                self.phase_telemetry.vcache_misses.saturating_add(layer_vcache_misses);

            if self.prefill_pcie_frac > 0.0 && !self.pcie_misses.is_empty() {
                if self.opt_gpu_soa && self.d_pcie_r4_stage.is_some() {
                    let exp_pairs = &self.exp_pairs;
                    let moe = &self.moe;
                    self.pcie_misses.sort_by(|&a, &b| {
                        let ha = exp_pairs[a].len() >= 4;
                        let hb = exp_pairs[b].len() >= 4;
                        let ra = moe.lookup_r4_ready(il, a).is_some();
                        let rb = moe.lookup_r4_ready(il, b).is_some();
                        hb.cmp(&ha)
                            .then_with(|| rb.cmp(&ra))
                            .then_with(|| exp_pairs[b].len().cmp(&exp_pairs[a].len()))
                            .then_with(|| a.cmp(&b))
                    });
                } else {
                    let exp_pairs = &self.exp_pairs;
                    self.pcie_misses.sort_by(|&a, &b| {
                        exp_pairs[b].len().cmp(&exp_pairs[a].len()).then_with(|| a.cmp(&b))
                    });
                }
                let gpu_lens: Vec<usize> = self
                    .gpu_hits
                    .iter()
                    .map(|&(_, eid)| self.exp_pairs[eid].len())
                    .collect();
                let miss_lens: Vec<usize> = self
                    .pcie_misses
                    .iter()
                    .map(|&eid| self.exp_pairs[eid].len())
                    .collect();
                let take_pcie = choose_prefill_pcie_take(
                    self.prefill_pcie_frac,
                    &gpu_lens,
                    &miss_lens,
                    4,
                );
                for &eid in &self.pcie_misses[take_pcie..] {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
                self.pcie_misses.truncate(take_pcie);
            } else {
                for eid in self.pcie_misses.drain(..) {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
            }

            let total_gpu_toks: usize = self
                .gpu_hits
                .iter()
                .map(|&(_, eid)| self.exp_pairs[eid].len())
                .sum::<usize>()
                + self
                    .pcie_misses
                    .iter()
                    .map(|&eid| self.exp_pairs[eid].len())
                    .sum::<usize>();

            let clamp = self.cfg.swiglu_clamp_exp[il];
            let cpu_pair_lens: Vec<usize> =
                self.cpu_misses[..n_cpu].iter().map(|(_, p)| p.len()).collect();
            let cpu_waves = split_cpu_moe_waves(&cpu_pair_lens, CPU_MOE_WAVE_PAIR_CAP);
            let run_cpu_bg = !cpu_waves.is_empty() && total_gpu_toks > 0;
            let r4_before = self.moe.r4_stats_snapshot();
            if n_cpu > 0 && scratch.span_cpu_moe_out.len() < active_span_len * d {
                scratch.span_cpu_moe_out.resize(active_span_len * d, 0.0);
            }

            if total_gpu_toks > 0 {
                let t_cur_up = Instant::now();
                self.upload_span_cur_burst(active_span_len * d, scratch, &ev_pin_cur_done)?;
                let row_bytes = d * 4;
                for slab in &out_slabs {
                    // SAFETY: slab.dev_ptr covers slab.n_rows * row_bytes inside a live CudaBuffer idle during Phase 2.
                    unsafe {
                        self.stream.memset_d8_raw_async(
                            slab.dev_ptr,
                            0,
                            slab.n_rows * row_bytes,
                        )?;
                    }
                }
                self.phase_telemetry.gpu_trunk_us = self
                    .phase_telemetry
                    .gpu_trunk_us
                    .saturating_add(t_cur_up.elapsed().as_micros() as u64);
            }

            let t_cpu = Instant::now();
            if run_cpu_bg {
                let (w0, w1) = cpu_waves[0];
                // SAFETY: span_cur, cpu_misses[w0..w1], and span_cpu_moe_out stay live and unaliased until wait_cpu_jobs_bg below.
                unsafe {
                    self.moe.eval_cpu_jobs_bg(
                        il,
                        &scratch.span_cur[..active_span_len * d],
                        active_span_len,
                        &self.cpu_misses[w0..w1],
                        clamp,
                        &mut scratch.span_cpu_moe_out[..active_span_len * d],
                        self.pool,
                    );
                }
            }

            let expert_bytes = (self.moe.layers[il].gate_mat_bytes
                + self.moe.layers[il].up_mat_bytes
                + self.moe.layers[il].down_mat_bytes) as u64;
            let t_gpu_loop = Instant::now();
            let pcie_us_before = self.phase_telemetry.pcie_dma_us;
            self.phase_telemetry.vram_bytes_moved = self
                .phase_telemetry
                .vram_bytes_moved
                .saturating_add((self.gpu_hits.len() as u64).saturating_mul(expert_bytes));

            if total_gpu_toks > 0 {
                let src_base = self.inp_buf.as_device_ptr();
                let single_stride = align256(total_gpu_toks * 4);
                let use_single_pass = scratch
                    .pin_phase2_idxs
                    .as_ref()
                    .is_some_and(|b| b.bytes() >= single_stride * 3)
                    && self.engram_kv_proj.bytes() >= single_stride * 3;

                if use_single_pass {
                    let mut gpu_spans: Vec<(VramExpertLoc, usize, usize)> =
                        Vec::with_capacity(self.gpu_hits.len());
                    let mut pcie_spans: Vec<(usize, usize, usize)> =
                        Vec::with_capacity(self.pcie_misses.len());
                    {
                        let p2_pin = scratch
                            .pin_phase2_idxs
                            .as_mut()
                            .ok_or("pin_phase2_idxs missing")?;
                        let base_u8 = p2_pin.as_mut_ptr();
                        // SAFETY: pin_phase2_idxs holds >= single_stride * 3 bytes with 256B-aligned disjoint g/l/w slices.
                        let (g_idxs_sl, l_idxs_sl, wts_sl) = unsafe {
                            (
                                core::slice::from_raw_parts_mut(base_u8 as *mut i32, total_gpu_toks),
                                core::slice::from_raw_parts_mut(
                                    base_u8.add(single_stride) as *mut i32,
                                    total_gpu_toks,
                                ),
                                core::slice::from_raw_parts_mut(
                                    base_u8.add(single_stride * 2) as *mut f32,
                                    total_gpu_toks,
                                ),
                            )
                        };
                        let mut off = 0usize;
                        for &(loc, eid) in &self.gpu_hits {
                            let sp_off = off;
                            let mut s_hint = 0usize;
                            for &(t, w) in &self.exp_pairs[eid] {
                                while s_hint + 1 < out_slabs.len()
                                    && t >= out_slabs[s_hint].start_row + out_slabs[s_hint].n_rows
                                {
                                    s_hint += 1;
                                }
                                g_idxs_sl[off] = t as i32;
                                l_idxs_sl[off] = (t - out_slabs[s_hint].start_row) as i32;
                                wts_sl[off] = w;
                                off += 1;
                            }
                            gpu_spans.push((loc, eid, sp_off));
                        }
                        for &eid in &self.pcie_misses {
                            let sp_off = off;
                            let mut s_hint = 0usize;
                            for &(t, w) in &self.exp_pairs[eid] {
                                while s_hint + 1 < out_slabs.len()
                                    && t >= out_slabs[s_hint].start_row + out_slabs[s_hint].n_rows
                                {
                                    s_hint += 1;
                                }
                                g_idxs_sl[off] = t as i32;
                                l_idxs_sl[off] = (t - out_slabs[s_hint].start_row) as i32;
                                wts_sl[off] = w;
                                off += 1;
                            }
                            pcie_spans.push((eid, sp_off, off - sp_off));
                        }
                        // SAFETY: single_stride * 3 <= pin_phase2_idxs.bytes() and <= engram_kv_proj.bytes().
                        let all_bytes = unsafe {
                            core::slice::from_raw_parts(p2_pin.as_ptr(), single_stride * 3)
                        };
                        self.engram_kv_proj
                            .upload_at_async(0, all_bytes, &self.stream)?;
                        self.phase_telemetry.pcie_bytes_moved = self
                            .phase_telemetry
                            .pcie_bytes_moved
                            .saturating_add((single_stride * 3) as u64);
                    }
                    let dev_base = self.engram_kv_proj.as_device_ptr();
                    self.run_phase2_gpu_moe_list(
                        il,
                        src_base,
                        &out_slabs,
                        dev_base,
                        dev_base + single_stride as u64,
                        dev_base + (single_stride * 2) as u64,
                        &gpu_spans,
                        &pcie_spans,
                        clamp,
                    )?;
                } else {
                    enum BatchItem {
                        Gpu(VramExpertLoc, usize),
                        Pcie(usize),
                    }
                    let mut batches: Vec<Vec<BatchItem>> = Vec::new();
                    let mut cur_batch: Vec<BatchItem> = Vec::new();
                    let mut cur_pairs = 0usize;
                    for &(loc, eid) in &self.gpu_hits {
                        let plen = self.exp_pairs[eid].len();
                        if !cur_batch.is_empty() && cur_pairs + plen > idx_cap {
                            batches.push(core::mem::take(&mut cur_batch));
                            cur_pairs = 0;
                        }
                        cur_batch.push(BatchItem::Gpu(loc, eid));
                        cur_pairs += plen;
                    }
                    for &eid in &self.pcie_misses {
                        let plen = self.exp_pairs[eid].len();
                        if !cur_batch.is_empty() && cur_pairs + plen > idx_cap {
                            batches.push(core::mem::take(&mut cur_batch));
                            cur_pairs = 0;
                        }
                        cur_batch.push(BatchItem::Pcie(eid));
                        cur_pairs += plen;
                    }
                    if !cur_batch.is_empty() {
                        batches.push(cur_batch);
                    }

                    for (bi, batch) in batches.iter().enumerate() {
                        if bi > 0 {
                            self.stream.synchronize()?;
                        }
                        let mut off = 0usize;
                        let mut gpu_spans: Vec<(VramExpertLoc, usize, usize)> = Vec::new();
                        let mut pcie_spans: Vec<(usize, usize, usize)> = Vec::new();
                        let total_b_pairs: usize = batch
                            .iter()
                            .map(|it| match *it {
                                BatchItem::Gpu(_, eid) | BatchItem::Pcie(eid) => {
                                    self.exp_pairs[eid].len()
                                }
                            })
                            .sum();
                        {
                            // SAFETY: pin_row_idxs, pin_ids, pin_row_weights hold >= idx_cap entries >= total_b_pairs.
                            let g_idxs_sl = unsafe {
                                core::slice::from_raw_parts_mut(
                                    self.pin_row_idxs.as_mut_ptr() as *mut i32,
                                    total_b_pairs,
                                )
                            };
                            // SAFETY: pin_ids holds max_chunk * k_used u32s >= total_b_pairs and is disjoint from pin_row_idxs.
                            let l_idxs_sl = unsafe {
                                core::slice::from_raw_parts_mut(
                                    self.pin_ids.as_mut_ptr() as *mut i32,
                                    total_b_pairs,
                                )
                            };
                            // SAFETY: pin_row_weights holds idx_cap f32s >= total_b_pairs and is disjoint.
                            let wts_sl = unsafe {
                                core::slice::from_raw_parts_mut(
                                    self.pin_row_weights.as_mut_ptr() as *mut f32,
                                    total_b_pairs,
                                )
                            };
                            for item in batch {
                                let eid = match *item {
                                    BatchItem::Gpu(_, e) | BatchItem::Pcie(e) => e,
                                };
                                let sp_off = off;
                                let mut s_hint = 0usize;
                                for &(t, w) in &self.exp_pairs[eid] {
                                    while s_hint + 1 < out_slabs.len()
                                        && t >= out_slabs[s_hint].start_row
                                            + out_slabs[s_hint].n_rows
                                    {
                                        s_hint += 1;
                                    }
                                    g_idxs_sl[off] = t as i32;
                                    l_idxs_sl[off] = (t - out_slabs[s_hint].start_row) as i32;
                                    wts_sl[off] = w;
                                    off += 1;
                                }
                                match *item {
                                    BatchItem::Gpu(loc, e) => gpu_spans.push((loc, e, sp_off)),
                                    BatchItem::Pcie(e) => pcie_spans.push((e, sp_off, off - sp_off)),
                                }
                            }
                            self.dev_row_idxs.upload_at_async(0, g_idxs_sl, &self.stream)?;
                            self.dev_topk_ids.upload_at_async(0, l_idxs_sl, &self.stream)?;
                            self.dev_row_weights.upload_at_async(0, wts_sl, &self.stream)?;
                            self.phase_telemetry.pcie_bytes_moved = self
                                .phase_telemetry
                                .pcie_bytes_moved
                                .saturating_add((total_b_pairs * 12) as u64);
                        }
                        self.run_phase2_gpu_moe_list(
                            il,
                            src_base,
                            &out_slabs,
                            self.dev_row_idxs.as_device_ptr(),
                            self.dev_topk_ids.as_device_ptr(),
                            self.dev_row_weights.as_device_ptr(),
                            &gpu_spans,
                            &pcie_spans,
                            clamp,
                        )?;
                    }
                }
            }
            let pcie_delta = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_sub(pcie_us_before);
            let gpu_us = (t_gpu_loop.elapsed().as_micros() as u64).saturating_sub(pcie_delta);
            self.phase_telemetry.gpu_trunk_us =
                self.phase_telemetry.gpu_trunk_us.saturating_add(gpu_us);

            if n_cpu > 0 {
                let cpu_us = if run_cpu_bg {
                    self.moe.wait_cpu_jobs_bg(self.pool);
                    if cpu_waves.len() > 1 {
                        if scratch.span_cpu_wave_tmp.len() < active_span_len * d {
                            scratch.span_cpu_wave_tmp.resize(active_span_len * d, 0.0);
                        }
                        for &(w0, w1) in &cpu_waves[1..] {
                            self.moe.eval_cpu_jobs(
                                il,
                                &scratch.span_cur[..active_span_len * d],
                                active_span_len,
                                &self.cpu_misses[w0..w1],
                                clamp,
                                &mut scratch.span_cpu_wave_tmp[..active_span_len * d],
                                self.pool,
                            );
                            parallel_add_assign_f32(
                                self.pool,
                                &mut scratch.span_cpu_moe_out[..active_span_len * d],
                                &scratch.span_cpu_wave_tmp[..active_span_len * d],
                            );
                        }
                    }
                    t_cpu.elapsed().as_micros() as u64
                } else {
                    let t_fg = Instant::now();
                    let (w0, w1) = cpu_waves[0];
                    self.moe.eval_cpu_jobs(
                        il,
                        &scratch.span_cur[..active_span_len * d],
                        active_span_len,
                        &self.cpu_misses[w0..w1],
                        clamp,
                        &mut scratch.span_cpu_moe_out[..active_span_len * d],
                        self.pool,
                    );
                    if cpu_waves.len() > 1 {
                        if scratch.span_cpu_wave_tmp.len() < active_span_len * d {
                            scratch.span_cpu_wave_tmp.resize(active_span_len * d, 0.0);
                        }
                        for &(w0, w1) in &cpu_waves[1..] {
                            self.moe.eval_cpu_jobs(
                                il,
                                &scratch.span_cur[..active_span_len * d],
                                active_span_len,
                                &self.cpu_misses[w0..w1],
                                clamp,
                                &mut scratch.span_cpu_wave_tmp[..active_span_len * d],
                                self.pool,
                            );
                            parallel_add_assign_f32(
                                self.pool,
                                &mut scratch.span_cpu_moe_out[..active_span_len * d],
                                &scratch.span_cpu_wave_tmp[..active_span_len * d],
                            );
                        }
                    }
                    t_fg.elapsed().as_micros() as u64
                };
                if self.profile_phases {
                    self.stats.cpu_moe_us += cpu_us;
                }
                self.phase_telemetry.cpu_moe_us =
                    self.phase_telemetry.cpu_moe_us.saturating_add(cpu_us);
                self.record_cpu_moe_tier_telemetry(il, n_cpu, cpu_us, r4_before);
            }

            let t_ffn = Instant::now();
            if total_gpu_toks > 0 {
                let row_bytes = d * 4;
                let has_s1 = scratch.pin_moe_out_s1.is_some();
                let s1_bytes = scratch
                    .pin_moe_out_s1
                    .as_ref()
                    .map_or(self.pin_moe_out.bytes(), |b| b.bytes());
                let pin_rows_cap = (self.pin_moe_out.bytes().min(s1_bytes) / row_bytes).max(1);
                let n_stripes = active_span_len.div_ceil(pin_rows_cap);

                ev_moe_done.record(&self.stream)?;
                self.stream_d2h.wait_event(&ev_moe_done)?;

                let buf0_ptr = self.pin_moe_out.as_mut_ptr() as *mut f32;
                let buf1_ptr = scratch
                    .pin_moe_out_s1
                    .as_mut()
                    .map_or(buf0_ptr, |b| b.as_mut_ptr() as *mut f32);

                let first_take = active_span_len.min(pin_rows_cap);
                self.enqueue_ffn_stripe_d2h(&out_slabs, 0, first_take, buf0_ptr, &ev_ffn_d2h[0])?;

                for si in 0..n_stripes {
                    let r0 = si * pin_rows_cap;
                    let take = (active_span_len - r0).min(pin_rows_cap);
                    let slot = if has_s1 { si & 1 } else { 0 };
                    if has_s1 && si + 1 < n_stripes {
                        let next_r0 = (si + 1) * pin_rows_cap;
                        let next_take = (active_span_len - next_r0).min(pin_rows_cap);
                        let next_slot = slot ^ 1;
                        let next_ptr = if next_slot == 0 { buf0_ptr } else { buf1_ptr };
                        self.enqueue_ffn_stripe_d2h(
                            &out_slabs,
                            next_r0,
                            next_take,
                            next_ptr,
                            &ev_ffn_d2h[next_slot],
                        )?;
                    }
                    ev_ffn_d2h[slot].synchronize()?;
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add((take * row_bytes) as u64);
                    let cur_ptr = if slot == 0 { buf0_ptr } else { buf1_ptr } as *const f32;
                    // SAFETY: ev_ffn_d2h[slot] completed DMA of take * d f32s into slot pinned buffer.
                    let gpu_sl = unsafe { core::slice::from_raw_parts(cur_ptr, take * d) };
                    let cpu_sl = if n_cpu > 0 {
                        Some(&scratch.span_cpu_moe_out[r0 * d..(r0 + take) * d])
                    } else {
                        None
                    };
                    cpu_combine_and_hc_post_inplace(
                        &scratch.span_shexp[r0 * d..(r0 + take) * d],
                        Some(gpu_sl),
                        cpu_sl,
                        &mut scratch.span_inp[r0 * hc * d..(r0 + take) * hc * d],
                        &scratch.span_ffn_post[r0 * hc..(r0 + take) * hc],
                        &scratch.span_ffn_comb[r0 * hc * hc..(r0 + take) * hc * hc],
                        take,
                        hc,
                        d,
                        Some(self.pool),
                    );
                    if let Some(ref lb) = self.layers[il].ortho_proj_host {
                        let mode = self.ortho_proj_mode;
                        for tok_off in 0..take {
                            let global_r = r0 + tok_off;
                            let ps = if span_proj_scales.len() == active_span_len {
                                span_proj_scales[global_r]
                            } else {
                                self.default_proj_scale
                            };
                            if ps != 0.0 {
                                apply_ortho_proj_layer_f32(
                                    &mut scratch.span_inp
                                        [global_r * hc * d..(global_r + 1) * hc * d],
                                    d,
                                    lb,
                                    ps,
                                    mode,
                                )?;
                            }
                        }
                    }
                    if !has_s1 && si + 1 < n_stripes {
                        let next_r0 = (si + 1) * pin_rows_cap;
                        let next_take = (active_span_len - next_r0).min(pin_rows_cap);
                        self.enqueue_ffn_stripe_d2h(
                            &out_slabs,
                            next_r0,
                            next_take,
                            buf0_ptr,
                            &ev_ffn_d2h[0],
                        )?;
                    }
                }
            } else {
                let cpu_sl = if n_cpu > 0 {
                    Some(&scratch.span_cpu_moe_out[..active_span_len * d])
                } else {
                    None
                };
                cpu_combine_and_hc_post_inplace(
                    &scratch.span_shexp[..active_span_len * d],
                    None,
                    cpu_sl,
                    &mut scratch.span_inp[..active_span_len * hc * d],
                    &scratch.span_ffn_post[..active_span_len * hc],
                    &scratch.span_ffn_comb[..active_span_len * hc * hc],
                    active_span_len,
                    hc,
                    d,
                    Some(self.pool),
                );
                if let Some(ref lb) = self.layers[il].ortho_proj_host {
                    let mode = self.ortho_proj_mode;
                    for r in 0..active_span_len {
                        let ps = if span_proj_scales.len() == active_span_len {
                            span_proj_scales[r]
                        } else {
                            self.default_proj_scale
                        };
                        if ps != 0.0 {
                            apply_ortho_proj_layer_f32(
                                &mut scratch.span_inp[r * hc * d..(r + 1) * hc * d],
                                d,
                                lb,
                                ps,
                                mode,
                            )?;
                        }
                    }
                }
            }
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_ffn.elapsed().as_micros() as u64);

            if let Some(ref mut counts) = self.profile_counts {
                let base = il * n_expert;
                for &eid in &self.access_eids {
                    if eid < n_expert {
                        counts[base + eid] = counts[base + eid].saturating_add(1);
                    }
                }
            }
            if do_prefill_hot_promote {
                let base = il * n_expert;
                for &eid in &self.access_eids {
                    if eid < n_expert {
                        self.prefill_prompt_counts[base + eid] =
                            self.prefill_prompt_counts[base + eid].saturating_add(1);
                    }
                }
            }
            self.vcache.touch_scan(il, &self.access_eids);
            if self.profile_phases {
                self.stats.moe_us += t_moe.elapsed().as_micros() as u64;
            }
        }
        Ok(())
        })();
        self.active_prefill_raw_valid_start = 0;
        self.active_prefill_skip_l20_comp = false;
        layer_loop_res?;
        if dspark_active && active_span_len > 0 {
            self.dspark_captured_tokens = span_cap_n;
        }

        if do_prefill_hot_promote
            && !should_protect_warm_decode_from_prefill_scan(
                self.vcache.decode_steps(),
                self.runtime_cfg.vcache_warmup_steps,
            )
        {
            self.run_prefill_hot_promote(span_len)?;
        }

        self.kv_slot_mut(kv_slot_idx).seq_len += span_len;
        self.stats.tokens += span_len;
        self.stats.steps += 1;
        if self.profile_counts.is_some() && (self.stats.steps % 256 == 0) {
            let _ = self.flush_expert_profile();
        }
        self.phase_telemetry.steps = self.phase_telemetry.steps.saturating_add(1);
        self.phase_telemetry.prefill_tokens = self
            .phase_telemetry
            .prefill_tokens
            .saturating_add(span_len as u64);

        if !return_logits {
            self.last_logits_rows = 0;
            self.stream.synchronize()?;
            self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
            self.pace_dax_thermal_after_step();
            return Ok(None);
        }

        let t_head = Instant::now();
        if active_span_len == 0 {
            return Err("forward_single_span_layer_major: return_logits requested on shed span".to_string());
        }
        let last_inp = &scratch.span_inp[(active_span_len - 1) * hc * d..active_span_len * hc * d];
        let last_pre = &scratch.span_pre_prev[(active_span_len - 1) * hc..active_span_len * hc];
        self.upload_f32_to_inp_via_pin_emb(0, last_inp, false, &ev_pin_emb_done, &mut pin_emb_busy)?;
        if let Some(ref mut pm) = scratch.pin_meta_h2d {
            // SAFETY: pin_meta_h2d[0] holds >= hc f32s and prior layer streams synchronized.
            let dst_pre = unsafe { pin_mut_slice::<f32>(&mut pm[0], hc) };
            dst_pre.copy_from_slice(last_pre);
            self.pre_prev.upload_at_async(0, dst_pre, &self.stream)?;
        } else {
            self.pre_prev.upload_at_async(0, last_pre, &self.stream)?;
        }
        self.run_or_capture_head(dg_target, 1, false, false)?;
        let mut no_pending = None;
        let (out_val, pcie_bytes) =
            self.finish_head_readout(1, readout, &mut no_pending, false)?;
        let head_us = t_head.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += head_us;
        }
        self.phase_telemetry.gpu_trunk_us =
            self.phase_telemetry.gpu_trunk_us.saturating_add(head_us);
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(self.output_head_vram_bytes);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add(pcie_bytes as u64);
        self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
        self.pace_dax_thermal_after_step();
        Ok(Some(out_val))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_span_layer_major_readout(
        &mut self,
        kv_slot_idx: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
        readout: Dsv41HeadReadout<'_>,
    ) -> Result<Option<Dsv41HeadOutput>, String> {
        if tokens.is_empty() {
            return Err("forward_span_layer_major_readout: empty token slice".to_string());
        }
        let span_cap = self.effective_layer_major_span_tokens();
        let spans = plan_layer_major_prefill_spans(tokens.len(), self.max_chunk, span_cap);
        let all_lora_scales = if self.lora_pair_count > 0
            && self.pending_row_lora_scales.len() == tokens.len()
        {
            core::mem::take(&mut self.pending_row_lora_scales)
        } else {
            Vec::new()
        };
        let all_proj_scales = if self.ortho_proj_active_layers > 0
            && self.pending_row_proj_scales.len() == tokens.len()
        {
            core::mem::take(&mut self.pending_row_proj_scales)
        } else {
            Vec::new()
        };
        let all_cassette_betas = if self.cassette_active_layers > 0
            && self.pending_row_cassette_betas.len() == tokens.len()
        {
            core::mem::take(&mut self.pending_row_cassette_betas)
        } else {
            Vec::new()
        };
        let max_lm_span = spans
            .iter()
            .filter(|sp| sp.len > self.max_chunk)
            .map(|sp| sp.len)
            .max()
            .unwrap_or(0);
        let mut scratch_opt = if max_lm_span > 0 {
            Some(self.alloc_layer_major_scratch(max_lm_span))
        } else {
            None
        };
        let prev_prompt_end = self.active_prompt_end_pos;
        if return_logits {
            self.active_prompt_end_pos = Some(start_pos + tokens.len());
        }
        let res = (|| -> Result<Option<Dsv41HeadOutput>, String> {
            let mut out = None;
            for (si, sp) in spans.iter().enumerate() {
                let is_last = si + 1 == spans.len();
                let want_lg = return_logits && is_last;
                let sp_toks = &tokens[sp.offset..sp.offset + sp.len];
                let sp_pos = start_pos + sp.offset;
                if all_lora_scales.len() == tokens.len() {
                    self.pending_row_lora_scales.clear();
                    self.pending_row_lora_scales
                        .extend_from_slice(&all_lora_scales[sp.offset..sp.offset + sp.len]);
                }
                if all_proj_scales.len() == tokens.len() {
                    self.pending_row_proj_scales.clear();
                    self.pending_row_proj_scales
                        .extend_from_slice(&all_proj_scales[sp.offset..sp.offset + sp.len]);
                }
                if all_cassette_betas.len() == tokens.len() {
                    self.pending_row_cassette_betas.clear();
                    self.pending_row_cassette_betas
                        .extend_from_slice(&all_cassette_betas[sp.offset..sp.offset + sp.len]);
                }
                out = if sp.len <= self.max_chunk {
                    self.forward_chunk_impl_slot_readout(
                        kv_slot_idx,
                        sp_toks,
                        history,
                        sp_pos,
                        want_lg,
                        false,
                        false,
                        readout,
                    )?
                } else {
                    let scratch = scratch_opt
                        .as_mut()
                        .ok_or("layer-major scratch missing")?;
                    self.forward_single_span_layer_major(
                        kv_slot_idx,
                        sp_toks,
                        history,
                        sp_pos,
                        want_lg,
                        readout,
                        scratch,
                    )?
                };
            }
            Ok(out)
        })();
        self.active_prompt_end_pos = prev_prompt_end;
        if scratch_opt.is_some() {
            let _ = self.stream.synchronize();
            let _ = self.stream_pcie.synchronize();
            let _ = self.stream_d2h.synchronize();
        }
        drop(scratch_opt);
        res
    }

    pub fn forward_span_layer_major(
        &mut self,
        tokens: &[i32],
        full_history: &[i32],
        start_pos: usize,
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        match self.forward_span_layer_major_readout(
            0,
            tokens,
            full_history,
            start_pos,
            return_logits,
            Dsv41HeadReadout::Full,
        )? {
            Some(Dsv41HeadOutput::Full(v)) => Ok(Some(v)),
            Some(Dsv41HeadOutput::Compact(_)) => Err("unexpected compact head output".to_string()),
            None => Ok(None),
        }
    }

    pub fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>, String> {
        let mut history = Vec::with_capacity(self.kv.seq_len + tokens.len());
        history.resize(self.kv.seq_len, 0);
        history.extend_from_slice(tokens);
        self.forward_with_history(tokens, &history)
    }

    pub fn forward_with_history(&mut self, tokens: &[i32], full_history: &[i32]) -> Result<Vec<f32>, String> {
        assert_eq!(full_history.len(), self.kv.seq_len + tokens.len());
        if self.runtime_cfg.layer_major_prefill && tokens.len() > self.max_chunk {
            let pos0 = self.kv.seq_len;
            return self
                .forward_span_layer_major(tokens, full_history, pos0, true)?
                .ok_or_else(|| "empty token slice".to_string());
        }
        let prev_prompt_end = self.active_prompt_end_pos;
        self.active_prompt_end_pos = Some(self.kv.seq_len + tokens.len());
        let res = (|| -> Result<Vec<f32>, String> {
            let mut off = 0usize;
            let mut out_logits = None;
            while off < tokens.len() {
                let take = (tokens.len() - off).min(self.max_chunk);
                let is_last = off + take == tokens.len();
                let pos0 = self.kv.seq_len;
                out_logits = self.forward_chunk(
                    &tokens[off..off + take],
                    full_history,
                    pos0,
                    is_last,
                )?;
                off += take;
            }
            out_logits.ok_or_else(|| "empty token slice".to_string())
        })();
        self.active_prompt_end_pos = prev_prompt_end;
        res
    }
}
