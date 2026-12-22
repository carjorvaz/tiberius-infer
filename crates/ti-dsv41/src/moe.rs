use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::{Dsv41Config, Dsv41RuntimeConfig, DEFAULT_PMEM0_WEIGHT};
use crate::cpu_iq::repack_r4::{
    layer_has_iq1_m, madvise_willneed, r4_block_bytes_ext, r4_supported, R4BgPrewarmHandle,
    R4CacheConfig, R4CacheSnapshot, R4ExpertCache, R4ExpertPtrs, RawLayerDesc,
};
use crate::cpu_iq::{
    fmadd_scaled_f32, matmul_r4_m1_slice_ext_cfg, matmul_r4_packed_ptr_ext_cfg,
    matmul_rows_m1_slice_cfg, matmul_rows_mt_ptr_cfg, matmul_rows_packed_ptr_cfg,
    matmul_rows_packed_tile_ptr_cfg, resolve_vpgather, scale_copy_f32, swiglu_clamp_inplace,
    Dsv41CpuPool, PoolRef, MAX_PACKED_M,
};
use crate::quants::{quantize_row_q8_k, BlockQ8K, QK_K};

#[derive(Clone, Copy)]
struct SubBatch {
    eid: usize,
    m: usize,
    toks_off: usize,
    mid_off: usize,
}

#[repr(align(64))]
struct Align64AtomicU8(AtomicU8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage1Schedule {
    Unfused,
    Direct256,
    Sub128,
    Sub64,
}

#[inline]
pub const fn choose_stage1_schedule(
    ff: usize,
    n_sub_batches: usize,
    max_sb_m: usize,
    nt: usize,
    n_workers: usize,
) -> Stage1Schedule {
    if ff == 0 || ff % QK_K != 0 {
        return Stage1Schedule::Unfused;
    }
    if n_workers <= 1 || max_sb_m > 8 || n_sub_batches == 0 {
        return Stage1Schedule::Direct256;
    }
    let nb_ff = ff / QK_K;
    let total_blks = n_sub_batches.saturating_mul(nb_ff);
    if total_blks >= 2 * n_workers && total_blks % n_workers == 0 {
        return Stage1Schedule::Direct256;
    }
    if nt > 8 && total_blks >= 3 * n_workers {
        return Stage1Schedule::Direct256;
    }
    if nt >= 2 && nt <= 8 && total_blks >= 6 * n_workers {
        return Stage1Schedule::Direct256;
    }
    if total_blks.saturating_mul(2) >= 2 * n_workers
        && total_blks.saturating_mul(2) % n_workers == 0
    {
        return Stage1Schedule::Sub128;
    }
    Stage1Schedule::Sub64
}

struct FusedStage1SubCtx<'a> {
    lr: &'a LayerMoERef,
    use_r4: bool,
    use_vpgather: bool,
    r4_ptrs: &'a [R4ExpertPtrs],
    r4_gate_blk_cmp: usize,
    r4_gate_blk_nl: usize,
    r4_up_blk_cmp: usize,
    r4_up_blk_nl: usize,
    rb_gate: usize,
    rb_up: usize,
    ff: usize,
    nb_x: usize,
    nb_ff: usize,
    clamp: f32,
    stage1_order: &'a [usize],
    sub_batches: &'a [SubBatch],
    flat_pairs: &'a [(usize, f32)],
    q8_x_ptr: usize,
    q8_x_packed_ptr: usize,
    gate_ptr: usize,
    q8_mid_ptr: usize,
    done_cnt: &'a [Align64AtomicU8],
}

macro_rules! impl_run_stage1_sub_mt {
    ($fn_name:ident, $chunk_gu:expr) => {
        fn $fn_name(sctx: &FusedStage1SubCtx<'_>, total_gu_blks: usize, exec_pool: ExecPool<'_>) {
            const CHUNK_GU: usize = $chunk_gu;
            const SUB_PER_BLK: usize = QK_K / CHUNK_GU;
            debug_assert_eq!(QK_K % CHUNK_GU, 0);
            exec_pool.parallel_for(total_gu_blks * SUB_PER_BLK, sctx, |c, item| {
                let blk_global = item / SUB_PER_BLK;
                let sub = item % SUB_PER_BLK;
                let ord = blk_global / c.nb_ff;
                let sb_idx = c.stage1_order[ord];
                let blk = blk_global % c.nb_ff;
                let sb = &c.sub_batches[sb_idx];
                let m = sb.m;
                let r0 = blk * QK_K + sub * CHUNK_GU;
                let r1 = r0 + CHUNK_GU;
                let mut g_uninit = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
                let mut u_uninit = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
                let g_ptr = g_uninit.as_mut_ptr() as *mut f32;
                let u_ptr = u_uninit.as_mut_ptr() as *mut f32;
                let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                // SAFETY: each (sb_idx, blk, sub) owns disjoint gate_buf sub-ranges, writes all m * CHUNK_GU floats before read, and cache-line-isolated atomic counter guards block quantization.
                unsafe {
                    if m == 1 {
                        let tok = c.flat_pairs[sb.toks_off].0;
                        let y0 = core::slice::from_raw_parts(
                            (c.q8_x_ptr as *const BlockQ8K).add(tok * c.nb_x),
                            c.nb_x,
                        );
                        let g_sl = core::slice::from_raw_parts_mut(g_ptr, CHUNK_GU);
                        let u_sl = core::slice::from_raw_parts_mut(u_ptr, CHUNK_GU);
                        if rp.is_valid() {
                            let rp_nl = rp.iq1m_nolut;
                            #[cfg(target_arch = "x86_64")]
                            {
                                let r4_up_blk = if rp_nl { c.r4_up_blk_nl } else { c.r4_up_blk_cmp };
                                let up_p = rp.up_ptr.add((r0 / 4) * c.nb_x * r4_up_blk) as *const i8;
                                let n_pf = (c.nb_x * r4_up_blk).min(256);
                                let mut off = 0usize;
                                while off < n_pf {
                                    core::arch::x86_64::_mm_prefetch(up_p.add(off), core::arch::x86_64::_MM_HINT_T1);
                                    off += 64;
                                }
                            }
                            matmul_r4_m1_slice_ext_cfg(c.lr.gate_ty, rp.gate_ptr, c.nb_x, r0, r1, y0, g_sl, rp_nl, c.use_vpgather);
                            matmul_r4_m1_slice_ext_cfg(c.lr.up_ty, rp.up_ptr, c.nb_x, r0, r1, y0, u_sl, rp_nl, c.use_vpgather);
                        } else {
                            let g_mat = core::slice::from_raw_parts(c.lr.gate_ptr.add(sb.eid * c.lr.gate_mat_bytes), c.lr.gate_mat_bytes);
                            let u_mat = core::slice::from_raw_parts(c.lr.up_ptr.add(sb.eid * c.lr.up_mat_bytes), c.lr.up_mat_bytes);
                            matmul_rows_m1_slice_cfg(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, y0, g_sl, c.use_vpgather);
                            matmul_rows_m1_slice_cfg(c.lr.up_ty, u_mat, c.rb_up, r0, r1, y0, u_sl, c.use_vpgather);
                        }
                        swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                        let dst = (c.gate_ptr as *mut f32).add(sb.mid_off * c.ff + r0);
                        core::ptr::copy_nonoverlapping(g_sl.as_ptr(), dst, CHUNK_GU);
                        if c.done_cnt[blk_global].0.fetch_add(1, Ordering::AcqRel) == (SUB_PER_BLK as u8 - 1) {
                            let blk_sl = core::slice::from_raw_parts(
                                (c.gate_ptr as *const f32).add(sb.mid_off * c.ff + blk * QK_K),
                                QK_K,
                            );
                            let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_ff + blk);
                            quantize_row_q8_k(blk_sl, core::slice::from_mut(q_dst));
                        }
                    } else {
                        let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                        if rp.is_valid() {
                            let rp_nl = rp.iq1m_nolut;
                            let r4_gate_blk = if rp_nl { c.r4_gate_blk_nl } else { c.r4_gate_blk_cmp };
                            let r4_up_blk = if rp_nl { c.r4_up_blk_nl } else { c.r4_up_blk_cmp };
                            let rg0 = r0 / 4;
                            #[cfg(target_arch = "x86_64")]
                            {
                                let up_p = rp.up_ptr.add(rg0 * c.nb_x * r4_up_blk) as *const i8;
                                let n_pf = (c.nb_x * r4_up_blk).min(256);
                                let mut off = 0usize;
                                while off < n_pf {
                                    core::arch::x86_64::_mm_prefetch(up_p.add(off), core::arch::x86_64::_MM_HINT_T1);
                                    off += 64;
                                }
                            }
                            matmul_r4_packed_ptr_ext_cfg(c.lr.gate_ty, rp.gate_ptr.add(rg0 * c.nb_x * r4_gate_blk), c.nb_x, 0, CHUNK_GU, packed, m, g_ptr, CHUNK_GU, rp_nl, c.use_vpgather);
                            matmul_r4_packed_ptr_ext_cfg(c.lr.up_ty, rp.up_ptr.add(rg0 * c.nb_x * r4_up_blk), c.nb_x, 0, CHUNK_GU, packed, m, u_ptr, CHUNK_GU, rp_nl, c.use_vpgather);
                        } else {
                            let g_mat = core::slice::from_raw_parts(c.lr.gate_ptr.add(sb.eid * c.lr.gate_mat_bytes), c.lr.gate_mat_bytes);
                            let u_mat = core::slice::from_raw_parts(c.lr.up_ptr.add(sb.eid * c.lr.up_mat_bytes), c.lr.up_mat_bytes);
                            matmul_rows_packed_tile_ptr_cfg(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, packed, c.nb_x, m, g_ptr, CHUNK_GU, c.use_vpgather);
                            matmul_rows_packed_tile_ptr_cfg(c.lr.up_ty, u_mat, c.rb_up, r0, r1, packed, c.nb_x, m, u_ptr, CHUNK_GU, c.use_vpgather);
                        }
                        let g_sl = core::slice::from_raw_parts_mut(g_ptr, m * CHUNK_GU);
                        let u_sl = core::slice::from_raw_parts(u_ptr, m * CHUNK_GU);
                        swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                        for local_t in 0..m {
                            let dst = (c.gate_ptr as *mut f32).add((sb.mid_off + local_t) * c.ff + r0);
                            core::ptr::copy_nonoverlapping(g_sl.as_ptr().add(local_t * CHUNK_GU), dst, CHUNK_GU);
                        }
                        if c.done_cnt[blk_global].0.fetch_add(1, Ordering::AcqRel) == (SUB_PER_BLK as u8 - 1) {
                            let dst_blk = (c.q8_mid_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_ff + blk * m);
                            let mut q_one = [BlockQ8K::default(); 1];
                            for local_t in 0..m {
                                let blk_sl = core::slice::from_raw_parts(
                                    (c.gate_ptr as *const f32).add((sb.mid_off + local_t) * c.ff + blk * QK_K),
                                    QK_K,
                                );
                                quantize_row_q8_k(blk_sl, &mut q_one);
                                *dst_blk.add(local_t) = q_one[0];
                            }
                        }
                    }
                }
            });
        }
    };
}

impl_run_stage1_sub_mt!(run_stage1_sub128_mt, 128);
impl_run_stage1_sub_mt!(run_stage1_sub64_mt, 64);

struct FusedGuSubQ8Ctx<'a> {
    lr: &'a LayerMoERef,
    use_r4: bool,
    use_vpgather: bool,
    r4_ptrs: &'a [R4ExpertPtrs],
    #[cfg(target_arch = "x86_64")]
    r4_up_blk_cmp: usize,
    #[cfg(target_arch = "x86_64")]
    r4_up_blk_nl: usize,
    rb_gate: usize,
    rb_up: usize,
    ff: usize,
    nb_x: usize,
    nb_ff: usize,
    clamp: f32,
    stage1_order: [usize; 16],
    exp_list: [(usize, f32); 16],
    q8_x: &'a [BlockQ8K],
    gate_ptr: usize,
    q8_mid_ptr: usize,
    done_cnt: &'a [Align64AtomicU8],
}

fn run_stage1_sub_m1<const CHUNK_GU: usize>(
    ctx: &FusedGuSubQ8Ctx<'_>,
    total_blks: usize,
    exec_pool: ExecPool<'_>,
) {
    let sub_per_blk = QK_K / CHUNK_GU;
    debug_assert_eq!(QK_K % CHUNK_GU, 0);
    // SAFETY: each sub-block writes a disjoint gate_buf slice; the last finishing worker quantizes its unique q8_mid slot.
    exec_pool.parallel_for(total_blks * sub_per_blk, ctx, |c, item| unsafe {
        let sub_per_blk = QK_K / CHUNK_GU;
        let blk_global = item / sub_per_blk;
        let sub = item % sub_per_blk;
        let ord = blk_global / c.nb_ff;
        let j = c.stage1_order[ord];
        let blk = blk_global % c.nb_ff;
        let r0 = blk * QK_K + sub * CHUNK_GU;
        let r1 = r0 + CHUNK_GU;
        let mut g_tmp = [0.0f32; CHUNK_GU];
        let mut u_tmp = [0.0f32; CHUNK_GU];
        let rp = if c.use_r4 { c.r4_ptrs[j] } else { R4ExpertPtrs::default() };
        if rp.is_valid() {
            let rp_nl = rp.iq1m_nolut;
            #[cfg(target_arch = "x86_64")]
            {
                let r4_up_blk = if rp_nl { c.r4_up_blk_nl } else { c.r4_up_blk_cmp };
                let up_p = rp.up_ptr.add((r0 / 4) * c.nb_x * r4_up_blk) as *const i8;
                let n_pf = (c.nb_x * r4_up_blk).min(256);
                let mut off = 0usize;
                while off < n_pf {
                    core::arch::x86_64::_mm_prefetch(up_p.add(off), core::arch::x86_64::_MM_HINT_T1);
                    off += 64;
                }
            }
            matmul_r4_m1_slice_ext_cfg(
                c.lr.gate_ty,
                rp.gate_ptr,
                c.nb_x,
                r0,
                r1,
                c.q8_x,
                &mut g_tmp,
                rp_nl,
                c.use_vpgather,
            );
            matmul_r4_m1_slice_ext_cfg(
                c.lr.up_ty,
                rp.up_ptr,
                c.nb_x,
                r0,
                r1,
                c.q8_x,
                &mut u_tmp,
                rp_nl,
                c.use_vpgather,
            );
        } else {
            let eid = c.exp_list[j].0;
            let g_mat = core::slice::from_raw_parts(
                c.lr.gate_ptr.add(eid * c.lr.gate_mat_bytes),
                c.lr.gate_mat_bytes,
            );
            let u_mat = core::slice::from_raw_parts(
                c.lr.up_ptr.add(eid * c.lr.up_mat_bytes),
                c.lr.up_mat_bytes,
            );
            matmul_rows_m1_slice_cfg(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, c.q8_x, &mut g_tmp, c.use_vpgather);
            matmul_rows_m1_slice_cfg(c.lr.up_ty, u_mat, c.rb_up, r0, r1, c.q8_x, &mut u_tmp, c.use_vpgather);
        }
        swiglu_clamp_inplace(&mut g_tmp, &u_tmp, c.clamp);
        let dst = (c.gate_ptr as *mut f32).add(j * c.ff + r0);
        core::ptr::copy_nonoverlapping(g_tmp.as_ptr(), dst, CHUNK_GU);
        if c.done_cnt[blk_global].0.fetch_add(1, Ordering::AcqRel) == (sub_per_blk as u8 - 1) {
            let blk_sl = core::slice::from_raw_parts(
                (c.gate_ptr as *const f32).add(j * c.ff + blk * QK_K),
                QK_K,
            );
            let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(j * c.nb_ff + blk);
            quantize_row_q8_k(blk_sl, core::slice::from_mut(q_dst));
        }
    });
}

const MAX_TAPER_CHUNKS: usize = 128;
pub const MAX_DAX_DOWN_STRIPES: usize = 4;

#[inline]
pub const fn choose_dax_down_stripe_count(d: usize, n_workers: usize) -> usize {
    if d == 0 || n_workers <= 1 {
        return 1;
    }
    let max_by_dim = d / 128;
    if max_by_dim == 0 {
        return 1;
    }
    let want = if n_workers < MAX_DAX_DOWN_STRIPES {
        n_workers
    } else {
        MAX_DAX_DOWN_STRIPES
    };
    if want > max_by_dim {
        max_by_dim
    } else {
        want
    }
}

#[inline]
pub const fn dax_down_stripe_range(
    d: usize,
    n_stripes: usize,
    stripe_idx: usize,
) -> (usize, usize) {
    if d == 0 || n_stripes <= 1 {
        return (0, d);
    }
    let s = if stripe_idx >= n_stripes {
        n_stripes - 1
    } else {
        stripe_idx
    };
    let n_groups = d / 4;
    let q = n_groups / n_stripes;
    let rem = n_groups % n_stripes;
    let g0 = if s < rem {
        s * (q + 1)
    } else {
        rem * (q + 1) + (s - rem) * q
    };
    let g1 = if s + 1 <= rem {
        (s + 1) * (q + 1)
    } else {
        rem * (q + 1) + (s + 1 - rem) * q
    };
    let r0 = g0 * 4;
    let r1 = if s + 1 == n_stripes { d } else { g1 * 4 };
    (r0, r1)
}

#[derive(Clone, Copy)]
struct DownRowPlan {
    n_chunks: usize,
    tapered: bool,
    ends: [u32; MAX_TAPER_CHUNKS],
    q_rg: usize,
    rem_rg: usize,
    fixed_chunk: usize,
    d: usize,
}

impl DownRowPlan {
    #[inline]
    fn new(d: usize, n_workers: usize, max_chunk: usize) -> Self {
        if d % 4 == 0 && n_workers > 1 && max_chunk >= 4 {
            let ng = d / 4;
            let max_rg = max_chunk / 4;
            let min_chunks = (d + max_chunk - 1) / max_chunk;
            if max_rg >= 4 && min_chunks >= 2 * n_workers {
                let min_rg = (max_rg / 4).max(1);
                let tail_target = (ng / 4).max(n_workers * min_rg).min(ng);
                let head_rg = ng - tail_target;
                let mut ends = [0u32; MAX_TAPER_CHUNKS];
                let mut n_chunks = 0usize;
                let mut acc = 0usize;
                while acc + max_rg <= head_rg && n_chunks + 1 < MAX_TAPER_CHUNKS {
                    acc += max_rg;
                    ends[n_chunks] = (acc * 4) as u32;
                    n_chunks += 1;
                }
                let rem_start = ng - acc;
                let mut ok = true;
                let mut rem = rem_start;
                while rem > 0 {
                    if n_chunks + 1 == MAX_TAPER_CHUNKS {
                        if rem > max_rg {
                            ok = false;
                            break;
                        }
                        acc += rem;
                        ends[n_chunks] = (acc * 4) as u32;
                        n_chunks += 1;
                        break;
                    }
                    let want = min_rg + ((max_rg - min_rg) * rem) / rem_start;
                    let take = want.clamp(min_rg, max_rg).min(rem);
                    acc += take;
                    rem -= take;
                    ends[n_chunks] = (acc * 4) as u32;
                    n_chunks += 1;
                }
                if ok && n_chunks > 0 && acc == ng {
                    return Self {
                        n_chunks,
                        tapered: true,
                        ends,
                        q_rg: 0,
                        rem_rg: 0,
                        fixed_chunk: 0,
                        d,
                    };
                }
            }
            let aligned = ((min_chunks + n_workers - 1) / n_workers) * n_workers;
            if aligned > 0 && aligned <= ng {
                let q_rg = ng / aligned;
                let rem_rg = ng % aligned;
                let max_rows = (q_rg + usize::from(rem_rg > 0)) * 4;
                if max_rows <= max_chunk {
                    return Self {
                        n_chunks: aligned,
                        tapered: false,
                        ends: [0; MAX_TAPER_CHUNKS],
                        q_rg,
                        rem_rg,
                        fixed_chunk: 0,
                        d,
                    };
                }
            }
        }
        Self {
            n_chunks: (d + max_chunk - 1) / max_chunk,
            tapered: false,
            ends: [0; MAX_TAPER_CHUNKS],
            q_rg: 0,
            rem_rg: 0,
            fixed_chunk: max_chunk,
            d,
        }
    }

    #[inline]
    fn range(&self, ci: usize) -> (usize, usize) {
        if self.tapered {
            let r0 = if ci == 0 {
                0
            } else {
                self.ends[ci - 1] as usize
            };
            (r0, self.ends[ci] as usize)
        } else if self.fixed_chunk > 0 {
            let r0 = ci * self.fixed_chunk;
            (r0, (r0 + self.fixed_chunk).min(self.d))
        } else {
            let (rg0, rg1) = if ci < self.rem_rg {
                (ci * (self.q_rg + 1), (ci + 1) * (self.q_rg + 1))
            } else {
                let base = self.rem_rg * (self.q_rg + 1) + (ci - self.rem_rg) * self.q_rg;
                (base, base + self.q_rg)
            };
            (rg0 * 4, rg1 * 4)
        }
    }
}

#[derive(Clone, Copy)]
enum ExecPool<'a> {
    Fg(&'a Dsv41CpuPool),
    Bg(&'a PoolRef),
}

impl<'a> ExecPool<'a> {
    #[inline]
    fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        match self {
            ExecPool::Fg(p) => p.parallel_for(items, ctx, func),
            ExecPool::Bg(p) => p.parallel_for_workers(items, ctx, func),
        }
    }

    #[inline]
    fn n_workers(&self) -> usize {
        match self {
            ExecPool::Fg(p) => p.n_threads().max(1),
            ExecPool::Bg(p) => p.n_threads().saturating_sub(1).max(1),
        }
    }

    #[inline]
    fn has_bg_workers(&self) -> bool {
        match self {
            ExecPool::Fg(p) => p.n_threads() > 1,
            ExecPool::Bg(p) => p.n_threads() > 1,
        }
    }

    #[inline]
    fn wake_idle_workers(&self) {
        match self {
            ExecPool::Fg(p) => p.wake_idle_workers(),
            ExecPool::Bg(p) => p.wake_idle_workers(),
        }
    }
}

struct BgMoeArgs {
    moe_ptr: usize,
    il: usize,
    cur_ptr: usize,
    cur_len: usize,
    nt: usize,
    jobs_ptr: usize,
    jobs_len: usize,
    clamp: f32,
    out_ptr: usize,
    out_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertQuantSupport {
    pub ty: GgmlType,
    pub cpu_raw: bool,
    pub cpu_r4: bool,
    pub gpu_raw: bool,
    pub gpu_soa16: bool,
}

#[inline]
pub const fn expert_quant_support(ty: GgmlType) -> ExpertQuantSupport {
    let supported = matches!(
        ty,
        GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::Q3_K
            | GgmlType::MXFP4
    );
    ExpertQuantSupport {
        ty,
        cpu_raw: supported,
        cpu_r4: supported,
        gpu_raw: supported,
        gpu_soa16: supported,
    }
}

#[inline]
pub fn is_pmem0_path(path: &std::path::Path) -> bool {
    let s = path.to_string_lossy();
    s == "/optane" || (s.starts_with("/optane/") && !s.starts_with("/optane-pool/"))
}

pub struct LayerMoERef {
    pub gate_ptr: *const u8,
    pub gate_ty: GgmlType,
    pub gate_mat_bytes: usize,
    pub gate_fd: i32,
    pub gate_file_off: u64,
    pub up_ptr: *const u8,
    pub up_ty: GgmlType,
    pub up_mat_bytes: usize,
    pub up_fd: i32,
    pub up_file_off: u64,
    pub down_ptr: *const u8,
    pub down_ty: GgmlType,
    pub down_mat_bytes: usize,
    pub down_fd: i32,
    pub down_file_off: u64,
}

impl LayerMoERef {
    #[inline]
    fn as_raw_desc(&self) -> RawLayerDesc {
        RawLayerDesc {
            gate_ptr: self.gate_ptr,
            gate_ty: self.gate_ty,
            gate_mat_bytes: self.gate_mat_bytes,
            gate_fd: self.gate_fd,
            gate_file_off: self.gate_file_off,
            up_ptr: self.up_ptr,
            up_ty: self.up_ty,
            up_mat_bytes: self.up_mat_bytes,
            up_fd: self.up_fd,
            up_file_off: self.up_file_off,
            down_ptr: self.down_ptr,
            down_ty: self.down_ty,
            down_mat_bytes: self.down_mat_bytes,
            down_fd: self.down_fd,
            down_file_off: self.down_file_off,
        }
    }

    #[inline]
    pub(crate) fn supports_r4(&self) -> bool {
        r4_supported(self.gate_ty) && r4_supported(self.up_ty) && r4_supported(self.down_ty)
    }
}

// SAFETY: LayerMoERef holds immutable weight pointers whose backing GGUF mmap or OwnedCpuMoe buffers outlive use.
unsafe impl Send for LayerMoERef {}
// SAFETY: LayerMoERef pointers are strictly read-only and safe to share across CPU worker threads.
unsafe impl Sync for LayerMoERef {}

pub struct OwnedCpuMoe {
    pub moe: CpuMoeExperts,
    _gate: Box<[u8]>,
    _up: Box<[u8]>,
    _down: Box<[u8]>,
}

impl OwnedCpuMoe {
    #[allow(clippy::too_many_arguments)]
    pub fn new_synthetic_layer(
        d: usize,
        ff: usize,
        n_exp: usize,
        g_ty: GgmlType,
        g_buf: Vec<u8>,
        u_ty: GgmlType,
        u_buf: Vec<u8>,
        d_ty: GgmlType,
        d_buf: Vec<u8>,
        use_r4: bool,
    ) -> Result<Self, String> {
        if d == 0 || ff == 0 || n_exp == 0 || d % QK_K != 0 || ff % QK_K != 0 {
            return Err(format!(
                "invalid synthetic MoE dimensions d={d} ff={ff} n_exp={n_exp}"
            ));
        }
        let gate_rb = g_ty.nbytes(d).map_err(|e| e.to_string())?;
        let up_rb = u_ty.nbytes(d).map_err(|e| e.to_string())?;
        let down_rb = d_ty.nbytes(ff).map_err(|e| e.to_string())?;
        let gate_mat_bytes = ff.checked_mul(gate_rb).ok_or("gate_mat overflow")?;
        let up_mat_bytes = ff.checked_mul(up_rb).ok_or("up_mat overflow")?;
        let down_mat_bytes = d.checked_mul(down_rb).ok_or("down_mat overflow")?;
        let need_g = n_exp.checked_mul(gate_mat_bytes).ok_or("gate_buf overflow")?;
        let need_u = n_exp.checked_mul(up_mat_bytes).ok_or("up_buf overflow")?;
        let need_d = n_exp.checked_mul(down_mat_bytes).ok_or("down_buf overflow")?;
        if g_buf.len() < need_g || u_buf.len() < need_u || d_buf.len() < need_d {
            return Err(format!(
                "synthetic MoE buffer too small: g={}/{need_g} u={}/{need_u} d={}/{need_d}",
                g_buf.len(),
                u_buf.len(),
                d_buf.len()
            ));
        }
        let gate_box = g_buf.into_boxed_slice();
        let up_box = u_buf.into_boxed_slice();
        let down_box = d_buf.into_boxed_slice();
        let r4_cache = if use_r4 {
            Some(R4ExpertCache::with_limits(1, n_exp, d, ff, usize::MAX, 1, 8))
        } else {
            None
        };
        let moe = CpuMoeExperts {
            layers: vec![LayerMoERef {
                gate_ptr: gate_box.as_ptr(),
                gate_ty: g_ty,
                gate_mat_bytes,
                gate_fd: -1,
                gate_file_off: 0,
                up_ptr: up_box.as_ptr(),
                up_ty: u_ty,
                up_mat_bytes,
                up_fd: -1,
                up_file_off: 0,
                down_ptr: down_box.as_ptr(),
                down_ty: d_ty,
                down_mat_bytes,
                down_fd: -1,
                down_file_off: 0,
            }],
            tier0_pmem0_layers: vec![false],
            pmem0_weight: DEFAULT_PMEM0_WEIGHT,
            r4_mutations_paused: false,
            _backing_files: Vec::new(),
            n_embd: d,
            n_ff_exp: ff,
            top_k: 6,
            n_expert: n_exp,
            backing_is_dax: false,
            fused_cpu_m1: true,
            use_vpgather: resolve_vpgather(None),
            r4_cfg: R4CacheConfig::default(),
            use_r4,
            r4_cache,
            r4_bg_prewarm: None,
            r4_reqs: Vec::new(),
            r4_ptrs: Vec::new(),
            r4_async_candidates: Vec::new(),
            q8_x: vec![BlockQ8K::default(); d / QK_K],
            q8_x_packed: Vec::new(),
            q8_mid: vec![BlockQ8K::default(); 6 * (ff / QK_K)],
            gate_buf: vec![0.0; 6 * ff],
            up_buf: vec![0.0; 6 * ff],
            down_buf: vec![0.0; 6 * d],
            flat_pairs: Vec::new(),
            sub_batches: Vec::new(),
            slot_meta: Vec::new(),
            tok_counts: Vec::new(),
            tok_offsets: Vec::new(),
            tok_slots: Vec::new(),
            stage1_done: (0..256).map(|_| Align64AtomicU8(AtomicU8::new(0))).collect(),
            bg_args: Box::new(BgMoeArgs {
                moe_ptr: 0,
                il: 0,
                cur_ptr: 0,
                cur_len: 0,
                nt: 0,
                jobs_ptr: 0,
                jobs_len: 0,
                clamp: 0.0,
                out_ptr: 0,
                out_len: 0,
            }),
            bg_in_flight: false,
        };
        Ok(Self {
            moe,
            _gate: gate_box,
            _up: up_box,
            _down: down_box,
        })
    }
}

pub struct CpuMoeExperts {
    pub layers: Vec<LayerMoERef>,
    tier0_pmem0_layers: Vec<bool>,
    pmem0_weight: f32,
    r4_mutations_paused: bool,
    _backing_files: Vec<std::fs::File>,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub top_k: usize,
    n_expert: usize,
    backing_is_dax: bool,
    fused_cpu_m1: bool,
    use_vpgather: bool,
    r4_cfg: R4CacheConfig,
    use_r4: bool,
    r4_cache: Option<R4ExpertCache>,
    r4_bg_prewarm: Option<R4BgPrewarmHandle>,
    r4_reqs: Vec<(usize, usize)>,
    r4_ptrs: Vec<R4ExpertPtrs>,
    r4_async_candidates: Vec<usize>,
    q8_x: Vec<BlockQ8K>,
    q8_x_packed: Vec<BlockQ8K>,
    q8_mid: Vec<BlockQ8K>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
    flat_pairs: Vec<(usize, f32)>,
    sub_batches: Vec<SubBatch>,
    slot_meta: Vec<(usize, usize, usize)>,
    tok_counts: Vec<u32>,
    tok_offsets: Vec<u32>,
    tok_slots: Vec<(u32, f32)>,
    stage1_done: Vec<Align64AtomicU8>,
    bg_args: Box<BgMoeArgs>,
    bg_in_flight: bool,
}

impl CpuMoeExperts {
    pub fn from_gguf(m: &GgufModel, cfg: &Dsv41Config, max_batch: usize) -> io::Result<Self> {
        let rt_cfg = Dsv41RuntimeConfig::from_env_or_default();
        Self::from_gguf_with_config(m, cfg, max_batch, &rt_cfg)
    }

    pub fn from_gguf_with_config(
        m: &GgufModel,
        cfg: &Dsv41Config,
        max_batch: usize,
        rt_cfg: &Dsv41RuntimeConfig,
    ) -> io::Result<Self> {
        let mut layers = Vec::with_capacity(cfg.block_count);
        let mut tier0_pmem0_layers = Vec::with_capacity(cfg.block_count);
        let mut backing_files: Vec<std::fs::File> = Vec::new();
        let mut shard_fds: BTreeMap<usize, i32> = BTreeMap::new();
        let mut shard_is_pmem0: BTreeMap<usize, bool> = BTreeMap::new();
        let mut all_routed_dax = cfg.block_count > 0;
        for il in 0..cfg.block_count {
            let mut get_exp = |kind: &str| -> io::Result<(*const u8, GgmlType, usize, i32, u64, bool)> {
                let name = format!("blk.{il}.ffn_{kind}_exps.weight");
                let info = m.tensor_info(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("missing {name}"))
                })?;
                if !expert_quant_support(info.ggml_type).cpu_raw {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!(
                            "{name} uses unsupported routed quant {:?} (supported: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q3_K, MXFP4)",
                            info.ggml_type
                        ),
                    ));
                }
                let bytes = m.tensor_bytes(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("bad bytes {name}"))
                })?;
                if !m.tensor_is_dax(&name) {
                    all_routed_dax = false;
                }
                let (fd, file_off, is_p0) = if let Some((file, off, _)) = m.tensor_file_loc(&name) {
                    #[cfg(target_os = "linux")]
                    let (raw_fd, p0) = {
                        use std::os::fd::AsRawFd;
                        if let Some(&existing) = shard_fds.get(&info.shard_idx) {
                            let existing_p0 = shard_is_pmem0.get(&info.shard_idx).copied().unwrap_or(false);
                            (existing, existing_p0)
                        } else if let Ok(cloned) = file.try_clone() {
                            let fd_i = cloned.as_raw_fd();
                            let p0 = std::fs::read_link(format!("/proc/self/fd/{fd_i}"))
                                .map(|p| is_pmem0_path(&p))
                                .unwrap_or(false);
                            backing_files.push(cloned);
                            shard_fds.insert(info.shard_idx, fd_i);
                            shard_is_pmem0.insert(info.shard_idx, p0);
                            (fd_i, p0)
                        } else {
                            (-1, false)
                        }
                    };
                    #[cfg(not(target_os = "linux"))]
                    let (raw_fd, p0) = {
                        let _ = (file, &mut backing_files, &mut shard_fds, &mut shard_is_pmem0);
                        (-1i32, false)
                    };
                    (raw_fd, off, p0)
                } else {
                    (-1, 0, false)
                };
                let per_exp = bytes.len() / cfg.n_expert;
                Ok((bytes.as_ptr(), info.ggml_type, per_exp, fd, file_off, is_p0))
            };
            let (gate_ptr, gate_ty, gate_mat_bytes, gate_fd, gate_file_off, gate_p0) = get_exp("gate")?;
            let (up_ptr, up_ty, up_mat_bytes, up_fd, up_file_off, up_p0) = get_exp("up")?;
            let (down_ptr, down_ty, down_mat_bytes, down_fd, down_file_off, down_p0) = get_exp("down")?;
            tier0_pmem0_layers.push(gate_p0 || up_p0 || down_p0);
            layers.push(LayerMoERef {
                gate_ptr,
                gate_ty,
                gate_mat_bytes,
                gate_fd,
                gate_file_off,
                up_ptr,
                up_ty,
                up_mat_bytes,
                up_fd,
                up_file_off,
                down_ptr,
                down_ty,
                down_mat_bytes,
                down_fd,
                down_file_off,
            });
        }

        let r4_cfg = R4CacheConfig::from_runtime_config(rt_cfg);
        let r4_on = rt_cfg.cpu_r4;
        let r4_cache = if r4_on {
            let mut cache = R4ExpertCache::with_config(
                cfg.block_count,
                cfg.n_expert,
                cfg.n_embd,
                cfg.n_ff_exp,
                r4_cfg,
            );
            cache.set_backing_is_dax(all_routed_dax);
            if rt_cfg.r4_eager {
                let descs: Vec<RawLayerDesc> = layers.iter().map(LayerMoERef::as_raw_desc).collect();
                // SAFETY: layers point into live mmap slices for the duration of repack_all_eager.
                unsafe { cache.repack_all_eager(&descs) };
            }
            Some(cache)
        } else {
            None
        };

        let nb_x = cfg.n_embd / QK_K;
        let nb_ff = cfg.n_ff_exp / QK_K;
        let max_slots = max_batch * cfg.n_expert_used;
        Ok(Self {
            layers,
            tier0_pmem0_layers,
            pmem0_weight: rt_cfg.pmem0_weight,
            r4_mutations_paused: false,
            _backing_files: backing_files,
            n_embd: cfg.n_embd,
            n_ff_exp: cfg.n_ff_exp,
            top_k: cfg.n_expert_used,
            n_expert: cfg.n_expert,
            backing_is_dax: all_routed_dax,
            fused_cpu_m1: rt_cfg.fused_cpu_m1,
            use_vpgather: resolve_vpgather(rt_cfg.cpu_gather),
            r4_cfg,
            use_r4: r4_on,
            r4_cache,
            r4_bg_prewarm: None,
            r4_reqs: Vec::with_capacity(max_slots),
            r4_ptrs: Vec::with_capacity(max_slots),
            r4_async_candidates: Vec::with_capacity(4),
            q8_x: vec![BlockQ8K::default(); max_batch * nb_x],
            q8_x_packed: Vec::new(),
            q8_mid: vec![BlockQ8K::default(); max_slots * nb_ff],
            gate_buf: vec![0.0; max_slots * cfg.n_ff_exp],
            up_buf: vec![0.0; max_slots * cfg.n_ff_exp],
            down_buf: vec![0.0; max_slots * cfg.n_embd],
            flat_pairs: Vec::with_capacity(max_slots),
            sub_batches: Vec::with_capacity(max_slots),
            slot_meta: Vec::with_capacity(max_slots),
            tok_counts: Vec::with_capacity(max_batch),
            tok_offsets: Vec::with_capacity(max_batch + 1),
            tok_slots: Vec::with_capacity(max_slots),
            stage1_done: (0..256).map(|_| Align64AtomicU8(AtomicU8::new(0))).collect(),
            bg_args: Box::new(BgMoeArgs {
                moe_ptr: 0,
                il: 0,
                cur_ptr: 0,
                cur_len: 0,
                nt: 0,
                jobs_ptr: 0,
                jobs_len: 0,
                clamp: 0.0,
                out_ptr: 0,
                out_len: 0,
            }),
            bg_in_flight: false,
        })
    }

    pub fn set_use_r4(&mut self, enabled: bool) {
        self.use_r4 = enabled;
        if enabled && self.r4_cache.is_none() {
            let mut cache = R4ExpertCache::with_config(
                self.layers.len(),
                self.n_expert,
                self.n_embd,
                self.n_ff_exp,
                self.r4_cfg,
            );
            cache.set_backing_is_dax(self.backing_is_dax);
            self.r4_cache = Some(cache);
        }
    }

    pub fn set_r4_limits(&mut self, max_bytes: usize, min_hits: u32, max_repack_nt: usize) {
        self.set_r4_limits_mode(max_bytes, min_hits, max_repack_nt, false);
    }

    pub fn set_r4_limits_mode(
        &mut self,
        max_bytes: usize,
        min_hits: u32,
        max_repack_nt: usize,
        async_repack: bool,
    ) {
        let nolut = self.r4_iq1m_nolut_active();
        let max_exp = self.r4_iq1m_nolut_max_experts();
        self.set_r4_limits_mode_nolut_cap(
            max_bytes,
            min_hits,
            max_repack_nt,
            async_repack,
            nolut,
            max_exp,
        );
    }

    pub fn set_r4_limits_mode_ext(
        &mut self,
        max_bytes: usize,
        min_hits: u32,
        max_repack_nt: usize,
        async_repack: bool,
        iq1m_nolut: bool,
    ) {
        self.set_r4_limits_mode_nolut_cap(
            max_bytes,
            min_hits,
            max_repack_nt,
            async_repack,
            iq1m_nolut,
            0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_r4_limits_mode_nolut_cap(
        &mut self,
        max_bytes: usize,
        min_hits: u32,
        max_repack_nt: usize,
        async_repack: bool,
        iq1m_nolut: bool,
        iq1m_nolut_max_experts: usize,
    ) {
        self.stop_r4_prewarm();
        let prev_evict = self
            .r4_cache
            .as_ref()
            .map(|c| (c.evict_min_age_epochs(), c.evict_cooldown_epochs()));
        let prev_cold = self
            .r4_cache
            .as_ref()
            .map(|c| (c.cold_hit_window_epochs(), c.cold_step_hit_cap()));
        let prev_evict_pc = self
            .r4_cache
            .as_ref()
            .is_some_and(R4ExpertCache::evict_pagecache);
        let cfg = R4CacheConfig {
            max_bytes,
            min_hits: min_hits.max(1),
            max_repack_nt,
            async_repack,
            iq1m_nolut,
            iq1m_nolut_max_experts,
            stats_enabled: self.r4_cfg.stats_enabled,
            numa_node0: self.r4_cfg.numa_node0,
        };
        self.r4_cfg = cfg;
        let mut cache = R4ExpertCache::with_config(
            self.layers.len(),
            self.n_expert,
            self.n_embd,
            self.n_ff_exp,
            cfg,
        );
        cache.set_backing_is_dax(self.backing_is_dax);
        cache.set_evict_pagecache(prev_evict_pc);
        if let Some((min_age, cd)) = prev_evict {
            cache.set_evict_policy(min_age, cd);
        }
        if let Some((win, cap)) = prev_cold {
            cache.set_cold_tail_policy(win, cap);
        }
        self.r4_cache = Some(cache);
    }

    pub fn set_r4_evict_pagecache(&mut self, enabled: bool) {
        if let Some(ref mut cache) = self.r4_cache {
            cache.set_evict_pagecache(enabled);
        }
    }

    pub fn set_r4_optane_max_gb_s(&mut self, max_gb_s: f64) {
        if let Some(ref mut cache) = self.r4_cache {
            cache.set_optane_max_gb_s(max_gb_s);
        }
    }

    #[inline]
    pub fn lookup_r4_ready(&self, il: usize, eid: usize) -> Option<R4ExpertPtrs> {
        if il >= self.layers.len() || eid >= self.n_expert {
            return None;
        }
        let ptrs = self.r4_cache.as_ref()?.get_ready(il, eid)?;
        let lr = &self.layers[il];
        if ptrs.iq1m_nolut
            && (lr.gate_ty == GgmlType::IQ1_M
                || lr.up_ty == GgmlType::IQ1_M
                || lr.down_ty == GgmlType::IQ1_M)
        {
            return None;
        }
        Some(ptrs)
    }

    pub fn r4_arena_slabs(&self) -> Vec<(usize, usize)> {
        self.r4_cache
            .as_ref()
            .map_or_else(Vec::new, R4ExpertCache::arena_slabs_snapshot)
    }

    pub fn set_r4_evict_policy(&mut self, min_age_epochs: u64, cooldown_epochs: u64) {
        if let Some(ref mut cache) = self.r4_cache {
            cache.set_evict_policy(min_age_epochs, cooldown_epochs);
        }
    }

    pub fn set_r4_cold_tail_policy(&mut self, window_epochs: u64, step_hit_cap: u32) {
        if let Some(ref mut cache) = self.r4_cache {
            cache.set_cold_tail_policy(window_epochs, step_hit_cap);
        }
    }

    #[inline]
    pub fn backing_is_dax(&self) -> bool {
        self.backing_is_dax
    }

    pub fn set_backing_is_dax(&mut self, is_dax: bool) {
        self.backing_is_dax = is_dax;
        if let Some(ref mut cache) = self.r4_cache {
            cache.set_backing_is_dax(is_dax);
        }
    }

    pub fn shrink_r4_budget_bytes(&mut self, new_max_bytes: usize) -> bool {
        let shrunk = self
            .r4_cache
            .as_ref()
            .is_some_and(|c| c.shrink_budget_bytes(new_max_bytes));
        if self.r4_arena_bytes() >= new_max_bytes {
            self.stop_r4_prewarm();
        }
        shrunk
    }

    #[inline]
    pub fn r4_stats_snapshot(&self) -> R4CacheSnapshot {
        self.r4_cache
            .as_ref()
            .map_or_else(R4CacheSnapshot::default, R4ExpertCache::snapshot)
    }

    pub fn non_vram_r4_footprint_bytes(&self, per_layer_vram_slots: &[usize]) -> usize {
        let nolut_active = self.r4_iq1m_nolut_active();
        let nolut_cap = self.r4_iq1m_nolut_max_experts();
        let mut base_total = 0usize;
        let mut iq1m_cpu_experts = 0usize;
        let mut iq1m_extra_sum = 0usize;
        for (il, lr) in self.layers.iter().enumerate() {
            let vram_n = per_layer_vram_slots.get(il).copied().unwrap_or(0);
            let cpu_n = self.n_expert.saturating_sub(vram_n);
            let desc = lr.as_raw_desc();
            let compact_exp = self
                .r4_cache
                .as_ref()
                .and_then(|c| c.expert_r4_bytes_with_nolut(&desc, false))
                .unwrap_or(lr.gate_mat_bytes + lr.up_mat_bytes + lr.down_mat_bytes);
            base_total = base_total.saturating_add(cpu_n.saturating_mul(compact_exp));
            if nolut_active && layer_has_iq1_m(&desc) {
                if let Some(nolut_exp) = self
                    .r4_cache
                    .as_ref()
                    .and_then(|c| c.expert_r4_bytes_with_nolut(&desc, true))
                {
                    let delta = nolut_exp.saturating_sub(compact_exp);
                    iq1m_cpu_experts = iq1m_cpu_experts.saturating_add(cpu_n);
                    iq1m_extra_sum = iq1m_extra_sum.saturating_add(cpu_n.saturating_mul(delta));
                }
            }
        }
        if !nolut_active || iq1m_cpu_experts == 0 || iq1m_extra_sum == 0 {
            return base_total;
        }
        if nolut_cap == 0 || nolut_cap >= iq1m_cpu_experts {
            return base_total.saturating_add(iq1m_extra_sum);
        }
        let scaled_extra = ((iq1m_extra_sum as u128)
            .saturating_mul(nolut_cap as u128)
            / (iq1m_cpu_experts as u128)) as usize;
        base_total.saturating_add(scaled_extra)
    }

    #[inline]
    pub fn recycle_r4_expert(&self, il: usize, eid: usize) -> bool {
        self.r4_cache
            .as_ref()
            .is_some_and(|c| c.recycle_slot_if_ready(il, eid))
    }

    pub fn stop_r4_prewarm(&mut self) {
        if let Some(handle) = self.r4_bg_prewarm.take() {
            handle.stop();
        }
    }

    #[inline]
    pub fn is_layer_tier0_pmem0(&self, il: usize) -> bool {
        self.tier0_pmem0_layers.get(il).copied().unwrap_or(false)
    }

    #[inline]
    pub fn has_tier0_pmem0_layers(&self) -> bool {
        self.tier0_pmem0_layers.iter().any(|&v| v)
    }

    #[inline]
    pub fn tier0_pmem0_layer_count(&self) -> usize {
        self.tier0_pmem0_layers.iter().filter(|&&v| v).count()
    }

    pub fn set_layer_tier0_pmem0(&mut self, il: usize, is_pmem0: bool) {
        if let Some(slot) = self.tier0_pmem0_layers.get_mut(il) {
            *slot = is_pmem0;
        }
    }

    #[inline]
    pub fn set_r4_mutations_paused(&mut self, paused: bool) {
        self.r4_mutations_paused = paused;
    }

    #[inline]
    pub fn r4_mutations_paused(&self) -> bool {
        self.r4_mutations_paused
    }

    pub fn rank_r4_prewarm_experts(
        &self,
        profile: Option<&[u64]>,
        vram_resident_mask: &[bool],
    ) -> Vec<(usize, usize)> {
        self.rank_r4_prewarm_experts_ext(profile, vram_resident_mask, false)
    }

    pub fn rank_r4_prewarm_experts_ext(
        &self,
        profile: Option<&[u64]>,
        vram_resident_mask: &[bool],
        include_unprofiled_tail: bool,
    ) -> Vec<(usize, usize)> {
        self.rank_r4_prewarm_experts_weighted_ext(
            profile,
            vram_resident_mask,
            self.pmem0_weight as f64,
            include_unprofiled_tail,
        )
    }

    pub fn rank_r4_prewarm_experts_weighted(
        &self,
        profile: Option<&[u64]>,
        vram_resident_mask: &[bool],
        pmem0_weight: f64,
    ) -> Vec<(usize, usize)> {
        self.rank_r4_prewarm_experts_weighted_ext(profile, vram_resident_mask, pmem0_weight, false)
    }

    pub fn rank_r4_prewarm_experts_weighted_ext(
        &self,
        profile: Option<&[u64]>,
        vram_resident_mask: &[bool],
        pmem0_weight: f64,
        include_unprofiled_tail: bool,
    ) -> Vec<(usize, usize)> {
        let n_layers = self.layers.len();
        let mut supports_r4 = Vec::with_capacity(n_layers);
        let mut is_pmem0 = Vec::with_capacity(n_layers);
        let mut exp_bytes = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            supports_r4.push(self.layers[il].supports_r4());
            is_pmem0.push(self.is_layer_tier0_pmem0(il));
            let b = self.r4_expert_bytes(il).unwrap_or_else(|| {
                let lr = &self.layers[il];
                lr.gate_mat_bytes
                    .saturating_add(lr.up_mat_bytes)
                    .saturating_add(lr.down_mat_bytes)
            });
            exp_bytes.push(b);
        }
        rank_r4_prewarm_candidates_ext(
            n_layers,
            self.n_expert,
            &supports_r4,
            &is_pmem0,
            &exp_bytes,
            profile,
            vram_resident_mask,
            pmem0_weight,
            include_unprofiled_tail,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_r4_from_profile(
        &mut self,
        profile: &[u64],
        vram_resident_mask: &[bool],
        sync_budget_bytes: usize,
        sync_time_budget_ms: u64,
        bg_budget_bytes: usize,
        pool: &Dsv41CpuPool,
    ) -> (usize, usize) {
        self.prewarm_r4_tier0_and_profile(
            Some(profile),
            vram_resident_mask,
            sync_budget_bytes,
            sync_time_budget_ms,
            bg_budget_bytes,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_r4_tier0_and_profile(
        &mut self,
        profile: Option<&[u64]>,
        vram_resident_mask: &[bool],
        sync_budget_bytes: usize,
        sync_time_budget_ms: u64,
        bg_budget_bytes: usize,
        pool: &Dsv41CpuPool,
    ) -> (usize, usize) {
        self.prewarm_r4_tier0_and_profile_ext(
            profile,
            vram_resident_mask,
            sync_budget_bytes,
            sync_time_budget_ms,
            bg_budget_bytes,
            false,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_r4_tier0_and_profile_ext(
        &mut self,
        profile: Option<&[u64]>,
        vram_resident_mask: &[bool],
        sync_budget_bytes: usize,
        sync_time_budget_ms: u64,
        bg_budget_bytes: usize,
        include_unprofiled_tail: bool,
        pool: &Dsv41CpuPool,
    ) -> (usize, usize) {
        self.stop_r4_prewarm();
        let n_layers = self.layers.len();
        let n_exp = self.n_expert;
        if !self.use_r4 || vram_resident_mask.len() != n_layers * n_exp {
            return (0, 0);
        }
        if let Some(prof) = profile {
            if prof.len() != n_layers * n_exp {
                return (0, 0);
            }
        }
        let pairs =
            self.rank_r4_prewarm_experts_ext(profile, vram_resident_mask, include_unprofiled_tail);
        if pairs.is_empty() {
            return (0, 0);
        }
        let Some(ref cache) = self.r4_cache else {
            return (0, 0);
        };

        let descs: Vec<RawLayerDesc> = self.layers.iter().map(LayerMoERef::as_raw_desc).collect();

        let sync_cap = sync_budget_bytes.min(cache.budget_bytes());
        let bg_cap = bg_budget_bytes.min(cache.budget_bytes());
        let mut cursor = 0usize;
        let mut sync_repacked = 0usize;

        if sync_cap > 0 && sync_time_budget_ms > 0 {
            let prewarm_batch = if self.backing_is_dax { 16usize } else { 8usize };
            let skip_madvise = self.backing_is_dax;
            let prefetch_slice = |sl: &[(usize, usize)]| {
                if skip_madvise {
                    return;
                }
                for &(il, eid) in sl {
                    let lr = &descs[il];
                    // SAFETY: eid < n_expert and layer pointers span n_expert * mat_bytes in backing mmap.
                    unsafe {
                        madvise_willneed(lr.gate_ptr.add(eid * lr.gate_mat_bytes), lr.gate_mat_bytes);
                        madvise_willneed(lr.up_ptr.add(eid * lr.up_mat_bytes), lr.up_mat_bytes);
                        madvise_willneed(lr.down_ptr.add(eid * lr.down_mat_bytes), lr.down_mat_bytes);
                    }
                }
            };
            let t0 = Instant::now();
            let deadline = Duration::from_millis(sync_time_budget_ms);
            let first_end = prewarm_batch.min(pairs.len());
            prefetch_slice(&pairs[..first_end]);
            while cursor < pairs.len() && cache.arena_bytes() < sync_cap && t0.elapsed() < deadline {
                let end = (cursor + prewarm_batch).min(pairs.len());
                let next_end = (end + prewarm_batch).min(pairs.len());
                if end < next_end {
                    prefetch_slice(&pairs[end..next_end]);
                }
                let batch = cache.claim_prewarm_pairs(&pairs[cursor..end], &descs, sync_cap);
                let claimed_n = batch.claimed_len();
                let had_unready = pairs[cursor..end]
                    .iter()
                    .any(|&(il, eid)| !cache.is_ready(il, eid));
                cursor = end;
                if claimed_n == 0 {
                    if had_unready || cache.arena_bytes() >= sync_cap {
                        break;
                    }
                    continue;
                }
                pool.parallel_for(batch.total_items(), &batch, |b, idx| {
                    // SAFETY: each idx in 0..total_items targets a disjoint row-group range in ThpArena.
                    unsafe {
                        b.run_item(idx);
                    }
                });
                cache.publish_prewarm_batch(batch);
                sync_repacked += claimed_n;
            }
            if sync_repacked > 0 {
                cache.finalize_hugepages();
            }
        }

        let mut bg_queued = 0usize;
        if bg_cap > cache.arena_bytes() && pool.n_threads() > 1 {
            let max_bg_pairs = n_layers.saturating_mul(n_exp);
            let rem: Vec<(usize, usize)> = pairs
                .iter()
                .copied()
                .filter(|&(il, eid)| !cache.is_ready(il, eid))
                .take(max_bg_pairs)
                .collect();
            bg_queued = rem.len();
            if !rem.is_empty() {
                // SAFETY: self.stop_r4_prewarm() runs in Dsv41Runtime::drop and CpuMoeExperts::drop before mmap unmap.
                self.r4_bg_prewarm =
                    unsafe { cache.start_bg_prewarm_ext(descs, rem, bg_cap, self.backing_is_dax) };
                if self.r4_bg_prewarm.is_some() {
                    pool.wake_idle_workers();
                } else {
                    bg_queued = 0;
                }
            }
        }

        (sync_repacked, bg_queued)
    }

    #[inline]
    pub fn use_r4(&self) -> bool {
        self.use_r4
    }

    #[inline]
    pub fn r4_iq1m_nolut(&self) -> bool {
        self.r4_cache
            .as_ref()
            .map_or(false, R4ExpertCache::is_all_iq1m_nolut)
    }

    #[inline]
    pub fn r4_iq1m_nolut_active(&self) -> bool {
        self.r4_cache.as_ref().map_or(false, R4ExpertCache::iq1m_nolut)
    }

    #[inline]
    pub fn r4_iq1m_nolut_max_experts(&self) -> usize {
        self.r4_cache
            .as_ref()
            .map_or(0, R4ExpertCache::iq1m_nolut_max_experts)
    }

    #[inline]
    pub fn r4_iq1m_nolut_experts(&self) -> usize {
        self.r4_cache
            .as_ref()
            .map_or(0, R4ExpertCache::iq1m_nolut_experts)
    }

    #[inline]
    pub fn r4_repacked_experts(&self) -> usize {
        self.r4_cache.as_ref().map_or(0, R4ExpertCache::repacked_experts)
    }

    pub fn wait_r4_repack_idle(&self, timeout: Duration) -> bool {
        self.r4_cache
            .as_ref()
            .map_or(true, |c| c.wait_async_idle(timeout))
    }

    #[inline]
    pub fn r4_arena_bytes(&self) -> usize {
        self.r4_cache.as_ref().map_or(0, R4ExpertCache::arena_bytes)
    }

    #[inline]
    pub fn r4_committed_bytes(&self) -> usize {
        self.r4_cache
            .as_ref()
            .map_or(0, R4ExpertCache::arena_committed_bytes)
    }

    #[inline]
    pub fn r4_budget_bytes(&self) -> usize {
        self.r4_cache.as_ref().map_or(0, R4ExpertCache::budget_bytes)
    }

    #[inline]
    pub fn r4_hit_stats(&self) -> (usize, usize, usize) {
        self.r4_cache.as_ref().map_or((0, 0, 0), R4ExpertCache::hit_stats)
    }

    #[inline]
    pub fn r4_slot_hits(&self, il: usize, eid: usize) -> u32 {
        if il >= self.layers.len() || eid >= self.n_expert {
            return 0;
        }
        self.r4_cache.as_ref().map_or(0, |c| c.slot_hits(il, eid))
    }

    #[inline]
    pub fn r4_expert_bytes(&self, il: usize) -> Option<usize> {
        let lr = self.layers.get(il)?;
        let desc = lr.as_raw_desc();
        self.r4_cache.as_ref()?.expert_r4_bytes(&desc)
    }

    fn prepare_r4_for_reqs(&mut self, il: usize, nt: usize, exec_pool: ExecPool<'_>) -> bool {
        self.r4_async_candidates.clear();
        if !self.use_r4 || !self.layers[il].supports_r4() {
            return false;
        }
        let Some(ref cache) = self.r4_cache else {
            return false;
        };

        let allow_repack = !self.r4_mutations_paused && nt <= cache.max_repack_nt();
        if allow_repack {
            cache.advance_epoch();
        }
        if !allow_repack && cache.repacked_experts() == 0 {
            cache.record_stats(0, self.r4_reqs.len(), 0);
            return false;
        }

        let all_ready = self.r4_reqs.iter().all(|&(eid, _)| cache.is_ready(il, eid));
        if all_ready {
            self.r4_ptrs.clear();
            for &(eid, _) in &self.r4_reqs {
                self.r4_ptrs
                    .push(cache.get_ready(il, eid).unwrap_or_default());
            }
            cache.record_stats(self.r4_reqs.len(), 0, 0);
            return !self.r4_ptrs.is_empty();
        }

        let use_async = cache.is_async() && exec_pool.has_bg_workers();
        let desc = self.layers[il].as_raw_desc();

        if !use_async && allow_repack {
            let batch = cache.claim_batch_gated(il, &self.r4_reqs, nt, desc);
            if !batch.is_empty() {
                // SAFETY: batch items target disjoint output slabs owned by the claimed R4 batch.
                exec_pool.parallel_for(batch.total_items(), &batch, |b, idx| unsafe {
                    b.run_item(idx);
                });
                cache.publish_batch(batch);
            }
        }

        let need_bytes = cache.expert_r4_bytes(&desc).unwrap_or(usize::MAX);
        let in_evict_mode = cache.arena_bytes().saturating_add(need_bytes) > cache.budget_bytes()
            && !cache.has_free_slots();
        let max_stage = if nt == 1 || in_evict_mode { 1usize } else { 2usize };

        self.r4_ptrs.clear();
        let mut any_r4 = false;
        let mut hits_cnt = 0usize;
        let mut cold_cnt = 0usize;
        let mut budget_cnt = 0usize;
        let mut cold_bypass_cnt = 0usize;
        let min_hits = cache.min_hits();
        let evict_min_hits = cache.evict_min_hits();
        for &(eid, m_tok) in &self.r4_reqs {
            if let Some(ptrs) = cache.get_ready(il, eid) {
                self.r4_ptrs.push(ptrs);
                any_r4 = true;
                hits_cnt += 1;
            } else {
                self.r4_ptrs.push(R4ExpertPtrs::default());
                if use_async && allow_repack {
                    if cache.record_hit_and_check_async_eligible(il, eid, m_tok, need_bytes)
                        && self.r4_async_candidates.len() < max_stage
                        && !self.r4_async_candidates.contains(&eid)
                    {
                        self.r4_async_candidates.push(eid);
                    }
                }
                let slot_h = cache.slot_hits(il, eid);
                if allow_repack && slot_h >= min_hits {
                    if in_evict_mode {
                        budget_cnt += 1;
                        if slot_h < evict_min_hits {
                            cold_bypass_cnt += 1;
                        }
                    } else {
                        cold_cnt += 1;
                    }
                } else {
                    cold_cnt += 1;
                    if allow_repack {
                        cold_bypass_cnt += 1;
                    }
                }
            }
        }
        cache.record_stats(hits_cnt, cold_cnt, budget_cnt);
        cache.record_cold_bypass(cold_bypass_cnt);
        let raw_miss_cnt = cold_cnt.saturating_add(budget_cnt);
        if raw_miss_cnt > 0 && self.backing_is_dax {
            let raw_exp_bytes = (desc.gate_mat_bytes
                + desc.up_mat_bytes
                + desc.down_mat_bytes) as u64;
            cache.record_dax_raw_read_bytes((raw_miss_cnt as u64).saturating_mul(raw_exp_bytes));
        }
        any_r4
    }

    fn stage_async_r4_candidates(&mut self, il: usize, exec_pool: ExecPool<'_>) {
        if self.r4_async_candidates.is_empty() {
            return;
        }
        let Some(ref cache) = self.r4_cache else {
            self.r4_async_candidates.clear();
            return;
        };
        let desc = self.layers[il].as_raw_desc();
        let raw_exp_bytes = (desc.gate_mat_bytes + desc.up_mat_bytes + desc.down_mat_bytes) as u64;
        let mut enqueued = false;
        for &eid in &self.r4_async_candidates {
            if !cache.dax_allow_repack_admission(raw_exp_bytes) {
                continue;
            }
            if let Some(plan) = cache.prepare_async_stage(il, eid, desc) {
                // SAFETY: copy items target disjoint staging regions inside the async stage plan.
                exec_pool.parallel_for(plan.copy_items(), &plan, |p, idx| unsafe {
                    p.run_copy_item(idx);
                });
                cache.record_raw_repack_reads(1);
                cache.record_dax_raw_read_bytes(raw_exp_bytes);
                cache.evict_raw_expert_if_enabled(&desc, eid);
                plan.enqueue();
                enqueued = true;
            }
        }
        self.r4_async_candidates.clear();
        if enqueued {
            exec_pool.wake_idle_workers();
        }
    }

    pub fn eval_layer(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        nt: usize,
        topk_ids: &[u32],
        topk_weights: &[f32],
        clamp: f32,
        out_f32: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        let mut by_exp: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for t in 0..nt {
            for k in 0..self.top_k {
                let idx = t * self.top_k + k;
                by_exp
                    .entry(topk_ids[idx] as usize)
                    .or_default()
                    .push((t, topk_weights[idx]));
            }
        }
        let jobs: Vec<(usize, Vec<(usize, f32)>)> = by_exp.into_iter().collect();
        self.eval_cpu_jobs(il, cur_f32, nt, &jobs, clamp, out_f32, pool);
    }

    pub fn eval_cpu_jobs(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        nt: usize,
        cpu_jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out_f32: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        assert!(!self.bg_in_flight, "bg CPU MoE still in flight");
        assert!(il < self.layers.len());
        assert_eq!(cur_f32.len(), nt * self.n_embd);
        assert_eq!(out_f32.len(), nt * self.n_embd);
        self.eval_cpu_jobs_exec(
            il,
            cur_f32,
            nt,
            cpu_jobs,
            clamp,
            out_f32,
            ExecPool::Fg(pool),
        );
    }

    pub fn eval_cpu_jobs_m1_fused_fg(
        &mut self,
        il: usize,
        cur: &[f32],
        jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        assert!(!self.bg_in_flight, "bg CPU MoE still in flight");
        assert!(il < self.layers.len());
        assert_eq!(cur.len(), self.n_embd);
        assert_eq!(out.len(), self.n_embd);
        assert!(!jobs.is_empty() && jobs.len() <= 16);
        assert!(jobs
            .iter()
            .all(|(eid, p)| *eid < self.n_expert && p.len() == 1 && p[0].0 == 0));
        self.eval_cpu_jobs_m1_fused(il, cur, jobs, clamp, out, ExecPool::Fg(pool));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_cpu_jobs_bg_sync(
        &mut self,
        il: usize,
        cur: &[f32],
        nt: usize,
        jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        assert!(il < self.layers.len());
        assert_eq!(cur.len(), nt * self.n_embd);
        assert_eq!(out.len(), nt * self.n_embd);
        assert!(jobs.iter().all(|(eid, pairs)| {
            *eid < self.n_expert && pairs.iter().all(|&(t, _)| t < nt)
        }));
        // SAFETY: cur, jobs, and out remain borrowed and unaliased until wait_cpu_jobs_bg completes.
        unsafe {
            self.eval_cpu_jobs_bg(il, cur, nt, jobs, clamp, out, pool);
        }
        self.wait_cpu_jobs_bg(pool);
    }

    // SAFETY: caller must keep self, cur_f32, cpu_jobs, and out_f32 valid and unaliased until wait_cpu_jobs_bg completes.
    pub unsafe fn eval_cpu_jobs_bg(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        nt: usize,
        cpu_jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out_f32: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        assert!(!self.bg_in_flight, "overlapping bg CPU MoE");
        self.bg_in_flight = true;
        *self.bg_args = BgMoeArgs {
            moe_ptr: (self as *mut Self) as usize,
            il,
            cur_ptr: cur_f32.as_ptr() as usize,
            cur_len: cur_f32.len(),
            nt,
            jobs_ptr: cpu_jobs.as_ptr() as usize,
            jobs_len: cpu_jobs.len(),
            clamp,
            out_ptr: out_f32.as_mut_ptr() as usize,
            out_len: out_f32.len(),
        };
        fn bg_driver(pr: &PoolRef, arg_addr: usize) {
            // SAFETY: arg_addr points to self.bg_args whose pointers remain valid and unaliased until wait_cpu_jobs_bg.
            unsafe {
                let a = &*(arg_addr as *const BgMoeArgs);
                let moe = &mut *(a.moe_ptr as *mut CpuMoeExperts);
                let cur = core::slice::from_raw_parts(a.cur_ptr as *const f32, a.cur_len);
                let jobs = core::slice::from_raw_parts(
                    a.jobs_ptr as *const (usize, Vec<(usize, f32)>),
                    a.jobs_len,
                );
                let out = core::slice::from_raw_parts_mut(a.out_ptr as *mut f32, a.out_len);
                moe.eval_cpu_jobs_exec(a.il, cur, a.nt, jobs, a.clamp, out, ExecPool::Bg(pr));
            }
        }
        // SAFETY: caller guarantees self.bg_args and its referenced slices stay live and unaliased until wait_cpu_jobs_bg.
        unsafe {
            pool.spawn_bg(bg_driver, (&*self.bg_args as *const BgMoeArgs) as usize);
        }
    }

    pub fn wait_cpu_jobs_bg(&mut self, pool: &Dsv41CpuPool) {
        if self.bg_in_flight {
            pool.wait_bg();
            self.bg_in_flight = false;
        }
    }

    fn eval_cpu_jobs_exec(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        nt: usize,
        cpu_jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out_f32: &mut [f32],
        exec_pool: ExecPool<'_>,
    ) {
        let d = self.n_embd;
        let ff = self.n_ff_exp;
        debug_assert_eq!(cur_f32.len(), nt * d);
        debug_assert_eq!(out_f32.len(), nt * d);

        if cpu_jobs.is_empty() {
            out_f32.fill(0.0);
            return;
        }

        if nt == 1
            && self.fused_cpu_m1
            && cpu_jobs.len() <= 16
            && cpu_jobs.iter().all(|(_, p)| p.len() == 1 && p[0].0 == 0)
        {
            self.eval_cpu_jobs_m1_fused(il, cur_f32, cpu_jobs, clamp, out_f32, exec_pool);
            return;
        }

        let nb_x = d / QK_K;
        let nb_ff = ff / QK_K;
        if self.q8_x.len() < nt * nb_x {
            self.q8_x.resize(nt * nb_x, BlockQ8K::default());
        }
        if nt >= 8 {
            struct QuantCtx {
                cur_ptr: usize,
                q8_ptr: usize,
                d: usize,
                nb_x: usize,
            }
            let qctx = QuantCtx {
                cur_ptr: cur_f32.as_ptr() as usize,
                q8_ptr: self.q8_x.as_mut_ptr() as usize,
                d,
                nb_x,
            };
            // SAFETY: each index t < nt owns disjoint cur_f32 and q8_x slices.
            exec_pool.parallel_for(nt, &qctx, |c, t| unsafe {
                let x_sl = core::slice::from_raw_parts((c.cur_ptr as *const f32).add(t * c.d), c.d);
                let q_sl = core::slice::from_raw_parts_mut(
                    (c.q8_ptr as *mut BlockQ8K).add(t * c.nb_x),
                    c.nb_x,
                );
                quantize_row_q8_k(x_sl, q_sl);
            });
        } else {
            for t in 0..nt {
                quantize_row_q8_k(
                    &cur_f32[t * d..(t + 1) * d],
                    &mut self.q8_x[t * nb_x..(t + 1) * nb_x],
                );
            }
        }

        self.flat_pairs.clear();
        self.sub_batches.clear();
        self.slot_meta.clear();
        self.r4_reqs.clear();
        let mut has_mt = false;
        let mut max_sb_m = 0usize;
        let fuse_stage1 = ff % QK_K == 0;
        for (eid, pairs) in cpu_jobs {
            for ch in pairs.chunks(MAX_PACKED_M) {
                let off = self.flat_pairs.len();
                self.flat_pairs.extend_from_slice(ch);
                let m = ch.len();
                if m > 1 {
                    has_mt = true;
                }
                if m > max_sb_m {
                    max_sb_m = m;
                }
                self.sub_batches.push(SubBatch {
                    eid: *eid,
                    m,
                    toks_off: off,
                    mid_off: 0,
                });
            }
        }
        if self.sub_batches.is_empty() {
            out_f32.fill(0.0);
            return;
        }
        if self.sub_batches.len() > 1 && has_mt {
            self.sub_batches.sort_unstable_by(|a, b| b.m.cmp(&a.m).then_with(|| a.eid.cmp(&b.eid)));
        }
        let mut slot_toks = 0usize;
        for sb in &mut self.sub_batches {
            sb.mid_off = slot_toks;
            self.r4_reqs.push((sb.eid, sb.m));
            if !fuse_stage1 {
                for local_t in 0..sb.m {
                    self.slot_meta.push((slot_toks, sb.m, local_t));
                }
            }
            slot_toks += sb.m;
        }
        if slot_toks == 0 {
            out_f32.fill(0.0);
            return;
        }
        let use_fused_down_mt = nt <= 8 && max_sb_m <= 8;
        let n_workers = exec_pool.n_workers();
        let stage1_sched = choose_stage1_schedule(
            ff,
            self.sub_batches.len(),
            max_sb_m,
            nt,
            n_workers,
        );
        let need_gate_buf = matches!(
            stage1_sched,
            Stage1Schedule::Unfused | Stage1Schedule::Sub128 | Stage1Schedule::Sub64
        );
        if slot_toks * nb_ff > self.q8_mid.len() {
            self.q8_mid.resize(slot_toks * nb_ff, BlockQ8K::default());
        }
        if !use_fused_down_mt && slot_toks * d > self.down_buf.len() {
            self.down_buf.resize(slot_toks * d, 0.0);
        }
        if need_gate_buf && slot_toks * ff > self.gate_buf.len() {
            self.gate_buf.resize(slot_toks * ff, 0.0);
            if stage1_sched == Stage1Schedule::Unfused {
                self.up_buf.resize(slot_toks * ff, 0.0);
            }
        }
        if has_mt && slot_toks * nb_x > self.q8_x_packed.len() {
            self.q8_x_packed.resize(slot_toks * nb_x, BlockQ8K::default());
        }

        let use_r4_layer = self.prepare_r4_for_reqs(il, nt, exec_pool);

        if has_mt {
            if slot_toks >= 64 {
                struct PackXCtx<'a> {
                    sub_batches: &'a [SubBatch],
                    flat_pairs: &'a [(usize, f32)],
                    q8_x_ptr: usize,
                    q8_packed_ptr: usize,
                    nb_x: usize,
                }
                let pctx = PackXCtx {
                    sub_batches: &self.sub_batches,
                    flat_pairs: &self.flat_pairs,
                    q8_x_ptr: self.q8_x.as_ptr() as usize,
                    q8_packed_ptr: self.q8_x_packed.as_mut_ptr() as usize,
                    nb_x,
                };
                // SAFETY: each sub_batch owns a disjoint mid_off range in q8_x_packed.
                exec_pool.parallel_for(self.sub_batches.len(), &pctx, |c, sb_idx| unsafe {
                    let sb = &c.sub_batches[sb_idx];
                    if sb.m <= 1 {
                        return;
                    }
                    let src_base = c.q8_x_ptr as *const BlockQ8K;
                    let dst_base = (c.q8_packed_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_x);
                    for local_t in 0..sb.m {
                        let tok = c.flat_pairs[sb.toks_off + local_t].0;
                        let src_tok = src_base.add(tok * c.nb_x);
                        for i in 0..c.nb_x {
                            *dst_base.add(i * sb.m + local_t) = *src_tok.add(i);
                        }
                    }
                });
            } else {
                for sb in &self.sub_batches {
                    if sb.m <= 1 {
                        continue;
                    }
                    let dst_off = sb.mid_off * nb_x;
                    for local_t in 0..sb.m {
                        let tok = self.flat_pairs[sb.toks_off + local_t].0;
                        for i in 0..nb_x {
                            self.q8_x_packed[dst_off + i * sb.m + local_t] =
                                self.q8_x[tok * nb_x + i];
                        }
                    }
                }
            }
        }

        let use_vpgather = self.use_vpgather;
        let total_gu_blks_pre = self.sub_batches.len() * nb_ff;
        if matches!(stage1_sched, Stage1Schedule::Sub128 | Stage1Schedule::Sub64) {
            if self.stage1_done.len() < total_gu_blks_pre {
                self.stage1_done
                    .resize_with(total_gu_blks_pre, || Align64AtomicU8(AtomicU8::new(0)));
            }
            for slot in &self.stage1_done[..total_gu_blks_pre] {
                slot.0.store(0, Ordering::Relaxed);
            }
        }
        let lr = &self.layers[il];
        let rb_gate = lr.gate_ty.nbytes(d).expect("supported gate_ty row bytes");
        let rb_up = lr.up_ty.nbytes(d).expect("supported up_ty row bytes");
        let rb_down = lr.down_ty.nbytes(ff).expect("supported down_ty row bytes");

        if fuse_stage1 {
            let r4_gate_blk_cmp = r4_block_bytes_ext(lr.gate_ty, false).unwrap_or(0);
            let r4_gate_blk_nl = r4_block_bytes_ext(lr.gate_ty, true).unwrap_or(0);
            let r4_up_blk_cmp = r4_block_bytes_ext(lr.up_ty, false).unwrap_or(0);
            let r4_up_blk_nl = r4_block_bytes_ext(lr.up_ty, true).unwrap_or(0);
            let n_sb = self.sub_batches.len();
            let total_gu_blks = n_sb * nb_ff;
            let mut stack_ord = [0usize; 64];
            let mut heap_ord = if n_sb > 64 { vec![0usize; n_sb] } else { Vec::new() };
            let ord_mut: &mut [usize] = if n_sb <= 64 {
                &mut stack_ord[..n_sb]
            } else {
                &mut heap_ord[..n_sb]
            };
            for (i, slot) in ord_mut.iter_mut().enumerate() {
                *slot = i;
            }
            if use_r4_layer && n_sb > 1 {
                let r4_ptrs_ref = &self.r4_ptrs;
                let sbs_ref = &self.sub_batches;
                ord_mut.sort_unstable_by(|&a, &b| {
                    let a_r4 = r4_ptrs_ref[a].is_valid();
                    let b_r4 = r4_ptrs_ref[b].is_valid();
                    a_r4.cmp(&b_r4)
                        .then_with(|| sbs_ref[b].m.cmp(&sbs_ref[a].m))
                        .then_with(|| a.cmp(&b))
                });
            }
            let stage1_order: &[usize] = ord_mut;
            if matches!(stage1_sched, Stage1Schedule::Sub128 | Stage1Schedule::Sub64) {
                let sctx = FusedStage1SubCtx {
                    lr,
                    use_r4: use_r4_layer,
                    use_vpgather,
                    r4_ptrs: &self.r4_ptrs,
                    r4_gate_blk_cmp,
                    r4_gate_blk_nl,
                    r4_up_blk_cmp,
                    r4_up_blk_nl,
                    rb_gate,
                    rb_up,
                    ff,
                    nb_x,
                    nb_ff,
                    clamp,
                    stage1_order,
                    sub_batches: &self.sub_batches,
                    flat_pairs: &self.flat_pairs,
                    q8_x_ptr: self.q8_x.as_ptr() as usize,
                    q8_x_packed_ptr: self.q8_x_packed.as_ptr() as usize,
                    gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                    q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
                    done_cnt: &self.stage1_done[..total_gu_blks],
                };
                if stage1_sched == Stage1Schedule::Sub128 {
                    run_stage1_sub128_mt(&sctx, total_gu_blks, exec_pool);
                } else {
                    run_stage1_sub64_mt(&sctx, total_gu_blks, exec_pool);
                }
            } else {
                struct FusedStage1Ctx<'a> {
                    lr: &'a LayerMoERef,
                    use_r4: bool,
                    use_vpgather: bool,
                    r4_ptrs: &'a [R4ExpertPtrs],
                    r4_gate_blk_cmp: usize,
                    r4_gate_blk_nl: usize,
                    r4_up_blk_cmp: usize,
                    r4_up_blk_nl: usize,
                    rb_gate: usize,
                    rb_up: usize,
                    nb_x: usize,
                    nb_ff: usize,
                    clamp: f32,
                    stage1_order: &'a [usize],
                    sub_batches: &'a [SubBatch],
                    flat_pairs: &'a [(usize, f32)],
                    q8_x_ptr: usize,
                    q8_x_packed_ptr: usize,
                    q8_mid_ptr: usize,
                }
                let gu_ctx = FusedStage1Ctx {
                    lr,
                    use_r4: use_r4_layer,
                    use_vpgather,
                    r4_ptrs: &self.r4_ptrs,
                    r4_gate_blk_cmp,
                    r4_gate_blk_nl,
                    r4_up_blk_cmp,
                    r4_up_blk_nl,
                    rb_gate,
                    rb_up,
                    nb_x,
                    nb_ff,
                    clamp,
                    stage1_order,
                    sub_batches: &self.sub_batches,
                    flat_pairs: &self.flat_pairs,
                    q8_x_ptr: self.q8_x.as_ptr() as usize,
                    q8_x_packed_ptr: self.q8_x_packed.as_ptr() as usize,
                    q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
                };
                exec_pool.parallel_for(total_gu_blks, &gu_ctx, |c, item| {
                    let ord = item / c.nb_ff;
                    let sb_idx = c.stage1_order[ord];
                    let blk = item % c.nb_ff;
                    let sb = &c.sub_batches[sb_idx];
                    let m = sb.m;
                    let r0 = blk * QK_K;
                    let r1 = r0 + QK_K;
                    let mut g_uninit = core::mem::MaybeUninit::<[f32; MAX_PACKED_M * QK_K]>::uninit();
                    let mut u_uninit = core::mem::MaybeUninit::<[f32; MAX_PACKED_M * QK_K]>::uninit();
                    let g_ptr = g_uninit.as_mut_ptr() as *mut f32;
                    let u_ptr = u_uninit.as_mut_ptr() as *mut f32;
                    let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                    // SAFETY: each (sb_idx, blk) owns disjoint q8_mid blocks and writes all m * QK_K tile floats before read.
                    unsafe {
                        if m == 1 {
                            let tok = c.flat_pairs[sb.toks_off].0;
                            let y0 = core::slice::from_raw_parts(
                                (c.q8_x_ptr as *const BlockQ8K).add(tok * c.nb_x),
                                c.nb_x,
                            );
                            let g_sl = core::slice::from_raw_parts_mut(g_ptr, QK_K);
                            let u_sl = core::slice::from_raw_parts_mut(u_ptr, QK_K);
                            if rp.is_valid() {
                                let rp_nl = rp.iq1m_nolut;
                                #[cfg(target_arch = "x86_64")]
                                {
                                    let r4_up_blk = if rp_nl { c.r4_up_blk_nl } else { c.r4_up_blk_cmp };
                                    let up_p = rp.up_ptr.add((r0 / 4) * c.nb_x * r4_up_blk) as *const i8;
                                    let n_pf = (c.nb_x * r4_up_blk).min(256);
                                    let mut off = 0usize;
                                    while off < n_pf {
                                        core::arch::x86_64::_mm_prefetch(up_p.add(off), core::arch::x86_64::_MM_HINT_T1);
                                        off += 64;
                                    }
                                }
                                matmul_r4_m1_slice_ext_cfg(c.lr.gate_ty, rp.gate_ptr, c.nb_x, r0, r1, y0, g_sl, rp_nl, c.use_vpgather);
                                matmul_r4_m1_slice_ext_cfg(c.lr.up_ty, rp.up_ptr, c.nb_x, r0, r1, y0, u_sl, rp_nl, c.use_vpgather);
                            } else {
                                let g_mat = core::slice::from_raw_parts(c.lr.gate_ptr.add(sb.eid * c.lr.gate_mat_bytes), c.lr.gate_mat_bytes);
                                let u_mat = core::slice::from_raw_parts(c.lr.up_ptr.add(sb.eid * c.lr.up_mat_bytes), c.lr.up_mat_bytes);
                                matmul_rows_m1_slice_cfg(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, y0, g_sl, c.use_vpgather);
                                matmul_rows_m1_slice_cfg(c.lr.up_ty, u_mat, c.rb_up, r0, r1, y0, u_sl, c.use_vpgather);
                            }
                            swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                            let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_ff + blk);
                            quantize_row_q8_k(g_sl, core::slice::from_mut(q_dst));
                        } else {
                            let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                            if rp.is_valid() {
                                let rp_nl = rp.iq1m_nolut;
                                let r4_gate_blk = if rp_nl { c.r4_gate_blk_nl } else { c.r4_gate_blk_cmp };
                                let r4_up_blk = if rp_nl { c.r4_up_blk_nl } else { c.r4_up_blk_cmp };
                                let rg0 = r0 / 4;
                                #[cfg(target_arch = "x86_64")]
                                {
                                    let up_p = rp.up_ptr.add(rg0 * c.nb_x * r4_up_blk) as *const i8;
                                    let n_pf = (c.nb_x * r4_up_blk).min(256);
                                    let mut off = 0usize;
                                    while off < n_pf {
                                        core::arch::x86_64::_mm_prefetch(up_p.add(off), core::arch::x86_64::_MM_HINT_T1);
                                        off += 64;
                                    }
                                }
                                matmul_r4_packed_ptr_ext_cfg(c.lr.gate_ty, rp.gate_ptr.add(rg0 * c.nb_x * r4_gate_blk), c.nb_x, 0, QK_K, packed, m, g_ptr, QK_K, rp_nl, c.use_vpgather);
                                matmul_r4_packed_ptr_ext_cfg(c.lr.up_ty, rp.up_ptr.add(rg0 * c.nb_x * r4_up_blk), c.nb_x, 0, QK_K, packed, m, u_ptr, QK_K, rp_nl, c.use_vpgather);
                            } else {
                                let g_mat = core::slice::from_raw_parts(c.lr.gate_ptr.add(sb.eid * c.lr.gate_mat_bytes), c.lr.gate_mat_bytes);
                                let u_mat = core::slice::from_raw_parts(c.lr.up_ptr.add(sb.eid * c.lr.up_mat_bytes), c.lr.up_mat_bytes);
                                matmul_rows_packed_tile_ptr_cfg(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, packed, c.nb_x, m, g_ptr, QK_K, c.use_vpgather);
                                matmul_rows_packed_tile_ptr_cfg(c.lr.up_ty, u_mat, c.rb_up, r0, r1, packed, c.nb_x, m, u_ptr, QK_K, c.use_vpgather);
                            }
                            let g_sl = core::slice::from_raw_parts_mut(g_ptr, m * QK_K);
                            let u_sl = core::slice::from_raw_parts(u_ptr, m * QK_K);
                            swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                            let dst_blk = (c.q8_mid_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_ff + blk * m);
                            let mut q_one = [BlockQ8K::default(); 1];
                            for local_t in 0..m {
                                quantize_row_q8_k(&g_sl[local_t * QK_K..(local_t + 1) * QK_K], &mut q_one);
                                *dst_blk.add(local_t) = q_one[0];
                            }
                        }
                    }
                });
            }
        } else {
            let chunk_ff = if self.sub_batches.len() >= 16 { 128usize } else { 64usize };
            let ff_chunks_per_sb = (ff + chunk_ff - 1) / chunk_ff;
            let total_gu_items = self.sub_batches.len() * 2 * ff_chunks_per_sb;

            struct GateUpCtx<'a> {
                lr: &'a LayerMoERef,
                use_r4: bool,
                use_vpgather: bool,
                r4_ptrs: &'a [R4ExpertPtrs],
                rb_gate: usize,
                rb_up: usize,
                ff: usize,
                nb_x: usize,
                chunk_ff: usize,
                ff_chunks_per_sb: usize,
                sub_batches: &'a [SubBatch],
                flat_pairs: &'a [(usize, f32)],
                q8_x_ptr: usize,
                q8_x_packed_ptr: usize,
                gate_ptr: usize,
                up_ptr: usize,
            }
            let gu_ctx = GateUpCtx {
                lr,
                use_r4: use_r4_layer,
                use_vpgather,
                r4_ptrs: &self.r4_ptrs,
                rb_gate,
                rb_up,
                ff,
                nb_x,
                chunk_ff,
                ff_chunks_per_sb,
                sub_batches: &self.sub_batches,
                flat_pairs: &self.flat_pairs,
                q8_x_ptr: self.q8_x.as_ptr() as usize,
                q8_x_packed_ptr: self.q8_x_packed.as_ptr() as usize,
                gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                up_ptr: self.up_buf.as_mut_ptr() as usize,
            };
            exec_pool.parallel_for(total_gu_items, &gu_ctx, |c, item| {
                let sb_idx = item / (2 * c.ff_chunks_per_sb);
                let rem = item % (2 * c.ff_chunks_per_sb);
                let is_up = rem >= c.ff_chunks_per_sb;
                let ci = rem % c.ff_chunks_per_sb;
                let sb = &c.sub_batches[sb_idx];
                let r0 = ci * c.chunk_ff;
                let r1 = (r0 + c.chunk_ff).min(c.ff);
                // SAFETY: each (sb_idx, is_up, ci) owns disjoint output slices in gate_buf / up_buf.
                unsafe {
                    let out_base = if !is_up { c.gate_ptr } else { c.up_ptr };
                    let out_p = (out_base as *mut f32).add(sb.mid_off * c.ff);
                    let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                    if rp.is_valid() {
                        let rp_nl = rp.iq1m_nolut;
                        let (ty, r4_p) = if !is_up {
                            (c.lr.gate_ty, rp.gate_ptr)
                        } else {
                            (c.lr.up_ty, rp.up_ptr)
                        };
                        if sb.m > 1 {
                            let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                            matmul_r4_packed_ptr_ext_cfg(
                                ty,
                                r4_p,
                                c.nb_x,
                                r0,
                                r1,
                                packed,
                                sb.m,
                                out_p,
                                c.ff,
                                rp_nl,
                                c.use_vpgather,
                            );
                        } else {
                            let tok = c.flat_pairs[sb.toks_off].0;
                            let y0 = core::slice::from_raw_parts(
                                (c.q8_x_ptr as *const BlockQ8K).add(tok * c.nb_x),
                                c.nb_x,
                            );
                            let out_sl = core::slice::from_raw_parts_mut(out_p.add(r0), r1 - r0);
                            matmul_r4_m1_slice_ext_cfg(
                                ty,
                                r4_p,
                                c.nb_x,
                                r0,
                                r1,
                                y0,
                                out_sl,
                                rp_nl,
                                c.use_vpgather,
                            );
                        }
                    } else {
                        let (ty, base, mb, rb) = if !is_up {
                            (c.lr.gate_ty, c.lr.gate_ptr, c.lr.gate_mat_bytes, c.rb_gate)
                        } else {
                            (c.lr.up_ty, c.lr.up_ptr, c.lr.up_mat_bytes, c.rb_up)
                        };
                        let mat = core::slice::from_raw_parts(base.add(sb.eid * mb), mb);
                        if sb.m > 1 {
                            let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                            matmul_rows_packed_ptr_cfg(ty, mat, rb, r0, r1, packed, c.nb_x, sb.m, out_p, c.ff, c.use_vpgather);
                        } else {
                            let tok = c.flat_pairs[sb.toks_off].0;
                            let y0 = core::slice::from_raw_parts(
                                (c.q8_x_ptr as *const BlockQ8K).add(tok * c.nb_x),
                                c.nb_x,
                            );
                            let ys = [y0];
                            matmul_rows_mt_ptr_cfg(ty, mat, rb, r0, r1, &ys, out_p, c.ff, c.use_vpgather);
                        }
                    }
                }
            });

            if slot_toks >= 4 {
                let swi_chunk = if slot_toks >= 16 { 4usize } else { 1usize };
                let n_swi_items = (slot_toks + swi_chunk - 1) / swi_chunk;
                struct SwiCtx<'a> {
                    gate_ptr: usize,
                    up_ptr: usize,
                    q8m_ptr: usize,
                    slot_meta: &'a [(usize, usize, usize)],
                    slot_toks: usize,
                    swi_chunk: usize,
                    ff: usize,
                    nb_ff: usize,
                    clamp: f32,
                }
                let sctx = SwiCtx {
                    gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                    up_ptr: self.up_buf.as_ptr() as usize,
                    q8m_ptr: self.q8_mid.as_mut_ptr() as usize,
                    slot_meta: &self.slot_meta,
                    slot_toks,
                    swi_chunk,
                    ff,
                    nb_ff,
                    clamp,
                };
                // SAFETY: each slot owns disjoint gate_buf, up_buf, and q8_mid entries.
                exec_pool.parallel_for(n_swi_items, &sctx, |c, ci| unsafe {
                    let s0 = ci * c.swi_chunk;
                    let s1 = (s0 + c.swi_chunk).min(c.slot_toks);
                    let mut tmp_q = [BlockQ8K::default(); 16];
                    let mut tmp_vec = if c.nb_ff > 16 { vec![BlockQ8K::default(); c.nb_ff] } else { Vec::new() };
                    for slot in s0..s1 {
                        let g_sl = core::slice::from_raw_parts_mut(
                            (c.gate_ptr as *mut f32).add(slot * c.ff),
                            c.ff,
                        );
                        let u_sl = core::slice::from_raw_parts(
                            (c.up_ptr as *const f32).add(slot * c.ff),
                            c.ff,
                        );
                        swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                        let (mid_off, m, local_t) = c.slot_meta[slot];
                        let dst_base = (c.q8m_ptr as *mut BlockQ8K).add(mid_off * c.nb_ff);
                        if m == 1 {
                            let q_sl = core::slice::from_raw_parts_mut(dst_base, c.nb_ff);
                            quantize_row_q8_k(g_sl, q_sl);
                        } else {
                            let q_tmp: &mut [BlockQ8K] = if c.nb_ff <= 16 {
                                &mut tmp_q[..c.nb_ff]
                            } else {
                                &mut tmp_vec[..c.nb_ff]
                            };
                            quantize_row_q8_k(g_sl, q_tmp);
                            for i in 0..c.nb_ff {
                                *dst_base.add(i * m + local_t) = q_tmp[i];
                            }
                        }
                    }
                });
            } else {
                let mut tmp_q = [BlockQ8K::default(); 16];
                let mut tmp_vec = if nb_ff > 16 { vec![BlockQ8K::default(); nb_ff] } else { Vec::new() };
                for slot in 0..slot_toks {
                    let g_sl = &mut self.gate_buf[slot * ff..(slot + 1) * ff];
                    let u_sl = &self.up_buf[slot * ff..(slot + 1) * ff];
                    swiglu_clamp_inplace(g_sl, u_sl, clamp);
                    let (mid_off, m, local_t) = self.slot_meta[slot];
                    if m == 1 {
                        quantize_row_q8_k(g_sl, &mut self.q8_mid[mid_off * nb_ff..(mid_off + 1) * nb_ff]);
                    } else {
                        let q_tmp: &mut [BlockQ8K] = if nb_ff <= 16 {
                            &mut tmp_q[..nb_ff]
                        } else {
                            &mut tmp_vec[..nb_ff]
                        };
                        quantize_row_q8_k(g_sl, q_tmp);
                        for i in 0..nb_ff {
                            self.q8_mid[mid_off * nb_ff + i * m + local_t] = q_tmp[i];
                        }
                    }
                }
            }
        }

        if use_fused_down_mt {
            const DN_CHUNK: usize = 128;
            let n_sb = self.sub_batches.len();
            let mut cold_sbs_stack = [0usize; 64];
            let mut r4_sbs_stack = [0usize; 64];
            let mut cold_sbs_heap = if self.backing_is_dax && n_sb > 64 {
                Vec::with_capacity(n_sb)
            } else {
                Vec::new()
            };
            let mut r4_sbs_heap = if self.backing_is_dax && n_sb > 64 {
                Vec::with_capacity(n_sb)
            } else {
                Vec::new()
            };
            let mut n_cold = 0usize;
            let mut n_r4 = 0usize;
            if self.backing_is_dax {
                for sb_idx in 0..n_sb {
                    let is_r4 = use_r4_layer && self.r4_ptrs[sb_idx].is_valid();
                    if is_r4 {
                        if n_sb <= 64 {
                            r4_sbs_stack[n_r4] = sb_idx;
                        } else {
                            r4_sbs_heap.push(sb_idx);
                        }
                        n_r4 += 1;
                    } else {
                        if n_sb <= 64 {
                            cold_sbs_stack[n_cold] = sb_idx;
                        } else {
                            cold_sbs_heap.push(sb_idx);
                        }
                        n_cold += 1;
                    }
                }
            }

            if self.backing_is_dax && n_cold > 0 {
                let cold_list: &[usize] = if n_sb <= 64 {
                    &cold_sbs_stack[..n_cold]
                } else {
                    &cold_sbs_heap[..n_cold]
                };
                let n_stripes = choose_dax_down_stripe_count(d, n_workers);
                struct ColdDaxDownMtCtx<'a> {
                    lr: &'a LayerMoERef,
                    use_vpgather: bool,
                    rb_down: usize,
                    nt: usize,
                    d: usize,
                    nb_ff: usize,
                    n_stripes: usize,
                    cold_list: &'a [usize],
                    sub_batches: &'a [SubBatch],
                    flat_pairs: &'a [(usize, f32)],
                    q8_mid_ptr: usize,
                    out_ptr: usize,
                }
                let cold_ctx = ColdDaxDownMtCtx {
                    lr,
                    use_vpgather,
                    rb_down,
                    nt,
                    d,
                    nb_ff,
                    n_stripes,
                    cold_list,
                    sub_batches: &self.sub_batches,
                    flat_pairs: &self.flat_pairs,
                    q8_mid_ptr: self.q8_mid.as_ptr() as usize,
                    out_ptr: out_f32.as_mut_ptr() as usize,
                };
                exec_pool.parallel_for(n_stripes, &cold_ctx, |c, si| {
                    let (s0, s1) = dax_down_stripe_range(c.d, c.n_stripes, si);
                    if s0 >= s1 {
                        return;
                    }
                    let mut tmp_uninit = core::mem::MaybeUninit::<[f32; 8 * DN_CHUNK]>::uninit();
                    let tmp_ptr = tmp_uninit.as_mut_ptr() as *mut f32;
                    let out_p = c.out_ptr as *mut f32;
                    // SAFETY: each stripe si owns disjoint [s0..s1) columns across all nt rows of out_f32 and reads valid q8_mid and raw W_down slabs.
                    unsafe {
                        for t in 0..c.nt {
                            core::ptr::write_bytes(out_p.add(t * c.d + s0), 0, s1 - s0);
                        }
                        for &sb_idx in c.cold_list {
                            let sb = &c.sub_batches[sb_idx];
                            let m = sb.m;
                            let packed =
                                (c.q8_mid_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_ff);
                            let mat = core::slice::from_raw_parts(
                                c.lr.down_ptr.add(sb.eid * c.lr.down_mat_bytes),
                                c.lr.down_mat_bytes,
                            );
                            let mut r0 = s0;
                            while r0 < s1 {
                                let r1 = (r0 + DN_CHUNK).min(s1);
                                let len = r1 - r0;
                                if m == 1 {
                                    let y_mid = core::slice::from_raw_parts(packed, c.nb_ff);
                                    let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                                    matmul_rows_m1_slice_cfg(
                                        c.lr.down_ty,
                                        mat,
                                        c.rb_down,
                                        r0,
                                        r1,
                                        y_mid,
                                        tmp_sl,
                                        c.use_vpgather,
                                    );
                                } else {
                                    matmul_rows_packed_tile_ptr_cfg(
                                        c.lr.down_ty,
                                        mat,
                                        c.rb_down,
                                        r0,
                                        r1,
                                        packed,
                                        c.nb_ff,
                                        m,
                                        tmp_ptr,
                                        DN_CHUNK,
                                        c.use_vpgather,
                                    );
                                }
                                for local_t in 0..m {
                                    let (tok, w) = c.flat_pairs[sb.toks_off + local_t];
                                    fmadd_scaled_f32(
                                        out_p.add(tok * c.d + r0),
                                        tmp_ptr.add(local_t * DN_CHUNK),
                                        w,
                                        len,
                                    );
                                }
                                r0 = r1;
                            }
                        }
                    }
                });

                if n_r4 > 0 {
                    let r4_list: &[usize] = if n_sb <= 64 {
                        &r4_sbs_stack[..n_r4]
                    } else {
                        &r4_sbs_heap[..n_r4]
                    };
                    let down_plan = DownRowPlan::new(d, n_workers, DN_CHUNK);
                    let r4_down_blk_cmp = r4_block_bytes_ext(lr.down_ty, false).unwrap_or(0);
                    let r4_down_blk_nl = r4_block_bytes_ext(lr.down_ty, true).unwrap_or(0);
                    struct R4AccumDownMtCtx<'a> {
                        lr: &'a LayerMoERef,
                        use_vpgather: bool,
                        r4_ptrs: &'a [R4ExpertPtrs],
                        r4_list: &'a [usize],
                        r4_down_blk_cmp: usize,
                        r4_down_blk_nl: usize,
                        nt: usize,
                        d: usize,
                        nb_ff: usize,
                        down_plan: DownRowPlan,
                        sub_batches: &'a [SubBatch],
                        flat_pairs: &'a [(usize, f32)],
                        q8_mid_ptr: usize,
                        out_ptr: usize,
                    }
                    let rctx = R4AccumDownMtCtx {
                        lr,
                        use_vpgather,
                        r4_ptrs: &self.r4_ptrs,
                        r4_list,
                        r4_down_blk_cmp,
                        r4_down_blk_nl,
                        nt,
                        d,
                        nb_ff,
                        down_plan,
                        sub_batches: &self.sub_batches,
                        flat_pairs: &self.flat_pairs,
                        q8_mid_ptr: self.q8_mid.as_ptr() as usize,
                        out_ptr: out_f32.as_mut_ptr() as usize,
                    };
                    exec_pool.parallel_for(down_plan.n_chunks, &rctx, |c, ci| {
                        let (r0, r1) = c.down_plan.range(ci);
                        let len = r1 - r0;
                        let mut acc_uninit = core::mem::MaybeUninit::<[[f32; DN_CHUNK]; 8]>::uninit();
                        let mut tmp_uninit = core::mem::MaybeUninit::<[f32; 8 * DN_CHUNK]>::uninit();
                        let acc_base = acc_uninit.as_mut_ptr() as *mut f32;
                        let tmp_ptr = tmp_uninit.as_mut_ptr() as *mut f32;
                        let out_p = c.out_ptr as *mut f32;
                        // SAFETY: each ci owns disjoint [r0..r1) columns across all nt rows initialized from Phase 2a out_f32.
                        unsafe {
                            for t in 0..c.nt {
                                core::ptr::copy_nonoverlapping(
                                    out_p.add(t * c.d + r0),
                                    acc_base.add(t * DN_CHUNK),
                                    len,
                                );
                            }
                            for (pos, &sb_idx) in c.r4_list.iter().enumerate() {
                                #[cfg(not(target_arch = "x86_64"))]
                                let _ = pos;
                                #[cfg(target_arch = "x86_64")]
                                if pos + 1 < c.r4_list.len() {
                                    let next_rp = c.r4_ptrs[c.r4_list[pos + 1]];
                                    let next_blk = if next_rp.iq1m_nolut {
                                        c.r4_down_blk_nl
                                    } else {
                                        c.r4_down_blk_cmp
                                    };
                                    let rg0 = r0 / 4;
                                    let p =
                                        next_rp.down_ptr.add(rg0 * c.nb_ff * next_blk) as *const i8;
                                    let n_pf = (c.nb_ff * next_blk).min(256);
                                    let mut off = 0usize;
                                    while off < n_pf {
                                        core::arch::x86_64::_mm_prefetch(
                                            p.add(off),
                                            core::arch::x86_64::_MM_HINT_T1,
                                        );
                                        off += 64;
                                    }
                                }
                                let sb = &c.sub_batches[sb_idx];
                                let m = sb.m;
                                let packed =
                                    (c.q8_mid_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_ff);
                                let rp = c.r4_ptrs[sb_idx];
                                let rp_nl = rp.iq1m_nolut;
                                if m == 1 {
                                    let y_mid = core::slice::from_raw_parts(packed, c.nb_ff);
                                    let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                                    matmul_r4_m1_slice_ext_cfg(
                                        c.lr.down_ty,
                                        rp.down_ptr,
                                        c.nb_ff,
                                        r0,
                                        r1,
                                        y_mid,
                                        tmp_sl,
                                        rp_nl,
                                        c.use_vpgather,
                                    );
                                } else {
                                    let r4_down_blk = if rp_nl {
                                        c.r4_down_blk_nl
                                    } else {
                                        c.r4_down_blk_cmp
                                    };
                                    let rg0 = r0 / 4;
                                    matmul_r4_packed_ptr_ext_cfg(
                                        c.lr.down_ty,
                                        rp.down_ptr.add(rg0 * c.nb_ff * r4_down_blk),
                                        c.nb_ff,
                                        0,
                                        len,
                                        packed,
                                        m,
                                        tmp_ptr,
                                        DN_CHUNK,
                                        rp_nl,
                                        c.use_vpgather,
                                    );
                                }
                                for local_t in 0..m {
                                    let (tok, w) = c.flat_pairs[sb.toks_off + local_t];
                                    fmadd_scaled_f32(
                                        acc_base.add(tok * DN_CHUNK),
                                        tmp_ptr.add(local_t * DN_CHUNK),
                                        w,
                                        len,
                                    );
                                }
                            }
                            for t in 0..c.nt {
                                core::ptr::copy_nonoverlapping(
                                    acc_base.add(t * DN_CHUNK),
                                    out_p.add(t * c.d + r0),
                                    len,
                                );
                            }
                        }
                    });
                }

                self.stage_async_r4_candidates(il, exec_pool);
                return;
            }

            let down_plan = DownRowPlan::new(d, n_workers, DN_CHUNK);
            let r4_down_blk_cmp = r4_block_bytes_ext(lr.down_ty, false).unwrap_or(0);
            let r4_down_blk_nl = r4_block_bytes_ext(lr.down_ty, true).unwrap_or(0);
            struct FusedDownMtCtx<'a> {
                lr: &'a LayerMoERef,
                use_r4: bool,
                use_vpgather: bool,
                r4_ptrs: &'a [R4ExpertPtrs],
                r4_down_blk_cmp: usize,
                r4_down_blk_nl: usize,
                rb_down: usize,
                nt: usize,
                d: usize,
                nb_ff: usize,
                down_plan: DownRowPlan,
                sub_batches: &'a [SubBatch],
                flat_pairs: &'a [(usize, f32)],
                q8_mid_ptr: usize,
                out_ptr: usize,
            }
            let dctx = FusedDownMtCtx {
                lr,
                use_r4: use_r4_layer,
                use_vpgather,
                r4_ptrs: &self.r4_ptrs,
                r4_down_blk_cmp,
                r4_down_blk_nl,
                rb_down,
                nt,
                d,
                nb_ff,
                down_plan,
                sub_batches: &self.sub_batches,
                flat_pairs: &self.flat_pairs,
                q8_mid_ptr: self.q8_mid.as_ptr() as usize,
                out_ptr: out_f32.as_mut_ptr() as usize,
            };
            exec_pool.parallel_for(down_plan.n_chunks, &dctx, |c, ci| {
                let (r0, r1) = c.down_plan.range(ci);
                let len = r1 - r0;
                let mut acc_uninit = core::mem::MaybeUninit::<[[f32; DN_CHUNK]; 8]>::uninit();
                let mut tmp_uninit = core::mem::MaybeUninit::<[f32; 8 * DN_CHUNK]>::uninit();
                let acc_base = acc_uninit.as_mut_ptr() as *mut f32;
                let tmp_ptr = tmp_uninit.as_mut_ptr() as *mut f32;
                // SAFETY: each ci owns disjoint [r0..r1) columns across all nt output rows, zeros acc[0..nt][0..len], and initializes tmp[0..m][0..len] before read.
                unsafe {
                    for t in 0..c.nt {
                        core::ptr::write_bytes(acc_base.add(t * DN_CHUNK), 0, len);
                    }
                    for (sb_idx, sb) in c.sub_batches.iter().enumerate() {
                        #[cfg(target_arch = "x86_64")]
                        if sb_idx + 1 < c.sub_batches.len() {
                            let next_sb = &c.sub_batches[sb_idx + 1];
                            let next_rp = if c.use_r4 {
                                c.r4_ptrs[sb_idx + 1]
                            } else {
                                R4ExpertPtrs::default()
                            };
                            if next_rp.is_valid() {
                                let next_blk = if next_rp.iq1m_nolut {
                                    c.r4_down_blk_nl
                                } else {
                                    c.r4_down_blk_cmp
                                };
                                let rg0 = r0 / 4;
                                let p = next_rp.down_ptr.add(rg0 * c.nb_ff * next_blk) as *const i8;
                                let n_pf = (c.nb_ff * next_blk).min(256);
                                let mut off = 0usize;
                                while off < n_pf {
                                    core::arch::x86_64::_mm_prefetch(p.add(off), core::arch::x86_64::_MM_HINT_T1);
                                    off += 64;
                                }
                            } else {
                                let next_mat = c.lr.down_ptr.add(next_sb.eid * c.lr.down_mat_bytes);
                                let n_pf = len.min(4);
                                for dr in 0..n_pf {
                                    core::arch::x86_64::_mm_prefetch(
                                        next_mat.add((r0 + dr) * c.rb_down) as *const i8,
                                        core::arch::x86_64::_MM_HINT_T1,
                                    );
                                }
                            }
                        }
                        let m = sb.m;
                        let packed = (c.q8_mid_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_ff);
                        let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                        if rp.is_valid() {
                            let rp_nl = rp.iq1m_nolut;
                            if m == 1 {
                                let y_mid = core::slice::from_raw_parts(packed, c.nb_ff);
                                let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                                matmul_r4_m1_slice_ext_cfg(
                                    c.lr.down_ty,
                                    rp.down_ptr,
                                    c.nb_ff,
                                    r0,
                                    r1,
                                    y_mid,
                                    tmp_sl,
                                    rp_nl,
                                    c.use_vpgather,
                                );
                            } else {
                                let r4_down_blk = if rp_nl {
                                    c.r4_down_blk_nl
                                } else {
                                    c.r4_down_blk_cmp
                                };
                                let rg0 = r0 / 4;
                                matmul_r4_packed_ptr_ext_cfg(
                                    c.lr.down_ty,
                                    rp.down_ptr.add(rg0 * c.nb_ff * r4_down_blk),
                                    c.nb_ff,
                                    0,
                                    len,
                                    packed,
                                    m,
                                    tmp_ptr,
                                    DN_CHUNK,
                                    rp_nl,
                                    c.use_vpgather,
                                );
                            }
                        } else {
                            let mat = core::slice::from_raw_parts(
                                c.lr.down_ptr.add(sb.eid * c.lr.down_mat_bytes),
                                c.lr.down_mat_bytes,
                            );
                            if m == 1 {
                                let y_mid = core::slice::from_raw_parts(packed, c.nb_ff);
                                let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                                matmul_rows_m1_slice_cfg(
                                    c.lr.down_ty,
                                    mat,
                                    c.rb_down,
                                    r0,
                                    r1,
                                    y_mid,
                                    tmp_sl,
                                    c.use_vpgather,
                                );
                            } else {
                                matmul_rows_packed_tile_ptr_cfg(
                                    c.lr.down_ty,
                                    mat,
                                    c.rb_down,
                                    r0,
                                    r1,
                                    packed,
                                    c.nb_ff,
                                    m,
                                    tmp_ptr,
                                    DN_CHUNK,
                                    c.use_vpgather,
                                );
                            }
                        }
                        for local_t in 0..m {
                            let (tok, w) = c.flat_pairs[sb.toks_off + local_t];
                            fmadd_scaled_f32(
                                acc_base.add(tok * DN_CHUNK),
                                tmp_ptr.add(local_t * DN_CHUNK),
                                w,
                                len,
                            );
                        }
                    }
                    let out_p = c.out_ptr as *mut f32;
                    for t in 0..c.nt {
                        core::ptr::copy_nonoverlapping(
                            acc_base.add(t * DN_CHUNK),
                            out_p.add(t * c.d + r0),
                            len,
                        );
                    }
                }
            });

            self.stage_async_r4_candidates(il, exec_pool);
            return;
        }

        let chunk_d = if self.sub_batches.len() <= 2 {
            32usize
        } else if self.sub_batches.len() >= 16 {
            128usize
        } else {
            64usize
        };
        let d_chunks_per_sb = (d + chunk_d - 1) / chunk_d;
        let total_down_items = self.sub_batches.len() * d_chunks_per_sb;
        struct DownCtx<'a> {
            lr: &'a LayerMoERef,
            use_r4: bool,
            use_vpgather: bool,
            r4_ptrs: &'a [R4ExpertPtrs],
            rb_down: usize,
            d: usize,
            nb_ff: usize,
            chunk_d: usize,
            d_chunks_per_sb: usize,
            sub_batches: &'a [SubBatch],
            q8_mid_ptr: usize,
            down_ptr: usize,
        }
        let down_ctx = DownCtx {
            lr,
            use_r4: use_r4_layer,
            use_vpgather,
            r4_ptrs: &self.r4_ptrs,
            rb_down,
            d,
            nb_ff,
            chunk_d,
            d_chunks_per_sb,
            sub_batches: &self.sub_batches,
            q8_mid_ptr: self.q8_mid.as_ptr() as usize,
            down_ptr: self.down_buf.as_mut_ptr() as usize,
        };
        exec_pool.parallel_for(total_down_items, &down_ctx, |c, item| {
            let sb_idx = item / c.d_chunks_per_sb;
            let ci = item % c.d_chunks_per_sb;
            let sb = &c.sub_batches[sb_idx];
            let r0 = ci * c.chunk_d;
            let r1 = (r0 + c.chunk_d).min(c.d);
            // SAFETY: each (sb_idx, ci) owns a disjoint row range in down_buf and reads valid q8_mid and weight slabs.
            unsafe {
                let out_p = (c.down_ptr as *mut f32).add(sb.mid_off * c.d);
                let packed = (c.q8_mid_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_ff);
                let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    let rp_nl = rp.iq1m_nolut;
                    if sb.m > 1 {
                        matmul_r4_packed_ptr_ext_cfg(
                            c.lr.down_ty,
                            rp.down_ptr,
                            c.nb_ff,
                            r0,
                            r1,
                            packed,
                            sb.m,
                            out_p,
                            c.d,
                            rp_nl,
                            c.use_vpgather,
                        );
                    } else {
                        let y_mid = core::slice::from_raw_parts(packed, c.nb_ff);
                        let out_sl = core::slice::from_raw_parts_mut(out_p.add(r0), r1 - r0);
                        matmul_r4_m1_slice_ext_cfg(
                            c.lr.down_ty,
                            rp.down_ptr,
                            c.nb_ff,
                            r0,
                            r1,
                            y_mid,
                            out_sl,
                            rp_nl,
                            c.use_vpgather,
                        );
                    }
                } else {
                    let mat = core::slice::from_raw_parts(
                        c.lr.down_ptr.add(sb.eid * c.lr.down_mat_bytes),
                        c.lr.down_mat_bytes,
                    );
                    matmul_rows_packed_ptr_cfg(
                        c.lr.down_ty,
                        mat,
                        c.rb_down,
                        r0,
                        r1,
                        packed,
                        c.nb_ff,
                        sb.m,
                        out_p,
                        c.d,
                        c.use_vpgather,
                    );
                }
            }
        });

        if self.tok_counts.len() < nt {
            self.tok_counts.resize(nt, 0);
        }
        self.tok_counts[..nt].fill(0);
        for &(t, _) in &self.flat_pairs {
            self.tok_counts[t] += 1;
        }
        if self.tok_offsets.len() < nt + 1 {
            self.tok_offsets.resize(nt + 1, 0);
        }
        let mut acc_off = 0u32;
        for t in 0..nt {
            self.tok_offsets[t] = acc_off;
            acc_off += self.tok_counts[t];
            self.tok_counts[t] = self.tok_offsets[t];
        }
        self.tok_offsets[nt] = acc_off;
        if self.tok_slots.len() < slot_toks {
            self.tok_slots.resize(slot_toks, (0, 0.0));
        }
        for sb in &self.sub_batches {
            for local_t in 0..sb.m {
                let (t, w) = self.flat_pairs[sb.toks_off + local_t];
                let pos = self.tok_counts[t] as usize;
                self.tok_counts[t] += 1;
                self.tok_slots[pos] = ((sb.mid_off + local_t) as u32, w);
            }
        }

        if nt >= 2 {
            let tok_chunk = if nt >= 64 { 16usize } else { 1usize };
            let n_tok_chunks = (nt + tok_chunk - 1) / tok_chunk;
            struct TokScatterCtx<'a> {
                tok_offsets: &'a [u32],
                tok_slots: &'a [(u32, f32)],
                down_ptr: usize,
                out_ptr: usize,
                d: usize,
                nt: usize,
                tok_chunk: usize,
            }
            let sctx = TokScatterCtx {
                tok_offsets: &self.tok_offsets[..=nt],
                tok_slots: &self.tok_slots[..slot_toks],
                down_ptr: self.down_buf.as_ptr() as usize,
                out_ptr: out_f32.as_mut_ptr() as usize,
                d,
                nt,
                tok_chunk,
            };
            // SAFETY: each token t owns a disjoint d-element row in out_f32 and reads valid down_buf slots.
            exec_pool.parallel_for(n_tok_chunks, &sctx, |c, ci| unsafe {
                let t0 = ci * c.tok_chunk;
                let t1 = (t0 + c.tok_chunk).min(c.nt);
                let out_p = c.out_ptr as *mut f32;
                let dn_p = c.down_ptr as *const f32;
                for t in t0..t1 {
                    let s0 = c.tok_offsets[t] as usize;
                    let s1 = c.tok_offsets[t + 1] as usize;
                    let dst = out_p.add(t * c.d);
                    if s0 == s1 {
                        core::ptr::write_bytes(dst, 0, c.d);
                    } else {
                        let (slot0, w0) = c.tok_slots[s0];
                        scale_copy_f32(dst, dn_p.add((slot0 as usize) * c.d), w0, c.d);
                        for k in (s0 + 1)..s1 {
                            let (sk, wk) = c.tok_slots[k];
                            fmadd_scaled_f32(dst, dn_p.add((sk as usize) * c.d), wk, c.d);
                        }
                    }
                }
            });
        } else {
            let out_p = out_f32.as_mut_ptr();
            let dn_p = self.down_buf.as_ptr();
            // SAFETY: tok_offsets and tok_slots index within out_f32 (nt * d) and down_buf (slot_toks * d).
            unsafe {
                for t in 0..nt {
                    let s0 = self.tok_offsets[t] as usize;
                    let s1 = self.tok_offsets[t + 1] as usize;
                    let dst = out_p.add(t * d);
                    if s0 == s1 {
                        core::ptr::write_bytes(dst, 0, d);
                    } else {
                        let (slot0, w0) = self.tok_slots[s0];
                        scale_copy_f32(dst, dn_p.add((slot0 as usize) * d), w0, d);
                        for k in (s0 + 1)..s1 {
                            let (sk, wk) = self.tok_slots[k];
                            fmadd_scaled_f32(dst, dn_p.add((sk as usize) * d), wk, d);
                        }
                    }
                }
            }
        }

        self.stage_async_r4_candidates(il, exec_pool);
    }

    fn eval_cpu_jobs_m1_fused(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        cpu_jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out_f32: &mut [f32],
        exec_pool: ExecPool<'_>,
    ) {
        let d = self.n_embd;
        let ff = self.n_ff_exp;
        let nb_x = d / QK_K;
        let nb_ff = ff / QK_K;
        let n_cpu = cpu_jobs.len();

        if self.q8_x.len() < nb_x {
            self.q8_x.resize(nb_x, BlockQ8K::default());
        }
        quantize_row_q8_k(cur_f32, &mut self.q8_x[..nb_x]);

        if n_cpu * nb_ff > self.q8_mid.len() {
            self.q8_mid.resize(n_cpu * nb_ff, BlockQ8K::default());
        }

        let mut exp_list = [(0usize, 0.0f32); 16];
        self.r4_reqs.clear();
        for (j, (eid, pairs)) in cpu_jobs.iter().enumerate() {
            exp_list[j] = (*eid, pairs[0].1);
            self.r4_reqs.push((*eid, 1usize));
        }

        let use_r4_layer = self.prepare_r4_for_reqs(il, 1, exec_pool);
        let use_vpgather = self.use_vpgather;
        let mut stage1_order = [0usize; 16];
        for j in 0..n_cpu {
            stage1_order[j] = j;
        }
        if use_r4_layer && n_cpu > 1 {
            let r4_ptrs_ref = &self.r4_ptrs;
            stage1_order[..n_cpu].sort_unstable_by(|&a, &b| {
                r4_ptrs_ref[a]
                    .is_valid()
                    .cmp(&r4_ptrs_ref[b].is_valid())
                    .then_with(|| a.cmp(&b))
            });
        }

        let n_workers = exec_pool.n_workers();
        let total_blks = n_cpu * nb_ff;
        let stage1_sched = choose_stage1_schedule(ff, n_cpu, 1, 1, n_workers);
        let use_direct_256 = stage1_sched == Stage1Schedule::Direct256;

        if !use_direct_256 {
            if n_cpu * ff > self.gate_buf.len() {
                self.gate_buf.resize(n_cpu * ff, 0.0);
            }
            if self.stage1_done.len() < total_blks {
                self.stage1_done
                    .resize_with(total_blks, || Align64AtomicU8(AtomicU8::new(0)));
            }
            for slot in &self.stage1_done[..total_blks] {
                slot.0.store(0, Ordering::Relaxed);
            }
        }

        let lr = &self.layers[il];
        let rb_gate = lr.gate_ty.nbytes(d).expect("supported gate_ty row bytes");
        let rb_up = lr.up_ty.nbytes(d).expect("supported up_ty row bytes");
        let rb_down = lr.down_ty.nbytes(ff).expect("supported down_ty row bytes");
        #[cfg(target_arch = "x86_64")]
        let r4_up_blk_cmp = r4_block_bytes_ext(lr.up_ty, false).unwrap_or(0);
        #[cfg(target_arch = "x86_64")]
        let r4_up_blk_nl = r4_block_bytes_ext(lr.up_ty, true).unwrap_or(0);

        if use_direct_256 {
            struct FusedGuQ8Ctx<'a> {
                lr: &'a LayerMoERef,
                use_r4: bool,
                use_vpgather: bool,
                r4_ptrs: &'a [R4ExpertPtrs],
                #[cfg(target_arch = "x86_64")]
                r4_up_blk_cmp: usize,
                #[cfg(target_arch = "x86_64")]
                r4_up_blk_nl: usize,
                rb_gate: usize,
                rb_up: usize,
                nb_x: usize,
                nb_ff: usize,
                clamp: f32,
                stage1_order: [usize; 16],
                exp_list: [(usize, f32); 16],
                q8_x: &'a [BlockQ8K],
                q8_mid_ptr: usize,
            }
            let ctx = FusedGuQ8Ctx {
                lr,
                use_r4: use_r4_layer,
                use_vpgather,
                r4_ptrs: &self.r4_ptrs,
                #[cfg(target_arch = "x86_64")]
                r4_up_blk_cmp,
                #[cfg(target_arch = "x86_64")]
                r4_up_blk_nl,
                rb_gate,
                rb_up,
                nb_x,
                nb_ff,
                clamp,
                stage1_order,
                exp_list,
                q8_x: &self.q8_x[..nb_x],
                q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
            };
            // SAFETY: each item owns a unique (j, blk) slot in q8_mid and reads valid q8_x and weight slabs.
            exec_pool.parallel_for(total_blks, &ctx, |c, item| unsafe {
                let ord = item / c.nb_ff;
                let j = c.stage1_order[ord];
                let blk = item % c.nb_ff;
                let r0 = blk * QK_K;
                let r1 = r0 + QK_K;
                let mut g_tmp = [0.0f32; QK_K];
                let mut u_tmp = [0.0f32; QK_K];
                let rp = if c.use_r4 { c.r4_ptrs[j] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    let rp_nl = rp.iq1m_nolut;
                    #[cfg(target_arch = "x86_64")]
                    {
                        let r4_up_blk = if rp_nl { c.r4_up_blk_nl } else { c.r4_up_blk_cmp };
                        let up_p = rp.up_ptr.add((r0 / 4) * c.nb_x * r4_up_blk) as *const i8;
                        let n_pf = (c.nb_x * r4_up_blk).min(256);
                        let mut off = 0usize;
                        while off < n_pf {
                            core::arch::x86_64::_mm_prefetch(up_p.add(off), core::arch::x86_64::_MM_HINT_T1);
                            off += 64;
                        }
                    }
                    matmul_r4_m1_slice_ext_cfg(
                        c.lr.gate_ty,
                        rp.gate_ptr,
                        c.nb_x,
                        r0,
                        r1,
                        c.q8_x,
                        &mut g_tmp,
                        rp_nl,
                        c.use_vpgather,
                    );
                    matmul_r4_m1_slice_ext_cfg(
                        c.lr.up_ty,
                        rp.up_ptr,
                        c.nb_x,
                        r0,
                        r1,
                        c.q8_x,
                        &mut u_tmp,
                        rp_nl,
                        c.use_vpgather,
                    );
                } else {
                    let eid = c.exp_list[j].0;
                    let g_mat = core::slice::from_raw_parts(
                        c.lr.gate_ptr.add(eid * c.lr.gate_mat_bytes),
                        c.lr.gate_mat_bytes,
                    );
                    let u_mat = core::slice::from_raw_parts(
                        c.lr.up_ptr.add(eid * c.lr.up_mat_bytes),
                        c.lr.up_mat_bytes,
                    );
                    matmul_rows_m1_slice_cfg(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, c.q8_x, &mut g_tmp, c.use_vpgather);
                    matmul_rows_m1_slice_cfg(c.lr.up_ty, u_mat, c.rb_up, r0, r1, c.q8_x, &mut u_tmp, c.use_vpgather);
                }
                swiglu_clamp_inplace(&mut g_tmp, &u_tmp, c.clamp);
                let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(j * c.nb_ff + blk);
                quantize_row_q8_k(&g_tmp, core::slice::from_mut(q_dst));
            });
        } else {
            debug_assert_eq!(ff % QK_K, 0);
            let ctx = FusedGuSubQ8Ctx {
                lr,
                use_r4: use_r4_layer,
                use_vpgather,
                r4_ptrs: &self.r4_ptrs,
                #[cfg(target_arch = "x86_64")]
                r4_up_blk_cmp,
                #[cfg(target_arch = "x86_64")]
                r4_up_blk_nl,
                rb_gate,
                rb_up,
                ff,
                nb_x,
                nb_ff,
                clamp,
                stage1_order,
                exp_list,
                q8_x: &self.q8_x[..nb_x],
                gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
                done_cnt: &self.stage1_done[..total_blks],
            };
            if stage1_sched == Stage1Schedule::Sub128 {
                run_stage1_sub_m1::<128>(&ctx, total_blks, exec_pool);
            } else {
                run_stage1_sub_m1::<64>(&ctx, total_blks, exec_pool);
            }
        }

        const DN_CHUNK_M1: usize = 128;
        let mut cold_m1 = [0usize; 16];
        let mut r4_m1 = [0usize; 16];
        let mut n_cold_m1 = 0usize;
        let mut n_r4_m1 = 0usize;
        if self.backing_is_dax {
            for j in 0..n_cpu {
                if use_r4_layer && self.r4_ptrs[j].is_valid() {
                    r4_m1[n_r4_m1] = j;
                    n_r4_m1 += 1;
                } else {
                    cold_m1[n_cold_m1] = j;
                    n_cold_m1 += 1;
                }
            }
        }
        if self.backing_is_dax && n_cold_m1 > 0 {
            let n_stripes = choose_dax_down_stripe_count(d, n_workers);
            struct ColdDaxDownM1Ctx<'a> {
                lr: &'a LayerMoERef,
                use_vpgather: bool,
                rb_down: usize,
                d: usize,
                nb_ff: usize,
                n_stripes: usize,
                cold_m1: [usize; 16],
                n_cold_m1: usize,
                exp_list: [(usize, f32); 16],
                q8_mid_ptr: usize,
                out_ptr: usize,
            }
            let cctx = ColdDaxDownM1Ctx {
                lr,
                use_vpgather,
                rb_down,
                d,
                nb_ff,
                n_stripes,
                cold_m1,
                n_cold_m1,
                exp_list,
                q8_mid_ptr: self.q8_mid.as_ptr() as usize,
                out_ptr: out_f32.as_mut_ptr() as usize,
            };
            // SAFETY: each stripe owns a disjoint [s0..s1) slice of out_f32 and reads valid q8_mid and raw W_down slabs.
            exec_pool.parallel_for(n_stripes, &cctx, |c, si| unsafe {
                let (s0, s1) = dax_down_stripe_range(c.d, c.n_stripes, si);
                if s0 >= s1 {
                    return;
                }
                let mut tmp_uninit = core::mem::MaybeUninit::<[f32; DN_CHUNK_M1]>::uninit();
                let tmp_ptr = tmp_uninit.as_mut_ptr() as *mut f32;
                let out_p = c.out_ptr as *mut f32;
                for ord in 0..c.n_cold_m1 {
                    let j = c.cold_m1[ord];
                    let (eid, w) = c.exp_list[j];
                    let y_mid = core::slice::from_raw_parts(
                        (c.q8_mid_ptr as *const BlockQ8K).add(j * c.nb_ff),
                        c.nb_ff,
                    );
                    let d_mat = core::slice::from_raw_parts(
                        c.lr.down_ptr.add(eid * c.lr.down_mat_bytes),
                        c.lr.down_mat_bytes,
                    );
                    let mut r0 = s0;
                    while r0 < s1 {
                        let r1 = (r0 + DN_CHUNK_M1).min(s1);
                        let len = r1 - r0;
                        let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                        matmul_rows_m1_slice_cfg(
                            c.lr.down_ty,
                            d_mat,
                            c.rb_down,
                            r0,
                            r1,
                            y_mid,
                            tmp_sl,
                            c.use_vpgather,
                        );
                        if ord == 0 {
                            scale_copy_f32(out_p.add(r0), tmp_sl.as_ptr(), w, len);
                        } else {
                            fmadd_scaled_f32(out_p.add(r0), tmp_sl.as_ptr(), w, len);
                        }
                        r0 = r1;
                    }
                }
            });

            if n_r4_m1 > 0 {
                let down_plan = DownRowPlan::new(d, n_workers, DN_CHUNK_M1);
                #[cfg(target_arch = "x86_64")]
                let r4_down_blk_cmp = r4_block_bytes_ext(lr.down_ty, false).unwrap_or(0);
                #[cfg(target_arch = "x86_64")]
                let r4_down_blk_nl = r4_block_bytes_ext(lr.down_ty, true).unwrap_or(0);
                struct R4AccumDownM1Ctx<'a> {
                    lr: &'a LayerMoERef,
                    use_vpgather: bool,
                    r4_ptrs: &'a [R4ExpertPtrs],
                    #[cfg(target_arch = "x86_64")]
                    r4_down_blk_cmp: usize,
                    #[cfg(target_arch = "x86_64")]
                    r4_down_blk_nl: usize,
                    nb_ff: usize,
                    down_plan: DownRowPlan,
                    r4_m1: [usize; 16],
                    n_r4_m1: usize,
                    exp_list: [(usize, f32); 16],
                    q8_mid_ptr: usize,
                    out_ptr: usize,
                }
                let rctx = R4AccumDownM1Ctx {
                    lr,
                    use_vpgather,
                    r4_ptrs: &self.r4_ptrs,
                    #[cfg(target_arch = "x86_64")]
                    r4_down_blk_cmp,
                    #[cfg(target_arch = "x86_64")]
                    r4_down_blk_nl,
                    nb_ff,
                    down_plan,
                    r4_m1,
                    n_r4_m1,
                    exp_list,
                    q8_mid_ptr: self.q8_mid.as_ptr() as usize,
                    out_ptr: out_f32.as_mut_ptr() as usize,
                };
                // SAFETY: each chunk owns a disjoint [r0..r1) slice of out_f32 initialized by Phase 2a.
                exec_pool.parallel_for(down_plan.n_chunks, &rctx, |c, ci| unsafe {
                    let (r0, r1) = c.down_plan.range(ci);
                    let len = r1 - r0;
                    let mut tmp_uninit = core::mem::MaybeUninit::<[f32; DN_CHUNK_M1]>::uninit();
                    let tmp_ptr = tmp_uninit.as_mut_ptr() as *mut f32;
                    let dst = (c.out_ptr as *mut f32).add(r0);
                    for ord in 0..c.n_r4_m1 {
                        #[cfg(target_arch = "x86_64")]
                        if ord + 1 < c.n_r4_m1 {
                            let next_rp = c.r4_ptrs[c.r4_m1[ord + 1]];
                            let next_blk = if next_rp.iq1m_nolut {
                                c.r4_down_blk_nl
                            } else {
                                c.r4_down_blk_cmp
                            };
                            let rg0 = r0 / 4;
                            let p = next_rp.down_ptr.add(rg0 * c.nb_ff * next_blk) as *const i8;
                            let n_pf = (c.nb_ff * next_blk).min(256);
                            let mut off = 0usize;
                            while off < n_pf {
                                core::arch::x86_64::_mm_prefetch(
                                    p.add(off),
                                    core::arch::x86_64::_MM_HINT_T1,
                                );
                                off += 64;
                            }
                        }
                        let j = c.r4_m1[ord];
                        let (_, w) = c.exp_list[j];
                        let y_mid = core::slice::from_raw_parts(
                            (c.q8_mid_ptr as *const BlockQ8K).add(j * c.nb_ff),
                            c.nb_ff,
                        );
                        let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                        let rp = c.r4_ptrs[j];
                        matmul_r4_m1_slice_ext_cfg(
                            c.lr.down_ty,
                            rp.down_ptr,
                            c.nb_ff,
                            r0,
                            r1,
                            y_mid,
                            tmp_sl,
                            rp.iq1m_nolut,
                            c.use_vpgather,
                        );
                        fmadd_scaled_f32(dst, tmp_sl.as_ptr(), w, len);
                    }
                });
            }

            self.stage_async_r4_candidates(il, exec_pool);
            return;
        }

        let down_plan = DownRowPlan::new(d, n_workers, DN_CHUNK_M1);
        #[cfg(target_arch = "x86_64")]
        let r4_down_blk_cmp = r4_block_bytes_ext(lr.down_ty, false).unwrap_or(0);
        #[cfg(target_arch = "x86_64")]
        let r4_down_blk_nl = r4_block_bytes_ext(lr.down_ty, true).unwrap_or(0);
        struct FusedDownCtx<'a> {
            lr: &'a LayerMoERef,
            use_r4: bool,
            use_vpgather: bool,
            r4_ptrs: &'a [R4ExpertPtrs],
            #[cfg(target_arch = "x86_64")]
            r4_down_blk_cmp: usize,
            #[cfg(target_arch = "x86_64")]
            r4_down_blk_nl: usize,
            rb_down: usize,
            nb_ff: usize,
            down_plan: DownRowPlan,
            n_cpu: usize,
            exp_list: [(usize, f32); 16],
            q8_mid_ptr: usize,
            out_ptr: usize,
        }
        let dctx = FusedDownCtx {
            lr,
            use_r4: use_r4_layer,
            use_vpgather,
            r4_ptrs: &self.r4_ptrs,
            #[cfg(target_arch = "x86_64")]
            r4_down_blk_cmp,
            #[cfg(target_arch = "x86_64")]
            r4_down_blk_nl,
            rb_down,
            nb_ff,
            down_plan,
            n_cpu,
            exp_list,
            q8_mid_ptr: self.q8_mid.as_ptr() as usize,
            out_ptr: out_f32.as_mut_ptr() as usize,
        };
        // SAFETY: each chunk owns a disjoint [r0..r1) slice of out_f32 and reads valid q8_mid and weight slabs.
        exec_pool.parallel_for(down_plan.n_chunks, &dctx, |c, ci| unsafe {
            let (r0, r1) = c.down_plan.range(ci);
            let len = r1 - r0;
            let mut acc_uninit = core::mem::MaybeUninit::<[f32; DN_CHUNK_M1]>::uninit();
            let mut tmp_uninit = core::mem::MaybeUninit::<[f32; DN_CHUNK_M1]>::uninit();
            let acc_ptr = acc_uninit.as_mut_ptr() as *mut f32;
            let tmp_ptr = tmp_uninit.as_mut_ptr() as *mut f32;
            for j in 0..c.n_cpu {
                #[cfg(target_arch = "x86_64")]
                if j + 1 < c.n_cpu {
                    let next_rp = if c.use_r4 {
                        c.r4_ptrs[j + 1]
                    } else {
                        R4ExpertPtrs::default()
                    };
                    if next_rp.is_valid() {
                        let next_blk = if next_rp.iq1m_nolut {
                            c.r4_down_blk_nl
                        } else {
                            c.r4_down_blk_cmp
                        };
                        let rg0 = r0 / 4;
                        let p = next_rp.down_ptr.add(rg0 * c.nb_ff * next_blk) as *const i8;
                        let n_pf = (c.nb_ff * next_blk).min(256);
                        let mut off = 0usize;
                        while off < n_pf {
                            core::arch::x86_64::_mm_prefetch(p.add(off), core::arch::x86_64::_MM_HINT_T1);
                            off += 64;
                        }
                    } else {
                        let next_eid = c.exp_list[j + 1].0;
                        let next_mat = c.lr.down_ptr.add(next_eid * c.lr.down_mat_bytes);
                        let n_pf = len.min(4);
                        for dr in 0..n_pf {
                            core::arch::x86_64::_mm_prefetch(
                                next_mat.add((r0 + dr) * c.rb_down) as *const i8,
                                core::arch::x86_64::_MM_HINT_T1,
                            );
                        }
                    }
                }
                let (eid, w) = c.exp_list[j];
                let y_mid = core::slice::from_raw_parts(
                    (c.q8_mid_ptr as *const BlockQ8K).add(j * c.nb_ff),
                    c.nb_ff,
                );
                let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                let rp = if c.use_r4 { c.r4_ptrs[j] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    matmul_r4_m1_slice_ext_cfg(
                        c.lr.down_ty,
                        rp.down_ptr,
                        c.nb_ff,
                        r0,
                        r1,
                        y_mid,
                        tmp_sl,
                        rp.iq1m_nolut,
                        c.use_vpgather,
                    );
                } else {
                    let d_mat = core::slice::from_raw_parts(
                        c.lr.down_ptr.add(eid * c.lr.down_mat_bytes),
                        c.lr.down_mat_bytes,
                    );
                    matmul_rows_m1_slice_cfg(
                        c.lr.down_ty,
                        d_mat,
                        c.rb_down,
                        r0,
                        r1,
                        y_mid,
                        tmp_sl,
                        c.use_vpgather,
                    );
                }
                if c.n_cpu == 1 {
                    let dst = (c.out_ptr as *mut f32).add(r0);
                    scale_copy_f32(dst, tmp_sl.as_ptr(), w, len);
                    return;
                }
                if j == 0 {
                    scale_copy_f32(acc_ptr, tmp_sl.as_ptr(), w, len);
                } else {
                    fmadd_scaled_f32(acc_ptr, tmp_sl.as_ptr(), w, len);
                }
            }
            let dst = (c.out_ptr as *mut f32).add(r0);
            core::ptr::copy_nonoverlapping(acc_ptr, dst, len);
        });

        self.stage_async_r4_candidates(il, exec_pool);
    }
}

impl Drop for CpuMoeExperts {
    fn drop(&mut self) {
        self.stop_r4_prewarm();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rank_r4_prewarm_candidates(
    n_layers: usize,
    n_expert: usize,
    layer_supports_r4: &[bool],
    layer_is_pmem0: &[bool],
    layer_expert_bytes: &[usize],
    profile: Option<&[u64]>,
    vram_resident_mask: &[bool],
    pmem0_weight: f64,
) -> Vec<(usize, usize)> {
    rank_r4_prewarm_candidates_ext(
        n_layers,
        n_expert,
        layer_supports_r4,
        layer_is_pmem0,
        layer_expert_bytes,
        profile,
        vram_resident_mask,
        pmem0_weight,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rank_r4_prewarm_candidates_ext(
    n_layers: usize,
    n_expert: usize,
    layer_supports_r4: &[bool],
    layer_is_pmem0: &[bool],
    layer_expert_bytes: &[usize],
    profile: Option<&[u64]>,
    vram_resident_mask: &[bool],
    pmem0_weight: f64,
    include_unprofiled_tail: bool,
) -> Vec<(usize, usize)> {
    let Some(total) = n_layers.checked_mul(n_expert) else {
        return Vec::new();
    };
    if n_layers == 0
        || n_expert == 0
        || layer_supports_r4.len() < n_layers
        || layer_is_pmem0.len() < n_layers
        || layer_expert_bytes.len() < n_layers
        || vram_resident_mask.len() != total
    {
        return Vec::new();
    }
    if let Some(prof) = profile {
        if prof.len() != total {
            return Vec::new();
        }
    }
    let has_any_profile = profile.is_some_and(|p| p.iter().any(|&c| c > 0));
    let w_pmem0 = if pmem0_weight.is_finite() {
        pmem0_weight.clamp(0.5, 100.0)
    } else {
        DEFAULT_PMEM0_WEIGHT as f64
    };
    let mut ranked: Vec<(u8, f64, u8, usize, usize)> = Vec::new();
    for il in 0..n_layers {
        if !layer_supports_r4[il] {
            continue;
        }
        let is_tier0 = layer_is_pmem0[il];
        let tier_tie = if is_tier0 { 0u8 } else { 1u8 };
        let alpha = if is_tier0 { w_pmem0 } else { 1.0f64 };
        let bytes = layer_expert_bytes[il].max(1) as f64;
        let row = profile.map(|p| &p[il * n_expert..(il + 1) * n_expert]);
        let layer_tot = row.map_or(0u64, |r| r.iter().copied().sum::<u64>());
        let inv_tot = if layer_tot > 0 {
            1.0f64 / (layer_tot as f64)
        } else {
            0.0f64
        };
        for eid in 0..n_expert {
            if vram_resident_mask[il * n_expert + eid] {
                continue;
            }
            let c = row.map_or(0u64, |r| r[eid]);
            if !has_any_profile {
                if is_tier0 {
                    ranked.push((0u8, 0.0, 0u8, il, eid));
                } else if include_unprofiled_tail {
                    ranked.push((2u8, 0.0, 1u8, il, eid));
                }
            } else if c > 0 {
                let score = ((c as f64) * inv_tot * alpha) / bytes;
                ranked.push((0u8, score, tier_tie, il, eid));
            } else if is_tier0 {
                ranked.push((1u8, 0.0, 0u8, il, eid));
            } else if include_unprofiled_tail {
                ranked.push((2u8, 0.0, 1u8, il, eid));
            }
        }
    }
    ranked.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
    });
    ranked.into_iter().map(|(_, _, _, il, eid)| (il, eid)).collect()
}
