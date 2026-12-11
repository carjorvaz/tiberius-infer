use ti_format::gguf::GgmlType;
use crate::cpu_iq::{eval_routed_expert_mt, fmadd_scaled_f32, swiglu_clamp_inplace, Dsv41CpuPool};
use crate::moe::LayerMoERef;
use crate::quants::{quantize_row_q8_k, BlockQ8K, QK_K};
use super::weights::{DsparkDevTensor, DsparkDeviceLayer};
#[cfg(target_arch = "x86_64")]
use super::q2k_kernels::dot_q2_k_q8_k_mt_avx512vnni;
use super::q2k_kernels::{dot_q2_k_q8_k_mt, dot_q2_k_q8_k_mt_scalar, has_avx512_vnni_cached, matmul_q2_k_r4_packed_slice, BLOCK_Q2_K_BYTES};
use super::r4_cache::{DsparkQ2KR4Cache, DsparkR4ExpertPtrs};

#[derive(Clone, Copy)]
struct DsparkExpertGroup {
    eid: usize,
    m: usize,
    pair_off: usize,
    pairs: [(usize, f32); 8],
}

pub(super) struct DsparkCpuMoeScratch {
    q8_toks: Vec<BlockQ8K>,
    q8_packed_x: Vec<BlockQ8K>,
    q8_packed_mid: Vec<BlockQ8K>,
    mid_f32: Vec<f32>,
    gu_blk_done: Vec<std::sync::atomic::AtomicU8>,
    groups: Vec<DsparkExpertGroup>,
}

impl DsparkCpuMoeScratch {
    pub(super) fn new(max_b: usize, top_k: usize, d: usize, ff: usize) -> Self {
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let max_pairs = max_b * top_k;
        let mut gu_blk_done = Vec::with_capacity(max_pairs * nb_ff);
        for _ in 0..max_pairs * nb_ff {
            gu_blk_done.push(std::sync::atomic::AtomicU8::new(0));
        }
        Self {
            q8_toks: vec![BlockQ8K::default(); max_b * nb_d],
            q8_packed_x: vec![BlockQ8K::default(); max_pairs * nb_d],
            q8_packed_mid: vec![BlockQ8K::default(); max_pairs * nb_ff],
            mid_f32: vec![0.0f32; max_pairs * ff],
            gu_blk_done,
            groups: Vec::with_capacity(max_pairs),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_dspark_layer_q2_k_r4_moe(
    pool: &Dsv41CpuPool,
    il: usize,
    b: usize,
    d: usize,
    ff: usize,
    top_k_exp: usize,
    clamp_exp: f32,
    host_cur: &[f32],
    host_ids: &[u32],
    host_wts: &[f32],
    r4_cache: &DsparkQ2KR4Cache,
    scratch: &mut DsparkCpuMoeScratch,
    out_acc: &mut [f32],
) -> usize {
    let nb_d = d / QK_K;
    let nb_ff = ff / QK_K;
    debug_assert!(b <= 8 && ff % QK_K == 0 && d % 4 == 0);

    for t in 0..b {
        quantize_row_q8_k(
            &host_cur[t * d..(t + 1) * d],
            &mut scratch.q8_toks[t * nb_d..(t + 1) * nb_d],
        );
    }

    scratch.groups.clear();
    for t in 0..b {
        for k in 0..top_k_exp {
            let e = host_ids[t * top_k_exp + k] as usize;
            let w = host_wts[t * top_k_exp + k];
            if let Some(g) = scratch.groups.iter_mut().find(|g| g.eid == e) {
                if g.m < 8 {
                    g.pairs[g.m] = (t, w);
                    g.m += 1;
                }
            } else {
                let mut pairs = [(0usize, 0.0f32); 8];
                pairs[0] = (t, w);
                scratch.groups.push(DsparkExpertGroup {
                    eid: e,
                    m: 1,
                    pair_off: 0,
                    pairs,
                });
            }
        }
    }
    let n_groups = scratch.groups.len();
    if n_groups == 0 {
        out_acc[..b * d].fill(0.0);
        return 0;
    }

    scratch.groups.sort_unstable_by(|a, b| b.m.cmp(&a.m));

    let mut total_pairs = 0usize;
    for g in &mut scratch.groups {
        g.pair_off = total_pairs;
        total_pairs += g.m;
    }
    if total_pairs * nb_d > scratch.q8_packed_x.len() {
        scratch.q8_packed_x.resize(total_pairs * nb_d, BlockQ8K::default());
    }
    if total_pairs * nb_ff > scratch.q8_packed_mid.len() {
        scratch.q8_packed_mid.resize(total_pairs * nb_ff, BlockQ8K::default());
    }
    if total_pairs * ff > scratch.mid_f32.len() {
        scratch.mid_f32.resize(total_pairs * ff, 0.0);
    }
    let need_done = n_groups * nb_ff;
    if need_done > scratch.gu_blk_done.len() {
        scratch
            .gu_blk_done
            .resize_with(need_done, || std::sync::atomic::AtomicU8::new(0));
    }
    for a in &scratch.gu_blk_done[..need_done] {
        a.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    let mut r4_ptrs = [DsparkR4ExpertPtrs {
        gate_ptr: core::ptr::null(),
        up_ptr: core::ptr::null(),
        down_ptr: core::ptr::null(),
    }; 24];
    let mut r4_ptrs_dyn: Vec<DsparkR4ExpertPtrs> = Vec::new();
    let r4_slice: &[DsparkR4ExpertPtrs] = if n_groups <= 24 {
        for (gi, g) in scratch.groups.iter().enumerate() {
            r4_ptrs[gi] = r4_cache.get(il, g.eid);
            if g.m > 1 {
                let dst_off = g.pair_off * nb_d;
                for mi in 0..g.m {
                    let tok = g.pairs[mi].0;
                    for i in 0..nb_d {
                        scratch.q8_packed_x[dst_off + i * g.m + mi] = scratch.q8_toks[tok * nb_d + i];
                    }
                }
            }
        }
        &r4_ptrs[..n_groups]
    } else {
        r4_ptrs_dyn.reserve(n_groups);
        for g in &scratch.groups {
            r4_ptrs_dyn.push(r4_cache.get(il, g.eid));
            if g.m > 1 {
                let dst_off = g.pair_off * nb_d;
                for mi in 0..g.m {
                    let tok = g.pairs[mi].0;
                    for i in 0..nb_d {
                        scratch.q8_packed_x[dst_off + i * g.m + mi] = scratch.q8_toks[tok * nb_d + i];
                    }
                }
            }
        }
        &r4_ptrs_dyn
    };

    const CHUNK_GU: usize = 64;
    const SUBS_PER_BLK: usize = QK_K / CHUNK_GU;
    struct R4GuCtx<'a> {
        groups: &'a [DsparkExpertGroup],
        r4_ptrs: &'a [DsparkR4ExpertPtrs],
        ff: usize,
        nb_d: usize,
        nb_ff: usize,
        clamp: f32,
        q8_toks_ptr: usize,
        q8_packed_x_ptr: usize,
        mid_f32_ptr: usize,
        q8_packed_mid_ptr: usize,
        gu_blk_done: &'a [std::sync::atomic::AtomicU8],
    }
    let gu_ctx = R4GuCtx {
        groups: &scratch.groups,
        r4_ptrs: r4_slice,
        ff,
        nb_d,
        nb_ff,
        clamp: clamp_exp,
        q8_toks_ptr: scratch.q8_toks.as_ptr() as usize,
        q8_packed_x_ptr: scratch.q8_packed_x.as_ptr() as usize,
        mid_f32_ptr: scratch.mid_f32.as_mut_ptr() as usize,
        q8_packed_mid_ptr: scratch.q8_packed_mid.as_mut_ptr() as usize,
        gu_blk_done: &scratch.gu_blk_done[..need_done],
    };
    pool.parallel_for(n_groups * nb_ff * SUBS_PER_BLK, &gu_ctx, |c, item| {
        let sub_per_grp = c.nb_ff * SUBS_PER_BLK;
        let gi = item / sub_per_grp;
        let rem = item - gi * sub_per_grp;
        let blk = rem / SUBS_PER_BLK;
        let sub = rem - blk * SUBS_PER_BLK;
        let g = &c.groups[gi];
        let rp = c.r4_ptrs[gi];
        let r0 = blk * QK_K + sub * CHUNK_GU;
        let r1 = r0 + CHUNK_GU;
        // SAFETY: each (gi, blk, sub) owns disjoint [r0..r1) mid_f32 slices; the final sub synchronizes via AcqRel before quantizing the 256-row block.
        unsafe {
            let x_packed = if g.m == 1 {
                (c.q8_toks_ptr as *const BlockQ8K).add(g.pairs[0].0 * c.nb_d)
            } else {
                (c.q8_packed_x_ptr as *const BlockQ8K).add(g.pair_off * c.nb_d)
            };
            let mut g_tmp_u = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
            let mut u_tmp_u = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
            let g_ptr = g_tmp_u.as_mut_ptr() as *mut f32;
            let u_ptr = u_tmp_u.as_mut_ptr() as *mut f32;
            matmul_q2_k_r4_packed_slice(
                rp.gate_ptr,
                c.nb_d,
                r0,
                r1,
                x_packed,
                g.m,
                g_ptr,
                CHUNK_GU,
            );
            matmul_q2_k_r4_packed_slice(
                rp.up_ptr,
                c.nb_d,
                r0,
                r1,
                x_packed,
                g.m,
                u_ptr,
                CHUNK_GU,
            );

            let g_tmp = core::slice::from_raw_parts_mut(g_ptr, g.m * CHUNK_GU);
            let u_tmp = core::slice::from_raw_parts(u_ptr, g.m * CHUNK_GU);
            let mid_f32 = c.mid_f32_ptr as *mut f32;
            for mi in 0..g.m {
                let g_sl = &mut g_tmp[mi * CHUNK_GU..(mi + 1) * CHUNK_GU];
                let u_sl = &u_tmp[mi * CHUNK_GU..(mi + 1) * CHUNK_GU];
                swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                core::ptr::copy_nonoverlapping(
                    g_sl.as_ptr(),
                    mid_f32.add((g.pair_off + mi) * c.ff + r0),
                    CHUNK_GU,
                );
            }
            if c.gu_blk_done[gi * c.nb_ff + blk]
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                == (SUBS_PER_BLK as u8 - 1)
            {
                let mid_base = (c.q8_packed_mid_ptr as *mut BlockQ8K)
                    .add(g.pair_off * c.nb_ff + blk * g.m);
                let blk_r0 = blk * QK_K;
                for mi in 0..g.m {
                    let row_sl = core::slice::from_raw_parts(
                        mid_f32.add((g.pair_off + mi) * c.ff + blk_r0),
                        QK_K,
                    );
                    let q_dst = &mut *mid_base.add(mi);
                    quantize_row_q8_k(row_sl, core::slice::from_mut(q_dst));
                }
            }
        }
    });

    const MAX_DN_CHUNK: usize = 128;
    const TARGET_DN_CHUNKS: usize = 48;
    let ng_d = (d / 4).max(1);
    let min_chunks = (d + MAX_DN_CHUNK - 1) / MAX_DN_CHUNK;
    let n_dn_chunks = min_chunks.max(TARGET_DN_CHUNKS).min(ng_d);
    let base_rg = ng_d / n_dn_chunks;
    let extra_rg = ng_d % n_dn_chunks;
    struct R4DnCtx<'a> {
        groups: &'a [DsparkExpertGroup],
        r4_ptrs: &'a [DsparkR4ExpertPtrs],
        b: usize,
        d: usize,
        nb_ff: usize,
        base_rg: usize,
        extra_rg: usize,
        q8_packed_mid_ptr: usize,
        out_ptr: usize,
    }
    let dn_ctx = R4DnCtx {
        groups: &scratch.groups,
        r4_ptrs: r4_slice,
        b,
        d,
        nb_ff,
        base_rg,
        extra_rg,
        q8_packed_mid_ptr: scratch.q8_packed_mid.as_ptr() as usize,
        out_ptr: out_acc.as_mut_ptr() as usize,
    };
    pool.parallel_for(n_dn_chunks, &dn_ctx, |c, ci| {
        let rg0 = ci * c.base_rg + ci.min(c.extra_rg);
        let rg1 = rg0 + c.base_rg + usize::from(ci < c.extra_rg);
        let r0 = rg0 * 4;
        let r1 = (rg1 * 4).min(c.d);
        let len = r1 - r0;
        let mut acc_u = core::mem::MaybeUninit::<[[f32; MAX_DN_CHUNK]; 8]>::uninit();
        let mut tmp_u = core::mem::MaybeUninit::<[f32; 8 * MAX_DN_CHUNK]>::uninit();
        let acc_base = acc_u.as_mut_ptr() as *mut f32;
        let tmp_ptr = tmp_u.as_mut_ptr() as *mut f32;
        // SAFETY: each chunk owns disjoint [r0..r1) rows across out_acc, zeros acc rows 0..c.b before accumulate, and reads immutable R4/mid_packed slices.
        unsafe {
            for t in 0..c.b {
                core::ptr::write_bytes(acc_base.add(t * MAX_DN_CHUNK), 0, len);
            }
            for (gi, g) in c.groups.iter().enumerate() {
                if gi + 1 < c.groups.len() {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let nxt = c.r4_ptrs[gi + 1].down_ptr.add(rg0 * c.nb_ff) as *const i8;
                        core::arch::x86_64::_mm_prefetch(nxt, core::arch::x86_64::_MM_HINT_T0);
                        core::arch::x86_64::_mm_prefetch(nxt.add(64), core::arch::x86_64::_MM_HINT_T0);
                        core::arch::x86_64::_mm_prefetch(nxt.add(128), core::arch::x86_64::_MM_HINT_T0);
                        core::arch::x86_64::_mm_prefetch(nxt.add(192), core::arch::x86_64::_MM_HINT_T0);
                    }
                }
                let rp = c.r4_ptrs[gi];
                let mid_packed = (c.q8_packed_mid_ptr as *const BlockQ8K).add(g.pair_off * c.nb_ff);
                matmul_q2_k_r4_packed_slice(
                    rp.down_ptr,
                    c.nb_ff,
                    r0,
                    r1,
                    mid_packed,
                    g.m,
                    tmp_ptr,
                    MAX_DN_CHUNK,
                );
                for mi in 0..g.m {
                    let (tok, w) = g.pairs[mi];
                    fmadd_scaled_f32(
                        acc_base.add(tok * MAX_DN_CHUNK),
                        tmp_ptr.add(mi * MAX_DN_CHUNK),
                        w,
                        len,
                    );
                }
            }
            let out_p = c.out_ptr as *mut f32;
            for t in 0..c.b {
                core::ptr::copy_nonoverlapping(
                    acc_base.add(t * MAX_DN_CHUNK),
                    out_p.add(t * c.d + r0),
                    len,
                );
            }
        }
    });

    n_groups
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_dspark_layer_q2_k_moe(
    pool: &Dsv41CpuPool,
    d: usize,
    ff: usize,
    routed: &LayerMoERef,
    clamp_exp: f32,
    q8_toks: &[Vec<BlockQ8K>],
    groups: &[(usize, Vec<(usize, f32)>)],
    out_acc: &mut [f32],
) -> Result<(), String> {
    if groups.is_empty() {
        return Ok(());
    }
    let gate_rb = routed.gate_ty.nbytes(d).map_err(|e| e.to_string())?;
    let up_rb = routed.up_ty.nbytes(d).map_err(|e| e.to_string())?;
    let down_rb = routed.down_ty.nbytes(ff).map_err(|e| e.to_string())?;
    let nb_ff = ff / QK_K;
    let use_vnni = has_avx512_vnni_cached();

    let n_groups = groups.len();
    let mut tok_offsets = Vec::with_capacity(n_groups + 1);
    let mut total_pairs = 0usize;
    for (_, pairs) in groups {
        tok_offsets.push(total_pairs);
        total_pairs += pairs.len();
    }
    tok_offsets.push(total_pairs);

    let mut hidden_all = vec![0.0f32; total_pairs * ff];
    const GU_RB: usize = 32;
    let gu_chunks_per_exp = (ff + GU_RB - 1) / GU_RB;
    let total_gu_tasks = n_groups * gu_chunks_per_exp;

    struct LayerGuCtx<'a> {
        ff: usize,
        gate_ptr: usize,
        gate_mat_bytes: usize,
        gate_rb: usize,
        up_ptr: usize,
        up_mat_bytes: usize,
        up_rb: usize,
        clamp: f32,
        use_vnni: bool,
        gu_chunks_per_exp: usize,
        q8_toks: &'a [Vec<BlockQ8K>],
        groups: &'a [(usize, Vec<(usize, f32)>)],
        tok_offsets: &'a [usize],
        hidden_ptr: usize,
    }
    let gu_ctx = LayerGuCtx {
        ff,
        gate_ptr: routed.gate_ptr as usize,
        gate_mat_bytes: routed.gate_mat_bytes,
        gate_rb,
        up_ptr: routed.up_ptr as usize,
        up_mat_bytes: routed.up_mat_bytes,
        up_rb,
        clamp: clamp_exp,
        use_vnni,
        gu_chunks_per_exp,
        q8_toks,
        groups,
        tok_offsets: &tok_offsets,
        hidden_ptr: hidden_all.as_mut_ptr() as usize,
    };

    pool.parallel_for(total_gu_tasks, &gu_ctx, |ctx, task_idx| {
        let gi = task_idx / ctx.gu_chunks_per_exp;
        let ci = task_idx - gi * ctx.gu_chunks_per_exp;
        let r0 = ci * GU_RB;
        let r1 = (r0 + GU_RB).min(ctx.ff);
        let (eid, ref pairs) = ctx.groups[gi];
        let m = pairs.len();
        let mut y_arr: [&[BlockQ8K]; 8] = [ctx.q8_toks[0].as_slice(); 8];
        for (mi, &(t, _)) in pairs.iter().enumerate() {
            y_arr[mi] = ctx.q8_toks[t].as_slice();
        }
        let y_refs = &y_arr[..m];
        let g_base = (ctx.gate_ptr as *const u8).wrapping_add(eid * ctx.gate_mat_bytes);
        let u_base = (ctx.up_ptr as *const u8).wrapping_add(eid * ctx.up_mat_bytes);
        let h_base = (ctx.hidden_ptr as *mut f32).wrapping_add(ctx.tok_offsets[gi] * ctx.ff);
        for r in r0..r1 {
            let mut g_tmp = [0.0f32; 8];
            let mut u_tmp = [0.0f32; 8];
            // SAFETY: gate_ptr and up_ptr point into live routed weight mmap covering r * rb + rb bytes.
            let (g_row, u_row) = unsafe {
                (
                    core::slice::from_raw_parts(g_base.add(r * ctx.gate_rb), ctx.gate_rb),
                    core::slice::from_raw_parts(u_base.add(r * ctx.up_rb), ctx.up_rb),
                )
            };
            #[cfg(target_arch = "x86_64")]
            if ctx.use_vnni {
                // SAFETY: ctx.use_vnni verified AVX-512 VNNI/F16C/FMA CPU support and slice bounds match.
                unsafe {
                    dot_q2_k_q8_k_mt_avx512vnni(g_row, y_refs, &mut g_tmp[..m]);
                    dot_q2_k_q8_k_mt_avx512vnni(u_row, y_refs, &mut u_tmp[..m]);
                }
            } else {
                dot_q2_k_q8_k_mt_scalar(g_row, y_refs, &mut g_tmp[..m]);
                dot_q2_k_q8_k_mt_scalar(u_row, y_refs, &mut u_tmp[..m]);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = ctx.use_vnni;
                dot_q2_k_q8_k_mt_scalar(g_row, y_refs, &mut g_tmp[..m]);
                dot_q2_k_q8_k_mt_scalar(u_row, y_refs, &mut u_tmp[..m]);
            }
            for mi in 0..m {
                let g = g_tmp[mi];
                let silu = (g / (1.0 + (-g).exp())).min(ctx.clamp);
                let u = u_tmp[mi].clamp(-ctx.clamp, ctx.clamp);
                // SAFETY: each (gi, r) task writes disjoint hidden_all slots across mi in 0..m.
                unsafe {
                    *h_base.add(mi * ctx.ff + r) = silu * u;
                }
            }
        }
    });

    let mut y_mid_all = vec![vec![BlockQ8K::default(); nb_ff]; total_pairs];
    for p in 0..total_pairs {
        quantize_row_q8_k(&hidden_all[p * ff..(p + 1) * ff], &mut y_mid_all[p]);
    }

    let mut exp_out_all = vec![0.0f32; total_pairs * d];
    const DN_RB: usize = 32;
    let dn_chunks_per_exp = (d + DN_RB - 1) / DN_RB;
    let total_dn_tasks = n_groups * dn_chunks_per_exp;

    struct LayerDnCtx<'a> {
        d: usize,
        down_ptr: usize,
        down_mat_bytes: usize,
        down_rb: usize,
        use_vnni: bool,
        dn_chunks_per_exp: usize,
        y_mid_all: &'a [Vec<BlockQ8K>],
        groups: &'a [(usize, Vec<(usize, f32)>)],
        tok_offsets: &'a [usize],
        exp_out_ptr: usize,
    }
    let dn_ctx = LayerDnCtx {
        d,
        down_ptr: routed.down_ptr as usize,
        down_mat_bytes: routed.down_mat_bytes,
        down_rb,
        use_vnni,
        dn_chunks_per_exp,
        y_mid_all: &y_mid_all,
        groups,
        tok_offsets: &tok_offsets,
        exp_out_ptr: exp_out_all.as_mut_ptr() as usize,
    };

    pool.parallel_for(total_dn_tasks, &dn_ctx, |ctx, task_idx| {
        let gi = task_idx / ctx.dn_chunks_per_exp;
        let ci = task_idx - gi * ctx.dn_chunks_per_exp;
        let r0 = ci * DN_RB;
        let r1 = (r0 + DN_RB).min(ctx.d);
        let (eid, ref pairs) = ctx.groups[gi];
        let m = pairs.len();
        let off = ctx.tok_offsets[gi];
        let mut y_arr: [&[BlockQ8K]; 8] = [ctx.y_mid_all[0].as_slice(); 8];
        for mi in 0..m {
            y_arr[mi] = ctx.y_mid_all[off + mi].as_slice();
        }
        let y_refs = &y_arr[..m];
        let d_base = (ctx.down_ptr as *const u8).wrapping_add(eid * ctx.down_mat_bytes);
        let o_base = (ctx.exp_out_ptr as *mut f32).wrapping_add(off * ctx.d);
        for r in r0..r1 {
            let mut d_tmp = [0.0f32; 8];
            // SAFETY: down_ptr points into live routed weight mmap covering r * down_rb + down_rb bytes.
            let d_row = unsafe { core::slice::from_raw_parts(d_base.add(r * ctx.down_rb), ctx.down_rb) };
            #[cfg(target_arch = "x86_64")]
            if ctx.use_vnni {
                // SAFETY: ctx.use_vnni verified AVX-512 VNNI/F16C/FMA CPU support and slice bounds match.
                unsafe {
                    dot_q2_k_q8_k_mt_avx512vnni(d_row, y_refs, &mut d_tmp[..m]);
                }
            } else {
                dot_q2_k_q8_k_mt_scalar(d_row, y_refs, &mut d_tmp[..m]);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = ctx.use_vnni;
                dot_q2_k_q8_k_mt_scalar(d_row, y_refs, &mut d_tmp[..m]);
            }
            for mi in 0..m {
                // SAFETY: each (gi, r) task writes disjoint exp_out_all slots across mi in 0..m.
                unsafe {
                    *o_base.add(mi * ctx.d + r) = d_tmp[mi];
                }
            }
        }
    });

    for (gi, (_, pairs)) in groups.iter().enumerate() {
        let off = tok_offsets[gi];
        for (mi, &(t, w)) in pairs.iter().enumerate() {
            let dst = &mut out_acc[t * d..(t + 1) * d];
            let src = &exp_out_all[(off + mi) * d..(off + mi + 1) * d];
            for i in 0..d {
                dst[i] += w * src[i];
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn eval_routed_expert_dspark_mt(
    pool: &Dsv41CpuPool,
    n_embd: usize,
    n_ff: usize,
    gate_ty: GgmlType,
    gate_exp_bytes: &[u8],
    up_ty: GgmlType,
    up_exp_bytes: &[u8],
    down_ty: GgmlType,
    down_exp_bytes: &[u8],
    clamp_limit: f32,
    y_in: &[Vec<BlockQ8K>],
    out_down: &mut [f32],
) -> Result<(), String> {
    if gate_ty != GgmlType::Q2_K && up_ty != GgmlType::Q2_K && down_ty != GgmlType::Q2_K {
        eval_routed_expert_mt(
            pool,
            n_embd,
            n_ff,
            gate_ty,
            gate_exp_bytes,
            up_ty,
            up_exp_bytes,
            down_ty,
            down_exp_bytes,
            clamp_limit,
            y_in,
            out_down,
        );
        return Ok(());
    }

    let m = y_in.len();
    if m == 0 || m > 8 {
        return Err(format!("eval_routed_expert_dspark_mt: invalid m={m}"));
    }
    if out_down.len() != m * n_embd {
        return Err(format!(
            "eval_routed_expert_dspark_mt: out_down len {} != {}",
            out_down.len(),
            m * n_embd
        ));
    }

    let gate_rb = gate_ty.nbytes(n_embd).map_err(|e| e.to_string())?;
    let up_rb = up_ty.nbytes(n_embd).map_err(|e| e.to_string())?;
    let down_rb = down_ty.nbytes(n_ff).map_err(|e| e.to_string())?;
    let nb_ff = n_ff / QK_K;
    let y_refs: Vec<&[BlockQ8K]> = y_in.iter().map(|v| v.as_slice()).collect();

    let mut hidden = vec![0.0f32; m * n_ff];
    const RB: usize = 64;
    let n_gu_chunks = (n_ff + RB - 1) / RB;

    struct GuCtx<'a> {
        n_ff: usize,
        gate_ty: GgmlType,
        gate_bytes: &'a [u8],
        gate_rb: usize,
        up_ty: GgmlType,
        up_bytes: &'a [u8],
        up_rb: usize,
        y_refs: &'a [&'a [BlockQ8K]],
        clamp: f32,
        hidden_ptr: usize,
    }
    let gu_ctx = GuCtx {
        n_ff,
        gate_ty,
        gate_bytes: gate_exp_bytes,
        gate_rb,
        up_ty,
        up_bytes: up_exp_bytes,
        up_rb,
        y_refs: &y_refs,
        clamp: clamp_limit,
        hidden_ptr: hidden.as_mut_ptr() as usize,
    };

    pool.parallel_for(n_gu_chunks, &gu_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_ff);
        let m = ctx.y_refs.len();
        let h_ptr = ctx.hidden_ptr as *mut f32;
        for r in r0..r1 {
            let mut g_tmp = [0.0f32; 8];
            let mut u_tmp = [0.0f32; 8];
            let g_row = &ctx.gate_bytes[r * ctx.gate_rb..(r + 1) * ctx.gate_rb];
            let u_row = &ctx.up_bytes[r * ctx.up_rb..(r + 1) * ctx.up_rb];
            if ctx.gate_ty == GgmlType::Q2_K {
                dot_q2_k_q8_k_mt(g_row, ctx.y_refs, &mut g_tmp[..m]);
            } else {
                crate::cpu_iq::dot_row_mt(ctx.gate_ty, g_row, ctx.y_refs, &mut g_tmp[..m]);
            }
            if ctx.up_ty == GgmlType::Q2_K {
                dot_q2_k_q8_k_mt(u_row, ctx.y_refs, &mut u_tmp[..m]);
            } else {
                crate::cpu_iq::dot_row_mt(ctx.up_ty, u_row, ctx.y_refs, &mut u_tmp[..m]);
            }
            for t in 0..m {
                let g = g_tmp[t];
                let silu = (g / (1.0 + (-g).exp())).min(ctx.clamp);
                let u = u_tmp[t].clamp(-ctx.clamp, ctx.clamp);
                // SAFETY: each chunk owns disjoint row range [r0..r1) across hidden buffer.
                unsafe {
                    *h_ptr.add(t * ctx.n_ff + r) = silu * u;
                }
            }
        }
    });

    let mut y_mid = vec![vec![BlockQ8K::default(); nb_ff]; m];
    for t in 0..m {
        quantize_row_q8_k(&hidden[t * n_ff..(t + 1) * n_ff], &mut y_mid[t]);
    }
    let mid_refs: Vec<&[BlockQ8K]> = y_mid.iter().map(|v| v.as_slice()).collect();

    const DRB: usize = 64;
    let n_dn_chunks = (n_embd + DRB - 1) / DRB;
    struct DnCtx<'a> {
        n_embd: usize,
        down_ty: GgmlType,
        down_bytes: &'a [u8],
        down_rb: usize,
        mid_refs: &'a [&'a [BlockQ8K]],
        out_ptr: usize,
    }
    let dn_ctx = DnCtx {
        n_embd,
        down_ty,
        down_bytes: down_exp_bytes,
        down_rb,
        mid_refs: &mid_refs,
        out_ptr: out_down.as_mut_ptr() as usize,
    };

    pool.parallel_for(n_dn_chunks, &dn_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * DRB;
        let r1 = (r0 + DRB).min(ctx.n_embd);
        let m = ctx.mid_refs.len();
        let o_ptr = ctx.out_ptr as *mut f32;
        for r in r0..r1 {
            let mut d_tmp = [0.0f32; 8];
            let d_row = &ctx.down_bytes[r * ctx.down_rb..(r + 1) * ctx.down_rb];
            if ctx.down_ty == GgmlType::Q2_K {
                dot_q2_k_q8_k_mt(d_row, ctx.mid_refs, &mut d_tmp[..m]);
            } else {
                crate::cpu_iq::dot_row_mt(ctx.down_ty, d_row, ctx.mid_refs, &mut d_tmp[..m]);
            }
            for t in 0..m {
                // SAFETY: each chunk owns disjoint row range [r0..r1) across out_down buffer.
                unsafe {
                    *o_ptr.add(t * ctx.n_embd + r) = d_tmp[t];
                }
            }
        }
    });

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn eval_dspark_q2_k_layer_raw_and_r4(
    d: usize,
    ff: usize,
    n_exp: usize,
    b: usize,
    top_k: usize,
    clamp: f32,
    gate_all: &[u8],
    up_all: &[u8],
    down_all: &[u8],
    host_cur: &[f32],
    host_ids: &[u32],
    host_wts: &[f32],
    pool: &Dsv41CpuPool,
) -> Result<(usize, Vec<f32>, Vec<f32>), String> {
    if d == 0 || ff == 0 || d % QK_K != 0 || ff % QK_K != 0 || n_exp == 0 || b == 0 || b > 8 || top_k == 0 {
        return Err(format!(
            "invalid DSpark Q2_K layer dims d={d} ff={ff} n_exp={n_exp} b={b} top_k={top_k}"
        ));
    }
    let nb_d = d / QK_K;
    let nb_ff = ff / QK_K;
    let g_mat_bytes = ff * nb_d * BLOCK_Q2_K_BYTES;
    let d_mat_bytes = d * nb_ff * BLOCK_Q2_K_BYTES;
    if gate_all.len() < n_exp * g_mat_bytes
        || up_all.len() < n_exp * g_mat_bytes
        || down_all.len() < n_exp * d_mat_bytes
    {
        return Err(format!(
            "DSpark Q2_K weight buffer too small: gate={}/{} up={}/{} down={}/{}",
            gate_all.len(),
            n_exp * g_mat_bytes,
            up_all.len(),
            n_exp * g_mat_bytes,
            down_all.len(),
            n_exp * d_mat_bytes
        ));
    }
    if host_cur.len() != b * d || host_ids.len() != b * top_k || host_wts.len() != b * top_k {
        return Err(format!(
            "DSpark Q2_K input mismatch: cur={} (exp {}), ids={} wts={} (exp {})",
            host_cur.len(),
            b * d,
            host_ids.len(),
            host_wts.len(),
            b * top_k
        ));
    }
    for &eid in host_ids {
        if (eid as usize) >= n_exp {
            return Err(format!("DSpark Q2_K expert id {eid} >= {n_exp}"));
        }
    }

    let routed = LayerMoERef {
        gate_ptr: gate_all.as_ptr(),
        gate_ty: GgmlType::Q2_K,
        gate_mat_bytes: g_mat_bytes,
        gate_fd: -1,
        gate_file_off: 0,
        up_ptr: up_all.as_ptr(),
        up_ty: GgmlType::Q2_K,
        up_mat_bytes: g_mat_bytes,
        up_fd: -1,
        up_file_off: 0,
        down_ptr: down_all.as_ptr(),
        down_ty: GgmlType::Q2_K,
        down_mat_bytes: d_mat_bytes,
        down_fd: -1,
        down_file_off: 0,
    };
    let dummy_dev = DsparkDevTensor {
        buf_idx: 0,
        ty: GgmlType::F32,
        nbytes: 0,
        is_q8_0_soa: false,
    };
    let layer = DsparkDeviceLayer {
        attn_norm: dummy_dev,
        attn_sinks: dummy_dev,
        wq_a: dummy_dev,
        attn_q_a_norm: dummy_dev,
        wq_b: dummy_dev,
        wkv: dummy_dev,
        attn_kv_a_norm: dummy_dev,
        wo_a: dummy_dev,
        wo_b: dummy_dev,
        hc_attn_fn: dummy_dev,
        hc_attn_base: dummy_dev,
        hc_attn_scale: dummy_dev,
        hc_ffn_fn: dummy_dev,
        hc_ffn_base: dummy_dev,
        hc_ffn_scale: dummy_dev,
        ffn_norm: dummy_dev,
        ffn_gate_inp: dummy_dev,
        exp_probs_b: dummy_dev,
        ffn_gate_shexp: dummy_dev,
        ffn_up_shexp: dummy_dev,
        ffn_down_shexp: dummy_dev,
        routed_cpu: LayerMoERef {
            gate_ptr: routed.gate_ptr,
            gate_ty: routed.gate_ty,
            gate_mat_bytes: routed.gate_mat_bytes,
            gate_fd: -1,
            gate_file_off: 0,
            up_ptr: routed.up_ptr,
            up_ty: routed.up_ty,
            up_mat_bytes: routed.up_mat_bytes,
            up_fd: -1,
            up_file_off: 0,
            down_ptr: routed.down_ptr,
            down_ty: routed.down_ty,
            down_mat_bytes: routed.down_mat_bytes,
            down_fd: -1,
            down_file_off: 0,
        },
    };
    let r4_cache = DsparkQ2KR4Cache::build_all(&[layer], n_exp, d, ff, pool, false, None)
        .ok_or_else(|| "failed building DsparkQ2KR4Cache".to_string())?;
    let mut scratch = DsparkCpuMoeScratch::new(b, top_k, d, ff);

    let mut q8_toks = vec![vec![BlockQ8K::default(); nb_d]; b];
    for t in 0..b {
        quantize_row_q8_k(&host_cur[t * d..(t + 1) * d], &mut q8_toks[t]);
    }
    let mut groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    for t in 0..b {
        for k in 0..top_k {
            let e = host_ids[t * top_k + k] as usize;
            let w = host_wts[t * top_k + k];
            if let Some((_, list)) = groups.iter_mut().find(|(id, _)| *id == e) {
                list.push((t, w));
            } else {
                groups.push((e, vec![(t, w)]));
            }
        }
    }
    let mut out_raw = vec![0.0f32; b * d];
    eval_dspark_layer_q2_k_moe(pool, d, ff, &routed, clamp, &q8_toks, &groups, &mut out_raw)?;

    let mut out_r4 = vec![0.0f32; b * d];
    let uniq = eval_dspark_layer_q2_k_r4_moe(
        pool,
        0,
        b,
        d,
        ff,
        top_k,
        clamp,
        host_cur,
        host_ids,
        host_wts,
        &r4_cache,
        &mut scratch,
        &mut out_r4,
    );
    Ok((uniq, out_raw, out_r4))
}
