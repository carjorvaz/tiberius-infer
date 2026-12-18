use std::collections::BTreeMap;

use ti_cpu::worker_pool::PinnedWorkerPool;

use crate::config::{
    RouterBiasSpace, NEMOCHONK_RELU2_TANH_CLAMP, NEMOCHONK_ROUTER_NORM_EPS,
};
use crate::quants::{
    axpy_f32, matmul_mxfp4_r4_f32_exact, matmul_mxfp4_r4_q8_1, quantize_row_q8_1,
    relu2_tanh_clamp_inplace, sigmoid_f32, BlockQ8_1, QK_MXFP4,
};
use crate::repack_r4::{
    ColMajorMxfp4WDown, Mxfp4R4Matrix, NemochonkArenaExpertView, NemochonkCpuArena,
    SparseWDownStats,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuMoePrecision {
    FastQ8_1,
    ExactF32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuMoeDispatchStats {
    pub experts_evaluated: usize,
    pub tokens_evaluated: usize,
    pub wdown_stats: SparseWDownStats,
}

impl CpuMoeDispatchStats {
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.experts_evaluated += other.experts_evaluated;
        self.tokens_evaluated += other.tokens_evaluated;
        self.wdown_stats.total_cols += other.wdown_stats.total_cols;
        self.wdown_stats.active_cols += other.wdown_stats.active_cols;
        self.wdown_stats.skipped_cols += other.wdown_stats.skipped_cols;
        self.wdown_stats.bytes_read += other.wdown_stats.bytes_read;
        self.wdown_stats.dense_bytes += other.wdown_stats.dense_bytes;
    }
}

pub fn route_nemochonk_topk(
    logits: &[f32],
    bias: &[f32],
    bias_space: RouterBiasSpace,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    out: &mut [(usize, f32)],
) -> Result<(), String> {
    let n = logits.len();
    if n == 0 || top_k == 0 || top_k > n {
        return Err(format!(
            "invalid NemoChonk router dims: n_expert={n} top_k={top_k}"
        ));
    }
    if bias.len() != n {
        return Err(format!(
            "NemoChonk router bias len {} != n_expert {n}",
            bias.len()
        ));
    }
    if out.len() != top_k {
        return Err(format!(
            "NemoChonk router out len {} != top_k {top_k}",
            out.len()
        ));
    }
    if !routed_scaling_factor.is_finite() {
        return Err(format!(
            "NemoChonk router non-finite routed_scaling_factor {routed_scaling_factor}"
        ));
    }

    const STACK_TOPK_MAX: usize = 32;
    let mut stack_best = [(0usize, f64::NEG_INFINITY, 0.0f64); STACK_TOPK_MAX];
    let mut heap_best: Vec<(usize, f64, f64)>;
    let best: &mut [(usize, f64, f64)] = if top_k <= STACK_TOPK_MAX {
        &mut stack_best[..top_k]
    } else {
        heap_best = vec![(0usize, f64::NEG_INFINITY, 0.0f64); top_k];
        &mut heap_best[..top_k]
    };

    let mut filled = 0usize;
    for e in 0..n {
        let logit = logits[e];
        let prob = sigmoid_f32(logit) as f64;
        let sel = match bias_space {
            RouterBiasSpace::Score => prob + (bias[e] as f64),
            RouterBiasSpace::Logit => (logit as f64) + (bias[e] as f64),
        };
        let is_better = |a_sel: f64, a_id: usize, b_sel: f64, b_id: usize| -> bool {
            match a_sel.total_cmp(&b_sel) {
                core::cmp::Ordering::Greater => true,
                core::cmp::Ordering::Less => false,
                core::cmp::Ordering::Equal => a_id < b_id,
            }
        };

        if filled < top_k {
            let mut pos = filled;
            while pos > 0 && is_better(sel, e, best[pos - 1].1, best[pos - 1].0) {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (e, sel, prob);
            filled += 1;
        } else if is_better(sel, e, best[top_k - 1].1, best[top_k - 1].0) {
            let mut pos = top_k - 1;
            while pos > 0 && is_better(sel, e, best[pos - 1].1, best[pos - 1].0) {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (e, sel, prob);
        }
    }

    let scale = if norm_topk_prob {
        let mut sum_w = 0.0f64;
        for item in best.iter() {
            sum_w += item.2;
        }
        let denom = sum_w.max(NEMOCHONK_ROUTER_NORM_EPS as f64);
        (routed_scaling_factor as f64) / denom
    } else {
        routed_scaling_factor as f64
    };

    for j in 0..top_k {
        out[j] = (best[j].0, (best[j].2 * scale) as f32);
    }
    Ok(())
}

pub fn route_nemochonk_topk_vec(
    logits: &[f32],
    bias: &[f32],
    bias_space: RouterBiasSpace,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<Vec<(usize, f32)>, String> {
    let mut out = vec![(0usize, 0.0f32); top_k];
    route_nemochonk_topk(
        logits,
        bias,
        bias_space,
        top_k,
        norm_topk_prob,
        routed_scaling_factor,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_routed_expert_m1(
    expert: NemochonkArenaExpertView<'_>,
    z: &[f32],
    z_q8: &[BlockQ8_1],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_buf: &mut [f32],
    out_buf: &mut [f32],
) -> Result<SparseWDownStats, String> {
    let dl = expert.latent_dim;
    let fe = expert.inter_dim;
    if z.len() != dl || inter_buf.len() != fe || out_buf.len() != dl {
        return Err(format!(
            "eval_routed_expert_m1 dim mismatch: z={} (exp {dl}) inter={} (exp {fe}) out={} (exp {dl})",
            z.len(),
            inter_buf.len(),
            out_buf.len()
        ));
    }
    let nb = dl / QK_MXFP4;
    match precision {
        CpuMoePrecision::FastQ8_1 => {
            matmul_mxfp4_r4_q8_1(expert.w_up_r4, fe, nb, 0, fe, z_q8, 1, inter_buf, fe)?;
        }
        CpuMoePrecision::ExactF32 => {
            matmul_mxfp4_r4_f32_exact(expert.w_up_r4, fe, nb, 0, fe, z, inter_buf)?;
        }
    }
    let _active = relu2_tanh_clamp_inplace(inter_buf, relu2_clamp);
    expert.w_down_col.sparse_matvec_into(inter_buf, out_buf)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_owned_expert_m1(
    w_up: &Mxfp4R4Matrix,
    w_down: &ColMajorMxfp4WDown,
    z: &[f32],
    z_q8: &mut [BlockQ8_1],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_buf: &mut [f32],
    out_buf: &mut [f32],
) -> Result<SparseWDownStats, String> {
    if w_up.cols != w_down.out_dim || w_up.rows != w_down.inter_dim {
        return Err(format!(
            "eval_owned_expert_m1 matrix shape mismatch: up={}x{} down={}x{}",
            w_up.rows, w_up.cols, w_down.out_dim, w_down.inter_dim
        ));
    }
    if matches!(precision, CpuMoePrecision::FastQ8_1) {
        quantize_row_q8_1(z, z_q8)?;
    }
    let view = NemochonkArenaExpertView {
        latent_dim: w_up.cols,
        inter_dim: w_up.rows,
        w_up_r4: &w_up.blocks,
        w_down_col: w_down.as_view(),
    };
    eval_routed_expert_m1(view, z, z_q8, precision, relu2_clamp, inter_buf, out_buf)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_routed_expert_batch(
    expert: NemochonkArenaExpertView<'_>,
    z_rows: &[f32],
    z_q8_rows: &[BlockQ8_1],
    m: usize,
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_rows: &mut [f32],
    out_rows: &mut [f32],
) -> Result<SparseWDownStats, String> {
    if m == 0 {
        return Ok(SparseWDownStats::default());
    }
    let dl = expert.latent_dim;
    let fe = expert.inter_dim;
    if z_rows.len() < m * dl || inter_rows.len() < m * fe || out_rows.len() < m * dl {
        return Err("eval_routed_expert_batch buffer too small".to_string());
    }
    let nb = dl / QK_MXFP4;
    match precision {
        CpuMoePrecision::FastQ8_1 => {
            matmul_mxfp4_r4_q8_1(
                expert.w_up_r4,
                fe,
                nb,
                0,
                fe,
                z_q8_rows,
                m,
                inter_rows,
                fe,
            )?;
        }
        CpuMoePrecision::ExactF32 => {
            for t in 0..m {
                matmul_mxfp4_r4_f32_exact(
                    expert.w_up_r4,
                    fe,
                    nb,
                    0,
                    fe,
                    &z_rows[t * dl..(t + 1) * dl],
                    &mut inter_rows[t * fe..(t + 1) * fe],
                )?;
            }
        }
    }
    let _active = relu2_tanh_clamp_inplace(&mut inter_rows[..m * fe], relu2_clamp);
    out_rows[..m * dl].fill(0.0);
    let ones_stack = [1.0f32; 8];
    let ones_heap: Vec<f32>;
    let unit_weights: &[f32] = if m <= ones_stack.len() {
        &ones_stack[..m]
    } else {
        ones_heap = vec![1.0f32; m];
        &ones_heap
    };
    expert.w_down_col.sparse_matmul_accumulate_batch(
        &inter_rows[..m * fe],
        unit_weights,
        m,
        &mut out_rows[..m * dl],
        dl,
    )
}

#[derive(Clone, Debug)]
pub struct CpuMoeScratch {
    pub latent_dim: usize,
    pub inter_dim: usize,
    pub max_slots: usize,
    pub q8_z: Vec<BlockQ8_1>,
    pub slot_inter: Vec<f32>,
    pub slot_out: Vec<f32>,
    pub slot_stats: Vec<SparseWDownStats>,
    pub slot_errs: Vec<Option<String>>,
}

impl CpuMoeScratch {
    pub fn new(latent_dim: usize, inter_dim: usize, max_slots: usize) -> Result<Self, String> {
        if latent_dim == 0 || latent_dim % QK_MXFP4 != 0 || inter_dim == 0 || max_slots == 0 {
            return Err(format!(
                "invalid CpuMoeScratch dims: dl={latent_dim} fe={inter_dim} slots={max_slots}"
            ));
        }
        let nb = latent_dim / QK_MXFP4;
        Ok(Self {
            latent_dim,
            inter_dim,
            max_slots,
            q8_z: vec![BlockQ8_1::default(); nb],
            slot_inter: vec![0.0f32; max_slots * inter_dim],
            slot_out: vec![0.0f32; max_slots * latent_dim],
            slot_stats: vec![SparseWDownStats::default(); max_slots],
            slot_errs: vec![None; max_slots],
        })
    }

    pub fn ensure_slots(&mut self, slots: usize) {
        if slots > self.max_slots {
            self.max_slots = slots;
            self.slot_inter.resize(slots * self.inter_dim, 0.0);
            self.slot_out.resize(slots * self.latent_dim, 0.0);
            self.slot_stats.resize(slots, SparseWDownStats::default());
            self.slot_errs.resize(slots, None);
        }
    }
}

struct SyncMutPtr<T>(*mut T);

// SAFETY: Parallel workers access strictly disjoint element ranges indexed by unique job IDs under parallel_for.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

#[derive(Clone, Copy, Debug)]
pub struct NemochonkCpuMoeDispatcher {
    pub precision: CpuMoePrecision,
    pub relu2_clamp: f32,
}

impl Default for NemochonkCpuMoeDispatcher {
    fn default() -> Self {
        Self {
            precision: CpuMoePrecision::FastQ8_1,
            relu2_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
        }
    }
}

impl NemochonkCpuMoeDispatcher {
    #[inline]
    pub const fn new(precision: CpuMoePrecision, relu2_clamp: f32) -> Self {
        Self {
            precision,
            relu2_clamp,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_m1(
        &self,
        arena: &NemochonkCpuArena,
        layer: usize,
        z: &[f32],
        experts: &[(usize, f32)],
        y_lat_out: &mut [f32],
        accumulate: bool,
        scratch: &mut CpuMoeScratch,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<CpuMoeDispatchStats, String> {
        let dl = scratch.latent_dim;
        let fe = scratch.inter_dim;
        if z.len() != dl || y_lat_out.len() != dl {
            return Err(format!(
                "dispatch_m1 dim mismatch: z={} out={} expected {dl}",
                z.len(),
                y_lat_out.len()
            ));
        }
        if !accumulate {
            y_lat_out.fill(0.0);
        }
        if experts.is_empty() {
            return Ok(CpuMoeDispatchStats::default());
        }

        let k = experts.len();
        scratch.ensure_slots(k);
        if matches!(self.precision, CpuMoePrecision::FastQ8_1) {
            quantize_row_q8_1(z, &mut scratch.q8_z)?;
        }

        if let Some(p) = pool.filter(|p| p.n_threads() > 1 && k > 1) {
            for e in &mut scratch.slot_errs[..k] {
                *e = None;
            }

            struct ParM1Ctx<'a> {
                arena: &'a NemochonkCpuArena,
                layer: usize,
                z: &'a [f32],
                z_q8: &'a [BlockQ8_1],
                experts: &'a [(usize, f32)],
                precision: CpuMoePrecision,
                relu2_clamp: f32,
                dl: usize,
                fe: usize,
                inter_ptr: SyncMutPtr<f32>,
                out_ptr: SyncMutPtr<f32>,
                stats_ptr: SyncMutPtr<SparseWDownStats>,
                errs_ptr: SyncMutPtr<Option<String>>,
            }

            fn worker_m1(ctx: &ParM1Ctx<'_>, slot: usize) {
                let (eid, _) = ctx.experts[slot];
                let Some(view) = ctx.arena.get_expert(ctx.layer, eid) else {
                    // SAFETY: Unique slot in 0..k guarantees exclusive mutable access to errs_ptr[slot].
                    unsafe {
                        *ctx.errs_ptr.0.add(slot) = Some(format!(
                            "missing expert (layer={}, eid={eid}) in NemochonkCpuArena",
                            ctx.layer
                        ));
                    }
                    return;
                };
                // SAFETY: Unique slot in 0..k references disjoint [slot*fe .. (slot+1)*fe] and [slot*dl .. (slot+1)*dl] slices.
                let (inter_sl, out_sl) = unsafe {
                    (
                        core::slice::from_raw_parts_mut(ctx.inter_ptr.0.add(slot * ctx.fe), ctx.fe),
                        core::slice::from_raw_parts_mut(ctx.out_ptr.0.add(slot * ctx.dl), ctx.dl),
                    )
                };
                match eval_routed_expert_m1(
                    view,
                    ctx.z,
                    ctx.z_q8,
                    ctx.precision,
                    ctx.relu2_clamp,
                    inter_sl,
                    out_sl,
                ) {
                    Ok(st) => {
                        // SAFETY: Unique slot in 0..k guarantees exclusive write to stats_ptr[slot].
                        unsafe {
                            *ctx.stats_ptr.0.add(slot) = st;
                        }
                    }
                    Err(e) => {
                        // SAFETY: Unique slot in 0..k guarantees exclusive write to errs_ptr[slot].
                        unsafe {
                            *ctx.errs_ptr.0.add(slot) = Some(e);
                        }
                    }
                }
            }

            let ctx = ParM1Ctx {
                arena,
                layer,
                z,
                z_q8: &scratch.q8_z,
                experts,
                precision: self.precision,
                relu2_clamp: self.relu2_clamp,
                dl,
                fe,
                inter_ptr: SyncMutPtr(scratch.slot_inter.as_mut_ptr()),
                out_ptr: SyncMutPtr(scratch.slot_out.as_mut_ptr()),
                stats_ptr: SyncMutPtr(scratch.slot_stats.as_mut_ptr()),
                errs_ptr: SyncMutPtr(scratch.slot_errs.as_mut_ptr()),
            };
            p.parallel_for(k, &ctx, worker_m1);

            for e in &mut scratch.slot_errs[..k] {
                if let Some(err) = e.take() {
                    return Err(err);
                }
            }
        } else {
            for (slot, &(eid, _)) in experts.iter().enumerate() {
                let view = arena.get_expert(layer, eid).ok_or_else(|| {
                    format!("missing expert (layer={layer}, eid={eid}) in NemochonkCpuArena")
                })?;
                let inter_sl = &mut scratch.slot_inter[slot * fe..(slot + 1) * fe];
                let out_sl = &mut scratch.slot_out[slot * dl..(slot + 1) * dl];
                scratch.slot_stats[slot] = eval_routed_expert_m1(
                    view,
                    z,
                    &scratch.q8_z,
                    self.precision,
                    self.relu2_clamp,
                    inter_sl,
                    out_sl,
                )?;
            }
        }

        let mut agg = CpuMoeDispatchStats {
            experts_evaluated: k,
            tokens_evaluated: 1,
            wdown_stats: SparseWDownStats::default(),
        };
        for (slot, &(_, weight)) in experts.iter().enumerate() {
            let out_sl = &scratch.slot_out[slot * dl..(slot + 1) * dl];
            axpy_f32(y_lat_out, out_sl, weight);
            let st = scratch.slot_stats[slot];
            agg.wdown_stats.total_cols += st.total_cols;
            agg.wdown_stats.active_cols += st.active_cols;
            agg.wdown_stats.skipped_cols += st.skipped_cols;
            agg.wdown_stats.bytes_read += st.bytes_read;
            agg.wdown_stats.dense_bytes += st.dense_bytes;
        }
        Ok(agg)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_batch(
        &self,
        arena: &NemochonkCpuArena,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        selected_per_tok: &[&[(usize, f32)]],
        y_lat_batch_out: &mut [f32],
        accumulate: bool,
        scratch: &mut CpuMoeScratch,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<CpuMoeDispatchStats, String> {
        if m == 0 {
            return Ok(CpuMoeDispatchStats::default());
        }
        let dl = scratch.latent_dim;
        let fe = scratch.inter_dim;
        if selected_per_tok.len() != m
            || z_batch.len() != m * dl
            || y_lat_batch_out.len() != m * dl
        {
            return Err(format!(
                "dispatch_batch dim mismatch: m={m} sel={} z={} out={} dl={dl}",
                selected_per_tok.len(),
                z_batch.len(),
                y_lat_batch_out.len()
            ));
        }
        if m == 1 {
            return self.dispatch_m1(
                arena,
                layer,
                z_batch,
                selected_per_tok[0],
                y_lat_batch_out,
                accumulate,
                scratch,
                pool,
            );
        }
        if !accumulate {
            y_lat_batch_out.fill(0.0);
        }

        let nb = dl / QK_MXFP4;
        let mut all_q8 = vec![BlockQ8_1::default(); m * nb];
        if matches!(self.precision, CpuMoePrecision::FastQ8_1) {
            for t in 0..m {
                quantize_row_q8_1(
                    &z_batch[t * dl..(t + 1) * dl],
                    &mut all_q8[t * nb..(t + 1) * nb],
                )?;
            }
        }

        let mut grouped: BTreeMap<usize, Vec<(usize, usize, f32)>> = BTreeMap::new();
        for (tok_idx, sel) in selected_per_tok.iter().enumerate() {
            for (slot_idx, &(eid, weight)) in sel.iter().enumerate() {
                grouped.entry(eid).or_default().push((tok_idx, slot_idx, weight));
            }
        }
        if grouped.is_empty() {
            return Ok(CpuMoeDispatchStats {
                experts_evaluated: 0,
                tokens_evaluated: m,
                wdown_stats: SparseWDownStats::default(),
            });
        }

        let jobs: Vec<(usize, Vec<(usize, usize, f32)>)> = grouped.into_iter().collect();
        let n_jobs = jobs.len();
        let mut job_outs: Vec<Vec<f32>> = jobs.iter().map(|(_, items)| vec![0.0f32; items.len() * dl]).collect();
        let mut job_stats = vec![SparseWDownStats::default(); n_jobs];
        let mut job_errs: Vec<Option<String>> = vec![None; n_jobs];

        let run_one_job = |job_eid: usize,
                           items: &[(usize, usize, f32)],
                           out_buf: &mut [f32]|
         -> Result<SparseWDownStats, String> {
            let view = arena.get_expert(layer, job_eid).ok_or_else(|| {
                format!("missing expert (layer={layer}, eid={job_eid}) in NemochonkCpuArena")
            })?;
            let gm = items.len();
            let mut z_sub = vec![0.0f32; gm * dl];
            let mut q8_sub = vec![BlockQ8_1::default(); gm * nb];
            for (k, &(tok_idx, _, _)) in items.iter().enumerate() {
                z_sub[k * dl..(k + 1) * dl]
                    .copy_from_slice(&z_batch[tok_idx * dl..(tok_idx + 1) * dl]);
                if matches!(self.precision, CpuMoePrecision::FastQ8_1) {
                    q8_sub[k * nb..(k + 1) * nb]
                        .copy_from_slice(&all_q8[tok_idx * nb..(tok_idx + 1) * nb]);
                }
            }
            let mut inter = vec![0.0f32; gm * fe];
            eval_routed_expert_batch(
                view,
                &z_sub,
                &q8_sub,
                gm,
                self.precision,
                self.relu2_clamp,
                &mut inter,
                out_buf,
            )
        };

        if let Some(p) = pool.filter(|p| p.n_threads() > 1 && n_jobs > 1) {
            struct ParBatchCtx<'a> {
                arena: &'a NemochonkCpuArena,
                layer: usize,
                z_batch: &'a [f32],
                all_q8: &'a [BlockQ8_1],
                jobs: &'a [(usize, Vec<(usize, usize, f32)>)],
                precision: CpuMoePrecision,
                relu2_clamp: f32,
                dl: usize,
                fe: usize,
                nb: usize,
                outs_ptr: SyncMutPtr<Vec<f32>>,
                stats_ptr: SyncMutPtr<SparseWDownStats>,
                errs_ptr: SyncMutPtr<Option<String>>,
            }

            fn worker_batch(ctx: &ParBatchCtx<'_>, job_idx: usize) {
                let (eid, ref items) = ctx.jobs[job_idx];
                let Some(view) = ctx.arena.get_expert(ctx.layer, eid) else {
                    // SAFETY: Unique job_idx in 0..n_jobs guarantees exclusive write to errs_ptr[job_idx].
                    unsafe {
                        *ctx.errs_ptr.0.add(job_idx) = Some(format!(
                            "missing expert (layer={}, eid={eid}) in NemochonkCpuArena",
                            ctx.layer
                        ));
                    }
                    return;
                };
                let gm = items.len();
                let mut z_sub = vec![0.0f32; gm * ctx.dl];
                let mut q8_sub = vec![BlockQ8_1::default(); gm * ctx.nb];
                for (k, &(tok_idx, _, _)) in items.iter().enumerate() {
                    z_sub[k * ctx.dl..(k + 1) * ctx.dl]
                        .copy_from_slice(&ctx.z_batch[tok_idx * ctx.dl..(tok_idx + 1) * ctx.dl]);
                    if matches!(ctx.precision, CpuMoePrecision::FastQ8_1) {
                        q8_sub[k * ctx.nb..(k + 1) * ctx.nb]
                            .copy_from_slice(&ctx.all_q8[tok_idx * ctx.nb..(tok_idx + 1) * ctx.nb]);
                    }
                }
                let mut inter = vec![0.0f32; gm * ctx.fe];
                // SAFETY: Unique job_idx in 0..n_jobs guarantees exclusive mutable reference to job_outs[job_idx].
                let out_vec = unsafe { &mut *ctx.outs_ptr.0.add(job_idx) };
                match eval_routed_expert_batch(
                    view,
                    &z_sub,
                    &q8_sub,
                    gm,
                    ctx.precision,
                    ctx.relu2_clamp,
                    &mut inter,
                    out_vec,
                ) {
                    Ok(st) => {
                        // SAFETY: Unique job_idx in 0..n_jobs guarantees exclusive write to stats_ptr[job_idx].
                        unsafe {
                            *ctx.stats_ptr.0.add(job_idx) = st;
                        }
                    }
                    Err(e) => {
                        // SAFETY: Unique job_idx in 0..n_jobs guarantees exclusive write to errs_ptr[job_idx].
                        unsafe {
                            *ctx.errs_ptr.0.add(job_idx) = Some(e);
                        }
                    }
                }
            }

            let ctx = ParBatchCtx {
                arena,
                layer,
                z_batch,
                all_q8: &all_q8,
                jobs: &jobs,
                precision: self.precision,
                relu2_clamp: self.relu2_clamp,
                dl,
                fe,
                nb,
                outs_ptr: SyncMutPtr(job_outs.as_mut_ptr()),
                stats_ptr: SyncMutPtr(job_stats.as_mut_ptr()),
                errs_ptr: SyncMutPtr(job_errs.as_mut_ptr()),
            };
            p.parallel_for(n_jobs, &ctx, worker_batch);

            for err in job_errs.into_iter().flatten() {
                return Err(err);
            }
        } else {
            for (job_idx, (eid, items)) in jobs.iter().enumerate() {
                job_stats[job_idx] = run_one_job(*eid, items, &mut job_outs[job_idx])?;
            }
        }

        let mut per_tok_contribs: Vec<Vec<(usize, usize, usize, f32)>> = vec![Vec::new(); m];
        for (job_idx, (_, items)) in jobs.iter().enumerate() {
            for (local_k, &(tok_idx, slot_idx, weight)) in items.iter().enumerate() {
                per_tok_contribs[tok_idx].push((slot_idx, job_idx, local_k, weight));
            }
        }

        let mut agg = CpuMoeDispatchStats {
            experts_evaluated: 0,
            tokens_evaluated: m,
            wdown_stats: SparseWDownStats::default(),
        };
        for (tok_idx, contribs) in per_tok_contribs.iter_mut().enumerate() {
            contribs.sort_by_key(|&(slot_idx, _, _, _)| slot_idx);
            let dst = &mut y_lat_batch_out[tok_idx * dl..(tok_idx + 1) * dl];
            for &(_, job_idx, local_k, weight) in contribs.iter() {
                let src = &job_outs[job_idx][local_k * dl..(local_k + 1) * dl];
                axpy_f32(dst, src, weight);
                agg.experts_evaluated += 1;
            }
        }
        for st in job_stats {
            agg.wdown_stats.total_cols += st.total_cols;
            agg.wdown_stats.active_cols += st.active_cols;
            agg.wdown_stats.skipped_cols += st.skipped_cols;
            agg.wdown_stats.bytes_read += st.bytes_read;
            agg.wdown_stats.dense_bytes += st.dense_bytes;
        }
        Ok(agg)
    }
}
