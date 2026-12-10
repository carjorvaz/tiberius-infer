use ti_cpu::worker_pool::PinnedWorkerPool;

use crate::quants::{relu2_inplace, rmsnorm_inplace_f32};
use crate::repack_col_wdown::{
    axpy_f32_slice, ColMajorWDown, R4RowMatrix, SparseWDownStats,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertTier {
    Vram,
    ZoneAR4,
    OptaneDax,
}

#[derive(Clone, Debug)]
pub struct ErgoExpertWeights {
    pub w_up: R4RowMatrix,
    pub w_down: ColMajorWDown,
    pub post_norm: Option<Vec<f32>>,
    pub tier: ExpertTier,
}

#[derive(Clone, Debug)]
pub struct ErgoSharedExpert {
    pub w_up: R4RowMatrix,
    pub w_down: ColMajorWDown,
    pub post_norm: Option<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErgoMoeStats {
    pub routed_evals: usize,
    pub vram_hits: usize,
    pub zone_a_hits: usize,
    pub optane_hits: usize,
    pub total_wdown_cols: usize,
    pub active_wdown_cols: usize,
    pub optane_bytes_read: usize,
}

pub fn route_sigmoid_bias(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<Vec<(usize, f32)>, String> {
    let n = logits.len();
    if n == 0 || top_k == 0 || top_k > n {
        return Err(format!(
            "invalid router dims: n_expert={n} top_k={top_k}"
        ));
    }
    if let Some(b) = bias {
        if b.len() != n {
            return Err(format!("router bias len {} != n_expert {n}", b.len()));
        }
    }

    let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(n);
    for e in 0..n {
        let sig = 1.0f64 / (1.0f64 + (-(logits[e] as f64)).exp());
        let sel = sig + bias.map_or(0.0f64, |b| b[e] as f64);
        scored.push((e, sel, sig));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);

    let sum_sig: f64 = scored.iter().map(|&(_, _, s)| s).sum();
    let denom = if norm_topk_prob {
        sum_sig + 1e-20
    } else {
        1.0
    };
    let scale = (routed_scaling_factor as f64) / denom;

    Ok(scored
        .into_iter()
        .map(|(eid, _, sig)| (eid, (sig * scale) as f32))
        .collect())
}

pub fn eval_non_gated_relu2_expert(
    w_up: &R4RowMatrix,
    w_down: &ColMajorWDown,
    post_norm: Option<&[f32]>,
    rms_eps: f32,
    x: &[f32],
    inter_buf: &mut [f32],
    out_buf: &mut [f32],
) -> SparseWDownStats {
    w_up.matvec(x, inter_buf);
    let _active = relu2_inplace(inter_buf);
    let stats = w_down.sparse_matvec_into(inter_buf, out_buf);
    if let Some(nw) = post_norm {
        rmsnorm_inplace_f32(out_buf, nw, rms_eps);
    }
    stats
}

#[derive(Clone, Debug)]
pub struct ErgoMoeLayer {
    pub router_weight: R4RowMatrix,
    pub router_bias: Option<Vec<f32>>,
    pub experts: Vec<ErgoExpertWeights>,
    pub shared: ErgoSharedExpert,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub rms_eps: f32,
}

struct SyncMutPtr<T>(*mut T);

// SAFETY: Parallel workers access strictly disjoint indices slot in 0..k under parallel_for.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl ErgoMoeLayer {
    pub fn route(&self, x: &[f32]) -> Result<Vec<(usize, f32)>, String> {
        let mut logits = vec![0.0f32; self.experts.len()];
        self.router_weight.matvec(x, &mut logits);
        route_sigmoid_bias(
            &logits,
            self.router_bias.as_deref(),
            self.top_k,
            self.norm_topk_prob,
            self.routed_scaling_factor,
        )
    }

    pub fn forward_token(
        &self,
        x: &[f32],
        out: &mut [f32],
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<ErgoMoeStats, String> {
        if x.len() != self.n_embd || out.len() != self.n_embd {
            return Err(format!(
                "ErgoMoeLayer dim mismatch: x={} out={} expected {}",
                x.len(),
                out.len(),
                self.n_embd
            ));
        }

        let selected = self.route(x)?;
        let k = selected.len();

        let mut sh_inter = vec![0.0f32; self.n_ff_shexp];
        let mut sh_out = vec![0.0f32; self.n_embd];
        let _sh_stats = eval_non_gated_relu2_expert(
            &self.shared.w_up,
            &self.shared.w_down,
            self.shared.post_norm.as_deref(),
            self.rms_eps,
            x,
            &mut sh_inter,
            &mut sh_out,
        );
        out.copy_from_slice(&sh_out);

        let mut slot_outs = vec![vec![0.0f32; self.n_embd]; k];
        let mut slot_stats = vec![SparseWDownStats::default(); k];

        if let Some(p) = pool.filter(|p| p.n_threads() > 1 && k > 1) {
            struct ParCtx<'a> {
                layer: &'a ErgoMoeLayer,
                x: &'a [f32],
                selected: &'a [(usize, f32)],
                outs: SyncMutPtr<Vec<f32>>,
                stats: SyncMutPtr<SparseWDownStats>,
            }

            fn worker(ctx: &ParCtx<'_>, slot: usize) {
                let (eid, _) = ctx.selected[slot];
                let exp = &ctx.layer.experts[eid];
                let mut inter = vec![0.0f32; ctx.layer.n_ff_exp];
                // SAFETY: Each worker receives a unique slot in 0..k referencing disjoint Vec/stats slots.
                let out_slot = unsafe { &mut *ctx.outs.0.add(slot) };
                let st = eval_non_gated_relu2_expert(
                    &exp.w_up,
                    &exp.w_down,
                    exp.post_norm.as_deref(),
                    ctx.layer.rms_eps,
                    ctx.x,
                    &mut inter,
                    out_slot,
                );
                // SAFETY: Unique slot index guarantees exclusive write to stats[slot].
                unsafe {
                    *ctx.stats.0.add(slot) = st;
                }
            }

            let ctx = ParCtx {
                layer: self,
                x,
                selected: &selected,
                outs: SyncMutPtr(slot_outs.as_mut_ptr()),
                stats: SyncMutPtr(slot_stats.as_mut_ptr()),
            };
            p.parallel_for(k, &ctx, worker);
        } else {
            let mut inter = vec![0.0f32; self.n_ff_exp];
            for (slot, &(eid, _)) in selected.iter().enumerate() {
                let exp = &self.experts[eid];
                slot_stats[slot] = eval_non_gated_relu2_expert(
                    &exp.w_up,
                    &exp.w_down,
                    exp.post_norm.as_deref(),
                    self.rms_eps,
                    x,
                    &mut inter,
                    &mut slot_outs[slot],
                );
            }
        }

        let mut agg = ErgoMoeStats {
            routed_evals: k,
            ..ErgoMoeStats::default()
        };
        for (slot, &(eid, weight)) in selected.iter().enumerate() {
            axpy_f32_slice(out, &slot_outs[slot], weight);
            let st = slot_stats[slot];
            agg.total_wdown_cols += st.total_cols;
            agg.active_wdown_cols += st.active_cols;
            match self.experts[eid].tier {
                ExpertTier::Vram => agg.vram_hits += 1,
                ExpertTier::ZoneAR4 => agg.zone_a_hits += 1,
                ExpertTier::OptaneDax => {
                    agg.optane_hits += 1;
                    let wup_bytes = self.experts[eid].w_up.data.len();
                    agg.optane_bytes_read += wup_bytes + st.bytes_read;
                }
            }
        }
        Ok(agg)
    }
}
