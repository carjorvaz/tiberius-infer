use ti_cpu::worker_pool::PinnedWorkerPool;

use crate::quants::{sigmoid_f32, swiglu_clamp_inplace_f32};
use crate::repack_r4::{axpy_f32_slice, R4Matrix};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertTier {
    Vram,
    ZoneAR4,
    OptaneDax,
}

#[derive(Clone, Debug)]
pub struct Glm53ExpertWeights {
    pub w_gate: R4Matrix,
    pub w_up: R4Matrix,
    pub w_down: R4Matrix,
    pub tier: ExpertTier,
}

impl Glm53ExpertWeights {
    #[inline]
    pub fn bytes(&self) -> usize {
        self.w_gate.data.len() + self.w_up.data.len() + self.w_down.data.len()
    }
}

#[derive(Clone, Debug)]
pub struct Glm53SharedExpert {
    pub w_gate: R4Matrix,
    pub w_up: R4Matrix,
    pub w_down: R4Matrix,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glm53MoeStats {
    pub routed_evals: usize,
    pub vram_hits: usize,
    pub zone_a_hits: usize,
    pub optane_hits: usize,
    pub optane_bytes_read: usize,
}

pub fn route_sigmoid_bias(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<Vec<(usize, f32)>, String> {
    if logits.is_empty() || top_k == 0 || top_k > logits.len() {
        return Err(format!(
            "invalid route_sigmoid_bias args: n_expert={} top_k={top_k}",
            logits.len()
        ));
    }
    if let Some(b) = bias {
        if b.len() != logits.len() {
            return Err(format!(
                "router bias len {} != n_expert {}",
                b.len(),
                logits.len()
            ));
        }
    }

    let n = logits.len();
    let mut probs = Vec::with_capacity(n);
    let mut scored = Vec::with_capacity(n);
    for e in 0..n {
        let p = sigmoid_f32(logits[e]);
        probs.push(p);
        let sel = match bias {
            Some(b) => p + b[e],
            None => p,
        };
        scored.push((e, sel));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);

    let mut sum = 0.0f64;
    for &(eid, _) in &scored {
        sum += probs[eid] as f64;
    }
    let scale = if norm_topk_prob {
        (routed_scaling_factor as f64) / (sum + 1e-20f64)
    } else {
        routed_scaling_factor as f64
    };

    let mut out = Vec::with_capacity(top_k);
    for &(eid, _) in &scored {
        out.push((eid, ((probs[eid] as f64) * scale) as f32));
    }
    Ok(out)
}

pub fn eval_swiglu_expert(
    w_gate: &R4Matrix,
    w_up: &R4Matrix,
    w_down: &R4Matrix,
    swiglu_limit: f32,
    x: &[f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    out_buf: &mut [f32],
) {
    w_gate.matvec(x, gate_buf);
    w_up.matvec(x, up_buf);
    swiglu_clamp_inplace_f32(gate_buf, up_buf, swiglu_limit);
    w_down.matvec(gate_buf, out_buf);
}

struct SyncMutPtr<T>(*mut T);

// SAFETY: Parallel workers write strictly disjoint expert output slices indexed by slot id.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

#[derive(Clone, Debug)]
pub struct Glm53MoeLayer {
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub swiglu_clamp_exp: f32,
    pub swiglu_clamp_shexp: f32,
    pub router: R4Matrix,
    pub exp_probs_bias: Option<Vec<f32>>,
    pub experts: Vec<Glm53ExpertWeights>,
    pub shared: Glm53SharedExpert,
}

impl Glm53MoeLayer {
    pub fn route(&self, x: &[f32]) -> Result<Vec<(usize, f32)>, String> {
        if x.len() != self.n_embd {
            return Err(format!(
                "Glm53MoeLayer::route x len {} != n_embd {}",
                x.len(),
                self.n_embd
            ));
        }
        let mut logits = vec![0.0f32; self.n_expert];
        self.router.matvec(x, &mut logits);
        route_sigmoid_bias(
            &logits,
            self.exp_probs_bias.as_deref(),
            self.n_expert_used,
            self.norm_topk_prob,
            self.routed_scaling_factor,
        )
    }

    pub fn forward_token(
        &self,
        x: &[f32],
        out: &mut [f32],
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<Glm53MoeStats, String> {
        if x.len() != self.n_embd || out.len() != self.n_embd {
            return Err("Glm53MoeLayer::forward_token dim mismatch".to_string());
        }
        let selected = self.route(x)?;
        let mut sh_gate = vec![0.0f32; self.shared.w_gate.rows];
        let mut sh_up = vec![0.0f32; self.shared.w_up.rows];
        eval_swiglu_expert(
            &self.shared.w_gate,
            &self.shared.w_up,
            &self.shared.w_down,
            self.swiglu_clamp_shexp,
            x,
            &mut sh_gate,
            &mut sh_up,
            out,
        );

        let mut stats = Glm53MoeStats::default();
        let k = selected.len();
        let mut exp_outs = vec![0.0f32; k * self.n_embd];

        if let Some(p) = pool.filter(|p| p.n_threads() > 1 && k > 1) {
            struct ParCtx<'a> {
                layer: &'a Glm53MoeLayer,
                x: &'a [f32],
                selected: &'a [(usize, f32)],
                exp_outs: SyncMutPtr<f32>,
            }

            fn worker(ctx: &ParCtx<'_>, slot: usize) {
                let eid = ctx.selected[slot].0;
                let exp = &ctx.layer.experts[eid];
                let mut gate_buf = vec![0.0f32; ctx.layer.n_ff_exp];
                let mut up_buf = vec![0.0f32; ctx.layer.n_ff_exp];
                let n = ctx.layer.n_embd;
                // SAFETY: Each slot writes strictly disjoint range [slot*n .. (slot+1)*n).
                let dst = unsafe { core::slice::from_raw_parts_mut(ctx.exp_outs.0.add(slot * n), n) };
                eval_swiglu_expert(
                    &exp.w_gate,
                    &exp.w_up,
                    &exp.w_down,
                    ctx.layer.swiglu_clamp_exp,
                    ctx.x,
                    &mut gate_buf,
                    &mut up_buf,
                    dst,
                );
            }

            let ctx = ParCtx {
                layer: self,
                x,
                selected: &selected,
                exp_outs: SyncMutPtr(exp_outs.as_mut_ptr()),
            };
            p.parallel_for(k, &ctx, worker);
        } else {
            let mut gate_buf = vec![0.0f32; self.n_ff_exp];
            let mut up_buf = vec![0.0f32; self.n_ff_exp];
            for (slot, &(eid, _)) in selected.iter().enumerate() {
                let exp = &self.experts[eid];
                let dst = &mut exp_outs[slot * self.n_embd..(slot + 1) * self.n_embd];
                eval_swiglu_expert(
                    &exp.w_gate,
                    &exp.w_up,
                    &exp.w_down,
                    self.swiglu_clamp_exp,
                    x,
                    &mut gate_buf,
                    &mut up_buf,
                    dst,
                );
            }
        }

        for (slot, &(eid, wt)) in selected.iter().enumerate() {
            let exp = &self.experts[eid];
            let eo = &exp_outs[slot * self.n_embd..(slot + 1) * self.n_embd];
            axpy_f32_slice(out, eo, wt);
            stats.routed_evals += 1;
            match exp.tier {
                ExpertTier::Vram => stats.vram_hits += 1,
                ExpertTier::ZoneAR4 => stats.zone_a_hits += 1,
                ExpertTier::OptaneDax => {
                    stats.optane_hits += 1;
                    stats.optane_bytes_read += exp.bytes();
                }
            }
        }

        Ok(stats)
    }
}
