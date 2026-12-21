use std::collections::BTreeSet;

use crate::vcache::NemoChonkVcache;

pub const DEFAULT_SPAN_PREFILL_TOKENS: usize = 4096;
pub const DEFAULT_SPAN_PREFILL_MIN_TOKENS: usize = 512;
pub const DEFAULT_SPAN_GPU_TC_MIN_TOKS: usize = 8;
pub const DEFAULT_SPAN_PCIE_TC_MIN_TOKS: usize = 16;
pub const DEFAULT_SPAN_BORROW_SLOTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanPrefillConfig {
    pub span_tokens: usize,
    pub min_tokens: usize,
    pub gpu_tc_min_toks: usize,
    pub pcie_tc_min_toks: usize,
    pub borrow_slots: usize,
}

impl Default for SpanPrefillConfig {
    fn default() -> Self {
        Self {
            span_tokens: DEFAULT_SPAN_PREFILL_TOKENS,
            min_tokens: DEFAULT_SPAN_PREFILL_MIN_TOKENS,
            gpu_tc_min_toks: DEFAULT_SPAN_GPU_TC_MIN_TOKS,
            pcie_tc_min_toks: DEFAULT_SPAN_PCIE_TC_MIN_TOKS,
            borrow_slots: DEFAULT_SPAN_BORROW_SLOTS,
        }
    }
}

impl SpanPrefillConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.span_tokens == 0 {
            return Err("SpanPrefillConfig::span_tokens must be > 0".to_string());
        }
        if self.min_tokens == 0 {
            return Err("SpanPrefillConfig::min_tokens must be > 0".to_string());
        }
        if self.gpu_tc_min_toks == 0 {
            return Err("SpanPrefillConfig::gpu_tc_min_toks must be > 0".to_string());
        }
        if self.pcie_tc_min_toks == 0 {
            return Err("SpanPrefillConfig::pcie_tc_min_toks must be > 0".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpanExpertBucket {
    pub eid: usize,
    pub tok_indices: Vec<u32>,
    pub weights: Vec<f32>,
}

impl SpanExpertBucket {
    #[inline]
    pub fn new(eid: usize) -> Self {
        Self {
            eid,
            tok_indices: Vec::new(),
            weights: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tok_indices.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tok_indices.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpanLayerMoEPlan {
    pub span_len: usize,
    pub top_k: usize,
    pub n_expert: usize,
    pub buckets: Vec<SpanExpertBucket>,
    pub vram_tc_eids: Vec<usize>,
    pub vram_gemv_eids: Vec<usize>,
    pub miss_pcie_tc_eids: Vec<usize>,
    pub miss_cpu_eids: Vec<usize>,
    pub total_assignments: usize,
}

impl SpanLayerMoEPlan {
    #[inline]
    pub fn bucket(&self, eid: usize) -> Option<&SpanExpertBucket> {
        self.buckets.get(eid)
    }

    #[inline]
    pub fn active_expert_count(&self) -> usize {
        self.vram_tc_eids
            .len()
            .saturating_add(self.vram_gemv_eids.len())
            .saturating_add(self.miss_pcie_tc_eids.len())
            .saturating_add(self.miss_cpu_eids.len())
    }
}

pub fn build_span_expert_buckets(
    span_len: usize,
    top_k: usize,
    n_expert: usize,
    topk_eids: &[i32],
    topk_weights: &[f32],
) -> Result<Vec<SpanExpertBucket>, String> {
    if n_expert == 0 {
        return Err("build_span_expert_buckets: n_expert must be > 0".to_string());
    }
    let expected = span_len
        .checked_mul(top_k)
        .ok_or_else(|| "build_span_expert_buckets: span_len * top_k overflow".to_string())?;
    if topk_eids.len() != expected || topk_weights.len() != expected {
        return Err(format!(
            "build_span_expert_buckets: len mismatch eids={} weights={} expected={expected}",
            topk_eids.len(),
            topk_weights.len()
        ));
    }

    let mut counts = vec![0usize; n_expert];
    for &eid_i in topk_eids {
        if eid_i < 0 || (eid_i as usize) >= n_expert {
            return Err(format!(
                "build_span_expert_buckets: invalid expert id {eid_i} outside 0..{n_expert}"
            ));
        }
        counts[eid_i as usize] = counts[eid_i as usize].saturating_add(1);
    }

    let mut buckets: Vec<SpanExpertBucket> = (0..n_expert)
        .map(|eid| SpanExpertBucket {
            eid,
            tok_indices: Vec::with_capacity(counts[eid]),
            weights: Vec::with_capacity(counts[eid]),
        })
        .collect();

    for t in 0..span_len {
        let base = t * top_k;
        let tok_u32 = u32::try_from(t)
            .map_err(|_| format!("build_span_expert_buckets: tok idx {t} exceeds u32::MAX"))?;
        for k in 0..top_k {
            let eid = topk_eids[base + k] as usize;
            let w = topk_weights[base + k];
            if !w.is_finite() {
                return Err(format!(
                    "build_span_expert_buckets: non-finite weight at tok={t} k={k}"
                ));
            }
            buckets[eid].tok_indices.push(tok_u32);
            buckets[eid].weights.push(w);
        }
    }
    Ok(buckets)
}

pub fn plan_span_layer_moe<F>(
    span_len: usize,
    top_k: usize,
    n_expert: usize,
    topk_eids: &[i32],
    topk_weights: &[f32],
    cfg: &SpanPrefillConfig,
    is_vram_hit: F,
) -> Result<SpanLayerMoEPlan, String>
where
    F: Fn(usize) -> bool,
{
    cfg.validate()?;
    let buckets = build_span_expert_buckets(span_len, top_k, n_expert, topk_eids, topk_weights)?;
    let mut vram_tc_eids = Vec::new();
    let mut vram_gemv_eids = Vec::new();
    let mut miss_pcie_tc_eids = Vec::new();
    let mut miss_cpu_eids = Vec::new();
    let mut total_assignments = 0usize;

    for b in &buckets {
        let n_tok = b.len();
        if n_tok == 0 {
            continue;
        }
        total_assignments = total_assignments.saturating_add(n_tok);
        if is_vram_hit(b.eid) {
            if n_tok >= cfg.gpu_tc_min_toks {
                vram_tc_eids.push(b.eid);
            } else {
                vram_gemv_eids.push(b.eid);
            }
        } else if cfg.borrow_slots > 0 && n_tok >= cfg.pcie_tc_min_toks {
            miss_pcie_tc_eids.push(b.eid);
        } else {
            miss_cpu_eids.push(b.eid);
        }
    }

    miss_pcie_tc_eids.sort_by(|&a, &b| {
        buckets[b]
            .len()
            .cmp(&buckets[a].len())
            .then_with(|| a.cmp(&b))
    });
    vram_tc_eids.sort_by(|&a, &b| {
        buckets[b]
            .len()
            .cmp(&buckets[a].len())
            .then_with(|| a.cmp(&b))
    });

    Ok(SpanLayerMoEPlan {
        span_len,
        top_k,
        n_expert,
        buckets,
        vram_tc_eids,
        vram_gemv_eids,
        miss_pcie_tc_eids,
        miss_cpu_eids,
        total_assignments,
    })
}

pub fn partition_span_misses_for_borrowed_owners(
    moe_idx: usize,
    borrowed: &[BorrowedVramSlot],
    miss_pcie_tc_eids: &[usize],
    miss_cpu_eids: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if borrowed.is_empty() {
        return (
            Vec::new(),
            miss_pcie_tc_eids.to_vec(),
            miss_cpu_eids.to_vec(),
        );
    }
    let is_borrowed_owner = |eid: usize| -> bool {
        borrowed
            .iter()
            .any(|b| b.owner_moe_idx == moe_idx && b.owner_eid == eid)
    };
    let mut forced_backup_gpu = Vec::new();
    let mut non_backup_pcie = Vec::with_capacity(miss_pcie_tc_eids.len());
    for &eid in miss_pcie_tc_eids {
        if is_borrowed_owner(eid) {
            forced_backup_gpu.push(eid);
        } else {
            non_backup_pcie.push(eid);
        }
    }
    let mut non_backup_cpu = Vec::with_capacity(miss_cpu_eids.len());
    for &eid in miss_cpu_eids {
        if is_borrowed_owner(eid) {
            forced_backup_gpu.push(eid);
        } else {
            non_backup_cpu.push(eid);
        }
    }
    (forced_backup_gpu, non_backup_pcie, non_backup_cpu)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BorrowedVramSlot {
    pub pool_idx: usize,
    pub slot: usize,
    pub owner_moe_idx: usize,
    pub owner_eid: usize,
}

pub fn select_span_borrow_candidates(
    vcache: &NemoChonkVcache,
    max_slots: usize,
) -> Vec<BorrowedVramSlot> {
    if max_slots == 0 {
        return Vec::new();
    }
    let n_moe = vcache.n_moe_layers();
    let n_exp = vcache.n_expert();
    let mut all_slots: Vec<BorrowedVramSlot> = Vec::new();
    for il in (0..n_moe).rev() {
        for eid in (0..n_exp).rev() {
            if let Some((pool_idx, slot)) = vcache.lookup_vram_slot(il, eid) {
                all_slots.push(BorrowedVramSlot {
                    pool_idx,
                    slot,
                    owner_moe_idx: il,
                    owner_eid: eid,
                });
            }
        }
    }
    all_slots.sort_by(|a, b| {
        b.slot
            .cmp(&a.slot)
            .then_with(|| b.pool_idx.cmp(&a.pool_idx))
            .then_with(|| b.owner_moe_idx.cmp(&a.owner_moe_idx))
            .then_with(|| b.owner_eid.cmp(&a.owner_eid))
    });
    let mut out = Vec::with_capacity(max_slots);
    let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
    for rec in all_slots {
        if out.len() >= max_slots {
            break;
        }
        if seen.insert((rec.pool_idx, rec.slot)) {
            out.push(rec);
        }
    }
    out
}

pub fn select_borrow_candidates(
    vcache: &NemoChonkVcache,
    avoid_moe_idx: usize,
    max_slots: usize,
) -> Vec<BorrowedVramSlot> {
    if max_slots == 0 {
        return Vec::new();
    }
    let n_moe = vcache.n_moe_layers();
    let n_exp = vcache.n_expert();
    let mut other_layer: Vec<BorrowedVramSlot> = Vec::new();
    let mut same_layer: Vec<BorrowedVramSlot> = Vec::new();

    for il in (0..n_moe).rev() {
        for eid in (0..n_exp).rev() {
            if let Some((pool_idx, slot)) = vcache.lookup_vram_slot(il, eid) {
                let rec = BorrowedVramSlot {
                    pool_idx,
                    slot,
                    owner_moe_idx: il,
                    owner_eid: eid,
                };
                if il != avoid_moe_idx {
                    other_layer.push(rec);
                } else {
                    same_layer.push(rec);
                }
            }
        }
    }

    other_layer.sort_by(|a, b| {
        b.slot
            .cmp(&a.slot)
            .then_with(|| b.pool_idx.cmp(&a.pool_idx))
            .then_with(|| b.owner_moe_idx.cmp(&a.owner_moe_idx))
            .then_with(|| b.owner_eid.cmp(&a.owner_eid))
    });
    same_layer.sort_by(|a, b| {
        b.slot
            .cmp(&a.slot)
            .then_with(|| b.pool_idx.cmp(&a.pool_idx))
            .then_with(|| b.owner_eid.cmp(&a.owner_eid))
    });

    let mut out = Vec::with_capacity(max_slots);
    let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
    for rec in other_layer.into_iter().chain(same_layer.into_iter()) {
        if out.len() >= max_slots {
            break;
        }
        if seen.insert((rec.pool_idx, rec.slot)) {
            out.push(rec);
        }
    }
    out
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VcacheBorrowState {
    active: Vec<BorrowedVramSlot>,
    total_borrows: u64,
    total_restores: u64,
}

impl VcacheBorrowState {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn active_borrowed(&self) -> usize {
        self.active.len()
    }

    #[inline]
    pub fn active_slots(&self) -> &[BorrowedVramSlot] {
        &self.active
    }

    #[inline]
    pub fn is_slot_borrowed(&self, pool_idx: usize, slot: usize) -> bool {
        self.active
            .iter()
            .any(|s| s.pool_idx == pool_idx && s.slot == slot)
    }

    #[inline]
    pub fn is_owner_borrowed(&self, moe_idx: usize, eid: usize) -> bool {
        self.active
            .iter()
            .any(|s| s.owner_moe_idx == moe_idx && s.owner_eid == eid)
    }

    #[inline]
    pub fn total_borrows(&self) -> u64 {
        self.total_borrows
    }

    #[inline]
    pub fn total_restores(&self) -> u64 {
        self.total_restores
    }

    pub fn acquire<'a>(
        &'a mut self,
        candidates: &[BorrowedVramSlot],
    ) -> Result<VcacheBorrowGuard<'a>, String> {
        let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
        for &c in candidates {
            if !seen.insert((c.pool_idx, c.slot)) {
                return Err(format!(
                    "VcacheBorrowState::acquire duplicate candidate pool={} slot={}",
                    c.pool_idx, c.slot
                ));
            }
            if self.is_slot_borrowed(c.pool_idx, c.slot) {
                return Err(format!(
                    "VcacheBorrowState::acquire slot pool={} slot={} already borrowed",
                    c.pool_idx, c.slot
                ));
            }
        }
        let borrowed = candidates.to_vec();
        self.active.extend_from_slice(&borrowed);
        self.total_borrows = self
            .total_borrows
            .saturating_add(borrowed.len() as u64);
        Ok(VcacheBorrowGuard {
            state: self,
            borrowed,
            released: false,
        })
    }

    fn release_slots(&mut self, slots: &[BorrowedVramSlot]) {
        let mut removed = 0u64;
        for &s in slots {
            if let Some(pos) = self
                .active
                .iter()
                .position(|a| a.pool_idx == s.pool_idx && a.slot == s.slot)
            {
                self.active.swap_remove(pos);
                removed = removed.saturating_add(1);
            }
        }
        self.total_restores = self.total_restores.saturating_add(removed);
    }
}

pub struct VcacheBorrowGuard<'a> {
    state: &'a mut VcacheBorrowState,
    borrowed: Vec<BorrowedVramSlot>,
    released: bool,
}

impl<'a> VcacheBorrowGuard<'a> {
    #[inline]
    pub fn slots(&self) -> &[BorrowedVramSlot] {
        &self.borrowed
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.borrowed.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.borrowed.is_empty()
    }

    #[inline]
    pub fn is_slot_borrowed(&self, pool_idx: usize, slot: usize) -> bool {
        self.borrowed
            .iter()
            .any(|s| s.pool_idx == pool_idx && s.slot == slot)
    }

    #[inline]
    pub fn is_owner_borrowed(&self, moe_idx: usize, eid: usize) -> bool {
        self.borrowed
            .iter()
            .any(|s| s.owner_moe_idx == moe_idx && s.owner_eid == eid)
    }

    pub fn restore_with<F>(mut self, mut restore_fn: F) -> Result<usize, String>
    where
        F: FnMut(BorrowedVramSlot) -> Result<(), String>,
    {
        let mut first_err: Option<String> = None;
        let mut restored_ok = 0usize;
        for &slot in &self.borrowed {
            match restore_fn(slot) {
                Ok(()) => restored_ok = restored_ok.saturating_add(1),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        self.state.release_slots(&self.borrowed);
        self.released = true;
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(restored_ok)
        }
    }
}

impl Drop for VcacheBorrowGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            self.state.release_slots(&self.borrowed);
            self.released = true;
        }
    }
}
