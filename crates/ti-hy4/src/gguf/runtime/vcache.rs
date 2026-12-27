use ti_cuda::ffi::CUdeviceptr;
use ti_format::gguf::GgmlType;

pub const HY4G_MIN_HOT_EXPERTS_PER_LAYER_FOR_DRAFTER: usize = 8;
pub const HY4G_VRAM_WATCHDOG_CAP_BYTES: usize = 21_504usize * 1024 * 1024;
pub const HY4G_VRAM_SAFE_PEAK_BYTES: usize = 21_150usize * 1024 * 1024;
pub const HY4G_VRAM_RESERVE_BYTES: usize = 620usize * 1024 * 1024;

#[inline]
pub const fn drafter_fits(
    free_vram_bytes: usize,
    dfly_bytes: usize,
    avg_expert_bytes: usize,
    n_moe_layers: usize,
) -> bool {
    if dfly_bytes == 0 {
        return true;
    }
    if free_vram_bytes < dfly_bytes {
        return false;
    }
    let remaining = free_vram_bytes - dfly_bytes;
    let min_experts = match n_moe_layers.checked_mul(HY4G_MIN_HOT_EXPERTS_PER_LAYER_FOR_DRAFTER) {
        Some(v) => v,
        None => return false,
    };
    let min_expert_bytes = match min_experts.checked_mul(avg_expert_bytes) {
        Some(v) => v,
        None => return false,
    };
    remaining >= min_expert_bytes
}

#[derive(Clone, Copy, Debug)]
pub struct GgufVramExpertLoc {
    pub gate_ptr: CUdeviceptr,
    pub up_ptr: CUdeviceptr,
    pub down_ptr: CUdeviceptr,
    pub gate_dt: GgmlType,
    pub up_dt: GgmlType,
    pub down_dt: GgmlType,
    pub is_soa16: bool,
    pub is_static: bool,
    pub slot_idx: usize,
}

#[derive(Clone, Copy, Debug)]
struct DynSlotMeta {
    base_off: usize,
    gate_off: usize,
    up_off: usize,
    down_off: usize,
    slot_cap_bytes: usize,
    resident: Option<(usize, usize)>,
    last_step: u64,
    score: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Hy4gPromotePlan {
    pub ml: usize,
    pub eid: usize,
    pub slot_idx: usize,
    pub gate_off: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub evicted: Option<(usize, usize)>,
}

pub struct Hy4GgufVcache {
    n_moe_layers: usize,
    n_expert: usize,
    lookup: Vec<Option<GgufVramExpertLoc>>,
    scores: Vec<f32>,
    dyn_slots: Vec<DynSlotMeta>,
    base_ptr: CUdeviceptr,
    decay: f32,
    hysteresis: f32,
    max_swaps_per_layer: usize,
    step: u64,
    pub static_count: usize,
    pub dynamic_count: usize,
    pub total_vram_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub promotes: u64,
}

impl Hy4GgufVcache {
    pub fn new(
        n_moe_layers: usize,
        n_expert: usize,
        base_ptr: CUdeviceptr,
        total_vram_bytes: usize,
        decay: f32,
        hysteresis: f32,
        max_swaps_per_layer: usize,
    ) -> Self {
        Self {
            n_moe_layers,
            n_expert,
            lookup: vec![None; n_moe_layers.saturating_mul(n_expert)],
            scores: vec![0.0; n_moe_layers.saturating_mul(n_expert)],
            dyn_slots: Vec::new(),
            base_ptr,
            decay: decay.clamp(0.5, 0.9999),
            hysteresis: hysteresis.max(1.0),
            max_swaps_per_layer,
            step: 0,
            static_count: 0,
            dynamic_count: 0,
            total_vram_bytes,
            hits: 0,
            misses: 0,
            promotes: 0,
        }
    }

    #[inline]
    pub fn expert_index(&self, ml: usize, eid: usize) -> Option<usize> {
        if ml < self.n_moe_layers && eid < self.n_expert {
            Some(ml * self.n_expert + eid)
        } else {
            None
        }
    }

    pub fn insert_static(&mut self, ml: usize, eid: usize, loc: GgufVramExpertLoc) {
        if let Some(idx) = self.expert_index(ml, eid) {
            self.lookup[idx] = Some(loc);
            self.static_count = self.static_count.saturating_add(1);
        }
    }

    pub fn add_dynamic_slot(&mut self, base_off: usize, slot_cap_bytes: usize) {
        self.dyn_slots.push(DynSlotMeta {
            base_off,
            gate_off: base_off,
            up_off: base_off,
            down_off: base_off,
            slot_cap_bytes,
            resident: None,
            last_step: 0,
            score: 0.0,
        });
        self.dynamic_count = self.dyn_slots.len();
    }

    #[inline]
    pub fn get(&self, ml: usize, eid: usize) -> Option<GgufVramExpertLoc> {
        let idx = self.expert_index(ml, eid)?;
        self.lookup[idx]
    }

    #[inline]
    pub fn resident_count(&self) -> usize {
        self.static_count
            .saturating_add(self.dyn_slots.iter().filter(|s| s.resident.is_some()).count())
    }

    #[inline]
    pub fn total_slot_count(&self) -> usize {
        self.static_count.saturating_add(self.dynamic_count)
    }

    pub fn advance_step(&mut self) {
        self.step = self.step.saturating_add(1);
        if (self.step & 63) == 0 {
            let d = self.decay.powi(64);
            for s in &mut self.scores {
                *s *= d;
            }
            for slot in &mut self.dyn_slots {
                slot.score *= d;
            }
        }
    }

    pub fn record_access(&mut self, ml: usize, eid: usize, hit: bool) {
        if hit {
            self.hits = self.hits.saturating_add(1);
        } else {
            self.misses = self.misses.saturating_add(1);
        }
        if let Some(idx) = self.expert_index(ml, eid) {
            let ns = self.scores[idx] + 1.0;
            self.scores[idx] = ns;
            if let Some(loc) = self.lookup[idx] {
                if !loc.is_static && loc.slot_idx < self.dyn_slots.len() {
                    self.dyn_slots[loc.slot_idx].last_step = self.step;
                    self.dyn_slots[loc.slot_idx].score = ns;
                }
            }
        }
    }

    pub fn plan_promote(
        &mut self,
        ml: usize,
        eid: usize,
        gate_bytes: usize,
        up_bytes: usize,
        down_bytes: usize,
        swaps_done_this_layer: usize,
    ) -> Option<Hy4gPromotePlan> {
        if self.dyn_slots.is_empty() || swaps_done_this_layer >= self.max_swaps_per_layer {
            return None;
        }
        let idx = self.expert_index(ml, eid)?;
        if self.lookup[idx].is_some() {
            return None;
        }
        let align256 = |n: usize| (n + 255) & !255;
        let g_sz = align256(gate_bytes);
        let u_sz = align256(up_bytes);
        let d_sz = align256(down_bytes);
        let need = g_sz.checked_add(u_sz)?.checked_add(d_sz)?;
        let cand_score = self.scores[idx];

        let mut best_free: Option<usize> = None;
        let mut best_victim: Option<(usize, f32)> = None;
        for (si, slot) in self.dyn_slots.iter().enumerate() {
            if slot.slot_cap_bytes < need {
                continue;
            }
            if slot.resident.is_none() {
                best_free = Some(si);
                break;
            }
            if self.step.saturating_sub(slot.last_step) < 4 {
                continue;
            }
            let replace = match best_victim {
                None => true,
                Some((_, bs)) => slot.score < bs,
            };
            if replace {
                best_victim = Some((si, slot.score));
            }
        }

        let pick = if let Some(si) = best_free {
            si
        } else if let Some((si, v_score)) = best_victim {
            if cand_score < v_score * self.hysteresis + 0.5 {
                return None;
            }
            si
        } else {
            return None;
        };

        let slot = &self.dyn_slots[pick];
        let gate_off = slot.base_off;
        let up_off = gate_off + g_sz;
        let down_off = up_off + u_sz;
        let evicted = slot.resident;
        Some(Hy4gPromotePlan {
            ml,
            eid,
            slot_idx: pick,
            gate_off,
            up_off,
            down_off,
            evicted,
        })
    }

    pub fn commit_promote(
        &mut self,
        plan: Hy4gPromotePlan,
        gate_dt: GgmlType,
        up_dt: GgmlType,
        down_dt: GgmlType,
        is_soa16: bool,
    ) {
        if let Some((ev_ml, ev_eid)) = plan.evicted {
            if let Some(ev_idx) = self.expert_index(ev_ml, ev_eid) {
                self.lookup[ev_idx] = None;
            }
        }
        if let Some(idx) = self.expert_index(plan.ml, plan.eid) {
            let score = self.scores[idx];
            if plan.slot_idx < self.dyn_slots.len() {
                let s = &mut self.dyn_slots[plan.slot_idx];
                s.gate_off = plan.gate_off;
                s.up_off = plan.up_off;
                s.down_off = plan.down_off;
                s.resident = Some((plan.ml, plan.eid));
                s.last_step = self.step;
                s.score = score;
            }
            self.lookup[idx] = Some(GgufVramExpertLoc {
                gate_ptr: self.base_ptr + plan.gate_off as u64,
                up_ptr: self.base_ptr + plan.up_off as u64,
                down_ptr: self.base_ptr + plan.down_off as u64,
                gate_dt,
                up_dt,
                down_dt,
                is_soa16,
                is_static: false,
                slot_idx: plan.slot_idx,
            });
            self.promotes = self.promotes.saturating_add(1);
        }
    }
}
