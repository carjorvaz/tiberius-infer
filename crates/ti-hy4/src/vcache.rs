use ti_cpu::{SkCode, HY4_E};

pub const VPROM_RING: usize = 8;
pub const VPROM_RING_PINNED: usize = 24;
pub const VPROM_MAX_PER_LAYER: usize = 4;
pub const VCACHE_DECAY: f64 = 0.992;
pub const VCACHE_LONG_DECAY: f64 = 0.996;
pub const VCACHE_LONG_FREQ_WEIGHT: f32 = 0.25;
pub const VCACHE_DEFAULT_MIN_EVICT_AGE: u64 = 4;
pub const VCACHE_HIT_HALVE_TOKENS: u64 = 64;
pub const VCACHE_HYST_STEADY: f32 = 1.25;
pub const VCACHE_HYST_WARMUP: f32 = 1.05;
pub const VCACHE_WARMUP_STEPS: u64 = 128;
pub const VCACHE_ADMIT_MIN_HITS: u16 = 2;
pub const VCACHE_PREFILL_SCORE_CAP: f32 = 56.0;
pub const VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT: f32 = 0.08;
pub const VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT: f32 = 0.10;
pub const VCACHE_STALE_PREFILL_VICTIM_DISCOUNT: f32 = 0.25;
pub const VCACHE_CROSS_CLASS_PENALTY: f32 = 1.5;
pub const VCACHE_WAVE9_LONG_DECAY: f64 = 0.9985;
pub const VCACHE_WAVE9_HYST_STEADY: f32 = 1.45;
pub const VCACHE_WAVE9_MIN_EVICT_AGE: u64 = 8;
pub const VCACHE_WAVE9_BATCH_ADMIT_MIN_HITS: u16 = 3;
pub const VCACHE_STEP_SWAP_BUDGET: usize = 16;
pub const VCACHE_PREFILL_D2D_MIN_CNT: usize = 8;
pub const VCACHE_PREFILL_HOT_DECODE_MIN_CNT: u16 = 64;

const VCACHE_MAX_FAST_CLASSES: usize = 32;

#[inline]
pub fn align4k(n: usize) -> usize {
    (n + 4095) & !4095
}

#[derive(Clone, Copy, Debug)]
pub struct GpuExpertEntry {
    pub dev_offset: usize,
    pub dn_off: usize,
    pub gu_code: SkCode,
    pub dn_code: SkCode,
    pub vcache_slot: i32,
}

impl GpuExpertEntry {
    pub const STATIC_SLOT: i32 = -1;

    #[inline]
    pub const fn new_static(
        dev_offset: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
    ) -> Self {
        Self {
            dev_offset,
            dn_off,
            gu_code,
            dn_code,
            vcache_slot: Self::STATIC_SLOT,
        }
    }

    #[inline]
    pub fn new_cached(
        dev_offset: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        vcache_slot: usize,
    ) -> Self {
        Self {
            dev_offset,
            dn_off,
            gu_code,
            dn_code,
            vcache_slot: i32::try_from(vcache_slot).expect("vcache slot index fits i32"),
        }
    }

    #[inline]
    pub const fn slot_index(&self) -> Option<usize> {
        if self.vcache_slot >= 0 {
            Some(self.vcache_slot as usize)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcacheSlotState {
    Free,
    Ready { ml: usize, eid: usize },
    Promoting { ml: usize, eid: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct VcachePromoteCmd {
    pub ml: usize,
    pub eid: usize,
    pub vslot: usize,
    pub dev_offset: usize,
    pub dn_off: usize,
    pub gu_code: SkCode,
    pub dn_code: SkCode,
    pub evicted: Option<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct SpecPendingTouch {
    ml: u16,
    eid: u16,
    rw: f32,
    slot: Option<u32>,
    row: u8,
}

#[derive(Clone, Copy)]
struct FastVictimEntry {
    s_idx: usize,
    score: f32,
    vml: usize,
    veid: usize,
    used: bool,
}

#[derive(Clone, Copy)]
enum SlotCandidate {
    Free {
        s_idx: usize,
        cap: usize,
    },
    Evict {
        s_idx: usize,
        cap: usize,
        score: f32,
        vml: usize,
        veid: usize,
    },
}

impl SlotCandidate {
    #[inline]
    fn into_slot_and_evicted(self) -> (usize, Option<(usize, usize)>) {
        match self {
            Self::Free { s_idx, .. } => (s_idx, None),
            Self::Evict {
                s_idx, vml, veid, ..
            } => (s_idx, Some((vml, veid))),
        }
    }
}

#[derive(Clone, Copy)]
enum ClassPickSource {
    Free,
    Other(usize),
    Same(usize),
}

#[derive(Clone, Copy)]
struct ClassPick {
    ci: usize,
    cap: usize,
    source: ClassPickSource,
    s_idx: usize,
    victim: Option<(f32, usize, usize)>,
}

#[derive(Clone, Copy)]
enum RebalanceVictimKind {
    Free,
    Ready { ml: usize, eid: usize, score: f32 },
}

#[derive(Clone, Copy)]
struct RebalanceVictim {
    s_idx: usize,
    cap: usize,
    kind: RebalanceVictimKind,
}

pub struct AdaptiveVcache {
    pub n_slots: usize,
    pub slot_stride: usize,
    pub base_offset: usize,
    pub moe_layers: usize,
    pub decay: f64,
    pub slots: Vec<VcacheSlotState>,
    pub vscore: Vec<f32>,
    pub inv_scale: f64,
    pub promoting_mask: Vec<bool>,
    pub step_count: u64,
    pub promotes_total: u64,
    pub deterministic: bool,
    slot_offsets: Vec<usize>,
    slot_caps: Vec<usize>,
    unique_class_caps: Vec<usize>,
    slot_class_id: Vec<Option<u8>>,
    slot_body_bytes: Vec<usize>,
    slot_byte_ratio: Vec<f32>,
    n_free_slots: usize,
    slot_ready_step: Vec<Option<u64>>,
    access_hits: Vec<u16>,
    admit_min_hits: u16,
    slot_prefill_only: Vec<bool>,
    slot_prefill_step: Vec<Option<u64>>,
    long_vscore: Vec<f32>,
    long_inv_scale: f64,
    long_decay: f64,
    long_freq_weight: f32,
    min_evict_age: u64,
    hyst_steady: f32,
    wave9_batch_admit: bool,
    step_swap_budget: usize,
    step_swaps_used: usize,
    byte_normalized_cross_class: bool,
    token_count: u64,
    hit_halve_units: u64,
    spec_pending: Vec<SpecPendingTouch>,
    in_spec_verify: bool,
}

impl AdaptiveVcache {
    pub fn new(moe_layers: usize, n_slots: usize, slot_stride: usize, base_offset: usize) -> Self {
        assert!(slot_stride == 0 || (slot_stride & 255) == 0);
        assert!((base_offset & 255) == 0);
        let slot_offsets: Vec<usize> = (0..n_slots).map(|s| base_offset + s * slot_stride).collect();
        let slot_caps = vec![slot_stride; n_slots];
        Self::new_with_slots(moe_layers, slot_offsets, slot_caps, base_offset)
    }

    pub fn new_with_slots(
        moe_layers: usize,
        slot_offsets: Vec<usize>,
        slot_caps: Vec<usize>,
        base_offset: usize,
    ) -> Self {
        assert_eq!(slot_offsets.len(), slot_caps.len());
        assert!((base_offset & 255) == 0);
        let mut max_cap = 0usize;
        for (&off, &cap) in slot_offsets.iter().zip(slot_caps.iter()) {
            assert!((off & 255) == 0);
            assert!(cap == 0 || (cap & 255) == 0);
            max_cap = max_cap.max(cap);
        }
        let n_slots = slot_offsets.len();
        let total_experts = moe_layers * HY4_E;
        let mut unique_class_caps: Vec<usize> = Vec::new();
        let mut slot_class_id: Vec<Option<u8>> = Vec::with_capacity(n_slots);
        for &cap in &slot_caps {
            let mut ci = 0usize;
            while ci < unique_class_caps.len() && unique_class_caps[ci] != cap {
                ci += 1;
            }
            if ci == unique_class_caps.len() {
                unique_class_caps.push(cap);
            }
            if ci < VCACHE_MAX_FAST_CLASSES {
                slot_class_id.push(Some(ci as u8));
            } else {
                slot_class_id.push(None);
            }
        }
        let slot_body_bytes = slot_caps.clone();
        let slot_byte_ratio = vec![1.0f32; n_slots];
        Self {
            n_slots,
            slot_stride: max_cap,
            base_offset,
            moe_layers,
            decay: VCACHE_DECAY,
            slots: vec![VcacheSlotState::Free; n_slots],
            vscore: vec![0.0f32; total_experts],
            inv_scale: 1.0,
            promoting_mask: vec![false; total_experts],
            step_count: 0,
            promotes_total: 0,
            deterministic: false,
            slot_offsets,
            slot_caps,
            unique_class_caps,
            slot_class_id,
            slot_body_bytes,
            slot_byte_ratio,
            n_free_slots: n_slots,
            slot_ready_step: vec![None; n_slots],
            access_hits: vec![0u16; total_experts],
            admit_min_hits: VCACHE_ADMIT_MIN_HITS,
            slot_prefill_only: vec![false; n_slots],
            slot_prefill_step: vec![None; n_slots],
            long_vscore: vec![0.0f32; total_experts],
            long_inv_scale: 1.0,
            long_decay: VCACHE_LONG_DECAY,
            long_freq_weight: 0.0,
            min_evict_age: 0,
            hyst_steady: VCACHE_HYST_STEADY,
            wave9_batch_admit: false,
            step_swap_budget: usize::MAX,
            step_swaps_used: 0,
            byte_normalized_cross_class: false,
            token_count: 0,
            hit_halve_units: 0,
            spec_pending: Vec::new(),
            in_spec_verify: false,
        }
    }

    #[inline]
    fn compute_slot_ratio(body_bytes: usize, cap: usize) -> f32 {
        if cap > 0 {
            (body_bytes.clamp(1, cap) as f32) / (cap as f32)
        } else {
            1.0
        }
    }

    #[inline]
    pub fn enable_wave8_policy(&mut self) {
        self.long_decay = VCACHE_LONG_DECAY;
        self.long_freq_weight = VCACHE_LONG_FREQ_WEIGHT;
        self.min_evict_age = VCACHE_DEFAULT_MIN_EVICT_AGE;
        self.hyst_steady = VCACHE_HYST_STEADY;
        self.byte_normalized_cross_class = true;
    }

    #[inline]
    pub fn enable_wave9_policy(&mut self) {
        self.long_decay = VCACHE_LONG_DECAY;
        self.long_freq_weight = VCACHE_LONG_FREQ_WEIGHT;
        self.min_evict_age = VCACHE_DEFAULT_MIN_EVICT_AGE;
        self.hyst_steady = VCACHE_HYST_STEADY;
        self.byte_normalized_cross_class = true;
        self.wave9_batch_admit = true;
        self.step_swap_budget = usize::MAX;
        self.admit_min_hits = VCACHE_ADMIT_MIN_HITS;
    }

    #[inline]
    pub fn set_long_freq_policy(&mut self, long_decay: f64, long_freq_weight: f32) {
        self.long_decay = long_decay.clamp(0.5, 0.99999);
        self.long_freq_weight = if long_freq_weight.is_finite() {
            long_freq_weight.max(0.0)
        } else {
            0.0
        };
    }

    #[inline]
    pub fn set_min_evict_age(&mut self, min_age: u64) {
        self.min_evict_age = min_age;
    }

    #[inline]
    pub fn set_hyst_steady(&mut self, hyst: f32) {
        if hyst.is_finite() && hyst >= 1.0 {
            self.hyst_steady = hyst;
        }
    }

    #[inline]
    pub fn hyst_steady(&self) -> f32 {
        self.hyst_steady
    }

    #[inline]
    pub fn long_decay(&self) -> f64 {
        self.long_decay
    }

    #[inline]
    pub fn admit_min_hits(&self) -> u16 {
        self.admit_min_hits
    }

    #[inline]
    pub fn set_admit_min_hits(&mut self, hits: u16) {
        self.admit_min_hits = hits.max(1);
    }

    #[inline]
    pub fn set_step_regime(&mut self, _distinct_seqs: usize, _is_prefill: bool) {
        if self.wave9_batch_admit {
            self.hyst_steady = VCACHE_HYST_STEADY;
            self.min_evict_age = VCACHE_DEFAULT_MIN_EVICT_AGE;
            self.admit_min_hits = VCACHE_ADMIT_MIN_HITS;
        }
    }

    #[inline]
    pub fn set_batch_concurrency(&mut self, distinct_seqs: usize) {
        self.set_step_regime(distinct_seqs, false);
    }

    #[inline]
    pub fn set_step_swap_budget(&mut self, budget: usize) {
        self.step_swap_budget = budget;
    }

    #[inline]
    pub fn step_swap_budget(&self) -> usize {
        self.step_swap_budget
    }

    #[inline]
    pub fn step_swaps_used(&self) -> usize {
        self.step_swaps_used
    }

    #[inline]
    pub fn remaining_step_swap_budget(&self) -> usize {
        self.step_swap_budget.saturating_sub(self.step_swaps_used)
    }

    #[inline]
    pub fn reset_step_swap_budget(&mut self) {
        self.step_swaps_used = 0;
    }

    #[inline]
    pub fn is_promoting(&self, ml: usize, eid: usize) -> bool {
        self.promoting_mask
            .get(ml * HY4_E + eid)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn n_free_slots(&self) -> usize {
        self.n_free_slots
    }

    pub fn sync_free_slots(&mut self) {
        let mut free_cnt = 0usize;
        for &st in &self.slots {
            if matches!(st, VcacheSlotState::Free) {
                free_cnt += 1;
            }
        }
        self.n_free_slots = free_cnt;
    }

    #[inline]
    pub fn set_byte_normalized_cross_class(&mut self, enabled: bool) {
        self.byte_normalized_cross_class = enabled;
    }

    #[inline]
    pub fn set_slot_body_bytes(&mut self, slot: usize, body_bytes: usize) {
        if slot < self.slot_body_bytes.len() {
            self.slot_body_bytes[slot] = body_bytes;
            self.slot_byte_ratio[slot] =
                Self::compute_slot_ratio(body_bytes, self.slot_caps[slot]);
        }
    }

    #[inline]
    pub fn slot_body_bytes(&self, slot: usize) -> usize {
        self.slot_body_bytes.get(slot).copied().unwrap_or(0)
    }

    #[inline]
    pub fn slot_byte_ratio(&self, slot: usize) -> f32 {
        self.slot_byte_ratio.get(slot).copied().unwrap_or(1.0)
    }

    #[inline]
    pub fn token_count(&self) -> u64 {
        self.token_count
    }

    #[inline]
    pub fn hit_halve_units(&self) -> u64 {
        self.hit_halve_units
    }

    #[inline]
    pub fn long_freq_weight(&self) -> f32 {
        self.long_freq_weight
    }

    #[inline]
    pub fn min_evict_age(&self) -> u64 {
        self.min_evict_age
    }

    #[inline]
    pub fn byte_normalized_cross_class(&self) -> bool {
        self.byte_normalized_cross_class
    }

    #[inline]
    pub fn seed_expert(&mut self, ml: usize, eid: usize, init_score: f32, init_hits: u16) {
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            self.vscore[idx] = (init_score as f64 * self.inv_scale) as f32;
            self.access_hits[idx] = init_hits;
        }
    }

    #[inline]
    pub fn seed_expert_long(&mut self, ml: usize, eid: usize, init_long_score: f32) {
        let idx = ml * HY4_E + eid;
        if idx < self.long_vscore.len() {
            self.long_vscore[idx] = (init_long_score.max(0.0) as f64 * self.long_inv_scale) as f32;
        }
    }

    pub fn seed_profile_global(
        &mut self,
        counts: &[u64],
        resident: &[Option<GpuExpertEntry>],
        init_hits: u16,
    ) {
        let total = self.moe_layers * HY4_E;
        let len = total.min(counts.len());
        let mut global_max = 1u64;
        for &c in &counts[..len] {
            if c > global_max {
                global_max = c;
            }
        }
        let inv_max = 1.0f64 / (global_max as f64);
        for idx in 0..len {
            let norm = ((counts[idx] as f64) * inv_max) as f32;
            self.long_vscore[idx] = ((norm * 4.0) as f64 * self.long_inv_scale) as f32;
            if let Some(s) = resident.get(idx).and_then(|e| *e).and_then(|ge| ge.slot_index()) {
                self.vscore[idx] = ((0.35 + 0.65 * norm) as f64 * self.inv_scale) as f32;
                self.access_hits[idx] = init_hits;
                if s < self.slot_ready_step.len() {
                    self.slot_ready_step[s] = None;
                }
            }
        }
        self.sync_free_slots();
    }

    #[inline]
    pub fn set_deterministic(&mut self, deterministic: bool) {
        self.deterministic = deterministic;
    }

    #[inline]
    pub fn score(&self, ml: usize, eid: usize) -> f32 {
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            (self.vscore[idx] as f64 / self.inv_scale.max(1e-12)) as f32
        } else {
            0.0
        }
    }

    #[inline]
    pub fn long_score(&self, ml: usize, eid: usize) -> f32 {
        let idx = ml * HY4_E + eid;
        if idx < self.long_vscore.len() {
            (self.long_vscore[idx] as f64 / self.long_inv_scale.max(1e-12)) as f32
        } else {
            0.0
        }
    }

    #[inline]
    pub fn effective_score(&self, ml: usize, eid: usize) -> f32 {
        let s = self.score(ml, eid);
        if self.long_freq_weight > 0.0 {
            s + self.long_freq_weight * self.long_score(ml, eid)
        } else {
            s
        }
    }

    #[inline]
    fn compare_score_idx(&self, idx: usize, inv_s: f32, long_w_inv: f32) -> f32 {
        if self.long_freq_weight > 0.0 {
            self.vscore[idx] * inv_s + self.long_vscore[idx] * long_w_inv
        } else {
            self.vscore[idx]
        }
    }

    #[inline]
    fn score_scales(&self) -> (f32, f32) {
        if self.long_freq_weight > 0.0 {
            let inv_s = (1.0 / self.inv_scale.max(1e-12)) as f32;
            let long_w_inv = (self.long_freq_weight as f64 / self.long_inv_scale.max(1e-12)) as f32;
            (inv_s, long_w_inv)
        } else {
            (1.0, 0.0)
        }
    }

    #[inline]
    pub fn advance_step(&mut self) {
        self.advance_step_batch(1, 1);
    }

    #[inline]
    pub fn advance_step_tokens(&mut self, batch_tokens: usize) {
        self.advance_step_batch(batch_tokens, 1);
    }

    #[inline]
    pub fn advance_step_prefill(&mut self) {
        self.advance_step_inner(1, 1, true);
    }

    #[inline]
    pub fn advance_step_batch(&mut self, committed_tokens: usize, distinct_seqs: usize) {
        self.advance_step_inner(committed_tokens, distinct_seqs, false);
    }

    #[inline]
    fn advance_step_inner(
        &mut self,
        committed_tokens: usize,
        distinct_seqs: usize,
        is_prefill: bool,
    ) {
        let toks = committed_tokens.max(1);
        let seqs = distinct_seqs.max(1);
        self.step_count += 1;
        self.step_swaps_used = 0;
        self.set_step_regime(seqs, is_prefill);
        let prev_bucket = self.hit_halve_units / VCACHE_HIT_HALVE_TOKENS;
        self.token_count = self.token_count.saturating_add(toks as u64);
        let halve_add = ((toks as u64) + (seqs as u64) - 1) / (seqs as u64);
        self.hit_halve_units = self.hit_halve_units.saturating_add(halve_add.max(1));
        let new_bucket = self.hit_halve_units / VCACHE_HIT_HALVE_TOKENS;

        let eff_pow = toks.min(16) as i32;
        if seqs == 1 {
            if eff_pow == 1 {
                self.inv_scale /= self.decay;
                self.long_inv_scale /= self.long_decay;
            } else {
                self.inv_scale /= self.decay.powi(eff_pow);
                self.long_inv_scale /= self.long_decay.powi(eff_pow);
            }
        } else {
            let eff_exp = ((toks as f64) / (seqs as f64).sqrt()).clamp(1.0, 4.0);
            self.inv_scale /= self.decay.powf(eff_exp);
            self.long_inv_scale /= self.long_decay.powi(eff_pow);
        }

        if self.inv_scale > 1.0e12 {
            let norm = (1.0 / self.inv_scale) as f32;
            for s in &mut self.vscore {
                *s *= norm;
            }
            self.inv_scale = 1.0;
        }
        if self.long_inv_scale > 1.0e12 {
            let norm = (1.0 / self.long_inv_scale) as f32;
            for s in &mut self.long_vscore {
                *s *= norm;
            }
            self.long_inv_scale = 1.0;
        }
        if new_bucket > prev_bucket {
            let shift = (new_bucket - prev_bucket).min(16) as u32;
            for h in &mut self.access_hits {
                *h >>= shift;
            }
        }
    }

    #[inline]
    pub fn record_access(&mut self, ml: usize, eid: usize, rw: f32) {
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            let w = (1.0 + 0.5 * rw) as f64;
            self.vscore[idx] += (w * self.inv_scale) as f32;
            self.long_vscore[idx] += (w * self.long_inv_scale) as f32;
            self.access_hits[idx] = self.access_hits[idx].saturating_add(1);
        }
    }

    #[inline]
    pub fn begin_spec_verify(&mut self) {
        self.spec_pending.clear();
        self.in_spec_verify = true;
    }

    #[inline]
    pub fn in_spec_verify(&self) -> bool {
        self.in_spec_verify
    }

    #[inline]
    pub fn record_spec_row_access(
        &mut self,
        row: usize,
        ml: usize,
        eid: usize,
        rw: f32,
        resident_slot: Option<usize>,
    ) {
        if !self.in_spec_verify || row == 0 {
            self.touch_decode_hit(ml, eid, rw, resident_slot);
            return;
        }
        if ml < self.moe_layers && eid < HY4_E && row <= u8::MAX as usize {
            self.spec_pending.push(SpecPendingTouch {
                ml: ml as u16,
                eid: eid as u16,
                rw,
                slot: resident_slot.and_then(|s| u32::try_from(s).ok()),
                row: row as u8,
            });
        }
    }

    pub fn commit_spec_verify(&mut self, accepted_draft: usize) {
        if !self.in_spec_verify {
            return;
        }
        self.in_spec_verify = false;
        let len = self.spec_pending.len();
        for i in 0..len {
            let t = self.spec_pending[i];
            if (t.row as usize) <= accepted_draft {
                self.touch_decode_hit(
                    t.ml as usize,
                    t.eid as usize,
                    t.rw,
                    t.slot.map(|s| s as usize),
                );
            }
        }
        self.spec_pending.clear();
        self.advance_step_tokens(1 + accepted_draft);
    }

    pub fn commit_spec_rows_mask(&mut self, accepted_row_mask: u32, committed_tokens: usize) {
        self.commit_spec_rows_mask_batch(accepted_row_mask, committed_tokens, 1);
    }

    pub fn commit_spec_rows_mask_batch(
        &mut self,
        accepted_row_mask: u32,
        committed_tokens: usize,
        distinct_seqs: usize,
    ) {
        if !self.in_spec_verify {
            return;
        }
        self.in_spec_verify = false;
        let len = self.spec_pending.len();
        for i in 0..len {
            let t = self.spec_pending[i];
            let r = t.row as u32;
            if r < 32 && ((accepted_row_mask >> r) & 1) != 0 {
                self.touch_decode_hit(
                    t.ml as usize,
                    t.eid as usize,
                    t.rw,
                    t.slot.map(|s| s as usize),
                );
            }
        }
        self.spec_pending.clear();
        self.advance_step_batch(committed_tokens.max(1), distinct_seqs);
    }

    pub fn abort_spec_verify(&mut self) {
        self.spec_pending.clear();
        self.in_spec_verify = false;
    }

    #[inline]
    pub fn record_prefill_chunk_access(
        &mut self,
        ml: usize,
        eid: usize,
        cnt: u16,
        resident_slot: Option<usize>,
    ) {
        if cnt == 0 {
            return;
        }
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            let boost = ((cnt as f32).sqrt() * 3.5).min(48.0);
            let cur_norm = self.score(ml, eid);
            let target_norm = (cur_norm + boost)
                .min(VCACHE_PREFILL_SCORE_CAP)
                .max(cur_norm);
            self.vscore[idx] = (target_norm as f64 * self.inv_scale) as f32;
            let hit_add = if cnt >= 4 { 2u16 } else { 1u16 };
            self.access_hits[idx] = self.access_hits[idx].saturating_add(hit_add);
        }
        if let Some(s) = resident_slot {
            if s < self.slot_prefill_step.len() {
                self.slot_prefill_step[s] = Some(self.step_count);
            }
        }
    }

    #[inline]
    pub fn touch_decode_hit(
        &mut self,
        ml: usize,
        eid: usize,
        rw: f32,
        resident_slot: Option<usize>,
    ) {
        if let Some(s) = resident_slot {
            if s < self.slot_prefill_only.len() && self.slot_prefill_only[s] {
                self.slot_prefill_only[s] = false;
                let idx = ml * HY4_E + eid;
                if idx < self.vscore.len() && self.score(ml, eid) > 8.0 {
                    self.vscore[idx] = (8.0f64 * self.inv_scale) as f32;
                }
            }
        }
        self.record_access(ml, eid, rw);
    }

    #[inline]
    pub fn slot_is_prefill_only(&self, slot: usize) -> bool {
        self.slot_prefill_only.get(slot).copied().unwrap_or(false)
    }

    #[inline]
    fn slot_protected_by_min_age(&self, s_idx: usize, for_prefill: bool) -> bool {
        if self.min_evict_age == 0 || for_prefill || self.slot_prefill_only[s_idx] {
            return false;
        }
        self.slot_ready_step[s_idx]
            .map_or(false, |ready_step| self.step_count.saturating_sub(ready_step) < self.min_evict_age)
    }

    #[inline]
    fn effective_victim_score(
        &self,
        s_idx: usize,
        vml: usize,
        veid: usize,
        for_prefill: bool,
        inv_s: f32,
        long_w_inv: f32,
    ) -> f32 {
        let raw = self.compare_score_idx(vml * HY4_E + veid, inv_s, long_w_inv);
        let is_pf_slot = self.slot_prefill_only[s_idx];
        if for_prefill {
            if is_pf_slot {
                let stale = self.slot_prefill_step[s_idx]
                    .map_or(true, |pf_step| self.step_count.saturating_sub(pf_step) >= 2);
                if stale {
                    raw * VCACHE_STALE_PREFILL_VICTIM_DISCOUNT
                } else {
                    raw
                }
            } else {
                raw * VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT
            }
        } else if is_pf_slot {
            raw * VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT
        } else {
            raw
        }
    }

    #[inline]
    fn victim_density_score(
        &self,
        s_idx: usize,
        vml: usize,
        veid: usize,
        cap: usize,
        for_prefill: bool,
        inv_s: f32,
        long_w_inv: f32,
    ) -> f32 {
        let vs = self.effective_victim_score(s_idx, vml, veid, for_prefill, inv_s, long_w_inv);
        if self.byte_normalized_cross_class && cap > 0 {
            vs * self.slot_byte_ratio[s_idx]
        } else {
            vs
        }
    }

    #[inline]
    fn cand_wins_slot(
        &self,
        cand_score: f32,
        cand_body: usize,
        cap: usize,
        is_exact: bool,
        has_exact_class: bool,
        victim_score_or_density: f32,
        eff_hyst: f32,
    ) -> bool {
        if self.byte_normalized_cross_class && cap > 0 {
            let cb = cand_body.clamp(1, cap);
            let cand_density = cand_score * ((cb as f32) / (cap as f32));
            cand_density > victim_score_or_density * eff_hyst
        } else if is_exact || !has_exact_class {
            cand_score > victim_score_or_density * eff_hyst
        } else {
            cand_score > victim_score_or_density * (eff_hyst * VCACHE_CROSS_CLASS_PENALTY)
        }
    }

    #[inline]
    pub fn hyst_threshold(&self) -> f32 {
        if self.step_count < VCACHE_WARMUP_STEPS {
            VCACHE_HYST_WARMUP
        } else {
            self.hyst_steady
        }
    }

    #[inline]
    fn prefers_free(cur: Option<SlotCandidate>, cap: usize) -> bool {
        match cur {
            None => true,
            Some(SlotCandidate::Evict { .. }) => true,
            Some(SlotCandidate::Free { cap: bcap, .. }) => cap < bcap,
        }
    }

    #[inline]
    fn prefers_evict(cur: Option<SlotCandidate>, cap: usize, vs: f32) -> bool {
        match cur {
            None => true,
            Some(SlotCandidate::Free { .. }) => false,
            Some(SlotCandidate::Evict {
                cap: bcap,
                score: bv,
                ..
            }) => cap < bcap || (cap == bcap && vs < bv),
        }
    }

    #[inline]
    fn is_better_class_pick(cand: ClassPick, cur: Option<ClassPick>) -> bool {
        let Some(b) = cur else {
            return true;
        };
        match (cand.victim, b.victim) {
            (None, Some(_)) => true,
            (None, None) => cand.cap < b.cap,
            (Some(_), None) => false,
            (Some((sc, _, _)), Some((bv, _, _))) => {
                cand.cap < b.cap
                    || (cand.cap == b.cap && (sc < bv || (sc == bv && cand.s_idx < b.s_idx)))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_slot_promotion(
        &mut self,
        ml: usize,
        eid: usize,
        vslot: usize,
        evicted: Option<(usize, usize)>,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        for_prefill: bool,
    ) -> VcachePromoteCmd {
        let idx = ml * HY4_E + eid;
        debug_assert!(idx < self.promoting_mask.len());
        debug_assert!(!self.promoting_mask[idx]);
        debug_assert!(resident[idx].is_none());
        debug_assert!(vslot < self.slots.len());
        if let Some((eml, eeid)) = evicted {
            debug_assert_eq!(self.slots[vslot], VcacheSlotState::Ready { ml: eml, eid: eeid });
            resident[eml * HY4_E + eeid] = None;
        } else {
            debug_assert_eq!(self.slots[vslot], VcacheSlotState::Free);
            self.n_free_slots = self.n_free_slots.saturating_sub(1);
        }
        self.promoting_mask[idx] = true;
        self.slots[vslot] = VcacheSlotState::Promoting { ml, eid };
        self.slot_body_bytes[vslot] = body_bytes;
        self.slot_byte_ratio[vslot] =
            Self::compute_slot_ratio(body_bytes, self.slot_caps[vslot]);
        self.slot_prefill_only[vslot] = for_prefill;
        self.slot_prefill_step[vslot] = for_prefill.then_some(self.step_count);
        VcachePromoteCmd {
            ml,
            eid,
            vslot,
            dev_offset: self.slot_offsets[vslot],
            dn_off,
            gu_code,
            dn_code,
            evicted,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reserve_victim_slot(
        &mut self,
        ml: usize,
        cand_eid: usize,
        cand_score: f32,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        hyst: f32,
        active_mask: Option<&[u64; 8]>,
        for_prefill: bool,
    ) -> Option<VcachePromoteCmd> {
        let idx = ml * HY4_E + cand_eid;
        if body_bytes > self.slot_stride
            || idx >= self.promoting_mask.len()
            || resident[idx].is_some()
            || self.promoting_mask[idx]
        {
            return None;
        }
        let (inv_s, long_w_inv) = self.score_scales();
        let cand_cap = align4k(body_bytes);
        let cand_admit = self.access_hits[idx] >= self.admit_min_hits;
        let mut has_exact_class = false;
        let mut best_exact: Option<SlotCandidate> = None;
        let mut best_fallback: Option<SlotCandidate> = None;
        let mut best_cross: Option<SlotCandidate> = None;

        for (s_idx, &st) in self.slots.iter().enumerate() {
            let cap = self.slot_caps[s_idx];
            if cap < body_bytes {
                continue;
            }
            let is_exact = cap == cand_cap;
            if is_exact {
                has_exact_class = true;
            }
            match st {
                VcacheSlotState::Free => {
                    if is_exact {
                        best_exact = Some(SlotCandidate::Free { s_idx, cap });
                        break;
                    }
                    if Self::prefers_free(best_fallback, cap) {
                        best_fallback = Some(SlotCandidate::Free { s_idx, cap });
                    }
                    if Self::prefers_free(best_cross, cap) {
                        best_cross = Some(SlotCandidate::Free { s_idx, cap });
                    }
                }
                VcacheSlotState::Ready { ml: vml, eid: veid } => {
                    if !cand_admit || self.slot_protected_by_min_age(s_idx, for_prefill) {
                        continue;
                    }
                    if vml == ml {
                        match active_mask {
                            Some(mask) => {
                                if veid < HY4_E && ((mask[veid >> 6] >> (veid & 63)) & 1) != 0 {
                                    continue;
                                }
                            }
                            None => continue,
                        }
                    }
                    let vs = self.victim_density_score(
                        s_idx,
                        vml,
                        veid,
                        cap,
                        for_prefill,
                        inv_s,
                        long_w_inv,
                    );
                    let eff_hyst = if vml == ml {
                        (hyst * 0.92).max(1.08)
                    } else {
                        hyst
                    };
                    if is_exact {
                        if self.cand_wins_slot(cand_score, body_bytes, cap, true, true, vs, eff_hyst)
                        {
                            let take = match best_exact {
                                None => true,
                                Some(SlotCandidate::Free { .. }) => false,
                                Some(SlotCandidate::Evict { score: bv, .. }) => vs < bv,
                            };
                            if take {
                                best_exact = Some(SlotCandidate::Evict {
                                    s_idx,
                                    cap,
                                    score: vs,
                                    vml,
                                    veid,
                                });
                            }
                        }
                    } else {
                        if self.cand_wins_slot(
                            cand_score,
                            body_bytes,
                            cap,
                            false,
                            false,
                            vs,
                            eff_hyst,
                        ) && Self::prefers_evict(best_fallback, cap, vs)
                        {
                            best_fallback = Some(SlotCandidate::Evict {
                                s_idx,
                                cap,
                                score: vs,
                                vml,
                                veid,
                            });
                        }
                        if self.cand_wins_slot(
                            cand_score,
                            body_bytes,
                            cap,
                            false,
                            true,
                            vs,
                            eff_hyst,
                        ) && Self::prefers_evict(best_cross, cap, vs)
                        {
                            best_cross = Some(SlotCandidate::Evict {
                                s_idx,
                                cap,
                                score: vs,
                                vml,
                                veid,
                            });
                        }
                    }
                }
                VcacheSlotState::Promoting { .. } => {}
            }
        }

        let chosen = if has_exact_class {
            best_exact.or(best_cross)?
        } else {
            best_fallback?
        };
        let (vslot, evicted) = chosen.into_slot_and_evicted();
        Some(self.begin_slot_promotion(
            ml,
            cand_eid,
            vslot,
            evicted,
            resident,
            body_bytes,
            dn_off,
            gu_code,
            dn_code,
            for_prefill,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_promote_eid(
        &mut self,
        ml: usize,
        cand_eid: usize,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
    ) -> Option<VcachePromoteCmd> {
        self.try_promote_eid_with_active(
            ml,
            cand_eid,
            resident,
            body_bytes,
            dn_off,
            gu_code,
            dn_code,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_promote_eid_with_active(
        &mut self,
        ml: usize,
        cand_eid: usize,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        active_mask: Option<&[u64; 8]>,
    ) -> Option<VcachePromoteCmd> {
        let idx = ml * HY4_E + cand_eid;
        if self.deterministic
            || self.n_slots == 0
            || idx >= self.vscore.len()
            || resident[idx].is_some()
            || self.promoting_mask[idx]
        {
            return None;
        }
        let (inv_s, long_w_inv) = self.score_scales();
        let cand_score = self.compare_score_idx(idx, inv_s, long_w_inv);
        let hyst = self.hyst_threshold();
        self.reserve_victim_slot(
            ml,
            cand_eid,
            cand_score,
            resident,
            body_bytes,
            dn_off,
            gu_code,
            dn_code,
            hyst,
            active_mask,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_promote_prefill_eid_with_active(
        &mut self,
        ml: usize,
        cand_eid: usize,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        active_mask: Option<&[u64; 8]>,
    ) -> Option<VcachePromoteCmd> {
        let idx = ml * HY4_E + cand_eid;
        if self.deterministic
            || self.n_slots == 0
            || idx >= self.vscore.len()
            || resident[idx].is_some()
            || self.promoting_mask[idx]
        {
            return None;
        }
        let (inv_s, long_w_inv) = self.score_scales();
        let cand_score = self.compare_score_idx(idx, inv_s, long_w_inv);
        let hyst = self.hyst_threshold();
        self.reserve_victim_slot(
            ml,
            cand_eid,
            cand_score,
            resident,
            body_bytes,
            dn_off,
            gu_code,
            dn_code,
            hyst,
            active_mask,
            true,
        )
    }

    #[inline]
    fn insert_coldest_victim(
        arr: &mut [Option<FastVictimEntry>; VPROM_MAX_PER_LAYER],
        len: &mut usize,
        entry: FastVictimEntry,
    ) {
        let k = *len;
        if k == VPROM_MAX_PER_LAYER {
            if let Some(last) = arr[VPROM_MAX_PER_LAYER - 1] {
                if entry.score > last.score
                    || (entry.score == last.score && entry.s_idx >= last.s_idx)
                {
                    return;
                }
            }
        }
        let mut pos = k.min(VPROM_MAX_PER_LAYER - 1);
        if k < VPROM_MAX_PER_LAYER {
            *len = k + 1;
        }
        while pos > 0 {
            if let Some(prev) = arr[pos - 1] {
                if entry.score < prev.score
                    || (entry.score == prev.score && entry.s_idx < prev.s_idx)
                {
                    arr[pos] = Some(prev);
                    pos -= 1;
                    continue;
                }
            }
            break;
        }
        arr[pos] = Some(entry);
    }

    pub fn plan_layer_promotions<F>(
        &mut self,
        ml: usize,
        layer_misses: &[(usize, f32)],
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        max_cmds: usize,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        self.plan_layer_promotions_with_active(ml, layer_misses, resident, meta_of, max_cmds, None)
    }

    pub fn plan_layer_promotions_with_active<F>(
        &mut self,
        ml: usize,
        layer_misses: &[(usize, f32)],
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        max_cmds: usize,
        active_mask: Option<&[u64; 8]>,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        let eff_max_cmds = max_cmds.min(self.remaining_step_swap_budget());
        if self.deterministic || self.n_slots == 0 || eff_max_cmds == 0 || layer_misses.is_empty() {
            return Vec::new();
        }
        let (inv_s, long_w_inv) = self.score_scales();
        let mut seen = [false; HY4_E];
        let mut raw_cands: [(usize, f32); HY4_E] = [(0, 0.0); HY4_E];
        let mut n_raw = 0usize;
        let mut any_admitted = false;
        for &(eid, _) in layer_misses {
            if eid >= HY4_E || seen[eid] {
                continue;
            }
            seen[eid] = true;
            let idx = ml * HY4_E + eid;
            if idx < self.vscore.len() && resident[idx].is_none() && !self.promoting_mask[idx] {
                let sc = self.compare_score_idx(idx, inv_s, long_w_inv);
                raw_cands[n_raw] = (eid, sc);
                n_raw += 1;
                if self.access_hits[idx] >= self.admit_min_hits {
                    any_admitted = true;
                }
            }
        }
        if n_raw == 0 || (self.n_free_slots == 0 && !any_admitted) {
            return Vec::new();
        }

        let hyst = self.hyst_threshold();
        let same_hyst = (hyst * 0.92).max(1.08);
        let mut scanned_free = 0usize;
        let n_classes = self.unique_class_caps.len().min(VCACHE_MAX_FAST_CLASSES);
        let class_overflow =
            eff_max_cmds > VPROM_MAX_PER_LAYER || self.unique_class_caps.len() > VCACHE_MAX_FAST_CLASSES;
        let mut class_free_slots: [[Option<usize>; VPROM_MAX_PER_LAYER]; VCACHE_MAX_FAST_CLASSES] =
            [[None; VPROM_MAX_PER_LAYER]; VCACHE_MAX_FAST_CLASSES];
        let mut class_free_len = [0usize; VCACHE_MAX_FAST_CLASSES];
        let mut class_free_head = [0usize; VCACHE_MAX_FAST_CLASSES];
        let mut class_other: [[Option<FastVictimEntry>; VPROM_MAX_PER_LAYER];
            VCACHE_MAX_FAST_CLASSES] = [[None; VPROM_MAX_PER_LAYER]; VCACHE_MAX_FAST_CLASSES];
        let mut class_other_len = [0usize; VCACHE_MAX_FAST_CLASSES];
        let mut class_same: [[Option<FastVictimEntry>; VPROM_MAX_PER_LAYER];
            VCACHE_MAX_FAST_CLASSES] = [[None; VPROM_MAX_PER_LAYER]; VCACHE_MAX_FAST_CLASSES];
        let mut class_same_len = [0usize; VCACHE_MAX_FAST_CLASSES];

        for (s_idx, &st) in self.slots.iter().enumerate() {
            let ci_opt = self.slot_class_id[s_idx]
                .map(|c| c as usize)
                .filter(|&c| c < n_classes);
            match st {
                VcacheSlotState::Free => {
                    scanned_free += 1;
                    if let Some(ci) = ci_opt {
                        if class_free_len[ci] < VPROM_MAX_PER_LAYER {
                            class_free_slots[ci][class_free_len[ci]] = Some(s_idx);
                            class_free_len[ci] += 1;
                        }
                    }
                }
                VcacheSlotState::Ready { ml: vml, eid: veid } => {
                    let Some(ci) = ci_opt else {
                        continue;
                    };
                    if !any_admitted || self.slot_protected_by_min_age(s_idx, false) {
                        continue;
                    }
                    let cap = self.slot_caps[s_idx];
                    if vml == ml {
                        match active_mask {
                            Some(mask) => {
                                if veid < HY4_E && ((mask[veid >> 6] >> (veid & 63)) & 1) != 0 {
                                    continue;
                                }
                            }
                            None => continue,
                        }
                        let vs = self.victim_density_score(
                            s_idx,
                            vml,
                            veid,
                            cap,
                            false,
                            inv_s,
                            long_w_inv,
                        );
                        Self::insert_coldest_victim(
                            &mut class_same[ci],
                            &mut class_same_len[ci],
                            FastVictimEntry {
                                s_idx,
                                score: vs,
                                vml,
                                veid,
                                used: false,
                            },
                        );
                    } else {
                        let vs = self.victim_density_score(
                            s_idx,
                            vml,
                            veid,
                            cap,
                            false,
                            inv_s,
                            long_w_inv,
                        );
                        Self::insert_coldest_victim(
                            &mut class_other[ci],
                            &mut class_other_len[ci],
                            FastVictimEntry {
                                s_idx,
                                score: vs,
                                vml,
                                veid,
                                used: false,
                            },
                        );
                    }
                }
                VcacheSlotState::Promoting { .. } => {}
            }
        }

        self.n_free_slots = scanned_free;
        let any_free = scanned_free > 0;
        if !any_free && !any_admitted {
            return Vec::new();
        }

        raw_cands[..n_raw].sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut cmds = Vec::with_capacity(eff_max_cmds);
        for &(cand_eid, cand_score) in &raw_cands[..n_raw] {
            if cmds.len() >= eff_max_cmds {
                break;
            }
            let idx = ml * HY4_E + cand_eid;
            let cand_admit = self.access_hits[idx] >= self.admit_min_hits;
            if !any_free && !cand_admit {
                continue;
            }
            if idx >= self.promoting_mask.len()
                || resident[idx].is_some()
                || self.promoting_mask[idx]
            {
                continue;
            }
            let Some((body_bytes, dn_off, gu_code, dn_code)) = meta_of(ml, cand_eid) else {
                continue;
            };
            if body_bytes > self.slot_stride {
                continue;
            }

            if class_overflow {
                if let Some(cmd) = self.reserve_victim_slot(
                    ml,
                    cand_eid,
                    cand_score,
                    resident,
                    body_bytes,
                    dn_off,
                    gu_code,
                    dn_code,
                    hyst,
                    active_mask,
                    false,
                ) {
                    cmds.push(cmd);
                }
                continue;
            }

            let cand_cap = align4k(body_bytes);
            let mut exact_ci = None;
            for ci in 0..n_classes {
                if self.unique_class_caps[ci] == cand_cap {
                    exact_ci = Some(ci);
                    break;
                }
            }

            let pick_class_best = |ci: usize,
                                   is_exact: bool,
                                   has_exact: bool,
                                   free_slots: &[[Option<usize>; VPROM_MAX_PER_LAYER]; VCACHE_MAX_FAST_CLASSES],
                                   free_head: &[usize; VCACHE_MAX_FAST_CLASSES],
                                   free_len: &[usize; VCACHE_MAX_FAST_CLASSES],
                                   other: &[[Option<FastVictimEntry>; VPROM_MAX_PER_LAYER]; VCACHE_MAX_FAST_CLASSES],
                                   other_len: &[usize; VCACHE_MAX_FAST_CLASSES],
                                   same: &[[Option<FastVictimEntry>; VPROM_MAX_PER_LAYER]; VCACHE_MAX_FAST_CLASSES],
                                   same_len: &[usize; VCACHE_MAX_FAST_CLASSES]|
             -> Option<ClassPick> {
                let cap = self.unique_class_caps[ci];
                if free_head[ci] < free_len[ci] {
                    let s_idx = free_slots[ci][free_head[ci]]?;
                    return Some(ClassPick {
                        ci,
                        cap,
                        source: ClassPickSource::Free,
                        s_idx,
                        victim: None,
                    });
                }
                if !cand_admit {
                    return None;
                }
                let mut best: Option<ClassPick> = None;
                for vi in 0..other_len[ci] {
                    let Some(e) = other[ci][vi] else {
                        continue;
                    };
                    if e.used {
                        continue;
                    }
                    if self.cand_wins_slot(
                        cand_score,
                        body_bytes,
                        cap,
                        is_exact,
                        has_exact,
                        e.score,
                        hyst,
                    ) {
                        best = Some(ClassPick {
                            ci,
                            cap,
                            source: ClassPickSource::Other(vi),
                            s_idx: e.s_idx,
                            victim: Some((e.score, e.vml, e.veid)),
                        });
                    }
                    break;
                }
                for vi in 0..same_len[ci] {
                    let Some(e) = same[ci][vi] else {
                        continue;
                    };
                    if e.used {
                        continue;
                    }
                    if self.cand_wins_slot(
                        cand_score,
                        body_bytes,
                        cap,
                        is_exact,
                        has_exact,
                        e.score,
                        same_hyst,
                    ) {
                        let take = best.map_or(true, |b| match b.victim {
                            None => false,
                            Some((bv, _, _)) => {
                                e.score < bv || (e.score == bv && e.s_idx < b.s_idx)
                            }
                        });
                        if take {
                            best = Some(ClassPick {
                                ci,
                                cap,
                                source: ClassPickSource::Same(vi),
                                s_idx: e.s_idx,
                                victim: Some((e.score, e.vml, e.veid)),
                            });
                        }
                    }
                    break;
                }
                best
            };

            let chosen: Option<ClassPick> = if let Some(ci) = exact_ci {
                if let Some(pick) = pick_class_best(
                    ci,
                    true,
                    true,
                    &class_free_slots,
                    &class_free_head,
                    &class_free_len,
                    &class_other,
                    &class_other_len,
                    &class_same,
                    &class_same_len,
                ) {
                    Some(pick)
                } else {
                    let mut best_cross: Option<ClassPick> = None;
                    for ci2 in 0..n_classes {
                        if self.unique_class_caps[ci2] <= cand_cap {
                            continue;
                        }
                        if let Some(pick) = pick_class_best(
                            ci2,
                            false,
                            true,
                            &class_free_slots,
                            &class_free_head,
                            &class_free_len,
                            &class_other,
                            &class_other_len,
                            &class_same,
                            &class_same_len,
                        ) {
                            if Self::is_better_class_pick(pick, best_cross) {
                                best_cross = Some(pick);
                            }
                        }
                    }
                    best_cross
                }
            } else {
                let mut best_fb: Option<ClassPick> = None;
                for ci in 0..n_classes {
                    if self.unique_class_caps[ci] < body_bytes {
                        continue;
                    }
                    if let Some(pick) = pick_class_best(
                        ci,
                        false,
                        false,
                        &class_free_slots,
                        &class_free_head,
                        &class_free_len,
                        &class_other,
                        &class_other_len,
                        &class_same,
                        &class_same_len,
                    ) {
                        if Self::is_better_class_pick(pick, best_fb) {
                            best_fb = Some(pick);
                        }
                    }
                }
                best_fb
            };

            let Some(pick) = chosen else {
                continue;
            };
            match pick.source {
                ClassPickSource::Free => {
                    class_free_head[pick.ci] += 1;
                }
                ClassPickSource::Other(vi) => {
                    if let Some(ref mut e) = class_other[pick.ci][vi] {
                        e.used = true;
                    }
                }
                ClassPickSource::Same(vi) => {
                    if let Some(ref mut e) = class_same[pick.ci][vi] {
                        e.used = true;
                    }
                }
            }
            let evicted = pick.victim.map(|(_, vml, veid)| (vml, veid));
            cmds.push(self.begin_slot_promotion(
                ml,
                cand_eid,
                pick.s_idx,
                evicted,
                resident,
                body_bytes,
                dn_off,
                gu_code,
                dn_code,
                false,
            ));
        }
        self.step_swaps_used = self.step_swaps_used.saturating_add(cmds.len());
        cmds
    }

    pub fn complete_promotion(
        &mut self,
        cmd: &VcachePromoteCmd,
        resident: &mut [Option<GpuExpertEntry>],
    ) {
        let idx = cmd.ml * HY4_E + cmd.eid;
        if idx < self.promoting_mask.len() {
            self.promoting_mask[idx] = false;
            resident[idx] = Some(GpuExpertEntry::new_cached(
                cmd.dev_offset,
                cmd.dn_off,
                cmd.gu_code,
                cmd.dn_code,
                cmd.vslot,
            ));
        }
        if cmd.vslot < self.slots.len() {
            self.slots[cmd.vslot] = VcacheSlotState::Ready {
                ml: cmd.ml,
                eid: cmd.eid,
            };
            self.slot_ready_step[cmd.vslot] = Some(self.step_count);
        }
        self.promotes_total += 1;
    }

    pub fn plan_global_rebalance<F>(
        &mut self,
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        limit: usize,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        self.plan_global_rebalance_inner(resident, meta_of, limit, false)
    }

    pub fn plan_prefill_global_rebalance<F>(
        &mut self,
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        limit: usize,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        self.plan_global_rebalance_inner(resident, meta_of, limit, true)
    }

    fn plan_global_rebalance_inner<F>(
        &mut self,
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        limit: usize,
        for_prefill: bool,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        if self.deterministic || self.n_slots == 0 || limit == 0 {
            return Vec::new();
        }
        let (inv_s, long_w_inv) = self.score_scales();
        let max_moves = limit.min(self.n_slots / 2).max(1);
        let mut misses: Vec<(usize, usize, f32)> = Vec::new();
        for ml in 0..self.moe_layers {
            for eid in 0..HY4_E {
                let idx = ml * HY4_E + eid;
                let sc = self.compare_score_idx(idx, inv_s, long_w_inv);
                if resident[idx].is_none()
                    && !self.promoting_mask[idx]
                    && sc > 0.0
                    && self.access_hits[idx] >= self.admit_min_hits
                {
                    misses.push((ml, eid, sc));
                }
            }
        }
        misses.sort_by(|a, b| b.2.total_cmp(&a.2));

        let mut victims: Vec<RebalanceVictim> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(s_idx, &st)| match st {
                VcacheSlotState::Free => Some(RebalanceVictim {
                    s_idx,
                    cap: self.slot_caps[s_idx],
                    kind: RebalanceVictimKind::Free,
                }),
                VcacheSlotState::Ready { ml, eid } => {
                    if self.slot_protected_by_min_age(s_idx, for_prefill) {
                        None
                    } else {
                        let cap = self.slot_caps[s_idx];
                        let score = self.victim_density_score(
                            s_idx,
                            ml,
                            eid,
                            cap,
                            for_prefill,
                            inv_s,
                            long_w_inv,
                        );
                        Some(RebalanceVictim {
                            s_idx,
                            cap,
                            kind: RebalanceVictimKind::Ready { ml, eid, score },
                        })
                    }
                }
                VcacheSlotState::Promoting { .. } => None,
            })
            .collect();
        victims.sort_by(|a, b| match (a.kind, b.kind) {
            (RebalanceVictimKind::Free, RebalanceVictimKind::Free) => core::cmp::Ordering::Equal,
            (RebalanceVictimKind::Free, RebalanceVictimKind::Ready { .. }) => {
                core::cmp::Ordering::Less
            }
            (RebalanceVictimKind::Ready { .. }, RebalanceVictimKind::Free) => {
                core::cmp::Ordering::Greater
            }
            (
                RebalanceVictimKind::Ready { score: sa, .. },
                RebalanceVictimKind::Ready { score: sb, .. },
            ) => sa.total_cmp(&sb),
        });

        let hyst = VCACHE_HYST_WARMUP;
        let mut cmds = Vec::new();
        let mut victim_used = vec![false; victims.len()];
        for (ml, eid, cand_score) in misses {
            if cmds.len() >= max_moves {
                break;
            }
            let Some((body_bytes, dn_off, gu_code, dn_code)) = meta_of(ml, eid) else {
                continue;
            };
            if body_bytes > self.slot_stride {
                continue;
            }
            let cand_cap = align4k(body_bytes);
            let has_exact = self.slot_caps.iter().any(|&c| c == cand_cap);
            let mut chosen: Option<usize> = None;
            for (vi, &v) in victims.iter().enumerate() {
                if victim_used[vi] || v.cap < body_bytes {
                    continue;
                }
                if has_exact && v.cap != cand_cap {
                    continue;
                }
                if let RebalanceVictimKind::Ready { score: v_score, .. } = v.kind {
                    if !self.cand_wins_slot(
                        cand_score,
                        body_bytes,
                        v.cap,
                        has_exact,
                        has_exact,
                        v_score,
                        hyst,
                    ) {
                        if has_exact && !self.byte_normalized_cross_class {
                            break;
                        }
                        continue;
                    }
                }
                chosen = Some(vi);
                break;
            }
            if chosen.is_none() && has_exact {
                for (vi, &v) in victims.iter().enumerate() {
                    if victim_used[vi] || v.cap <= cand_cap {
                        continue;
                    }
                    if let RebalanceVictimKind::Ready { score: v_score, .. } = v.kind {
                        if !self.cand_wins_slot(
                            cand_score,
                            body_bytes,
                            v.cap,
                            false,
                            true,
                            v_score,
                            hyst,
                        ) {
                            if !self.byte_normalized_cross_class {
                                break;
                            }
                            continue;
                        }
                    }
                    chosen = Some(vi);
                    break;
                }
            }
            let Some(vi) = chosen else {
                continue;
            };
            victim_used[vi] = true;
            let victim = victims[vi];
            let evicted = match victim.kind {
                RebalanceVictimKind::Free => None,
                RebalanceVictimKind::Ready {
                    ml: eml,
                    eid: eeid,
                    ..
                } => Some((eml, eeid)),
            };
            cmds.push(self.begin_slot_promotion(
                ml,
                eid,
                victim.s_idx,
                evicted,
                resident,
                body_bytes,
                dn_off,
                gu_code,
                dn_code,
                for_prefill,
            ));
        }
        cmds
    }
}
