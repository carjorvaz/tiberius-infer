use std::collections::BTreeMap;

use crate::profile::rank_layer_experts;

pub const DEFAULT_MIN_SLOTS_PER_LAYER: usize = 28;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcacheMode {
    Global,
    Uniform,
}

impl VcacheMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "global" | "skew" | "wtinylfu" => Some(Self::Global),
            "uniform" | "legacy" | "per_layer" => Some(Self::Uniform),
            _ => None,
        }
    }

    pub fn from_env_var(var_name: &str) -> Self {
        std::env::var(var_name)
            .ok()
            .and_then(|s| Self::parse(&s))
            .unwrap_or(Self::Global)
    }

    pub fn from_env() -> Self {
        Self::from_env_var("TI_MOE_VCACHE_MODE")
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Uniform => "uniform",
        }
    }
}

#[inline]
pub fn effective_hysteresis(mode: VcacheMode, same_layer: bool, hysteresis: f32) -> f32 {
    match mode {
        VcacheMode::Uniform => hysteresis,
        VcacheMode::Global => {
            if same_layer {
                (hysteresis * 0.92).max(1.10)
            } else {
                (hysteresis * 1.04).max(1.25)
            }
        }
    }
}

#[inline]
pub fn effective_score(mode: VcacheMode, ema: f32, freq: f32) -> f32 {
    match mode {
        VcacheMode::Uniform => ema,
        VcacheMode::Global => ema + 0.25 * freq,
    }
}

#[inline]
fn sanitize_layer_weight(layer_weights: Option<&[f64]>, n_layers: usize, il: usize) -> f64 {
    let Some(weights) = layer_weights.filter(|w| w.len() == n_layers) else {
        return 1.0;
    };
    let w = weights[il];
    if w.is_finite() && w >= 0.0 {
        w
    } else {
        1.0
    }
}

pub fn compute_global_slot_allocation(
    slot_strides: &[usize],
    n_expert: usize,
    target_bytes: usize,
    initial_profile: Option<&[u64]>,
    mode: VcacheMode,
    min_floor_slots: usize,
) -> Vec<usize> {
    compute_global_slot_allocation_weighted(
        slot_strides,
        n_expert,
        target_bytes,
        initial_profile,
        None,
        mode,
        min_floor_slots,
    )
}

pub fn compute_global_slot_allocation_weighted(
    slot_strides: &[usize],
    n_expert: usize,
    target_bytes: usize,
    initial_profile: Option<&[u64]>,
    layer_weights: Option<&[f64]>,
    mode: VcacheMode,
    min_floor_slots: usize,
) -> Vec<usize> {
    let n_layers = slot_strides.len();
    if n_layers == 0 || n_expert == 0 {
        return Vec::new();
    }

    if mode == VcacheMode::Uniform {
        let active_layers = (0..n_layers)
            .filter(|&il| sanitize_layer_weight(layer_weights, n_layers, il) > 0.0)
            .count();
        if active_layers == 0 {
            return vec![0; n_layers];
        }
        let per_layer_budget = target_bytes / active_layers;
        return slot_strides
            .iter()
            .enumerate()
            .map(|(il, &st)| {
                let w = sanitize_layer_weight(layer_weights, n_layers, il);
                if st == 0 || w == 0.0 {
                    0
                } else {
                    (per_layer_budget / st).min(n_expert)
                }
            })
            .collect();
    }

    let active_sum_strides: usize = slot_strides
        .iter()
        .enumerate()
        .filter(|&(il, _)| sanitize_layer_weight(layer_weights, n_layers, il) > 0.0)
        .map(|(_, &st)| st)
        .sum();
    if active_sum_strides == 0 || target_bytes < active_sum_strides {
        return vec![0; n_layers];
    }

    let max_feasible_floor = (target_bytes / active_sum_strides).min(n_expert);
    let eff_floor = min_floor_slots.min(max_feasible_floor);
    let mut slots = vec![0usize; n_layers];
    let mut used_bytes = 0usize;
    for il in 0..n_layers {
        if sanitize_layer_weight(layer_weights, n_layers, il) > 0.0 {
            slots[il] = eff_floor;
            used_bytes = used_bytes.saturating_add(eff_floor.saturating_mul(slot_strides[il]));
        }
    }

    let valid_profile = initial_profile.filter(|p| p.len() == n_layers * n_expert);
    if let Some(counts) = valid_profile {
        let mut sorted_c: Vec<Vec<u64>> = Vec::with_capacity(n_layers);
        let mut layer_tots: Vec<f64> = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let mut row = counts[il * n_expert..(il + 1) * n_expert].to_vec();
            row.sort_unstable_by(|a, b| b.cmp(a));
            let tot = row.iter().copied().sum::<u64>().max(1) as f64;
            sorted_c.push(row);
            layer_tots.push(tot);
        }

        loop {
            let mut best_il: Option<usize> = None;
            let mut best_gain = -1.0f64;
            for il in 0..n_layers {
                let w = sanitize_layer_weight(layer_weights, n_layers, il);
                let s = slots[il];
                let st = slot_strides[il];
                if w == 0.0 || s >= n_expert || st == 0 || used_bytes + st > target_bytes {
                    continue;
                }
                let marg_prob = (sorted_c[il][s] as f64) / layer_tots[il];
                let gain = w * (marg_prob + 1e-12 / ((s + 1) as f64)) / (st as f64);
                let is_better = match best_il {
                    None => true,
                    Some(prev) => {
                        gain > best_gain + 1e-24
                            || ((gain - best_gain).abs() <= 1e-24 && st < slot_strides[prev])
                    }
                };
                if is_better {
                    best_gain = gain;
                    best_il = Some(il);
                }
            }
            let Some(il) = best_il else {
                break;
            };
            slots[il] += 1;
            used_bytes += slot_strides[il];
        }
    } else {
        loop {
            let mut best_il: Option<usize> = None;
            let mut best_score = -1.0f64;
            for il in 0..n_layers {
                let w = sanitize_layer_weight(layer_weights, n_layers, il);
                let s = slots[il];
                let st = slot_strides[il];
                if w == 0.0 || s >= n_expert || st == 0 || used_bytes + st > target_bytes {
                    continue;
                }
                let score = w / (((s + 1) as f64) * (st as f64));
                if score > best_score {
                    best_score = score;
                    best_il = Some(il);
                }
            }
            let Some(il) = best_il else {
                break;
            };
            slots[il] += 1;
            used_bytes += slot_strides[il];
        }
    }

    slots
}

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct NewlyResidentQueue {
    entries: Vec<(usize, usize)>,
}

impl NewlyResidentQueue {
    #[inline]
    pub fn push(&mut self, il: usize, eid: usize) {
        if !self.entries.contains(&(il, eid)) {
            self.entries.push((il, eid));
        }
    }

    #[inline]
    pub fn remove(&mut self, il: usize, eid: usize) {
        if let Some(pos) = self.entries.iter().position(|&x| x == (il, eid)) {
            self.entries.swap_remove(pos);
        }
    }

    #[inline]
    pub fn drain_all(&mut self) -> Vec<(usize, usize)> {
        core::mem::take(&mut self.entries)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn contains(&self, il: usize, eid: usize) -> bool {
        self.entries.contains(&(il, eid))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromoteCmd {
    pub pool_idx: usize,
    pub slot: usize,
    pub new_il: usize,
    pub new_eid: usize,
    pub victim_il: usize,
    pub victim_eid: usize,
}

#[derive(Clone, Debug)]
pub struct VcachePolicyConfig {
    pub mode: VcacheMode,
    pub min_floor_slots: usize,
    pub max_swaps_per_layer: usize,
    pub admit_min_score: f32,
    pub ema_decay_override: Option<f32>,
    pub deterministic: bool,
}

impl Default for VcachePolicyConfig {
    fn default() -> Self {
        Self {
            mode: VcacheMode::Global,
            min_floor_slots: DEFAULT_MIN_SLOTS_PER_LAYER,
            max_swaps_per_layer: 2,
            admit_min_score: 0.0,
            ema_decay_override: None,
            deterministic: false,
        }
    }
}

pub const FREE_SLOT_OWNER: (u16, u16) = (u16::MAX, u16::MAX);

#[derive(Clone, Debug)]
pub struct PoolPolicyState {
    pub slot_stride: usize,
    pub n_slots: usize,
    pub slot_owner: Vec<(u16, u16)>,
    pub promoting_slot: Vec<bool>,
    pub member_layers: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct LayerPolicyState {
    pub pool_idx: usize,
    pub slot_stride: usize,
    pub min_slots: usize,
    pub resident_count: usize,
    pub exp_to_slot: Vec<i32>,
    pub ema_score: Vec<f32>,
    pub freq_score: Vec<f32>,
    pub last_touch: Vec<u64>,
    pub promoting_exp: Vec<bool>,
}

#[derive(Clone, Debug)]
pub struct VcachePolicy {
    pools: Vec<PoolPolicyState>,
    layers: Vec<LayerPolicyState>,
    n_expert: usize,
    newly_resident: NewlyResidentQueue,
    tick: u64,
    max_swaps_per_layer: usize,
    admit_min_score: f32,
    ema_decay_override: Option<f32>,
    pub mode: VcacheMode,
    pub enabled: bool,
    pub deterministic: bool,
    pub resident_experts: usize,
    pub hits: u64,
    pub accesses: u64,
    pub swaps: u64,
    pub cross_layer_swaps: u64,
}

impl VcachePolicy {
    pub fn disabled(cfg: VcachePolicyConfig) -> Self {
        Self {
            pools: Vec::new(),
            layers: Vec::new(),
            n_expert: 0,
            newly_resident: NewlyResidentQueue::default(),
            tick: 0,
            max_swaps_per_layer: cfg.max_swaps_per_layer.min(6),
            admit_min_score: cfg.admit_min_score,
            ema_decay_override: cfg.ema_decay_override,
            mode: cfg.mode,
            enabled: false,
            deterministic: cfg.deterministic,
            resident_experts: 0,
            hits: 0,
            accesses: 0,
            swaps: 0,
            cross_layer_swaps: 0,
        }
    }

    pub fn new(
        slot_strides: &[usize],
        n_expert: usize,
        target_bytes: usize,
        initial_profile: Option<&[u64]>,
        cfg: VcachePolicyConfig,
    ) -> Self {
        Self::new_weighted(
            slot_strides,
            n_expert,
            target_bytes,
            initial_profile,
            None,
            cfg,
        )
    }

    pub fn new_weighted(
        slot_strides: &[usize],
        n_expert: usize,
        target_bytes: usize,
        initial_profile: Option<&[u64]>,
        layer_weights: Option<&[f64]>,
        cfg: VcachePolicyConfig,
    ) -> Self {
        let n_layers = slot_strides.len();
        if n_layers == 0 || n_expert == 0 {
            return Self::disabled(cfg);
        }
        let per_layer_slots = compute_global_slot_allocation_weighted(
            slot_strides,
            n_expert,
            target_bytes,
            initial_profile,
            layer_weights,
            cfg.mode,
            cfg.min_floor_slots,
        );
        Self::from_per_layer_slots(
            slot_strides,
            &per_layer_slots,
            n_expert,
            initial_profile,
            cfg,
        )
    }

    pub fn from_per_layer_slots(
        slot_strides: &[usize],
        per_layer_slots: &[usize],
        n_expert: usize,
        initial_profile: Option<&[u64]>,
        cfg: VcachePolicyConfig,
    ) -> Self {
        let n_layers = slot_strides.len();
        if n_layers == 0 || n_expert == 0 || per_layer_slots.len() != n_layers {
            return Self::disabled(cfg);
        }

        let mode = cfg.mode;
        let min_floor = cfg.min_floor_slots;
        let clamped_slots: Vec<usize> = per_layer_slots
            .iter()
            .map(|&s| s.min(n_expert))
            .collect();

        let mut pool_groups: Vec<(usize, Vec<usize>)> = Vec::new();
        if mode == VcacheMode::Global {
            let mut by_stride: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (il, &st) in slot_strides.iter().enumerate() {
                by_stride.entry(st).or_default().push(il);
            }
            for (st, members) in by_stride {
                pool_groups.push((st, members));
            }
        } else {
            for (il, &st) in slot_strides.iter().enumerate() {
                pool_groups.push((st, vec![il]));
            }
        }

        let mut layer_to_pool = vec![0usize; n_layers];
        let mut pools = Vec::with_capacity(pool_groups.len());
        let mut resident_experts = 0usize;

        for (pidx, (stride, members)) in pool_groups.into_iter().enumerate() {
            let pool_slots: usize = members.iter().map(|&il| clamped_slots[il]).sum();
            resident_experts += pool_slots;
            for &il in &members {
                layer_to_pool[il] = pidx;
            }
            pools.push(PoolPolicyState {
                slot_stride: stride,
                n_slots: pool_slots,
                slot_owner: vec![(0u16, 0u16); pool_slots],
                promoting_slot: vec![false; pool_slots],
                member_layers: members,
            });
        }

        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let init_slots = clamped_slots[il];
            layers.push(LayerPolicyState {
                pool_idx: layer_to_pool[il],
                slot_stride: slot_strides[il],
                min_slots: min_floor.min(init_slots),
                resident_count: init_slots,
                exp_to_slot: vec![-1i32; n_expert],
                ema_score: vec![0.0f32; n_expert],
                freq_score: vec![0.0f32; n_expert],
                last_touch: vec![0u64; n_expert],
                promoting_exp: vec![false; n_expert],
            });
        }

        let valid_profile = initial_profile.filter(|p| p.len() == n_layers * n_expert);
        let mut pool_cursors = vec![0usize; pools.len()];
        for il in 0..n_layers {
            let n_slots = clamped_slots[il];
            let pidx = layers[il].pool_idx;
            let cursor = &mut pool_cursors[pidx];
            if let Some(counts) = valid_profile {
                let ranked = rank_layer_experts(counts, il, n_expert);
                let base = il * n_expert;
                let max_c = counts[base..base + n_expert]
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(1) as f32;
                for &eid in ranked.iter().take(n_slots) {
                    let s = *cursor;
                    *cursor += 1;
                    pools[pidx].slot_owner[s] = (il as u16, eid as u16);
                    layers[il].exp_to_slot[eid] = s as i32;
                    let norm = (counts[base + eid] as f32) / max_c;
                    match mode {
                        VcacheMode::Uniform => {
                            layers[il].ema_score[eid] = 0.05 + 0.45 * norm;
                            layers[il].freq_score[eid] = 0.0;
                        }
                        VcacheMode::Global => {
                            layers[il].ema_score[eid] = 0.05 + 0.20 * norm;
                            layers[il].freq_score[eid] = 0.20 * norm;
                        }
                    }
                }
            } else {
                for eid in 0..n_slots {
                    let s = *cursor;
                    *cursor += 1;
                    pools[pidx].slot_owner[s] = (il as u16, eid as u16);
                    layers[il].exp_to_slot[eid] = s as i32;
                    layers[il].ema_score[eid] = 0.05;
                    layers[il].freq_score[eid] = 0.05;
                }
            }
        }

        Self {
            pools,
            layers,
            n_expert,
            newly_resident: NewlyResidentQueue::default(),
            tick: 0,
            max_swaps_per_layer: cfg.max_swaps_per_layer.min(6),
            admit_min_score: cfg.admit_min_score,
            ema_decay_override: cfg.ema_decay_override,
            mode,
            enabled: true,
            deterministic: cfg.deterministic,
            resident_experts,
            hits: 0,
            accesses: 0,
            swaps: 0,
            cross_layer_swaps: 0,
        }
    }

    #[inline]
    pub fn pools(&self) -> &[PoolPolicyState] {
        &self.pools
    }

    #[inline]
    pub fn layers(&self) -> &[LayerPolicyState] {
        &self.layers
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    #[inline]
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    #[inline]
    pub fn set_deterministic(&mut self, deterministic: bool) {
        self.deterministic = deterministic;
    }

    pub fn per_layer_resident_counts(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.resident_count).collect()
    }

    pub fn pool_layer_groups(&self) -> Vec<Vec<usize>> {
        self.pools.iter().map(|p| p.member_layers.clone()).collect()
    }

    #[inline]
    pub fn lookup_slot(&self, il: usize, eid: usize) -> Option<(usize, usize)> {
        if !self.enabled || il >= self.layers.len() || eid >= self.n_expert {
            return None;
        }
        let lm = &self.layers[il];
        let slot = lm.exp_to_slot[eid];
        if slot < 0 {
            return None;
        }
        Some((lm.pool_idx, slot as usize))
    }

    pub fn first_resident_eids(&self, il: usize, k: usize) -> Vec<usize> {
        if !self.enabled || il >= self.layers.len() || k == 0 {
            return Vec::new();
        }
        let pidx = self.layers[il].pool_idx;
        self.pools[pidx]
            .slot_owner
            .iter()
            .enumerate()
            .filter(|&(s, &(owner_il, eid))| {
                owner_il as usize == il
                    && !self.pools[pidx].promoting_slot[s]
                    && self.layers[il].exp_to_slot[eid as usize] == s as i32
            })
            .take(k)
            .map(|(_, &(_, eid))| eid as usize)
            .collect()
    }

    pub fn drain_newly_resident(&mut self) -> Vec<(usize, usize)> {
        self.newly_resident.drain_all()
    }

    pub fn shrink_pool_tail(
        &mut self,
        pidx: usize,
        new_n_slots: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if !self.enabled || pidx >= self.pools.len() {
            return Ok(Vec::new());
        }
        let old_n_slots = self.pools[pidx].n_slots;
        if new_n_slots >= old_n_slots {
            return Ok(Vec::new());
        }
        for s in new_n_slots..old_n_slots {
            if self.pools[pidx].promoting_slot[s] {
                return Err(format!(
                    "VcachePolicy::shrink_pool_tail pool {pidx} slot {s} is actively promoting"
                ));
            }
        }
        let mut evicted = Vec::with_capacity(old_n_slots - new_n_slots);
        for s in new_n_slots..old_n_slots {
            let owner = self.pools[pidx].slot_owner[s];
            if owner == FREE_SLOT_OWNER {
                continue;
            }
            let oil = owner.0 as usize;
            let oeid = owner.1 as usize;
            if oil < self.layers.len() && oeid < self.n_expert {
                let lm = &mut self.layers[oil];
                if lm.exp_to_slot[oeid] == s as i32 {
                    lm.exp_to_slot[oeid] = -1;
                    lm.resident_count = lm.resident_count.saturating_sub(1);
                    if lm.min_slots > lm.resident_count {
                        lm.min_slots = lm.resident_count;
                    }
                    self.resident_experts = self.resident_experts.saturating_sub(1);
                    self.newly_resident.remove(oil, oeid);
                    evicted.push((oil, oeid));
                }
            }
        }
        self.pools[pidx].slot_owner.truncate(new_n_slots);
        self.pools[pidx].promoting_slot.truncate(new_n_slots);
        self.pools[pidx].n_slots = new_n_slots;
        Ok(evicted)
    }

    pub fn grow_pool_tail(&mut self, pidx: usize, new_n_slots: usize) -> usize {
        if !self.enabled || pidx >= self.pools.len() {
            return 0;
        }
        let old_n_slots = self.pools[pidx].n_slots;
        if new_n_slots <= old_n_slots {
            return 0;
        }
        let added = new_n_slots - old_n_slots;
        self.pools[pidx].slot_owner.resize(new_n_slots, FREE_SLOT_OWNER);
        self.pools[pidx].promoting_slot.resize(new_n_slots, false);
        self.pools[pidx].n_slots = new_n_slots;
        added
    }

    pub fn complete_promotion(&mut self, cmd: PromoteCmd) {
        if !self.enabled || cmd.pool_idx >= self.pools.len() || cmd.new_il >= self.layers.len() {
            return;
        }
        let pool = &mut self.pools[cmd.pool_idx];
        if cmd.slot >= pool.n_slots || cmd.new_eid >= self.n_expert {
            return;
        }
        pool.slot_owner[cmd.slot] = (cmd.new_il as u16, cmd.new_eid as u16);
        pool.promoting_slot[cmd.slot] = false;
        let lm = &mut self.layers[cmd.new_il];
        lm.exp_to_slot[cmd.new_eid] = cmd.slot as i32;
        lm.promoting_exp[cmd.new_eid] = false;
        self.newly_resident.push(cmd.new_il, cmd.new_eid);
    }

    pub fn record_and_plan_promotions(
        &mut self,
        il: usize,
        eids: &[usize],
        allow_promote: bool,
        max_free_ring_slots: usize,
        decay: f32,
        hysteresis: f32,
    ) -> Vec<PromoteCmd> {
        if !self.enabled || il >= self.layers.len() || eids.is_empty() {
            return Vec::new();
        }

        if !allow_promote || self.deterministic || self.max_swaps_per_layer == 0 {
            let lm = &self.layers[il];
            for &eid in eids {
                if eid < self.n_expert {
                    self.accesses += 1;
                    if lm.exp_to_slot[eid] >= 0 {
                        self.hits += 1;
                    }
                }
            }
            return Vec::new();
        }

        self.tick = self.tick.wrapping_add(1);
        let cur_tick = self.tick;
        let mode = self.mode;
        let base_ema_decay = self.ema_decay_override.unwrap_or(match mode {
            VcacheMode::Uniform => decay,
            VcacheMode::Global => decay.min(0.992),
        });
        let batch_toks = if eids.len() <= 48 {
            (eids.len() / 6).clamp(1, 8) as i32
        } else {
            1
        };
        let ema_decay = if batch_toks > 1 {
            base_ema_decay.powi(batch_toks)
        } else {
            base_ema_decay
        };
        let freq_decay = if batch_toks > 1 {
            0.996f32.powi(batch_toks)
        } else {
            0.996f32
        };
        let pidx = self.layers[il].pool_idx;

        let mut active_mask = [0u64; 8];
        let mut misses: [(usize, f32); 8] = [(0, 0.0); 8];
        let mut n_misses = 0usize;
        {
            let lm = &mut self.layers[il];
            for sc in &mut lm.ema_score {
                *sc *= ema_decay;
            }
            if mode == VcacheMode::Global {
                for fr in &mut lm.freq_score {
                    *fr *= freq_decay;
                }
            }
            for &eid in eids {
                if eid >= self.n_expert {
                    continue;
                }
                self.accesses += 1;
                lm.ema_score[eid] += 1.0;
                if mode == VcacheMode::Global {
                    lm.freq_score[eid] += 1.0;
                    lm.last_touch[eid] = cur_tick;
                }
                if eid < 512 {
                    active_mask[eid >> 6] |= 1u64 << (eid & 63);
                }
                if lm.exp_to_slot[eid] >= 0 {
                    self.hits += 1;
                }
            }
            let cap = self.max_swaps_per_layer.min(misses.len());
            if cap > 0 {
                let mut seen_miss_mask = [0u64; 8];
                for &eid in eids {
                    if eid >= self.n_expert || lm.exp_to_slot[eid] >= 0 || lm.promoting_exp[eid] {
                        continue;
                    }
                    if eid < 512 {
                        let word = eid >> 6;
                        let bit = 1u64 << (eid & 63);
                        if (seen_miss_mask[word] & bit) != 0 {
                            continue;
                        }
                        seen_miss_mask[word] |= bit;
                    } else if misses[..n_misses].iter().any(|&(me, _)| me == eid) {
                        continue;
                    }
                    let s = effective_score(mode, lm.ema_score[eid], lm.freq_score[eid]);
                    if s < self.admit_min_score {
                        continue;
                    }
                    if n_misses < cap {
                        misses[n_misses] = (eid, s);
                        n_misses += 1;
                    } else {
                        let mut min_i = 0usize;
                        let mut min_s = misses[0].1;
                        for j in 1..cap {
                            if misses[j].1 < min_s {
                                min_s = misses[j].1;
                                min_i = j;
                            }
                        }
                        if s > min_s {
                            misses[min_i] = (eid, s);
                        }
                    }
                }
            }
        }

        if n_misses == 0 || max_free_ring_slots == 0 {
            return Vec::new();
        }
        misses[..n_misses].sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_sw = self
            .max_swaps_per_layer
            .min(n_misses)
            .min(max_free_ring_slots);
        let mut planned = Vec::with_capacity(max_sw);

        for &(miss_e, miss_score) in &misses[..max_sw] {
            let mut free_slot: Option<usize> = None;
            let mut best_victim: Option<(usize, usize, usize, f32, u64)> = None;
            let pool_ref = &self.pools[pidx];
            for (s, &(owner_il_u16, owner_e_u16)) in pool_ref.slot_owner.iter().enumerate() {
                if pool_ref.promoting_slot[s] {
                    continue;
                }
                if (owner_il_u16, owner_e_u16) == FREE_SLOT_OWNER {
                    free_slot = Some(s);
                    break;
                }
                let v_il = owner_il_u16 as usize;
                let v_e = owner_e_u16 as usize;
                if mode == VcacheMode::Uniform && v_il != il {
                    continue;
                }
                if v_il == il {
                    let is_active = if v_e < 512 {
                        ((active_mask[v_e >> 6] >> (v_e & 63)) & 1) != 0
                    } else {
                        eids.contains(&v_e)
                    };
                    if is_active {
                        continue;
                    }
                } else if self.layers[v_il].resident_count <= self.layers[v_il].min_slots {
                    continue;
                }
                if self.layers[v_il].exp_to_slot[v_e] != s as i32 {
                    continue;
                }
                let sc = effective_score(
                    mode,
                    self.layers[v_il].ema_score[v_e],
                    self.layers[v_il].freq_score[v_e],
                );
                let lt = self.layers[v_il].last_touch[v_e];
                let is_colder = match best_victim {
                    None => true,
                    Some((_, _, _, min_sc, min_lt)) => {
                        sc < min_sc - 1e-6 || ((sc - min_sc).abs() <= 1e-6 && lt < min_lt)
                    }
                };
                if is_colder {
                    best_victim = Some((s, v_il, v_e, sc, lt));
                }
            }

            if let Some(s) = free_slot {
                self.layers[il].resident_count += 1;
                self.resident_experts += 1;
                self.pools[pidx].promoting_slot[s] = true;
                self.layers[il].promoting_exp[miss_e] = true;
                self.swaps += 1;
                planned.push(PromoteCmd {
                    pool_idx: pidx,
                    slot: s,
                    new_il: il,
                    new_eid: miss_e,
                    victim_il: usize::MAX,
                    victim_eid: usize::MAX,
                });
                continue;
            }

            let Some((min_slot, victim_il, old_e, min_score, _)) = best_victim else {
                break;
            };

            let eff_hyst = effective_hysteresis(mode, victim_il == il, hysteresis);

            if miss_score > min_score * eff_hyst && self.pools[pidx].n_slots > 0 {
                self.layers[victim_il].exp_to_slot[old_e] = -1;
                self.newly_resident.remove(victim_il, old_e);
                if victim_il != il {
                    self.layers[victim_il].resident_count =
                        self.layers[victim_il].resident_count.saturating_sub(1);
                    self.layers[il].resident_count += 1;
                    self.cross_layer_swaps += 1;
                }
                self.pools[pidx].promoting_slot[min_slot] = true;
                self.layers[il].promoting_exp[miss_e] = true;
                self.swaps += 1;
                planned.push(PromoteCmd {
                    pool_idx: pidx,
                    slot: min_slot,
                    new_il: il,
                    new_eid: miss_e,
                    victim_il,
                    victim_eid: old_e,
                });
            } else {
                break;
            }
        }

        planned
    }

    pub fn hit_rate_pct(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            100.0 * (self.hits as f64) / (self.accesses as f64)
        }
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if !self.enabled {
            if !self.pools.is_empty() || !self.layers.is_empty() || self.resident_experts != 0 {
                return Err("disabled VcachePolicy has non-empty state".to_string());
            }
            return Ok(());
        }

        let n_layers = self.layers.len();
        let mut total_pool_slots = 0usize;
        let mut total_free_slots = 0usize;
        let mut pool_prom_counts = vec![0usize; self.pools.len()];

        for (pidx, pool) in self.pools.iter().enumerate() {
            if pool.slot_owner.len() != pool.n_slots || pool.promoting_slot.len() != pool.n_slots {
                return Err(format!("pool {pidx} slot vec length mismatch"));
            }
            total_pool_slots += pool.n_slots;
            for &ml in &pool.member_layers {
                if ml >= n_layers || self.layers[ml].pool_idx != pidx {
                    return Err(format!(
                        "pool {pidx} member layer {ml} back-pointer mismatch"
                    ));
                }
            }
            for s in 0..pool.n_slots {
                if pool.promoting_slot[s] {
                    pool_prom_counts[pidx] += 1;
                    continue;
                }
                let (oil, oeid) = pool.slot_owner[s];
                if (oil, oeid) == FREE_SLOT_OWNER {
                    total_free_slots += 1;
                    continue;
                }
                let il = oil as usize;
                let eid = oeid as usize;
                if il >= n_layers || eid >= self.n_expert {
                    return Err(format!("pool {pidx} slot {s} out-of-range owner ({il},{eid})"));
                }
                let lm = &self.layers[il];
                if lm.pool_idx != pidx {
                    return Err(format!(
                        "pool {pidx} slot {s} owner layer {il} belongs to pool {}",
                        lm.pool_idx
                    ));
                }
                if lm.exp_to_slot[eid] != s as i32 {
                    return Err(format!(
                        "pool {pidx} slot {s} owner ({il},{eid}) disagrees with exp_to_slot {}",
                        lm.exp_to_slot[eid]
                    ));
                }
            }
        }

        let mut total_layer_res = 0usize;
        let mut layer_prom_by_pool = vec![0usize; self.pools.len()];
        for (il, lm) in self.layers.iter().enumerate() {
            if lm.pool_idx >= self.pools.len() {
                return Err(format!("layer {il} pool_idx {} out of range", lm.pool_idx));
            }
            if lm.exp_to_slot.len() != self.n_expert
                || lm.ema_score.len() != self.n_expert
                || lm.freq_score.len() != self.n_expert
                || lm.last_touch.len() != self.n_expert
                || lm.promoting_exp.len() != self.n_expert
            {
                return Err(format!("layer {il} expert vec length != {}", self.n_expert));
            }
            if lm.resident_count < lm.min_slots {
                return Err(format!(
                    "layer {il} resident_count {} < min_slots {}",
                    lm.resident_count, lm.min_slots
                ));
            }
            total_layer_res += lm.resident_count;

            let mut res_here = 0usize;
            let mut prom_here = 0usize;
            let pool = &self.pools[lm.pool_idx];
            for eid in 0..self.n_expert {
                if !lm.ema_score[eid].is_finite()
                    || lm.ema_score[eid] < 0.0
                    || !lm.freq_score[eid].is_finite()
                    || lm.freq_score[eid] < 0.0
                {
                    return Err(format!("layer {il} expert {eid} invalid score"));
                }
                let slot_i = lm.exp_to_slot[eid];
                if lm.promoting_exp[eid] {
                    if slot_i >= 0 {
                        return Err(format!(
                            "layer {il} expert {eid} both resident (slot {slot_i}) and promoting"
                        ));
                    }
                    prom_here += 1;
                } else if slot_i >= 0 {
                    let s = slot_i as usize;
                    if s >= pool.n_slots {
                        return Err(format!(
                            "layer {il} expert {eid} slot {s} >= pool n_slots {}",
                            pool.n_slots
                        ));
                    }
                    if pool.promoting_slot[s] {
                        return Err(format!(
                            "layer {il} expert {eid} points to promoting slot {s}"
                        ));
                    }
                    if pool.slot_owner[s] != (il as u16, eid as u16) {
                        return Err(format!(
                            "layer {il} expert {eid} slot {s} owner mismatch {:?}",
                            pool.slot_owner[s]
                        ));
                    }
                    res_here += 1;
                } else if slot_i != -1 {
                    return Err(format!(
                        "layer {il} expert {eid} invalid negative slot {slot_i}"
                    ));
                }
            }
            if res_here + prom_here != lm.resident_count {
                return Err(format!(
                    "layer {il} resident({res_here})+promoting({prom_here}) != resident_count({})",
                    lm.resident_count
                ));
            }
            layer_prom_by_pool[lm.pool_idx] += prom_here;
        }

        if total_pool_slots != self.resident_experts + total_free_slots
            || total_layer_res != self.resident_experts
        {
            return Err(format!(
                "slot conservation violated: pools={total_pool_slots} free={total_free_slots} layers={total_layer_res} total={}",
                self.resident_experts
            ));
        }
        if pool_prom_counts != layer_prom_by_pool {
            return Err(format!(
                "promoting count mismatch: pools={pool_prom_counts:?} layers={layer_prom_by_pool:?}"
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillPromoteCandidate {
    pub il: usize,
    pub eid: usize,
    pub hits: u64,
}

#[inline]
pub const fn recommended_prefill_promote_budget(prompt_tokens: usize) -> (usize, u64) {
    if prompt_tokens < 64 {
        (0, 0)
    } else if prompt_tokens < 512 {
        (64, 4)
    } else if prompt_tokens < 2048 {
        (128, 12)
    } else {
        (256, 32)
    }
}

pub fn plan_prefill_hot_promotions<F>(
    n_layers: usize,
    n_expert: usize,
    prompt_counts: &[u64],
    is_resident: F,
    max_promote: usize,
    min_hits: u64,
) -> Vec<PrefillPromoteCandidate>
where
    F: Fn(usize, usize) -> bool,
{
    let expected = n_layers.saturating_mul(n_expert);
    if max_promote == 0 || expected == 0 || prompt_counts.len() != expected {
        return Vec::new();
    }
    let floor_hits = min_hits.max(1);
    let mut cands: Vec<PrefillPromoteCandidate> = Vec::new();
    for il in 0..n_layers {
        let base = il * n_expert;
        for eid in 0..n_expert {
            let hits = prompt_counts[base + eid];
            if hits >= floor_hits && !is_resident(il, eid) {
                cands.push(PrefillPromoteCandidate { il, eid, hits });
            }
        }
    }
    cands.sort_unstable_by(|a, b| {
        b.hits
            .cmp(&a.hits)
            .then_with(|| a.il.cmp(&b.il))
            .then_with(|| a.eid.cmp(&b.eid))
    });
    cands.truncate(max_promote);
    cands
}

pub fn layer_routing_entropy_nats(counts: &[u64], layer: usize, n_experts: usize) -> f64 {
    if n_experts <= 1 {
        return 0.0;
    }
    let Some(base) = layer.checked_mul(n_experts) else {
        return (n_experts as f64).ln();
    };
    let Some(row) = counts.get(base..base.saturating_add(n_experts)) else {
        return (n_experts as f64).ln();
    };
    let tot: u64 = row.iter().copied().sum();
    if tot == 0 {
        return (n_experts as f64).ln();
    }
    let inv = 1.0f64 / (tot as f64);
    let mut h = 0.0f64;
    for &c in row {
        if c > 0 {
            let p = (c as f64) * inv;
            h -= p * p.ln();
        }
    }
    h.max(0.0)
}

pub fn solve_zipf_exponent_for_entropy(target_h_nats: f64, n_experts: usize) -> f64 {
    if n_experts <= 1 || !target_h_nats.is_finite() {
        return 0.0;
    }
    let h_max = (n_experts as f64).ln();
    let tgt = target_h_nats.clamp(0.0, h_max);
    if tgt >= h_max - 1e-12 {
        return 0.0;
    }
    let mut lo = 0.0f64;
    let mut hi = 4.0f64;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let mut z = 0.0f64;
        for k in 1..=n_experts {
            z += (k as f64).powf(-mid);
        }
        let inv_z = 1.0 / z;
        let mut h = 0.0f64;
        for k in 1..=n_experts {
            let p = (k as f64).powf(-mid) * inv_z;
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
        if h > tgt {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub fn compute_entropy_zipf_slot_allocation(
    slot_strides: &[usize],
    n_expert: usize,
    target_bytes: usize,
    layer_entropies_nats: &[f64],
    layer_weights: Option<&[f64]>,
    min_floor_slots: usize,
) -> Vec<usize> {
    let n_layers = slot_strides.len();
    if n_layers == 0 || n_expert == 0 || layer_entropies_nats.len() != n_layers {
        return Vec::new();
    }
    let active_sum_strides: usize = slot_strides
        .iter()
        .enumerate()
        .filter(|&(il, _)| sanitize_layer_weight(layer_weights, n_layers, il) > 0.0)
        .map(|(_, &st)| st)
        .sum();
    if active_sum_strides == 0 || target_bytes < active_sum_strides {
        return vec![0; n_layers];
    }
    let max_feasible_floor = (target_bytes / active_sum_strides).min(n_expert);
    let eff_floor = min_floor_slots.min(max_feasible_floor);
    let mut slots = vec![0usize; n_layers];
    let mut used_bytes = 0usize;
    for il in 0..n_layers {
        if sanitize_layer_weight(layer_weights, n_layers, il) > 0.0 {
            slots[il] = eff_floor;
            used_bytes = used_bytes.saturating_add(eff_floor.saturating_mul(slot_strides[il]));
        }
    }
    let mut zipf_probs: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    for &h in layer_entropies_nats {
        let s = solve_zipf_exponent_for_entropy(h, n_expert);
        let mut row = Vec::with_capacity(n_expert);
        let mut z = 0.0f64;
        for k in 1..=n_expert {
            let w = (k as f64).powf(-s);
            z += w;
            row.push(w);
        }
        let inv_z = 1.0 / z.max(1e-30);
        for v in &mut row {
            *v *= inv_z;
        }
        zipf_probs.push(row);
    }
    loop {
        let mut best_il: Option<usize> = None;
        let mut best_gain = -1.0f64;
        for il in 0..n_layers {
            let w = sanitize_layer_weight(layer_weights, n_layers, il);
            let s = slots[il];
            let st = slot_strides[il];
            if w == 0.0 || s >= n_expert || st == 0 || used_bytes + st > target_bytes {
                continue;
            }
            let gain = w * (zipf_probs[il][s] + 1e-12 / ((s + 1) as f64)) / (st as f64);
            let is_better = match best_il {
                None => true,
                Some(prev) => {
                    gain > best_gain + 1e-24
                        || ((gain - best_gain).abs() <= 1e-24 && st < slot_strides[prev])
                }
            };
            if is_better {
                best_gain = gain;
                best_il = Some(il);
            }
        }
        let Some(il) = best_il else {
            break;
        };
        slots[il] += 1;
        used_bytes += slot_strides[il];
    }
    slots
}

pub fn evaluate_static_profile_hit_rate(
    counts: &[u64],
    n_experts: usize,
    per_layer_slots: &[usize],
    active_layers: usize,
) -> f64 {
    if n_experts == 0 || active_layers == 0 || per_layer_slots.len() < active_layers {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut counted = 0usize;
    for (il, &k_raw) in per_layer_slots.iter().enumerate().take(active_layers) {
        let Some(base) = il.checked_mul(n_experts) else {
            break;
        };
        let Some(row) = counts.get(base..base.saturating_add(n_experts)) else {
            break;
        };
        let tot: u64 = row.iter().copied().sum();
        if tot == 0 {
            continue;
        }
        let mut sorted = row.to_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let k = k_raw.min(n_experts);
        let hits: u64 = sorted[..k].iter().copied().sum();
        sum += (hits as f64) / (tot as f64);
        counted += 1;
    }
    if counted == 0 {
        0.0
    } else {
        sum / (counted as f64)
    }
}
