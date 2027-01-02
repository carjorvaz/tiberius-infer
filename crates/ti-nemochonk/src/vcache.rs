use std::path::Path;

use ti_moe::dax_throttle::{
    DaxCachePriorConfig, DaxCachePriorDecision, DaxStepDecision, DaxThermalThrottle,
    DaxThrottleConfig,
};
use ti_moe::profile::{
    load_profile_counts_any, rank_experts_by_profile_generic, save_expert_profile,
};
use ti_moe::vcache_policy::{PromoteCmd, VcachePolicy, VcachePolicyConfig};

pub use ti_moe::roofline::{
    DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkExpertTier {
    Vram,
    ZoneAR4,
    OptaneDax,
}

pub fn load_nemochonk_expert_profile(
    path: &Path,
    n_moe_layers: usize,
    n_expert: usize,
) -> Option<Vec<u64>> {
    load_profile_counts_any(path, n_moe_layers, n_expert)
}

pub fn save_nemochonk_expert_profile(
    path: &Path,
    n_moe_layers: usize,
    n_expert: usize,
    counts: &[u64],
) -> Result<(), String> {
    save_expert_profile(path, n_moe_layers, n_expert, counts)
}

pub fn rank_nemochonk_experts_by_profile(
    counts: &[u64],
    n_expert: usize,
    items: &[(usize, usize, usize)],
) -> Vec<(usize, usize)> {
    rank_experts_by_profile_generic(counts, n_expert, items)
}

#[inline]
fn sanitize_vcache_layer_weight(layer_weights: Option<&[f64]>, n_moe_layers: usize, il: usize) -> f64 {
    let Some(weights) = layer_weights.filter(|w| w.len() == n_moe_layers) else {
        return 1.0;
    };
    let w = weights[il];
    if w.is_finite() && w >= 0.0 {
        w
    } else {
        1.0
    }
}

pub fn rank_nemochonk_experts_by_profile_weighted(
    counts: Option<&[u64]>,
    n_moe_layers: usize,
    n_expert: usize,
    items: &[(usize, usize, usize)],
    layer_weights: Option<&[f64]>,
) -> Vec<(usize, usize)> {
    let has_non_unit_weight = layer_weights
        .filter(|w| w.len() == n_moe_layers)
        .is_some_and(|ws| {
            ws.iter().any(|&raw_w| {
                let w = if raw_w.is_finite() && raw_w >= 0.0 {
                    raw_w
                } else {
                    1.0
                };
                (w - 1.0).abs() > 1e-12
            })
        });
    let valid_counts = counts.filter(|p| p.len() == n_moe_layers.saturating_mul(n_expert));
    if !has_non_unit_weight {
        return if let Some(prof) = valid_counts {
            rank_nemochonk_experts_by_profile(prof, n_expert, items)
        } else {
            items.iter().map(|&(il, eid, _)| (il, eid)).collect()
        };
    }

    struct WeightedRankItem {
        tier: u8,
        weighted_c: f64,
        w: f64,
        raw_c: u64,
        body_bytes: usize,
        ml: usize,
        eid: usize,
    }

    let mut ranked: Vec<WeightedRankItem> = items
        .iter()
        .map(|&(ml, eid, body_bytes)| {
            let w = sanitize_vcache_layer_weight(layer_weights, n_moe_layers, ml);
            let tier = if w > 1.0 {
                2u8
            } else if w > 0.0 {
                1u8
            } else {
                0u8
            };
            let idx = ml.saturating_mul(n_expert).saturating_add(eid);
            let raw_c = valid_counts
                .and_then(|p| p.get(idx).copied())
                .unwrap_or(0);
            let weighted_c = w * (raw_c as f64);
            WeightedRankItem {
                tier,
                weighted_c,
                w,
                raw_c,
                body_bytes,
                ml,
                eid,
            }
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.tier
            .cmp(&a.tier)
            .then_with(|| b.weighted_c.total_cmp(&a.weighted_c))
            .then_with(|| b.w.total_cmp(&a.w))
            .then_with(|| b.raw_c.cmp(&a.raw_c))
            .then_with(|| a.body_bytes.cmp(&b.body_bytes))
            .then_with(|| a.ml.cmp(&b.ml))
            .then_with(|| a.eid.cmp(&b.eid))
    });
    ranked.into_iter().map(|it| (it.ml, it.eid)).collect()
}

#[derive(Clone, Debug)]
pub struct NemoChonkVcache {
    policy: VcachePolicy,
    dax_throttle: DaxThermalThrottle,
    zone_a_resident: Vec<Vec<bool>>,
    zone_a_inclusive: bool,
    arena_exclusive: bool,
    routing_counts: Vec<u64>,
    n_moe_layers: usize,
    n_expert: usize,
    allow_optane_dax: bool,
    profile_prewarmed: bool,
}

impl NemoChonkVcache {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slot_strides: &[usize],
        n_expert: usize,
        vram_target_bytes: usize,
        zone_a_slots_per_layer: usize,
        allow_optane_dax: bool,
        initial_profile: Option<&[u64]>,
        vcache_cfg: VcachePolicyConfig,
        dax_cfg: DaxThrottleConfig,
    ) -> Result<Self, String> {
        let n_moe_layers = slot_strides.len();
        let zone_a_total_slots = zone_a_slots_per_layer.saturating_mul(n_moe_layers);
        Self::new_with_global_zone_a(
            slot_strides,
            n_expert,
            vram_target_bytes,
            zone_a_total_slots,
            allow_optane_dax,
            allow_optane_dax,
            initial_profile,
            vcache_cfg,
            dax_cfg,
            DaxCachePriorConfig::disabled(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_global_zone_a(
        slot_strides: &[usize],
        n_expert: usize,
        vram_target_bytes: usize,
        zone_a_total_slots: usize,
        allow_optane_dax: bool,
        arena_exclusive: bool,
        initial_profile: Option<&[u64]>,
        vcache_cfg: VcachePolicyConfig,
        dax_cfg: DaxThrottleConfig,
        cache_prior_cfg: DaxCachePriorConfig,
    ) -> Result<Self, String> {
        Self::new_with_global_zone_a_weighted(
            slot_strides,
            n_expert,
            vram_target_bytes,
            zone_a_total_slots,
            allow_optane_dax,
            arena_exclusive,
            initial_profile,
            None,
            vcache_cfg,
            dax_cfg,
            cache_prior_cfg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_global_zone_a_weighted(
        slot_strides: &[usize],
        n_expert: usize,
        vram_target_bytes: usize,
        zone_a_total_slots: usize,
        allow_optane_dax: bool,
        arena_exclusive: bool,
        initial_profile: Option<&[u64]>,
        layer_weights: Option<&[f64]>,
        vcache_cfg: VcachePolicyConfig,
        dax_cfg: DaxThrottleConfig,
        cache_prior_cfg: DaxCachePriorConfig,
    ) -> Result<Self, String> {
        let n_moe_layers = slot_strides.len();
        if n_moe_layers == 0 || n_expert == 0 {
            return Err("NemoChonkVcache requires n_moe_layers > 0 and n_expert > 0".to_string());
        }
        let dax_throttle = DaxThermalThrottle::new_with_cache_prior(dax_cfg, cache_prior_cfg)?;
        let policy = VcachePolicy::new_weighted(
            slot_strides,
            n_expert,
            vram_target_bytes,
            initial_profile,
            layer_weights,
            vcache_cfg,
        );
        let total_experts = n_moe_layers.saturating_mul(n_expert);
        let zone_a_inclusive =
            !arena_exclusive && !allow_optane_dax && zone_a_total_slots >= total_experts;
        let mut zone_a_resident = vec![vec![zone_a_inclusive; n_expert]; n_moe_layers];
        if !zone_a_inclusive {
            let mut ranked_items: Vec<(usize, usize, usize)> = Vec::new();
            for il in 0..n_moe_layers {
                for eid in 0..n_expert {
                    if policy.lookup_slot(il, eid).is_none() {
                        ranked_items.push((il, eid, slot_strides[il]));
                    }
                }
            }
            let ordered_non_vram = rank_nemochonk_experts_by_profile_weighted(
                initial_profile,
                n_moe_layers,
                n_expert,
                &ranked_items,
                layer_weights,
            );

            for (il, eid) in ordered_non_vram.into_iter().take(zone_a_total_slots) {
                zone_a_resident[il][eid] = true;
            }
        }

        if !allow_optane_dax {
            for il in 0..n_moe_layers {
                for eid in 0..n_expert {
                    if policy.lookup_slot(il, eid).is_none() && !zone_a_resident[il][eid] {
                        return Err(format!(
                            "NemoChonkVcache layer {il} expert {eid} spilled outside VRAM+Zone-A with allow_optane_dax=false"
                        ));
                    }
                }
            }
        }

        let routing_counts = vec![0u64; total_experts];
        Ok(Self {
            policy,
            dax_throttle,
            zone_a_resident,
            zone_a_inclusive,
            arena_exclusive,
            routing_counts,
            n_moe_layers,
            n_expert,
            allow_optane_dax,
            profile_prewarmed: initial_profile.is_some(),
        })
    }

    #[inline]
    pub fn policy(&self) -> &VcachePolicy {
        &self.policy
    }

    #[inline]
    pub fn dax_throttle(&self) -> &DaxThermalThrottle {
        &self.dax_throttle
    }

    #[inline]
    pub fn n_moe_layers(&self) -> usize {
        self.n_moe_layers
    }

    #[inline]
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    #[inline]
    pub fn allow_optane_dax(&self) -> bool {
        self.allow_optane_dax
    }

    #[inline]
    pub fn arena_exclusive(&self) -> bool {
        self.arena_exclusive
    }

    #[inline]
    pub fn can_evict_vram_without_copy(&self) -> bool {
        self.zone_a_inclusive || self.allow_optane_dax
    }

    pub fn shrink_pool_tail(
        &mut self,
        pidx: usize,
        new_n_slots: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if !self.can_evict_vram_without_copy() {
            return Err(
                "NemoChonkVcache::shrink_pool_tail requires CPU/Optane backing for all experts"
                    .to_string(),
            );
        }
        self.policy.shrink_pool_tail(pidx, new_n_slots)
    }

    pub fn grow_pool_tail(&mut self, pidx: usize, new_n_slots: usize) -> usize {
        self.policy.grow_pool_tail(pidx, new_n_slots)
    }

    #[inline]
    pub fn is_profile_prewarmed(&self) -> bool {
        self.profile_prewarmed
    }

    pub fn set_cache_prior_config(&mut self, cp_cfg: DaxCachePriorConfig) -> Result<(), String> {
        self.dax_throttle.set_cache_prior_config(cp_cfg)
    }

    #[inline]
    pub fn cache_prior_decision(&self) -> DaxCachePriorDecision {
        self.dax_throttle.cache_prior_decision()
    }

    #[inline]
    pub fn cache_prior_decision_for_step(
        &self,
        is_prefill: bool,
        layer_idx: usize,
    ) -> DaxCachePriorDecision {
        self.dax_throttle.cache_prior_decision_for_step(
            self.policy.deterministic,
            self.allow_optane_dax,
            is_prefill,
            layer_idx,
        )
    }

    pub fn observe_dax_epoch(
        &mut self,
        optane_bytes_read: u64,
        elapsed_ms: u32,
        optane_temp_c: i32,
        media_all_ok: bool,
    ) -> DaxStepDecision {
        let eff_bytes = if self.allow_optane_dax {
            optane_bytes_read
        } else {
            0
        };
        self.dax_throttle
            .observe_epoch(eff_bytes, elapsed_ms.max(1), optane_temp_c, media_all_ok)
    }

    pub fn resident_bitset_u32_words(&self, moe_layer: usize) -> [u32; 16] {
        let mut words = [0u32; 16];
        if moe_layer >= self.n_moe_layers {
            return words;
        }
        let lim = self.n_expert.min(512);
        for eid in 0..lim {
            if self.lookup_tier(moe_layer, eid) != NemoChonkExpertTier::OptaneDax {
                words[eid >> 5] |= 1u32 << (eid & 31);
            }
        }
        words
    }

    pub fn zone_a_resident_count(&self) -> usize {
        let mut n = 0usize;
        for row in &self.zone_a_resident {
            for &b in row {
                if b {
                    n += 1;
                }
            }
        }
        n
    }

    pub fn mark_zone_a_recycle(
        &mut self,
        promoted_il: usize,
        promoted_eid: usize,
        victim_il: usize,
        victim_eid: usize,
    ) -> bool {
        if promoted_il >= self.n_moe_layers
            || promoted_eid >= self.n_expert
            || victim_il >= self.n_moe_layers
            || victim_eid >= self.n_expert
        {
            return false;
        }
        if promoted_il == victim_il && promoted_eid == victim_eid {
            return false;
        }
        if !self.zone_a_resident[promoted_il][promoted_eid]
            && !(!self.allow_optane_dax && self.zone_a_resident[victim_il][victim_eid])
        {
            return false;
        }
        self.zone_a_resident[promoted_il][promoted_eid] = false;
        self.zone_a_resident[victim_il][victim_eid] = true;
        true
    }

    #[inline]
    pub fn lookup_vram_slot(&self, moe_layer: usize, eid: usize) -> Option<(usize, usize)> {
        if moe_layer >= self.n_moe_layers || eid >= self.n_expert {
            return None;
        }
        self.policy.lookup_slot(moe_layer, eid)
    }

    #[inline]
    pub fn lookup_tier(&self, moe_layer: usize, eid: usize) -> NemoChonkExpertTier {
        if moe_layer >= self.n_moe_layers || eid >= self.n_expert {
            return if self.allow_optane_dax {
                NemoChonkExpertTier::OptaneDax
            } else {
                NemoChonkExpertTier::ZoneAR4
            };
        }
        if self.policy.lookup_slot(moe_layer, eid).is_some() {
            NemoChonkExpertTier::Vram
        } else if self.zone_a_resident[moe_layer][eid] {
            NemoChonkExpertTier::ZoneAR4
        } else {
            NemoChonkExpertTier::OptaneDax
        }
    }

    pub fn set_zone_a_resident(&mut self, moe_layer: usize, eid: usize, resident: bool) -> bool {
        if moe_layer >= self.n_moe_layers || eid >= self.n_expert {
            return false;
        }
        self.zone_a_resident[moe_layer][eid] = resident;
        true
    }

    #[inline]
    pub fn routing_counts(&self) -> &[u64] {
        &self.routing_counts
    }

    #[inline]
    pub fn total_routing_samples(&self) -> u64 {
        self.routing_counts
            .iter()
            .copied()
            .fold(0u64, u64::saturating_add)
    }

    #[inline]
    pub fn swaps_total(&self) -> u64 {
        self.policy.swaps
    }

    #[inline]
    pub fn cross_layer_swaps_total(&self) -> u64 {
        self.policy.cross_layer_swaps
    }

    #[inline]
    pub fn is_deterministic(&self) -> bool {
        self.policy.deterministic
    }

    #[inline]
    pub fn set_deterministic(&mut self, deterministic: bool) {
        self.policy.set_deterministic(deterministic);
    }

    pub fn record_routing_counts(&mut self, moe_layer: usize, eids: &[usize]) {
        if moe_layer >= self.n_moe_layers {
            return;
        }
        let base = moe_layer.saturating_mul(self.n_expert);
        for &eid in eids {
            if eid < self.n_expert {
                self.routing_counts[base + eid] =
                    self.routing_counts[base + eid].saturating_add(1);
            }
        }
    }

    pub fn merge_routing_counts(&mut self, counts: &[u64]) -> Result<(), String> {
        if counts.len() != self.routing_counts.len() {
            return Err(format!(
                "merge_routing_counts len {} != expected {}",
                counts.len(),
                self.routing_counts.len()
            ));
        }
        for (dst, &src) in self.routing_counts.iter_mut().zip(counts.iter()) {
            *dst = dst.saturating_add(src);
        }
        Ok(())
    }

    pub fn save_profile(&self, path: &Path) -> Result<(), String> {
        save_nemochonk_expert_profile(path, self.n_moe_layers, self.n_expert, &self.routing_counts)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_step(
        &mut self,
        moe_layer: usize,
        eids: &[usize],
        optane_bytes_read: u64,
        elapsed_ms: u32,
        optane_temp_c: i32,
        media_all_ok: bool,
        free_ring_slots: usize,
        decay: f32,
        hysteresis: f32,
    ) -> (Vec<PromoteCmd>, DaxStepDecision) {
        self.record_step_prefill_hot(
            moe_layer,
            eids,
            eids,
            optane_bytes_read,
            elapsed_ms,
            optane_temp_c,
            media_all_ok,
            free_ring_slots,
            decay,
            hysteresis,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_step_prefill_hot(
        &mut self,
        moe_layer: usize,
        all_eids: &[usize],
        policy_eids: &[usize],
        optane_bytes_read: u64,
        elapsed_ms: u32,
        optane_temp_c: i32,
        media_all_ok: bool,
        free_ring_slots: usize,
        decay: f32,
        hysteresis: f32,
    ) -> (Vec<PromoteCmd>, DaxStepDecision) {
        self.record_routing_counts(moe_layer, all_eids);
        let eff_optane_bytes = if self.allow_optane_dax {
            optane_bytes_read
        } else {
            0
        };
        let decision = self.dax_throttle.observe_epoch(
            eff_optane_bytes,
            elapsed_ms,
            optane_temp_c,
            media_all_ok,
        );
        let allow_promote = decision.allow_bg_repack;
        let cmds = if policy_eids.is_empty() {
            Vec::new()
        } else {
            self.policy.record_and_plan_promotions(
                moe_layer,
                policy_eids,
                allow_promote,
                free_ring_slots,
                decay,
                hysteresis,
            )
        };
        if !self.allow_optane_dax {
            for cmd in &cmds {
                if cmd.victim_il < self.n_moe_layers && cmd.victim_eid < self.n_expert {
                    self.zone_a_resident[cmd.victim_il][cmd.victim_eid] = true;
                }
            }
        }
        (cmds, decision)
    }

    pub fn complete_promotion(&mut self, cmd: PromoteCmd) {
        self.policy.complete_promotion(cmd);
        if !self.zone_a_inclusive
            && !self.allow_optane_dax
            && cmd.new_il < self.n_moe_layers
            && cmd.new_eid < self.n_expert
        {
            self.zone_a_resident[cmd.new_il][cmd.new_eid] = false;
        }
    }

    pub fn count_layer_tiers(&self, moe_layer: usize) -> (usize, usize, usize) {
        if moe_layer >= self.n_moe_layers {
            return (0, 0, 0);
        }
        let mut vram = 0usize;
        let mut zone_a = 0usize;
        let mut optane = 0usize;
        for eid in 0..self.n_expert {
            match self.lookup_tier(moe_layer, eid) {
                NemoChonkExpertTier::Vram => vram += 1,
                NemoChonkExpertTier::ZoneAR4 => zone_a += 1,
                NemoChonkExpertTier::OptaneDax => optane += 1,
            }
        }
        (vram, zone_a, optane)
    }

    pub fn count_tiers(&self) -> (usize, usize, usize) {
        let mut vram = 0usize;
        let mut zone_a = 0usize;
        let mut optane = 0usize;
        for il in 0..self.n_moe_layers {
            for eid in 0..self.n_expert {
                match self.lookup_tier(il, eid) {
                    NemoChonkExpertTier::Vram => vram += 1,
                    NemoChonkExpertTier::ZoneAR4 => zone_a += 1,
                    NemoChonkExpertTier::OptaneDax => optane += 1,
                }
            }
        }
        (vram, zone_a, optane)
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        self.policy.verify_invariants()?;
        self.dax_throttle.verify_invariants()?;
        if self.zone_a_resident.len() != self.n_moe_layers {
            return Err("zone_a_resident layer count mismatch".to_string());
        }
        if self.routing_counts.len() != self.n_moe_layers.saturating_mul(self.n_expert) {
            return Err("routing_counts length mismatch".to_string());
        }
        for (il, row) in self.zone_a_resident.iter().enumerate() {
            if row.len() != self.n_expert {
                return Err(format!("zone_a_resident[{il}] len mismatch"));
            }
            if !self.allow_optane_dax {
                for eid in 0..self.n_expert {
                    if self.policy.lookup_slot(il, eid).is_none() && !row[eid] {
                        return Err(format!(
                            "layer {il} expert {eid} unplaced while allow_optane_dax=false"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}
