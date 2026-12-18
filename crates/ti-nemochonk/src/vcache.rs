use std::path::Path;

use ti_moe::dax_throttle::{DaxStepDecision, DaxThermalThrottle, DaxThrottleConfig};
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

#[derive(Clone, Debug)]
pub struct NemoChonkVcache {
    policy: VcachePolicy,
    dax_throttle: DaxThermalThrottle,
    zone_a_resident: Vec<Vec<bool>>,
    zone_a_inclusive: bool,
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
        if n_moe_layers == 0 || n_expert == 0 {
            return Err("NemoChonkVcache requires n_moe_layers > 0 and n_expert > 0".to_string());
        }
        let dax_throttle = DaxThermalThrottle::new(dax_cfg)?;
        let policy = VcachePolicy::new(
            slot_strides,
            n_expert,
            vram_target_bytes,
            initial_profile,
            vcache_cfg,
        );
        let zone_a_inclusive = zone_a_slots_per_layer >= n_expert;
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
            let ordered_non_vram: Vec<(usize, usize)> = if let Some(prof) = initial_profile {
                if prof.len() == n_moe_layers * n_expert {
                    rank_nemochonk_experts_by_profile(prof, n_expert, &ranked_items)
                } else {
                    ranked_items.iter().map(|&(il, eid, _)| (il, eid)).collect()
                }
            } else {
                ranked_items.iter().map(|&(il, eid, _)| (il, eid)).collect()
            };

            let mut placed_per_layer = vec![0usize; n_moe_layers];
            for (il, eid) in ordered_non_vram {
                if placed_per_layer[il] < zone_a_slots_per_layer {
                    zone_a_resident[il][eid] = true;
                    placed_per_layer[il] += 1;
                }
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

        let routing_counts = vec![0u64; n_moe_layers.saturating_mul(n_expert)];
        Ok(Self {
            policy,
            dax_throttle,
            zone_a_resident,
            zone_a_inclusive,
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
    pub fn is_profile_prewarmed(&self) -> bool {
        self.profile_prewarmed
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
