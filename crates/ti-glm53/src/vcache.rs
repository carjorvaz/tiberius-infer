use std::path::Path;

use ti_moe::dax_throttle::{DaxStepDecision, DaxThermalThrottle, DaxThrottleConfig};
use ti_moe::profile::{load_profile_counts_any, rank_experts_by_profile_generic};
use ti_moe::vcache_policy::{PromoteCmd, VcachePolicy, VcachePolicyConfig};

pub use ti_moe::roofline::{
    DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};

use crate::moe::ExpertTier;

pub fn load_glm53_expert_profile(
    path: &Path,
    n_moe_layers: usize,
    n_expert: usize,
) -> Option<Vec<u64>> {
    load_profile_counts_any(path, n_moe_layers, n_expert)
}

pub fn rank_glm53_experts_by_profile(
    counts: &[u64],
    n_expert: usize,
    items: &[(usize, usize, usize)],
) -> Vec<(usize, usize)> {
    rank_experts_by_profile_generic(counts, n_expert, items)
}

#[derive(Clone, Debug)]
pub struct Glm53Vcache {
    policy: VcachePolicy,
    dax_throttle: DaxThermalThrottle,
    zone_a_resident: Vec<Vec<bool>>,
    n_moe_layers: usize,
    n_expert: usize,
}

impl Glm53Vcache {
    pub fn new(
        slot_strides: &[usize],
        n_expert: usize,
        vram_target_bytes: usize,
        zone_a_slots_per_layer: usize,
        initial_profile: Option<&[u64]>,
        vcache_cfg: VcachePolicyConfig,
        dax_cfg: DaxThrottleConfig,
    ) -> Result<Self, String> {
        let dax_throttle = DaxThermalThrottle::new(dax_cfg)?;
        let n_moe_layers = slot_strides.len();
        let policy = VcachePolicy::new(
            slot_strides,
            n_expert,
            vram_target_bytes,
            initial_profile,
            vcache_cfg,
        );
        let mut zone_a_resident = vec![vec![false; n_expert]; n_moe_layers];
        for (il, row) in zone_a_resident.iter_mut().enumerate() {
            let mut placed = 0usize;
            for eid in 0..n_expert {
                if placed >= zone_a_slots_per_layer {
                    break;
                }
                if policy.lookup_slot(il, eid).is_none() {
                    row[eid] = true;
                    placed += 1;
                }
            }
        }
        Ok(Self {
            policy,
            dax_throttle,
            zone_a_resident,
            n_moe_layers,
            n_expert,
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

    pub fn lookup_tier(&self, moe_layer: usize, eid: usize) -> ExpertTier {
        if moe_layer >= self.n_moe_layers || eid >= self.n_expert {
            return ExpertTier::OptaneDax;
        }
        if self.policy.lookup_slot(moe_layer, eid).is_some() {
            ExpertTier::Vram
        } else if self.zone_a_resident[moe_layer][eid] {
            ExpertTier::ZoneAR4
        } else {
            ExpertTier::OptaneDax
        }
    }

    pub fn set_zone_a_resident(&mut self, moe_layer: usize, eid: usize, resident: bool) -> bool {
        if moe_layer >= self.n_moe_layers || eid >= self.n_expert {
            return false;
        }
        self.zone_a_resident[moe_layer][eid] = resident;
        true
    }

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
        let decision = self.dax_throttle.observe_epoch(
            optane_bytes_read,
            elapsed_ms,
            optane_temp_c,
            media_all_ok,
        );
        let allow_promote = decision.allow_bg_repack;
        let cmds = self.policy.record_and_plan_promotions(
            moe_layer,
            eids,
            allow_promote,
            free_ring_slots,
            decay,
            hysteresis,
        );
        (cmds, decision)
    }

    pub fn complete_promotion(&mut self, cmd: PromoteCmd) {
        self.policy.complete_promotion(cmd);
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        self.policy.verify_invariants()?;
        self.dax_throttle.verify_invariants()?;
        if self.zone_a_resident.len() != self.n_moe_layers {
            return Err("zone_a_resident layer count mismatch".to_string());
        }
        for (il, row) in self.zone_a_resident.iter().enumerate() {
            if row.len() != self.n_expert {
                return Err(format!("zone_a_resident[{il}] len mismatch"));
            }
        }
        Ok(())
    }
}
