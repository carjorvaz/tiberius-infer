use ti_moe::dax_throttle::{DaxStepDecision, DaxThrottleMode};

use crate::exl3_loader::Exlr8PlacementTier;

pub const TIBERIUS_SOLO_DDR4_MB_S: u32 = 76_800;
pub const TIBERIUS_SOLO_POOL_MB_S: u32 = 20_450;
pub const TIBERIUS_SOLO_PMEM0_MB_S: u32 = 6_920;
pub const TIBERIUS_5DIMM_OPTANE_MB_S: u32 = 24_970;
pub const TIBERIUS_CONCURRENT_DDR4_MB_S: u32 = 46_600;
pub const TIBERIUS_CONCURRENT_OPTANE_MB_S: u32 = 9_720;
pub const TIBERIUS_CONCURRENT_ETA_X1000: u16 = 680;
pub const TIBERIUS_CONTENDED_ETA_X1000: u16 = 548;

pub const IMC_DEFAULT_TOTAL_WORKERS: u16 = 12;
pub const IMC_CONCURRENT_DDR_THREADS: u16 = 8;
pub const IMC_CONCURRENT_POOL_THREADS: u16 = 3;
pub const IMC_CONCURRENT_PMEM0_THREADS: u16 = 1;
pub const IMC_BURST_POOL_THREADS: u16 = 10;
pub const IMC_BURST_PMEM0_THREADS: u16 = 2;

pub const PROMOE_MAX_PREFETCH_SLOTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImcScheduleConfig {
    pub total_workers: u16,
    pub concurrent_ddr_max: u16,
    pub concurrent_pool_max: u16,
    pub concurrent_pmem0_max: u16,
    pub burst_pool_max: u16,
    pub burst_pmem0_max: u16,
    pub five_dimm_enabled: bool,
}

impl Default for ImcScheduleConfig {
    fn default() -> Self {
        Self::tiberius_calibrated()
    }
}

impl ImcScheduleConfig {
    #[inline]
    pub const fn tiberius_calibrated() -> Self {
        Self {
            total_workers: IMC_DEFAULT_TOTAL_WORKERS,
            concurrent_ddr_max: IMC_CONCURRENT_DDR_THREADS,
            concurrent_pool_max: IMC_CONCURRENT_POOL_THREADS,
            concurrent_pmem0_max: IMC_CONCURRENT_PMEM0_THREADS,
            burst_pool_max: IMC_BURST_POOL_THREADS,
            burst_pmem0_max: IMC_BURST_PMEM0_THREADS,
            five_dimm_enabled: true,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.total_workers == 0 || self.total_workers > 128 {
            return Err(format!(
                "ImcScheduleConfig total_workers {} out of range 1..=128",
                self.total_workers
            ));
        }
        if self.concurrent_ddr_max == 0 || self.concurrent_ddr_max > self.total_workers {
            return Err(format!(
                "ImcScheduleConfig concurrent_ddr_max {} invalid for total_workers {}",
                self.concurrent_ddr_max, self.total_workers
            ));
        }
        if self.concurrent_pool_max == 0 || self.burst_pool_max == 0 {
            return Err("ImcScheduleConfig pool worker caps must be > 0".to_string());
        }
        if self.concurrent_pool_max > self.burst_pool_max {
            return Err(format!(
                "ImcScheduleConfig concurrent_pool_max {} > burst_pool_max {}",
                self.concurrent_pool_max, self.burst_pool_max
            ));
        }
        if self.concurrent_pmem0_max > self.burst_pmem0_max {
            return Err(format!(
                "ImcScheduleConfig concurrent_pmem0_max {} > burst_pmem0_max {}",
                self.concurrent_pmem0_max, self.burst_pmem0_max
            ));
        }
        if self.burst_pool_max.saturating_add(self.burst_pmem0_max) > self.total_workers {
            return Err(format!(
                "ImcScheduleConfig burst optane workers {}+{} > total_workers {}",
                self.burst_pool_max, self.burst_pmem0_max, self.total_workers
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImcDispatchPlan {
    pub ddr_workers: u16,
    pub pool_workers: u16,
    pub pmem0_workers: u16,
    pub burst_mode: bool,
    pub effective_cold_cap: u16,
    pub throttled_by_dax: bool,
    pub halted_by_thermal: bool,
    pub predicted_eta_x1000: u16,
}

impl ImcDispatchPlan {
    #[inline]
    pub const fn total_assigned(self) -> u16 {
        self.ddr_workers
            .saturating_add(self.pool_workers)
            .saturating_add(self.pmem0_workers)
    }

    #[inline]
    pub const fn total_optane(self) -> u16 {
        self.pool_workers.saturating_add(self.pmem0_workers)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImcScheduler {
    cfg: ImcScheduleConfig,
    concurrent_dispatches: u64,
    burst_dispatches: u64,
    thermal_halts: u64,
    dax_throttles: u64,
}

impl ImcScheduler {
    pub fn new(cfg: ImcScheduleConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            concurrent_dispatches: 0,
            burst_dispatches: 0,
            thermal_halts: 0,
            dax_throttles: 0,
        })
    }

    #[inline]
    pub const fn config(&self) -> ImcScheduleConfig {
        self.cfg
    }

    #[inline]
    pub const fn concurrent_dispatches(&self) -> u64 {
        self.concurrent_dispatches
    }

    #[inline]
    pub const fn burst_dispatches(&self) -> u64 {
        self.burst_dispatches
    }

    #[inline]
    pub const fn thermal_halts(&self) -> u64 {
        self.thermal_halts
    }

    #[inline]
    pub const fn dax_throttles(&self) -> u64 {
        self.dax_throttles
    }

    pub fn plan_pure(
        cfg: ImcScheduleConfig,
        pending_ddr: u16,
        pending_pool: u16,
        pending_pmem0: u16,
        dax_decision: DaxStepDecision,
    ) -> ImcDispatchPlan {
        let total = cfg.total_workers;
        let halted = dax_decision.mode == DaxThrottleMode::ThermalHalt;
        let throttled = matches!(
            dax_decision.mode,
            DaxThrottleMode::BandwidthPaced | DaxThrottleMode::ThermalThrottled
        );
        let dax_cap = if halted {
            0
        } else {
            dax_decision.allowed_cold_experts.min(total)
        };

        let eff_pmem0_pending = if cfg.five_dimm_enabled {
            pending_pmem0
        } else {
            0
        };

        if pending_ddr > 0 {
            let max_pool = cfg.concurrent_pool_max;
            let max_pmem0 = if cfg.five_dimm_enabled {
                cfg.concurrent_pmem0_max
            } else {
                0
            };
            let cold_budget = max_pool.saturating_add(max_pmem0).min(dax_cap);
            let mut pool_w = pending_pool.min(max_pool).min(cold_budget);
            let rem_cold = cold_budget.saturating_sub(pool_w);
            let mut pmem0_w = eff_pmem0_pending.min(max_pmem0).min(rem_cold);

            let optane_w = pool_w.saturating_add(pmem0_w);
            let ddr_avail = total.saturating_sub(optane_w);
            let ddr_w = if ddr_avail == 0 {
                if pmem0_w > 0 {
                    pmem0_w = pmem0_w.saturating_sub(1);
                } else if pool_w > 0 {
                    pool_w = pool_w.saturating_sub(1);
                }
                pending_ddr.min(total.saturating_sub(pool_w.saturating_add(pmem0_w)))
            } else {
                pending_ddr.min(ddr_avail)
            };

            let final_optane = pool_w.saturating_add(pmem0_w);
            let eta = if final_optane == 0 {
                1000
            } else if final_optane <= 4 {
                TIBERIUS_CONCURRENT_ETA_X1000
            } else {
                TIBERIUS_CONTENDED_ETA_X1000
            };

            ImcDispatchPlan {
                ddr_workers: ddr_w,
                pool_workers: pool_w,
                pmem0_workers: pmem0_w,
                burst_mode: false,
                effective_cold_cap: cold_budget,
                throttled_by_dax: throttled,
                halted_by_thermal: halted,
                predicted_eta_x1000: eta,
            }
        } else {
            let max_pool = cfg.burst_pool_max;
            let max_pmem0 = if cfg.five_dimm_enabled {
                cfg.burst_pmem0_max
            } else {
                0
            };
            let cold_budget = max_pool.saturating_add(max_pmem0).min(dax_cap);
            let pool_w = pending_pool.min(max_pool).min(cold_budget);
            let rem_cold = cold_budget.saturating_sub(pool_w);
            let pmem0_w = eff_pmem0_pending.min(max_pmem0).min(rem_cold);

            ImcDispatchPlan {
                ddr_workers: 0,
                pool_workers: pool_w,
                pmem0_workers: pmem0_w,
                burst_mode: pool_w.saturating_add(pmem0_w) > 0,
                effective_cold_cap: cold_budget,
                throttled_by_dax: throttled,
                halted_by_thermal: halted,
                predicted_eta_x1000: 1000,
            }
        }
    }

    pub fn plan(
        &mut self,
        pending_ddr: u16,
        pending_pool: u16,
        pending_pmem0: u16,
        dax_decision: DaxStepDecision,
    ) -> ImcDispatchPlan {
        let p = Self::plan_pure(
            self.cfg,
            pending_ddr,
            pending_pool,
            pending_pmem0,
            dax_decision,
        );
        if p.halted_by_thermal {
            self.thermal_halts = self.thermal_halts.saturating_add(1);
        }
        if p.throttled_by_dax {
            self.dax_throttles = self.dax_throttles.saturating_add(1);
        }
        if p.burst_mode {
            self.burst_dispatches = self.burst_dispatches.saturating_add(1);
        } else if p.ddr_workers > 0 && p.total_optane() > 0 {
            self.concurrent_dispatches = self.concurrent_dispatches.saturating_add(1);
        }
        p
    }

    pub fn verify_plan_invariants(
        &self,
        plan: ImcDispatchPlan,
        pending_ddr: u16,
        dax_decision: DaxStepDecision,
    ) -> Result<(), String> {
        if plan.total_assigned() > self.cfg.total_workers {
            return Err(format!(
                "IMC plan assigned {} > total_workers {}",
                plan.total_assigned(),
                self.cfg.total_workers
            ));
        }
        if dax_decision.mode == DaxThrottleMode::ThermalHalt && plan.total_optane() != 0 {
            return Err(format!(
                "IMC plan scheduled {} Optane workers during ThermalHalt",
                plan.total_optane()
            ));
        }
        if dax_decision.mode != DaxThrottleMode::ThermalHalt
            && plan.total_optane() > dax_decision.allowed_cold_experts
        {
            return Err(format!(
                "IMC plan Optane workers {} > DAX cap {}",
                plan.total_optane(),
                dax_decision.allowed_cold_experts
            ));
        }
        if pending_ddr > 0 {
            if plan.burst_mode {
                return Err("IMC plan enabled burst_mode while Zone-A DDR4 tasks pending".to_string());
            }
            if plan.pool_workers > self.cfg.concurrent_pool_max {
                return Err(format!(
                    "IMC concurrent pool_workers {} > cap {}",
                    plan.pool_workers, self.cfg.concurrent_pool_max
                ));
            }
            if plan.pmem0_workers > self.cfg.concurrent_pmem0_max {
                return Err(format!(
                    "IMC concurrent pmem0_workers {} > cap {}",
                    plan.pmem0_workers, self.cfg.concurrent_pmem0_max
                ));
            }
            if plan.ddr_workers == 0 {
                return Err("IMC plan starved Zone-A DDR4 while pending_ddr > 0".to_string());
            }
        } else {
            if plan.pool_workers > self.cfg.burst_pool_max {
                return Err(format!(
                    "IMC burst pool_workers {} > cap {}",
                    plan.pool_workers, self.cfg.burst_pool_max
                ));
            }
            if plan.pmem0_workers > self.cfg.burst_pmem0_max {
                return Err(format!(
                    "IMC burst pmem0_workers {} > cap {}",
                    plan.pmem0_workers, self.cfg.burst_pmem0_max
                ));
            }
        }
        if !self.cfg.five_dimm_enabled && plan.pmem0_workers != 0 {
            return Err("IMC plan scheduled pmem0 workers with five_dimm_enabled=false".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefetchSlotState {
    Idle,
    Prefetching {
        layer: usize,
        expert_id: usize,
        ticket: u64,
        tier: Exlr8PlacementTier,
    },
    Ready {
        layer: usize,
        expert_id: usize,
        ticket: u64,
    },
    Preempted {
        layer: usize,
        expert_id: usize,
        ticket: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchCmd {
    pub slot_idx: usize,
    pub ticket: u64,
    pub layer: usize,
    pub expert_id: usize,
    pub tier: Exlr8PlacementTier,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProMoEPrefetcher {
    slots: Vec<PrefetchSlotState>,
    next_ticket: u64,
    active_layer: usize,
    issued: u64,
    completed: u64,
    hits: u64,
    preempted: u64,
    stale_completions: u64,
}

impl ProMoEPrefetcher {
    pub fn new(max_slots: usize) -> Result<Self, String> {
        if max_slots == 0 || max_slots > PROMOE_MAX_PREFETCH_SLOTS {
            return Err(format!(
                "ProMoEPrefetcher max_slots {max_slots} out of range 1..={PROMOE_MAX_PREFETCH_SLOTS}"
            ));
        }
        Ok(Self {
            slots: vec![PrefetchSlotState::Idle; max_slots],
            next_ticket: 1,
            active_layer: 0,
            issued: 0,
            completed: 0,
            hits: 0,
            preempted: 0,
            stale_completions: 0,
        })
    }

    #[inline]
    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn active_layer(&self) -> usize {
        self.active_layer
    }

    #[inline]
    pub fn slots(&self) -> &[PrefetchSlotState] {
        &self.slots
    }

    #[inline]
    pub fn issued(&self) -> u64 {
        self.issued
    }

    #[inline]
    pub fn completed(&self) -> u64 {
        self.completed
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn preempted(&self) -> u64 {
        self.preempted
    }

    #[inline]
    pub fn stale_completions(&self) -> u64 {
        self.stale_completions
    }

    #[inline]
    pub fn in_flight_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, PrefetchSlotState::Prefetching { .. }))
            .count()
    }

    #[inline]
    pub fn ready_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, PrefetchSlotState::Ready { .. }))
            .count()
    }

    pub fn begin_layer(&mut self, layer: usize, dax_decision: DaxStepDecision) -> usize {
        self.active_layer = layer;
        let mut cancelled = 0usize;
        let force_cancel_future = dax_decision.mode != DaxThrottleMode::Nominal;
        for slot in &mut self.slots {
            match *slot {
                PrefetchSlotState::Prefetching {
                    layer: s_layer,
                    expert_id,
                    ticket,
                    ..
                } => {
                    if s_layer < layer || (force_cancel_future && s_layer > layer) {
                        *slot = PrefetchSlotState::Preempted {
                            layer: s_layer,
                            expert_id,
                            ticket,
                        };
                        cancelled += 1;
                        self.preempted = self.preempted.saturating_add(1);
                    }
                }
                PrefetchSlotState::Ready { layer: s_layer, .. } if s_layer < layer => {
                    *slot = PrefetchSlotState::Idle;
                }
                PrefetchSlotState::Preempted { layer: s_layer, .. } if s_layer < layer => {
                    *slot = PrefetchSlotState::Idle;
                }
                _ => {}
            }
        }
        cancelled
    }

    pub fn preempt_future(&mut self, active_layer: usize) -> usize {
        self.active_layer = active_layer;
        let mut cancelled = 0usize;
        for slot in &mut self.slots {
            if let PrefetchSlotState::Prefetching {
                layer,
                expert_id,
                ticket,
                ..
            } = *slot
            {
                if layer != active_layer {
                    *slot = PrefetchSlotState::Preempted {
                        layer,
                        expert_id,
                        ticket,
                    };
                    cancelled += 1;
                    self.preempted = self.preempted.saturating_add(1);
                }
            }
        }
        cancelled
    }

    pub fn issue_lookahead(
        &mut self,
        target_layer: usize,
        predicted: &[(usize, Exlr8PlacementTier)],
        dax_decision: DaxStepDecision,
        max_new: usize,
    ) -> Vec<PrefetchCmd> {
        if dax_decision.mode != DaxThrottleMode::Nominal
            || !dax_decision.allow_bg_repack
            || max_new == 0
            || target_layer <= self.active_layer
        {
            return Vec::new();
        }
        let mut cmds = Vec::new();
        for &(eid, tier) in predicted {
            if cmds.len() >= max_new {
                break;
            }
            if matches!(tier, Exlr8PlacementTier::Vram | Exlr8PlacementTier::ZoneA) {
                continue;
            }
            let already_tracked = self.slots.iter().any(|s| match *s {
                PrefetchSlotState::Prefetching {
                    layer, expert_id, ..
                }
                | PrefetchSlotState::Ready {
                    layer, expert_id, ..
                } => layer == target_layer && expert_id == eid,
                _ => false,
            });
            if already_tracked {
                continue;
            }
            let free_idx = self.slots.iter().position(|s| {
                matches!(
                    s,
                    PrefetchSlotState::Idle | PrefetchSlotState::Preempted { .. }
                )
            });
            let Some(slot_idx) = free_idx else {
                break;
            };
            let ticket = self.next_ticket;
            self.next_ticket = self.next_ticket.wrapping_add(1).max(1);
            self.slots[slot_idx] = PrefetchSlotState::Prefetching {
                layer: target_layer,
                expert_id: eid,
                ticket,
                tier,
            };
            self.issued = self.issued.saturating_add(1);
            cmds.push(PrefetchCmd {
                slot_idx,
                ticket,
                layer: target_layer,
                expert_id: eid,
                tier,
            });
        }
        cmds
    }

    pub fn complete_prefetch(&mut self, slot_idx: usize, ticket: u64) -> bool {
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            self.stale_completions = self.stale_completions.saturating_add(1);
            return false;
        };
        match *slot {
            PrefetchSlotState::Prefetching {
                layer,
                expert_id,
                ticket: cur_ticket,
                ..
            } if cur_ticket == ticket => {
                if layer < self.active_layer {
                    *slot = PrefetchSlotState::Idle;
                    self.stale_completions = self.stale_completions.saturating_add(1);
                    false
                } else {
                    *slot = PrefetchSlotState::Ready {
                        layer,
                        expert_id,
                        ticket,
                    };
                    self.completed = self.completed.saturating_add(1);
                    true
                }
            }
            PrefetchSlotState::Preempted {
                ticket: cur_ticket, ..
            } if cur_ticket == ticket => {
                *slot = PrefetchSlotState::Idle;
                self.stale_completions = self.stale_completions.saturating_add(1);
                false
            }
            _ => {
                self.stale_completions = self.stale_completions.saturating_add(1);
                false
            }
        }
    }

    pub fn consume_ready(&mut self, layer: usize, expert_id: usize) -> bool {
        for slot in &mut self.slots {
            if let PrefetchSlotState::Ready {
                layer: s_layer,
                expert_id: s_eid,
                ..
            } = *slot
            {
                if s_layer == layer && s_eid == expert_id {
                    *slot = PrefetchSlotState::Idle;
                    self.hits = self.hits.saturating_add(1);
                    return true;
                }
            }
        }
        false
    }

    pub fn reset(&mut self) {
        self.slots.fill(PrefetchSlotState::Idle);
        self.active_layer = 0;
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.slots.is_empty() || self.slots.len() > PROMOE_MAX_PREFETCH_SLOTS {
            return Err("ProMoEPrefetcher slot count out of bounds".to_string());
        }
        if self.completed > self.issued {
            return Err(format!(
                "ProMoEPrefetcher completed {} > issued {}",
                self.completed, self.issued
            ));
        }
        if self.hits > self.completed {
            return Err(format!(
                "ProMoEPrefetcher hits {} > completed {}",
                self.hits, self.completed
            ));
        }
        for i in 0..self.slots.len() {
            let pair_i = match self.slots[i] {
                PrefetchSlotState::Prefetching {
                    layer, expert_id, ..
                }
                | PrefetchSlotState::Ready {
                    layer, expert_id, ..
                } => Some((layer, expert_id)),
                _ => None,
            };
            if let Some(pi) = pair_i {
                for j in (i + 1)..self.slots.len() {
                    let pair_j = match self.slots[j] {
                        PrefetchSlotState::Prefetching {
                            layer, expert_id, ..
                        }
                        | PrefetchSlotState::Ready {
                            layer, expert_id, ..
                        } => Some((layer, expert_id)),
                        _ => None,
                    };
                    if pair_j == Some(pi) {
                        return Err(format!(
                            "ProMoEPrefetcher duplicate active/ready entry for layer={} eid={}",
                            pi.0, pi.1
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}
