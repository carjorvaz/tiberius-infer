use std::collections::{BTreeSet, VecDeque};

use ti_cpu::{SkCode, HY4_E};
use ti_hy4::dfly2::{
    dfly_should_accept_conf, DflyAdaptiveController, DflyPreDraftAction, DFLY_KMAX,
};
use ti_hy4::vcache::{
    align4k, AdaptiveVcache, GpuExpertEntry, VcachePromoteCmd, VcacheSlotState,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub const SUITE: &str = "bmc_hy4";

const VC_LAYERS: usize = 2;
const VC_EXPERTS: usize = 3;
const VC_SLOTS: usize = 4;
const VC_OFFSETS: [usize; VC_SLOTS] = [0, 4096, 8192, 16384];
const VC_CAPS: [usize; VC_SLOTS] = [4096, 4096, 8192, 8192];

fn expert_meta(ml: usize, eid: usize) -> Option<(usize, usize, SkCode, SkCode)> {
    if ml >= VC_LAYERS || eid >= VC_EXPERTS {
        return None;
    }
    if eid < 2 {
        Some((3584, 2048, SkCode::S2K, SkCode::S3K))
    } else {
        Some((7168, 4096, SkCode::S4K, SkCode::S5K))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hy4VcAction {
    DecodeHit(usize, usize),
    PrefillChunk(usize, usize),
    PlanLayerPromotes(usize),
    TryPrefillPromote(usize, usize),
    Rebalance,
    CompleteFirst,
    CompleteLast,
    SpecCommit(usize, usize, usize),
    SpecMaskBatch(usize, usize, usize),
    SpecAbort(usize, usize),
    AdvanceStep,
    DetFreezeProbe,
}

const HY4_VC_ACTIONS: &[Hy4VcAction] = &[
    Hy4VcAction::DecodeHit(0, 0),
    Hy4VcAction::DecodeHit(0, 1),
    Hy4VcAction::DecodeHit(0, 2),
    Hy4VcAction::DecodeHit(1, 0),
    Hy4VcAction::DecodeHit(1, 2),
    Hy4VcAction::PrefillChunk(1, 1),
    Hy4VcAction::PlanLayerPromotes(0),
    Hy4VcAction::PlanLayerPromotes(1),
    Hy4VcAction::TryPrefillPromote(1, 1),
    Hy4VcAction::Rebalance,
    Hy4VcAction::CompleteFirst,
    Hy4VcAction::CompleteLast,
    Hy4VcAction::SpecCommit(0, 0, 1),
    Hy4VcAction::SpecMaskBatch(1, 0, 2),
    Hy4VcAction::SpecAbort(0, 2),
    Hy4VcAction::AdvanceStep,
    Hy4VcAction::DetFreezeProbe,
];

#[derive(Default)]
struct Hy4VcFlags {
    saw_free_fill: bool,
    saw_eviction: bool,
    saw_cross_class_spill: bool,
    saw_ooo_complete: bool,
    saw_spec_commit: bool,
    saw_spec_abort: bool,
    saw_prefill_promote: bool,
    saw_rebalance: bool,
    saw_det_freeze: bool,
}

struct Hy4VcWorld {
    vc: AdaptiveVcache,
    resident: Vec<Option<GpuExpertEntry>>,
    in_flight: Vec<VcachePromoteCmd>,
    wave9: bool,
}

impl Hy4VcWorld {
    fn new(wave9: bool) -> Self {
        let mut vc = AdaptiveVcache::new_with_slots(
            VC_LAYERS,
            VC_OFFSETS.to_vec(),
            VC_CAPS.to_vec(),
            0,
        );
        if wave9 {
            vc.enable_wave9_policy();
            vc.set_step_swap_budget(2);
            vc.set_min_evict_age(1);
        } else {
            vc.enable_wave8_policy();
            vc.set_step_swap_budget(2);
            vc.set_min_evict_age(1);
            vc.set_admit_min_hits(1);
        }
        Self {
            vc,
            resident: vec![None; VC_LAYERS * HY4_E],
            in_flight: Vec::new(),
            wave9,
        }
    }

    fn verify(&self, step: u64) -> Result<(), SimFailure> {
        let scenario = "bmc_hy4_adaptive_vcache";
        let mut free_cnt = 0usize;
        let mut ready_set: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut prom_set: BTreeSet<(usize, usize)> = BTreeSet::new();

        for (s, &st) in self.vc.slots.iter().enumerate() {
            let ratio = self.vc.slot_byte_ratio(s);
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                ratio.is_finite() && ratio > 0.0 && ratio <= 1.0,
                "slot_byte_ratio stays finite in (0, 1]",
                || format!("slot={s} ratio={ratio}"),
            )?;
            match st {
                VcacheSlotState::Free => {
                    free_cnt += 1;
                }
                VcacheSlotState::Ready { ml, eid } => {
                    let idx = ml * HY4_E + eid;
                    let body = expert_meta(ml, eid).map_or(usize::MAX, |m| m.0);
                    let entry_ok = self.resident[idx]
                        .and_then(|e| e.slot_index())
                        == Some(s);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        ready_set.insert((ml, eid))
                            && entry_ok
                            && !self.vc.is_promoting(ml, eid)
                            && body <= VC_CAPS[s],
                        "Ready slot bijects with resident table, not promoting, and fits slot capacity",
                        || format!("s={s} ml={ml} eid={eid} body={body} cap={}", VC_CAPS[s]),
                    )?;
                }
                VcacheSlotState::Promoting { ml, eid } => {
                    let idx = ml * HY4_E + eid;
                    let body = expert_meta(ml, eid).map_or(usize::MAX, |m| m.0);
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        prom_set.insert((ml, eid))
                            && self.resident[idx].is_none()
                            && self.vc.is_promoting(ml, eid)
                            && body <= VC_CAPS[s],
                        "Promoting slot has resident=None, promoting_mask=true, and fits slot capacity",
                        || format!("s={s} ml={ml} eid={eid} body={body} cap={}", VC_CAPS[s]),
                    )?;
                }
            }
        }

        let mut resident_cnt = 0usize;
        for ml in 0..VC_LAYERS {
            for eid in 0..VC_EXPERTS {
                let idx = ml * HY4_E + eid;
                if let Some(entry) = self.resident[idx] {
                    resident_cnt += 1;
                    let slot_ok = entry
                        .slot_index()
                        .is_some_and(|s| self.vc.slots[s] == VcacheSlotState::Ready { ml, eid });
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        slot_ok && !self.vc.is_promoting(ml, eid),
                        "every resident entry points back to its exact Ready slot",
                        || format!("ml={ml} eid={eid} entry={entry:?}"),
                    )?;
                }
                let s1 = self.vc.score(ml, eid);
                let s2 = self.vc.long_score(ml, eid);
                let se = self.vc.effective_score(ml, eid);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    s1.is_finite()
                        && s1 >= 0.0
                        && s2.is_finite()
                        && s2 >= 0.0
                        && se.is_finite()
                        && se >= 0.0,
                    "AdaptiveVcache scores remain finite and non-negative",
                    || format!("ml={ml} eid={eid} s=({s1},{s2},{se})"),
                )?;
            }
        }

        let mut cmd_slots = BTreeSet::new();
        for cmd in &self.in_flight {
            check_invariant(
                SUITE,
                scenario,
                0,
                step,
                cmd_slots.insert(cmd.vslot)
                    && self.vc.slots[cmd.vslot]
                        == VcacheSlotState::Promoting {
                            ml: cmd.ml,
                            eid: cmd.eid,
                        },
                "every in-flight VcachePromoteCmd matches a unique Promoting slot",
                || format!("cmd={cmd:?}"),
            )?;
        }

        check_invariant(
            SUITE,
            scenario,
            0,
            step,
            self.vc.n_free_slots() == free_cnt
                && resident_cnt == ready_set.len()
                && self.in_flight.len() == prom_set.len()
                && self.vc.step_swaps_used() <= self.vc.step_swap_budget()
                && !self.vc.in_spec_verify(),
            "AdaptiveVcache maintains exact free/ready/promoting counts and step swap budget",
            || {
                format!(
                    "wave9={} free={}/{} res={}/{} inf={}/{} swaps={}/{}",
                    self.wave9,
                    self.vc.n_free_slots(),
                    free_cnt,
                    resident_cnt,
                    ready_set.len(),
                    self.in_flight.len(),
                    prom_set.len(),
                    self.vc.step_swaps_used(),
                    self.vc.step_swap_budget()
                )
            },
        )
    }

    fn record_cmds(&mut self, cmds: Vec<VcachePromoteCmd>, flags: &mut Hy4VcFlags) {
        for cmd in cmds {
            if cmd.evicted.is_some() {
                flags.saw_eviction = true;
            } else {
                flags.saw_free_fill = true;
            }
            if let Some((body, _, _, _)) = expert_meta(cmd.ml, cmd.eid) {
                if VC_CAPS[cmd.vslot] > align4k(body) {
                    flags.saw_cross_class_spill = true;
                }
            }
            self.in_flight.push(cmd);
        }
    }

    fn apply(
        &mut self,
        act: Hy4VcAction,
        step: u64,
        flags: &mut Hy4VcFlags,
    ) -> Result<bool, SimFailure> {
        let scenario = "bmc_hy4_adaptive_vcache";
        let mut changed = true;
        match act {
            Hy4VcAction::DecodeHit(ml, eid) => {
                let slot = self.resident[ml * HY4_E + eid].and_then(|e| e.slot_index());
                self.vc.touch_decode_hit(ml, eid, 0.5, slot);
            }
            Hy4VcAction::PrefillChunk(ml, eid) => {
                let slot = self.resident[ml * HY4_E + eid].and_then(|e| e.slot_index());
                self.vc.record_prefill_chunk_access(ml, eid, 12, slot);
            }
            Hy4VcAction::PlanLayerPromotes(ml) => {
                let mut misses = Vec::new();
                let mut active_mask = [0u64; 8];
                let mut pinned: Option<usize> = None;
                for eid in 0..VC_EXPERTS {
                    let idx = ml * HY4_E + eid;
                    if self.resident[idx].is_some() && pinned.is_none() {
                        active_mask[eid >> 6] |= 1u64 << (eid & 63);
                        pinned = Some(eid);
                    } else if self.resident[idx].is_none() {
                        misses.push((eid, 0.4));
                    }
                }
                let cmds = self.vc.plan_layer_promotions_with_active(
                    ml,
                    &misses,
                    &mut self.resident,
                    expert_meta,
                    2,
                    Some(&active_mask),
                );
                if let Some(pe) = pinned {
                    let evicted_pinned = cmds.iter().any(|c| c.evicted == Some((ml, pe)));
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        step,
                        !evicted_pinned,
                        "plan_layer_promotions_with_active never evicts an expert marked in active_mask",
                        || format!("ml={ml} pinned={pe} cmds={cmds:?}"),
                    )?;
                }
                changed = !cmds.is_empty();
                self.record_cmds(cmds, flags);
            }
            Hy4VcAction::TryPrefillPromote(ml, eid) => {
                if let Some((body, dn_off, gu, dn)) = expert_meta(ml, eid) {
                    if let Some(cmd) = self.vc.try_promote_prefill_eid_with_active(
                        ml,
                        eid,
                        &mut self.resident,
                        body,
                        dn_off,
                        gu,
                        dn,
                        None,
                    ) {
                        flags.saw_prefill_promote = true;
                        check_invariant(
                            SUITE,
                            scenario,
                            0,
                            step,
                            self.vc.slot_is_prefill_only(cmd.vslot),
                            "try_promote_prefill_eid_with_active marks target slot prefill-only",
                            || format!("cmd={cmd:?}"),
                        )?;
                        self.record_cmds(vec![cmd], flags);
                    } else {
                        changed = false;
                    }
                } else {
                    changed = false;
                }
            }
            Hy4VcAction::Rebalance => {
                let cmds = self.vc.plan_global_rebalance(&mut self.resident, expert_meta, 2);
                if cmds.is_empty() {
                    changed = false;
                } else {
                    flags.saw_rebalance = true;
                    self.record_cmds(cmds, flags);
                }
            }
            Hy4VcAction::CompleteFirst => {
                if self.in_flight.is_empty() {
                    changed = false;
                } else {
                    let cmd = self.in_flight.remove(0);
                    self.vc.complete_promotion(&cmd, &mut self.resident);
                }
            }
            Hy4VcAction::CompleteLast => {
                if self.in_flight.is_empty() {
                    changed = false;
                } else {
                    if self.in_flight.len() >= 2 {
                        flags.saw_ooo_complete = true;
                    }
                    let cmd = self.in_flight.remove(self.in_flight.len() - 1);
                    self.vc.complete_promotion(&cmd, &mut self.resident);
                }
            }
            Hy4VcAction::SpecCommit(ml, eid_acc, eid_rej) => {
                let pre_rej = self.vc.score(ml, eid_rej);
                let slot_acc = self.resident[ml * HY4_E + eid_acc].and_then(|e| e.slot_index());
                let slot_rej = self.resident[ml * HY4_E + eid_rej].and_then(|e| e.slot_index());
                self.vc.begin_spec_verify();
                self.vc.record_spec_row_access(1, ml, eid_acc, 0.5, slot_acc);
                self.vc.record_spec_row_access(2, ml, eid_rej, 0.5, slot_rej);
                self.vc.commit_spec_verify(1);
                let post_rej = self.vc.score(ml, eid_rej);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    !self.vc.in_spec_verify() && post_rej <= pre_rej + 1e-6,
                    "commit_spec_verify(1) discards row=2 touches without boosting rejected expert",
                    || format!("pre_rej={pre_rej} post_rej={post_rej}"),
                )?;
                flags.saw_spec_commit = true;
            }
            Hy4VcAction::SpecMaskBatch(ml, eid_acc, eid_rej) => {
                let pre_rej = self.vc.score(ml, eid_rej);
                let slot_acc = self.resident[ml * HY4_E + eid_acc].and_then(|e| e.slot_index());
                let slot_rej = self.resident[ml * HY4_E + eid_rej].and_then(|e| e.slot_index());
                self.vc.begin_spec_verify();
                self.vc.record_spec_row_access(1, ml, eid_acc, 0.5, slot_acc);
                self.vc.record_spec_row_access(2, ml, eid_rej, 0.5, slot_rej);
                self.vc.commit_spec_rows_mask_batch(0b010, 2, 2);
                let post_rej = self.vc.score(ml, eid_rej);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    !self.vc.in_spec_verify() && post_rej <= pre_rej + 1e-6,
                    "commit_spec_rows_mask_batch commits only masked rows",
                    || format!("pre_rej={pre_rej} post_rej={post_rej}"),
                )?;
            }
            Hy4VcAction::SpecAbort(ml, eid) => {
                let pre_score = self.vc.score(ml, eid);
                let pre_step = self.vc.step_count;
                let slot = self.resident[ml * HY4_E + eid].and_then(|e| e.slot_index());
                self.vc.begin_spec_verify();
                self.vc.record_spec_row_access(1, ml, eid, 0.5, slot);
                self.vc.abort_spec_verify();
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    !self.vc.in_spec_verify()
                        && self.vc.score(ml, eid).to_bits() == pre_score.to_bits()
                        && self.vc.step_count == pre_step,
                    "abort_spec_verify discards pending spec touches with zero score or step mutation",
                    || format!("pre={pre_score} post={}", self.vc.score(ml, eid)),
                )?;
                flags.saw_spec_abort = true;
                changed = false;
            }
            Hy4VcAction::AdvanceStep => {
                self.vc.advance_step_batch(2, 1);
            }
            Hy4VcAction::DetFreezeProbe => {
                self.vc.set_deterministic(true);
                let p1 = self.vc.try_promote_eid(0, 0, &mut self.resident, 3584, 2048, SkCode::S2K, SkCode::S3K);
                let p2 = self.vc.plan_layer_promotions(0, &[(0, 0.5), (1, 0.5)], &mut self.resident, expert_meta, 2);
                let p3 = self.vc.plan_global_rebalance(&mut self.resident, expert_meta, 2);
                self.vc.set_deterministic(false);
                check_invariant(
                    SUITE,
                    scenario,
                    0,
                    step,
                    p1.is_none() && p2.is_empty() && p3.is_empty(),
                    "deterministic mode freezes all AdaptiveVcache promotions and rebalances",
                    || format!("p1={} p2={} p3={}", p1.is_some(), p2.len(), p3.len()),
                )?;
                flags.saw_det_freeze = true;
                changed = false;
            }
        }
        self.verify(step)?;
        Ok(changed)
    }

    fn state_key(&self) -> (Vec<(u8, u8, u8)>, usize, usize) {
        let slots = self
            .vc
            .slots
            .iter()
            .map(|&st| match st {
                VcacheSlotState::Free => (0u8, 0u8, 0u8),
                VcacheSlotState::Ready { ml, eid } => (1u8, ml as u8, eid as u8),
                VcacheSlotState::Promoting { ml, eid } => (2u8, ml as u8, eid as u8),
            })
            .collect();
        (slots, self.vc.step_swaps_used(), self.in_flight.len())
    }
}

fn run_bmc_adaptive_vcache_mode(wave9: bool) -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_hy4_adaptive_vcache";
    let mut visited: BTreeSet<(Vec<(u8, u8, u8)>, usize, usize)> = BTreeSet::new();
    let mut queue: VecDeque<Vec<Hy4VcAction>> = VecDeque::new();
    let init = Hy4VcWorld::new(wave9);
    init.verify(0)?;
    visited.insert(init.state_key());
    queue.push_back(Vec::new());

    let mut transitions = 0u64;
    let mut flags = Hy4VcFlags::default();

    while let Some(trace) = queue.pop_front() {
        if trace.len() >= 5 {
            continue;
        }
        for &act in HY4_VC_ACTIONS {
            let mut w = Hy4VcWorld::new(wave9);
            let mut dummy = Hy4VcFlags::default();
            for &prev in &trace {
                let _ = w.apply(prev, transitions, &mut dummy)?;
            }
            transitions += 1;
            let changed = w.apply(act, transitions, &mut flags)?;
            if !changed {
                continue;
            }
            let key = w.state_key();
            if visited.len() < 120 && visited.insert(key) {
                let mut next = Vec::with_capacity(trace.len() + 1);
                next.extend_from_slice(&trace);
                next.push(act);
                queue.push_back(next);
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        visited.len() >= 40
            && transitions >= 300
            && flags.saw_free_fill
            && flags.saw_spec_commit
            && flags.saw_spec_abort
            && flags.saw_prefill_promote
            && flags.saw_det_freeze,
        "BMC AdaptiveVcache BFS covered multi-class fills, prefill promotes, spec commit/abort, and deterministic freeze",
        || {
            format!(
                "wave9={wave9} states={} trans={transitions} free={} ev={} spill={} ooo={} sc={} sa={} pf={} reb={} det={}",
                visited.len(),
                flags.saw_free_fill,
                flags.saw_eviction,
                flags.saw_cross_class_spill,
                flags.saw_ooo_complete,
                flags.saw_spec_commit,
                flags.saw_spec_abort,
                flags.saw_prefill_promote,
                flags.saw_rebalance,
                flags.saw_det_freeze
            )
        },
    )?;

    Ok(BmcStats {
        states_explored: visited.len() as u64,
        transitions_checked: transitions,
        checks_passed: transitions + 1,
    })
}

fn run_bmc_adaptive_vcache_stress_and_rescale() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_hy4_adaptive_vcache_rescale";
    let mut w = Hy4VcWorld::new(false);
    let mut flags = Hy4VcFlags::default();

    for ml in 0..VC_LAYERS {
        for eid in 0..VC_EXPERTS {
            for _ in 0..3 {
                w.vc.record_access(ml, eid, 0.5);
            }
        }
    }
    let cmds1 = w.vc.plan_layer_promotions(0, &[(0, 0.5), (1, 0.5)], &mut w.resident, expert_meta, 2);
    w.record_cmds(cmds1, &mut flags);
    w.vc.advance_step();
    let cmds2 = w.vc.plan_layer_promotions(1, &[(0, 0.5), (1, 0.5)], &mut w.resident, expert_meta, 2);
    w.record_cmds(cmds2, &mut flags);
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        flags.saw_cross_class_spill && w.in_flight.len() == 4,
        "small experts spill cleanly into 8 KiB class when 4 KiB slots are full",
        || format!("spill={} inf={}", flags.saw_cross_class_spill, w.in_flight.len()),
    )?;

    while !w.in_flight.is_empty() {
        if w.in_flight.len() >= 2 {
            flags.saw_ooo_complete = true;
        }
        let cmd = w.in_flight.remove(w.in_flight.len() - 1);
        w.vc.complete_promotion(&cmd, &mut w.resident);
    }
    w.verify(2)?;

    w.vc.advance_step();
    w.vc.advance_step();
    for _ in 0..20 {
        w.vc.record_access(0, 2, 0.9);
    }
    let ev_cmds = w.vc.plan_global_rebalance(&mut w.resident, expert_meta, 2);
    w.record_cmds(ev_cmds, &mut flags);
    for cmd in core::mem::take(&mut w.in_flight) {
        w.vc.complete_promotion(&cmd, &mut w.resident);
    }
    w.verify(3)?;
    check_invariant(
        SUITE,
        scenario,
        0,
        4,
        flags.saw_eviction && flags.saw_ooo_complete && w.resident[2].is_some(),
        "hot large expert evicts cold spilled small expert from 8 KiB class via rebalance",
        || format!("ev={} ooo={}", flags.saw_eviction, flags.saw_ooo_complete),
    )?;

    let mut vc = AdaptiveVcache::new(1, 2, 4096, 0);
    vc.enable_wave8_policy();
    vc.seed_expert(0, 0, 10.0, 4);
    vc.seed_expert_long(0, 0, 10.0);
    vc.seed_expert(0, 1, 2.0, 2);
    vc.seed_expert_long(0, 1, 2.0);
    for step in 0..4000u64 {
        vc.advance_step();
        if step % 500 == 0 {
            vc.record_access(0, 0, 0.8);
            vc.record_access(0, 1, 0.1);
        }
    }
    let s0 = vc.effective_score(0, 0);
    let s1 = vc.effective_score(0, 1);
    check_invariant(
        SUITE,
        scenario,
        0,
        5,
        s0.is_finite()
            && s1.is_finite()
            && s0 > s1
            && vc.inv_scale.is_finite()
            && vc.inv_scale <= 1.0e12,
        "4000-step inv_scale and long_inv_scale rescaling stays finite and preserves score ordering",
        || format!("s0={s0} s1={s1} inv={}", vc.inv_scale),
    )?;

    Ok(BmcStats {
        states_explored: 5,
        transitions_checked: 10,
        checks_passed: 6,
    })
}

fn run_bmc_dfly_adaptive_controller() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_hy4_dfly_adaptive_controller";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    let mut det = DflyAdaptiveController::new(3, 5, 0.25, true);
    let d_skip = det.plan_pre_draft(0, &[1, 2, 3, 4], 5, 0);
    let d_run = det.plan_pre_draft(0, &[1, 2, 3, 4], 5, 4);
    let d_j1_fail = det.decide_after_j1(0.20, 3);
    let d_j1_nan = det.decide_after_j1(f32::NAN, 3);
    let d_j1_ok = det.decide_after_j1(0.60, 3);
    let d_post = det.select_post_draft_k(&[0.50, 0.30, 0.10, 0.90]);
    let det_ok = d_skip == DflyPreDraftAction::Skip
        && matches!(d_run, DflyPreDraftAction::RunDfly { k_req: 3, .. })
        && d_j1_fail.abort_all
        && d_j1_fail.lm_head_rows == 0
        && d_j1_nan.abort_all
        && !d_j1_ok.abort_all
        && d_j1_ok.lm_head_rows == 3
        && d_post == 2
        && !det.allow_batched_dfly(2)
        && !det.needs_batched_baseline_probe(2)
        && dfly_should_accept_conf(0.5, 0.0)
        && !dfly_should_accept_conf(f32::NAN, 0.2)
        && dfly_should_accept_conf(f32::NAN, 0.0);
    transitions += 7;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        det_ok,
        "deterministic DflyAdaptiveController obeys fixed k/threshold gates and disables batched adaptive ROI",
        || format!("d_run={d_run:?} d_post={d_post}"),
    )?;
    checks += 1;

    let mut ctrl = DflyAdaptiveController::new(3, 5, 0.25, false);
    let mut saw_suffix_draft = false;
    let mut saw_dfly_draft = false;
    let mut saw_entropy_skip = false;
    let mut saw_j1_abort = false;
    let mut saw_j1_pass = false;
    let mut saw_batched_probe = false;
    let mut saw_batched_cd_high = false;
    let mut saw_batched_cd_mid = false;
    let mut saw_batched_recover = false;

    let mut rep_hist = Vec::new();
    for _ in 0..4 {
        rep_hist.extend_from_slice(&[11, 12, 13, 14, 15, 16, 17, 18]);
    }
    rep_hist.extend_from_slice(&[11, 12, 13]);
    let act_suf = ctrl.plan_pre_draft(0, &rep_hist, 14, 5);
    transitions += 1;
    if let DflyPreDraftAction::SuffixDraft(sm) = act_suf {
        saw_suffix_draft = sm.len >= 1 && sm.len <= 5 && sm.match_len >= 4;
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        saw_suffix_draft,
        "repetitive history triggers SuffixDraft with bounded len and match_len >= 4",
        || format!("act_suf={act_suf:?}"),
    )?;
    checks += 1;

    ctrl.reset_slot(0);
    let act_dfly = ctrl.plan_pre_draft(1, &[101, 102, 103, 104], 105, 5);
    transitions += 1;
    if let DflyPreDraftAction::RunDfly { k_req, min_conf_j1 } = act_dfly {
        saw_dfly_draft = (1..=5).contains(&k_req) && min_conf_j1 <= 0.32;
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        saw_dfly_draft,
        "fresh slot history dispatches RunDfly with bounded k_req and capped j1 floor",
        || format!("act_dfly={act_dfly:?}"),
    )?;
    checks += 1;

    for &(conf1, k_req) in &[
        (f32::NAN, 3usize),
        (-1.0, 3),
        (0.05, 3),
        (0.28, 3),
        (0.40, 1),
        (0.85, 5),
        (0.98, 7),
    ] {
        let dec = ctrl.decide_after_j1(conf1, k_req);
        transitions += 1;
        if dec.abort_all {
            saw_j1_abort = true;
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                dec.lm_head_rows == 0,
                "aborted j1 decision always sets lm_head_rows == 0",
                || format!("conf1={conf1} dec={dec:?}"),
            )?;
        } else {
            saw_j1_pass = true;
            check_invariant(
                SUITE,
                scenario,
                0,
                transitions,
                dec.lm_head_rows >= 1 && dec.lm_head_rows <= k_req.clamp(1, DFLY_KMAX),
                "passing j1 decision bounds lm_head_rows within 1..=k_req",
                || format!("conf1={conf1} k_req={k_req} dec={dec:?}"),
            )?;
        }
        checks += 1;
    }

    for confs in [
        [].as_slice(),
        &[0.10, 0.90],
        &[f32::NAN, 0.90],
        &[0.85, 0.80, 0.75, 0.70, 0.65],
    ] {
        let k = ctrl.select_post_draft_k(confs);
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            k <= confs.len().min(DFLY_KMAX),
            "select_post_draft_k stays within confs.len().min(DFLY_KMAX)",
            || format!("confs={confs:?} k={k}"),
        )?;
        checks += 1;
    }

    for &(d, a, vm, vms, dms, ent, suf) in &[
        (0usize, 0usize, 1usize, 30.0f32, 0.0f32, 0.5f32, false),
        (0, 0, 1, 31.0, 0.0, 0.5, false),
        (1, 1, 2, 42.0, 2.5, 0.4, false),
        (1, 1, 2, 43.0, 2.6, 0.4, false),
        (3, 2, 4, 65.0, 3.0, 0.3, false),
        (2, 2, 3, 52.0, 0.0, 0.2, true),
        (2, 0, 3, f32::NAN, f32::INFINITY, -1.0, false),
    ] {
        let confs = [0.7f32; 3];
        ctrl.observe_step(d, a, &confs[..d.min(3)], vm, vms, dms, ent, suf);
        transitions += 1;
        let ema_ok = (1..=8).all(|k| {
            let v = ctrl.single_cost_tracker().ema_ms[k];
            v.is_finite() && v > 0.0
        });
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            ema_ok,
            "observe_step maintains finite positive verify cost EMAs across valid and adversarial inputs",
            || format!("ema={:?}", ctrl.single_cost_tracker().ema_ms),
        )?;
        checks += 1;
    }

    for _ in 0..20 {
        ctrl.observe_step(2, 0, &[0.5, 0.5], 3, 55.0, 2.5, 4.5, false);
        let act = ctrl.plan_pre_draft(2, &[901, 902, 903, 904], 905, 4);
        transitions += 1;
        if act == DflyPreDraftAction::Skip {
            saw_entropy_skip = true;
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        saw_entropy_skip && ctrl.entropy_skips_total > 0,
        "sustained high target entropy and zero-accept steps trigger entropy gate Skip",
        || format!("skips={}", ctrl.entropy_skips_total),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        !ctrl.allow_batched_dfly(0)
            && !ctrl.allow_batched_dfly(1)
            && !ctrl.allow_batched_dfly(5)
            && !ctrl.needs_batched_baseline_probe(1)
            && ctrl.batched_net_gain_ms_per_tok(1) == 0.0
            && ctrl.batched_net_gain_ms_per_tok(5) == 0.0,
        "out-of-range batch_c safely disables batched DFly and reports zero gain",
        || "oob batch_c check failed".to_string(),
    )?;
    checks += 1;

    for _ in 0..2 {
        ctrl.observe_batched_spec_outcome(2, 4, 80.0, 3.0, 2, 0);
        transitions += 1;
    }
    if ctrl.needs_batched_baseline_probe(2) {
        saw_batched_probe = true;
    }
    ctrl.observe_batched_verify_ms(2, 50.0);
    ctrl.observe_batched_verify_ms(2, 50.0);
    for _ in 0..3 {
        ctrl.observe_batched_spec_outcome(2, 4, 85.0, 4.0, 2, 0);
        transitions += 1;
    }
    if ctrl.batched_dfly_cooldown[2] == 8 {
        saw_batched_cd_high = true;
    }
    let mut cd_steps = 0usize;
    while !ctrl.allow_batched_dfly(2) && cd_steps < 16 {
        cd_steps += 1;
        transitions += 1;
    }
    if cd_steps == 8 && ctrl.batched_dfly_cooldown[2] == 0 {
        saw_batched_recover = true;
    }

    ctrl.observe_batched_verify_ms(3, 75.0);
    ctrl.observe_batched_verify_ms(3, 75.0);
    for _ in 0..5 {
        ctrl.observe_batched_spec_outcome(3, 5, 106.0, 2.0, 2, 1);
        transitions += 1;
    }
    if ctrl.batched_dfly_cooldown[3] == 4 {
        saw_batched_cd_mid = true;
    }

    ctrl.observe_batched_conf(0.75, true);
    ctrl.observe_batched_conf(0.40, false);
    let mut batched_bounds_ok = true;
    for bc in 2..=4usize {
        let c1 = ctrl.min_batched_k1_conf(bc, 2.0);
        let cm = ctrl.min_batched_k1_marginal_conf(bc, bc);
        let suf_min = ctrl.batched_suffix_min_accept(bc);
        let gain = ctrl.batched_net_gain_ms_per_tok(bc);
        if !(0.45..=0.78).contains(&c1)
            || !(0.42..=0.72).contains(&cm)
            || !suf_min.is_finite()
            || !gain.is_finite()
        {
            batched_bounds_ok = false;
        }
    }

    check_invariant(
        SUITE,
        scenario,
        0,
        transitions + 1,
        saw_suffix_draft
            && saw_dfly_draft
            && saw_entropy_skip
            && saw_j1_abort
            && saw_j1_pass
            && saw_batched_probe
            && saw_batched_cd_high
            && saw_batched_cd_mid
            && saw_batched_recover
            && batched_bounds_ok,
        "BMC DflyAdaptiveController exercised suffix/dfly/skip, j1 pass/abort, batched probe, high/mid ROI cooldowns, and recovery",
        || {
            format!(
                "suf={saw_suffix_draft} dfly={saw_dfly_draft} ent={saw_entropy_skip} j1=({saw_j1_pass},{saw_j1_abort}) probe={saw_batched_probe} cd=({saw_batched_cd_high},{saw_batched_cd_mid}) rec={saw_batched_recover} bnd={batched_bounds_ok}"
            )
        },
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: transitions,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

pub fn run_bmc_hy4() -> Result<BmcStats, SimFailure> {
    let vc8 = run_bmc_adaptive_vcache_mode(false)?;
    let vc9 = run_bmc_adaptive_vcache_mode(true)?;
    let vc_stress = run_bmc_adaptive_vcache_stress_and_rescale()?;
    let dfly = run_bmc_dfly_adaptive_controller()?;
    Ok(BmcStats {
        states_explored: vc8.states_explored
            + vc9.states_explored
            + vc_stress.states_explored
            + dfly.states_explored,
        transitions_checked: vc8.transitions_checked
            + vc9.transitions_checked
            + vc_stress.transitions_checked
            + dfly.transitions_checked,
        checks_passed: vc8.checks_passed
            + vc9.checks_passed
            + vc_stress.checks_passed
            + dfly.checks_passed,
    })
}

pub fn run(_cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let st = run_bmc_hy4()?;
    report.seeds_run = 4;
    report.ticks_total = st.transitions_checked;
    report.checks_passed = st.checks_passed;
    Ok(report)
}
