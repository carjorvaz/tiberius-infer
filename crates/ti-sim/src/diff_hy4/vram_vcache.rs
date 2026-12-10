use std::collections::{BTreeMap, BTreeSet};
use ti_cpu::{SkCode, HY4_E};
use ti_hy4::gpu_runtime::{plan_hy4_vram_budget, Hy4ScratchAliasLayout, Hy4VramBudgetInput, MAX_PREFILL_CHUNK, PREFILL_D2D_MAX_SWAPS_PER_LAYER, VRAM_DEFAULT_PEAK_CAP_BYTES, VRAM_DEFAULT_SPLIT_W_F16, VRAM_RESERVE_DFLY2_BYTES, VRAM_RESERVE_OFF_BYTES, VRAM_SAFE_PEAK_TARGET_BYTES, VRAM_WATCHDOG_CAP_BYTES};
use ti_hy4::vcache::{align4k, AdaptiveVcache, GpuExpertEntry, VcachePromoteCmd, VcacheSlotState, VCACHE_ADMIT_MIN_HITS, VCACHE_CROSS_CLASS_PENALTY, VCACHE_DECAY, VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT, VCACHE_DEFAULT_MIN_EVICT_AGE, VCACHE_HIT_HALVE_TOKENS, VCACHE_HYST_STEADY, VCACHE_HYST_WARMUP, VCACHE_LONG_DECAY, VCACHE_LONG_FREQ_WEIGHT, VCACHE_PREFILL_D2D_MIN_CNT, VCACHE_PREFILL_SCORE_CAP, VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT, VCACHE_STALE_PREFILL_VICTIM_DISCOUNT, VCACHE_STEP_SWAP_BUDGET, VCACHE_WARMUP_STEPS, VPROM_MAX_PER_LAYER};
use crate::harness::{check_close_f64, check_invariant, SimFailure, SimRng, ZipfSampler};
use super::SUITE;

pub(super) fn run_hy4_vcache_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_adaptive_vcache_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_0005);

    let moe_layers = 4usize;
    let mut resident = vec![None; moe_layers * HY4_E];
    let mut vc = AdaptiveVcache::new(moe_layers, 2, 4096, 8192);
    vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
    vc.slots[1] = VcacheSlotState::Ready { ml: 0, eid: 2 };
    resident[1] = Some(GpuExpertEntry {
        dev_offset: 8192,
        dn_off: 2048,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S5K,
        vcache_slot: 0,
    });
    resident[2] = Some(GpuExpertEntry {
        dev_offset: 8192 + 4096,
        dn_off: 2048,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S5K,
        vcache_slot: 1,
    });
    vc.record_access(0, 1, 0.1);
    vc.record_access(0, 2, 0.2);
    vc.advance_step();
    for _ in 0..5 {
        vc.record_access(1, 42, 0.8);
        vc.advance_step();
    }
    let cmds = vc.plan_layer_promotions(
        1,
        &[(42, 0.8)],
        &mut resident,
        |_, _| Some((4096, 2048, SkCode::S4K, SkCode::S5K)),
        VPROM_MAX_PER_LAYER,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        cmds.len() == 1
            && cmds[0].evicted == Some((0, 1))
            && resident[1].is_none()
            && resident[HY4_E + 42].is_none(),
        "AdaptiveVcache evicts coldest victim and hides promoted expert until complete_promotion",
        || format!("cmds={cmds:?}"),
    )?;
    vc.complete_promotion(&cmds[0], &mut resident);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        resident[HY4_E + 42].is_some() && vc.promotes_total == 1,
        "complete_promotion makes slot visible and increments promotes_total",
        || format!("promotes={}", vc.promotes_total),
    )?;

    vc.set_deterministic(true);
    for _ in 0..10 {
        vc.record_access(2, 99, 1.0);
        vc.advance_step();
    }
    let frozen_cmds = vc.plan_layer_promotions(
        2,
        &[(99, 1.0)],
        &mut resident,
        |_, _| Some((4096, 2048, SkCode::S4K, SkCode::S5K)),
        VPROM_MAX_PER_LAYER,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        frozen_cmds.is_empty(),
        "set_deterministic(true) freezes AdaptiveVcache swaps",
        || format!("frozen_cmds={frozen_cmds:?}"),
    )?;

    let n_slots = 8usize;
    let mut sim_res = vec![None; moe_layers * HY4_E];
    let mut sim_vc = AdaptiveVcache::new(moe_layers, n_slots, 4096, 8192);
    let zipf = ZipfSampler::new(64, 1.2);
    let mut trace_hash = seed;
    let mut checks = 3u64;

    for step in 0..80u64 {
        let phase = ((step / 20) as usize) * 16;
        for ml in 0..moe_layers {
            let mut misses = Vec::new();
            for _ in 0..4 {
                let eid = (zipf.sample(&mut rng) + phase) % 128;
                let rw = 0.1 + rng.next_f32() * 0.9;
                sim_vc.record_access(ml, eid, rw);
                if sim_res[ml * HY4_E + eid].is_none() {
                    misses.push((eid, rw));
                }
            }
            let pcmds = sim_vc.plan_layer_promotions(
                ml,
                &misses,
                &mut sim_res,
                |_, _| Some((4096, 2048, SkCode::S4K, SkCode::S5K)),
                2,
            );
            for c in &pcmds {
                trace_hash = trace_hash
                    .wrapping_mul(31)
                    .wrapping_add(((c.vslot << 12) ^ (c.ml << 8) ^ c.eid) as u64);
                sim_vc.complete_promotion(c, &mut sim_res);
            }
        }
        sim_vc.advance_step();

        let mut seen = BTreeSet::new();
        let mut ready_count = 0usize;
        for (s, st) in sim_vc.slots.iter().enumerate() {
            if let VcacheSlotState::Ready { ml, eid } = *st {
                ready_count += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step + 3,
                    seen.insert((ml, eid))
                        && sim_res[ml * HY4_E + eid]
                            .map_or(false, |e| e.vcache_slot as usize == s),
                    "AdaptiveVcache ready slot bijection and zero duplicates",
                    || format!("slot={s} ml={ml} eid={eid}"),
                )?;
            }
        }
        let res_count = sim_res.iter().filter(|e| e.is_some()).count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 3,
            ready_count == res_count && ready_count <= n_slots,
            "AdaptiveVcache exact resident slot conservation",
            || format!("ready={ready_count} res={res_count} max={n_slots}"),
        )?;
        checks += 1;
    }

    Ok((checks, trace_hash))
}

fn hy4_active_mask_has(mask: &[u64; 8], eid: usize) -> bool {
    eid < HY4_E && ((mask[eid >> 6] >> (eid & 63)) & 1) != 0
}

fn hy4_active_mask_set(mask: &mut [u64; 8], eid: usize) {
    if eid < HY4_E {
        mask[eid >> 6] |= 1u64 << (eid & 63);
    }
}

pub(super) fn run_hy4_size_class_vcache_chaos_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_size_class_vcache_wtinylfu_active_mask_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_0007);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x51C1_A551;

    const SQ96_CLASSES: [usize; 3] = [3_121_152, 4_005_888, 4_890_624];
    const SQ128_CLASSES: [usize; 3] = [4_005_888, 4_890_624, 6_070_272];

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        VCACHE_ADMIT_MIN_HITS == 2
            && align4k(3_121_152) == 3_121_152
            && align4k(4_005_888) == 4_005_888
            && align4k(4_890_624) == 4_890_624
            && align4k(6_070_272) == 6_070_272
            && align4k(3_120_000) == 3_121_152,
        "Hy4 size-class constants and 4 KiB alignment exact",
        || "size-class alignment mismatch".to_string(),
    )?;
    checks += 1;

    {
        let mut cursor = 8192usize;
        let mut offs = Vec::new();
        let mut caps = Vec::new();
        for &sz in &SQ96_CLASSES {
            offs.push(cursor);
            caps.push(sz);
            cursor += sz;
        }
        let mut vc = AdaptiveVcache::new_with_slots(3, offs.clone(), caps.clone(), 8192);
        let mut res = vec![None; 3 * HY4_E];
        for s in 0..3usize {
            let eid = 10 + s;
            vc.slots[s] = VcacheSlotState::Ready { ml: 0, eid };
            res[eid] = Some(GpuExpertEntry {
                dev_offset: offs[s],
                dn_off: 1024,
                gu_code: SkCode::S4K,
                dn_code: SkCode::S5K,
                vcache_slot: s as i32,
            });
            vc.seed_expert(0, eid, 0.1, 2);
        }

        vc.record_access(1, 50, 1.0);
        let one_hit_layer = vc.plan_layer_promotions_with_active(
            1,
            &[(50, 1.0)],
            &mut res,
            |_, _| Some((4_005_888, 1024, SkCode::S5K, SkCode::S5K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        let one_hit_try = vc.try_promote_eid_with_active(
            1,
            50,
            &mut res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        let one_hit_rebal = vc.plan_global_rebalance(
            &mut res,
            |_, _| Some((4_005_888, 1024, SkCode::S5K, SkCode::S5K)),
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            one_hit_layer.is_empty() && one_hit_try.is_none() && one_hit_rebal.is_empty(),
            "2-hit admission filter blocks 1-hit wonder across layer/try/global promotion",
            || format!("layer={one_hit_layer:?} try={one_hit_try:?} rebal={one_hit_rebal:?}"),
        )?;

        let over_cap = vc.try_promote_eid_with_active(
            1,
            50,
            &mut res,
            6_070_272,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        vc.record_access(1, 50, 1.0);
        let over_cap_after_2hits = vc.try_promote_eid_with_active(
            1,
            50,
            &mut res,
            6_070_272,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            over_cap.is_none() && over_cap_after_2hits.is_none(),
            "oversized expert > max slot capacity is always rejected",
            || format!("over={over_cap_after_2hits:?}"),
        )?;

        let two_hit_cmds = vc.plan_layer_promotions_with_active(
            1,
            &[(50, 1.0), (50, 1.0), (50, 0.9)],
            &mut res,
            |_, _| Some((4_005_888, 1024, SkCode::S5K, SkCode::S5K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            two_hit_cmds.len() == 1
                && two_hit_cmds[0].vslot == 1
                && two_hit_cmds[0].dev_offset == offs[1]
                && two_hit_cmds[0].evicted == Some((0, 11)),
            "2nd hit admits exact size-class slot and deduplicates duplicate-eid misses",
            || format!("cmds={two_hit_cmds:?}"),
        )?;
        vc.complete_promotion(&two_hit_cmds[0], &mut res);

        vc.record_access(2, 77, 1.0);
        for _ in 0..128 {
            vc.advance_step();
        }
        vc.record_access(2, 77, 1.0);
        let post_decay_one_hit = vc.try_promote_eid_with_active(
            2,
            77,
            &mut res,
            3_121_152,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        vc.record_access(2, 77, 1.0);
        let post_decay_two_hits = vc.try_promote_eid_with_active(
            2,
            77,
            &mut res,
            3_121_152,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            post_decay_one_hit.is_none()
                && post_decay_two_hits
                    .map_or(false, |c| c.vslot == 0 && c.evicted == Some((0, 10))),
            "periodic access_hits halving decays 1-hit expert to 0 requiring 2 fresh hits",
            || format!("one={post_decay_one_hit:?} two={post_decay_two_hits:?}"),
        )?;
        if let Some(cmd) = post_decay_two_hits {
            vc.complete_promotion(&cmd, &mut res);
        }

        let mut same_vc = AdaptiveVcache::new_with_slots(
            2,
            vec![8192, 8192 + 4_005_888],
            vec![4_005_888, 4_005_888],
            8192,
        );
        let mut same_res = vec![None; 2 * HY4_E];
        same_vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 10 };
        same_vc.slots[1] = VcacheSlotState::Ready { ml: 0, eid: 20 };
        same_res[10] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 0,
        });
        same_res[20] = Some(GpuExpertEntry {
            dev_offset: 8192 + 4_005_888,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 1,
        });
        same_vc.seed_expert(0, 10, 0.05, 2);
        same_vc.seed_expert(0, 20, 0.20, 2);
        for _ in 0..4 {
            same_vc.record_access(0, 30, 1.0);
        }
        let guard_none = same_vc.try_promote_eid_with_active(
            0,
            30,
            &mut same_res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        let mut mask_both = [0u64; 8];
        hy4_active_mask_set(&mut mask_both, 10);
        hy4_active_mask_set(&mut mask_both, 20);
        let guard_both = same_vc.try_promote_eid_with_active(
            0,
            30,
            &mut same_res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            Some(&mask_both),
        );
        let mut mask_only_10 = [0u64; 8];
        hy4_active_mask_set(&mut mask_only_10, 10);
        let guard_skip_10 = same_vc.try_promote_eid_with_active(
            0,
            30,
            &mut same_res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            Some(&mask_only_10),
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            guard_none.is_none()
                && guard_both.is_none()
                && guard_skip_10
                    .map_or(false, |c| c.vslot == 1 && c.evicted == Some((0, 20)))
                && same_res[10].is_some(),
            "same-layer active_mask blocks evicting colder active eid=10 and evicts inactive eid=20",
            || format!("none={guard_none:?} both={guard_both:?} skip10={guard_skip_10:?}"),
        )?;

        let mut fb_vc = AdaptiveVcache::new_with_slots(
            1,
            vec![8192, 8192 + 4_890_624],
            vec![4_890_624, 3_121_152],
            8192,
        );
        let mut fb_res = vec![None; HY4_E];
        fb_vc.record_access(0, 5, 1.0);
        let fb_cmd = fb_vc.try_promote_eid_with_active(
            0,
            5,
            &mut fb_res,
            2_000_000,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            fb_cmd.map_or(false, |c| c.vslot == 1 && c.dev_offset == 8192 + 4_890_624),
            "fallback placement chooses smallest fitting free slot when no exact class exists",
            || format!("fb_cmd={fb_cmd:?}"),
        )?;
        checks += 6;
    }

    let sim_ticks = ticks.min(96);
    for (prof_idx, classes) in [SQ96_CLASSES, SQ128_CLASSES].iter().enumerate() {
        let moe_layers = 4usize;
        let slots_per_class = 6usize;
        let n_slots = classes.len() * slots_per_class;
        let mut slot_offsets = Vec::with_capacity(n_slots);
        let mut slot_caps = Vec::with_capacity(n_slots);
        let mut cursor = 16_384usize;
        for &cap in classes {
            for _ in 0..slots_per_class {
                slot_offsets.push(cursor);
                slot_caps.push(cap);
                cursor += cap;
            }
        }
        let max_cap = *classes.iter().max().unwrap_or(&0);

        let mut exp_bytes = vec![0usize; moe_layers * HY4_E];
        let mut exp_codes = vec![(SkCode::S4K, SkCode::S5K); moe_layers * HY4_E];
        for ml in 0..moe_layers {
            for eid in 0..HY4_E {
                let idx = ml * HY4_E + eid;
                let roll = rng.next_usize(100);
                let (sz, gc, dc) = if roll < 5 {
                    (max_cap + 4096, SkCode::S8K, SkCode::S8K)
                } else if roll < 15 {
                    (2_500_000, SkCode::S4K, SkCode::S4K)
                } else {
                    let cls = classes[rng.next_usize(classes.len())];
                    let jitter = if rng.chance(1, 3) {
                        rng.range_usize(1, 2048)
                    } else {
                        0
                    };
                    let code = match cls {
                        3_121_152 => SkCode::S4K,
                        4_005_888 => SkCode::S5K,
                        4_890_624 => SkCode::S6K,
                        _ => SkCode::S8K,
                    };
                    (cls - jitter, code, code)
                };
                exp_bytes[idx] = sz;
                exp_codes[idx] = (gc, dc);
            }
        }

        let mut vc =
            AdaptiveVcache::new_with_slots(moe_layers, slot_offsets.clone(), slot_caps.clone(), 16_384);
        let mut resident: Vec<Option<GpuExpertEntry>> = vec![None; moe_layers * HY4_E];
        let mut shadow_hits = vec![0u16; moe_layers * HY4_E];

        let mut next_seed_eid = [0usize; 4];
        for s in 0..n_slots {
            if s % 2 == 1 {
                continue;
            }
            let cap = slot_caps[s];
            let ml = s % moe_layers;
            let mut found = None;
            while next_seed_eid[ml] < HY4_E {
                let eid = next_seed_eid[ml];
                next_seed_eid[ml] += 1;
                let idx = ml * HY4_E + eid;
                if resident[idx].is_none() && align4k(exp_bytes[idx]) == cap {
                    found = Some(eid);
                    break;
                }
            }
            if let Some(eid) = found {
                let idx = ml * HY4_E + eid;
                let (gc, dc) = exp_codes[idx];
                vc.slots[s] = VcacheSlotState::Ready { ml, eid };
                resident[idx] = Some(GpuExpertEntry {
                    dev_offset: slot_offsets[s],
                    dn_off: 2048,
                    gu_code: gc,
                    dn_code: dc,
                    vcache_slot: s as i32,
                });
                let init_score = 0.25 + rng.next_f32() * 2.5;
                let init_hits = if rng.chance(1, 2) { 2u16 } else { 1u16 };
                vc.seed_expert(ml, eid, init_score, init_hits);
                shadow_hits[idx] = init_hits;
            }
        }

        let zipf = ZipfSampler::new(96, 1.15);
        let mut pending: Vec<(u64, VcachePromoteCmd)> = Vec::new();

        for tick in 0..sim_ticks {
            let mut still_pending = Vec::new();
            for (ready_tick, cmd) in pending.drain(..) {
                if ready_tick <= tick {
                    let prev_prom = vc.promotes_total;
                    vc.complete_promotion(&cmd, &mut resident);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        vc.promotes_total == prev_prom + 1,
                        "complete_promotion increments promotes_total by exact 1",
                        || format!("prev={prev_prom} cur={}", vc.promotes_total),
                    )?;
                } else {
                    still_pending.push((ready_tick, cmd));
                }
            }
            pending = still_pending;

            let phase = ((tick / 24) as usize) * 24;
            for ml in 0..moe_layers {
                let n_routed = rng.range_usize(6, 12);
                let mut active_mask = [0u64; 8];
                let mut misses: Vec<(usize, f32)> = Vec::new();
                for _ in 0..n_routed {
                    let eid = (zipf.sample(&mut rng) + phase) % 192;
                    let rw = 0.1 + rng.next_f32() * 0.9;
                    hy4_active_mask_set(&mut active_mask, eid);
                    vc.record_access(ml, eid, rw);
                    let idx = ml * HY4_E + eid;
                    shadow_hits[idx] = shadow_hits[idx].saturating_add(1);
                    if resident[idx].is_none() {
                        misses.push((eid, rw));
                        if rng.chance(1, 3) {
                            misses.push((eid, rw * 0.8));
                        }
                    }
                }

                let use_active = rng.chance(4, 5);
                let active_arg = if use_active { Some(&active_mask) } else { None };
                let cmds = if rng.chance(3, 4) {
                    vc.plan_layer_promotions_with_active(
                        ml,
                        &misses,
                        &mut resident,
                        |l, e| {
                            let idx = l * HY4_E + e;
                            let (gc, dc) = exp_codes[idx];
                            Some((exp_bytes[idx], 2048, gc, dc))
                        },
                        VPROM_MAX_PER_LAYER,
                        active_arg,
                    )
                } else if let Some(&(eid, _)) = misses.first() {
                    let idx = ml * HY4_E + eid;
                    let (gc, dc) = exp_codes[idx];
                    vc.try_promote_eid_with_active(
                        ml,
                        eid,
                        &mut resident,
                        exp_bytes[idx],
                        2048,
                        gc,
                        dc,
                        active_arg,
                    )
                    .into_iter()
                    .collect()
                } else {
                    Vec::new()
                };

                let mut cmd_eids = BTreeSet::new();
                let mut cmd_slots = BTreeSet::new();
                for cmd in cmds {
                    let idx = cmd.ml * HY4_E + cmd.eid;
                    let bsz = exp_bytes[idx];
                    let cap = slot_caps[cmd.vslot];
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        cmd_eids.insert((cmd.ml, cmd.eid))
                            && cmd_slots.insert(cmd.vslot)
                            && cmd.dev_offset == slot_offsets[cmd.vslot]
                            && bsz <= cap,
                        "promotion cmd enforces unique eid/slot, offset, and zero over-capacity placement",
                        || format!("prof={prof_idx} cmd={cmd:?} bsz={bsz} cap={cap}"),
                    )?;
                    if let Some((eml, eeid)) = cmd.evicted {
                        let active_violation = if use_active {
                            eml == ml && hy4_active_mask_has(&active_mask, eeid)
                        } else {
                            eml == ml
                        };
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            !active_violation
                                && resident[eml * HY4_E + eeid].is_none()
                                && shadow_hits[idx] >= VCACHE_ADMIT_MIN_HITS,
                            "eviction respects active_mask guard and 2-hit W-TinyLFU filter",
                            || {
                                format!(
                                    "prof={prof_idx} ml={ml} use_active={use_active} ev=({eml},{eeid}) hits={}",
                                    shadow_hits[idx]
                                )
                            },
                        )?;
                    }
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                        ((prof_idx as u64) << 24)
                            ^ ((cmd.vslot as u64) << 16)
                            ^ ((cmd.ml as u64) << 10)
                            ^ (cmd.eid as u64),
                    );
                    let delay = rng.range_usize(0, 2) as u64;
                    if delay == 0 {
                        vc.complete_promotion(&cmd, &mut resident);
                    } else {
                        pending.push((tick + delay, cmd));
                    }
                }
            }

            if tick > 0 && tick % 19 == 0 {
                let rcmds = vc.plan_global_rebalance(
                    &mut resident,
                    |l, e| {
                        let idx = l * HY4_E + e;
                        let (gc, dc) = exp_codes[idx];
                        Some((exp_bytes[idx], 2048, gc, dc))
                    },
                    3,
                );
                for cmd in rcmds {
                    let idx = cmd.ml * HY4_E + cmd.eid;
                    let bsz = exp_bytes[idx];
                    let cap = slot_caps[cmd.vslot];
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        cmd.dev_offset == slot_offsets[cmd.vslot]
                            && bsz <= cap
                            && shadow_hits[idx] >= VCACHE_ADMIT_MIN_HITS,
                        "global rebalance enforces zero over-capacity placement and 2-hit filter",
                        || format!("prof={prof_idx} rcmd={cmd:?} bsz={bsz} cap={cap} hits={}", shadow_hits[idx]),
                    )?;
                    trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                        ((cmd.vslot as u64) << 12) ^ ((cmd.ml as u64) << 9) ^ (cmd.eid as u64),
                    );
                    pending.push((tick + 1, cmd));
                }
            }

            vc.advance_step();

            let mut seen_all = BTreeSet::new();
            let mut ready_cnt = 0usize;
            let mut prom_cnt = 0usize;
            let mut free_cnt = 0usize;
            for (s, &st) in vc.slots.iter().enumerate() {
                match st {
                    VcacheSlotState::Free => {
                        free_cnt += 1;
                    }
                    VcacheSlotState::Ready { ml, eid } => {
                        ready_cnt += 1;
                        let idx = ml * HY4_E + eid;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            seen_all.insert((ml, eid))
                                && exp_bytes[idx] <= slot_caps[s]
                                && !vc.promoting_mask[idx]
                                && resident[idx].map_or(false, |e| {
                                    e.vcache_slot as usize == s && e.dev_offset == slot_offsets[s]
                                }),
                            "every Ready slot has exact bijection, offset, non-promoting, and capacity fit",
                            || format!("prof={prof_idx} slot={s} ml={ml} eid={eid} bsz={} cap={}", exp_bytes[idx], slot_caps[s]),
                        )?;
                    }
                    VcacheSlotState::Promoting { ml, eid } => {
                        prom_cnt += 1;
                        let idx = ml * HY4_E + eid;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            seen_all.insert((ml, eid))
                                && exp_bytes[idx] <= slot_caps[s]
                                && vc.promoting_mask[idx]
                                && resident[idx].is_none(),
                            "every Promoting slot has exact promoting_mask, hidden resident, and capacity fit",
                            || format!("prof={prof_idx} slot={s} ml={ml} eid={eid}"),
                        )?;
                    }
                }
            }
            let res_cnt = resident.iter().filter(|e| e.is_some()).count();
            let mask_cnt = vc.promoting_mask.iter().filter(|&&m| m).count();
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                free_cnt + ready_cnt + prom_cnt == n_slots
                    && ready_cnt == res_cnt
                    && prom_cnt == mask_cnt,
                "exact slot conservation and resident/promoting_mask bijection every tick",
                || format!("free={free_cnt} ready={ready_cnt} res={res_cnt} prom={prom_cnt} mask={mask_cnt} n={n_slots}"),
            )?;
            checks += 1;
        }

        for (_, cmd) in pending.drain(..) {
            vc.complete_promotion(&cmd, &mut resident);
        }
        let final_prom = vc.promoting_mask.iter().filter(|&&m| m).count();
        let final_res = resident.iter().filter(|e| e.is_some()).count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            sim_ticks,
            final_prom == 0 && final_res <= n_slots,
            "all in-flight promotions drain cleanly at end of simulation",
            || format!("final_prom={final_prom} final_res={final_res}"),
        )?;
        checks += 1;
    }

    Ok((checks, trace_hash))
}

fn hy4_prefill_vcache_reps(cnt: u16) -> usize {
    if cnt == 0 {
        0
    } else if cnt >= 64 {
        4
    } else if cnt >= 16 {
        3
    } else if cnt >= 4 {
        2
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn audit_hy4_vcache_state(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    vc: &AdaptiveVcache,
    resident: &[Option<GpuExpertEntry>],
    slot_offsets: &[usize],
    slot_caps: &[usize],
    exp_bytes: &[usize],
    score_ceiling: f32,
) -> Result<(), SimFailure> {
    let n_slots = vc.n_slots;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        vc.inv_scale.is_finite() && vc.inv_scale >= 1.0 && vc.inv_scale <= 1.0e12,
        "AdaptiveVcache inv_scale stays finite and normalized in [1, 1e12]",
        || format!("inv_scale={}", vc.inv_scale),
    )?;
    for ml in 0..vc.moe_layers {
        for eid in 0..HY4_E {
            let sc = vc.score(ml, eid);
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                sc.is_finite() && sc >= 0.0 && sc <= score_ceiling,
                "AdaptiveVcache vscore stays finite, non-negative, and bounded",
                || format!("ml={ml} eid={eid} score={sc} ceiling={score_ceiling}"),
            )?;
        }
    }
    let mut seen_all = BTreeSet::new();
    let mut ready_cnt = 0usize;
    let mut prom_cnt = 0usize;
    let mut free_cnt = 0usize;
    for (s, &st) in vc.slots.iter().enumerate() {
        match st {
            VcacheSlotState::Free => {
                free_cnt += 1;
            }
            VcacheSlotState::Ready { ml, eid } => {
                ready_cnt += 1;
                let idx = ml * HY4_E + eid;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    seen_all.insert((ml, eid))
                        && exp_bytes[idx] <= slot_caps[s]
                        && !vc.promoting_mask[idx]
                        && resident[idx].map_or(false, |e| {
                            e.vcache_slot as usize == s && e.dev_offset == slot_offsets[s]
                        }),
                    "Ready slot maintains bijection, offset, non-promoting mask, and size-class fit",
                    || format!("slot={s} ml={ml} eid={eid} bsz={} cap={}", exp_bytes[idx], slot_caps[s]),
                )?;
            }
            VcacheSlotState::Promoting { ml, eid } => {
                prom_cnt += 1;
                let idx = ml * HY4_E + eid;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    seen_all.insert((ml, eid))
                        && exp_bytes[idx] <= slot_caps[s]
                        && vc.promoting_mask[idx]
                        && resident[idx].is_none(),
                    "Promoting slot maintains promoting_mask, hidden resident, and size-class fit",
                    || format!("slot={s} ml={ml} eid={eid} bsz={} cap={}", exp_bytes[idx], slot_caps[s]),
                )?;
            }
        }
    }
    let res_cnt = resident.iter().filter(|e| e.is_some()).count();
    let mask_cnt = vc.promoting_mask.iter().filter(|&&m| m).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        free_cnt + ready_cnt + prom_cnt == n_slots && ready_cnt == res_cnt && prom_cnt == mask_cnt,
        "AdaptiveVcache exact slot conservation and resident/promoting_mask bijection",
        || format!("free={free_cnt} ready={ready_cnt} res={res_cnt} prom={prom_cnt} mask={mask_cnt} n={n_slots}"),
    )
}

pub(super) fn run_hy4_prefill_wtinylfu_antilock_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_prefill_wtinylfu_antilock_32k_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_0008);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x32A0_10CC;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        hy4_prefill_vcache_reps(0) == 0
            && hy4_prefill_vcache_reps(1) == 1
            && hy4_prefill_vcache_reps(3) == 1
            && hy4_prefill_vcache_reps(4) == 2
            && hy4_prefill_vcache_reps(15) == 2
            && hy4_prefill_vcache_reps(16) == 3
            && hy4_prefill_vcache_reps(63) == 3
            && hy4_prefill_vcache_reps(64) == 4
            && hy4_prefill_vcache_reps(2048) == 4
            && hy4_prefill_vcache_reps(u16::MAX) == 4,
        "Hy4 prefill W-TinyLFU log-cap reps exact step boundaries (1..=4)",
        || "prefill log-cap step mismatch".to_string(),
    )?;
    checks += 1;

    const SQ96_CLASSES: [usize; 3] = [3_121_152, 4_005_888, 4_890_624];
    let moe_layers = 4usize;
    let slots_per_class = 4usize;
    let n_slots = SQ96_CLASSES.len() * slots_per_class;
    let mut slot_offsets = Vec::with_capacity(n_slots);
    let mut slot_caps = Vec::with_capacity(n_slots);
    let mut cursor = 16_384usize;
    for &cap in &SQ96_CLASSES {
        for _ in 0..slots_per_class {
            slot_offsets.push(cursor);
            slot_caps.push(cap);
            cursor += cap;
        }
    }

    let mut exp_bytes = vec![0usize; moe_layers * HY4_E];
    let mut exp_codes = vec![(SkCode::S4K, SkCode::S4K); moe_layers * HY4_E];
    for ml in 0..moe_layers {
        for eid in 0..HY4_E {
            let idx = ml * HY4_E + eid;
            let cls = if eid < 24 || (200..224).contains(&eid) {
                SQ96_CLASSES[eid % SQ96_CLASSES.len()]
            } else if rng.chance(1, 20) {
                SQ96_CLASSES[2] + 4096
            } else {
                SQ96_CLASSES[rng.next_usize(SQ96_CLASSES.len())]
            };
            let code = match cls {
                3_121_152 => SkCode::S4K,
                4_005_888 => SkCode::S5K,
                4_890_624 => SkCode::S6K,
                _ => SkCode::S8K,
            };
            exp_bytes[idx] = cls;
            exp_codes[idx] = (code, code);
        }
    }

    let mut vc_capped =
        AdaptiveVcache::new_with_slots(moe_layers, slot_offsets.clone(), slot_caps.clone(), 16_384);
    let mut res_capped: Vec<Option<GpuExpertEntry>> = vec![None; moe_layers * HY4_E];
    let mut pend_capped: Vec<VcachePromoteCmd> = Vec::new();

    let mut vc_uncapped =
        AdaptiveVcache::new_with_slots(moe_layers, slot_offsets.clone(), slot_caps.clone(), 16_384);
    let mut res_uncapped: Vec<Option<GpuExpertEntry>> = vec![None; moe_layers * HY4_E];
    let mut pend_uncapped: Vec<VcachePromoteCmd> = Vec::new();

    let prefill_chunks = 16usize;
    let prefill_score_cap = 4.125f32 / (1.0 - VCACHE_DECAY as f32) + 1.0;

    for chunk in 0..prefill_chunks {
        for cmd in pend_capped.drain(..) {
            vc_capped.complete_promotion(&cmd, &mut res_capped);
        }
        for cmd in pend_uncapped.drain(..) {
            vc_uncapped.complete_promotion(&cmd, &mut res_uncapped);
        }

        for ml in 0..moe_layers {
            let mut pf_cnt = [0u16; HY4_E];
            let mut active_mask = [0u64; 8];

            for eid in 0..12usize {
                let c = rng.range_usize(128, 400) as u16;
                pf_cnt[eid] = c;
                hy4_active_mask_set(&mut active_mask, eid);
            }
            for eid in 12..24usize {
                let c = rng.range_usize(4, 63) as u16;
                pf_cnt[eid] = c;
                hy4_active_mask_set(&mut active_mask, eid);
            }
            for _ in 0..4usize {
                let needle_eid = rng.range_usize(100, 119);
                let c = rng.range_usize(1, 3) as u16;
                pf_cnt[needle_eid] = pf_cnt[needle_eid].saturating_add(c);
                hy4_active_mask_set(&mut active_mask, needle_eid);
            }

            for (eid, &cnt) in pf_cnt.iter().enumerate() {
                if cnt > 0 {
                    let reps = hy4_prefill_vcache_reps(cnt);
                    for _ in 0..reps {
                        vc_capped.record_access(ml, eid, 0.0625);
                    }
                    for _ in 0..cnt {
                        vc_uncapped.record_access(ml, eid, 0.0625);
                    }
                }
            }

            let mut pcie_order: Vec<(usize, u16)> = (0..24usize).map(|e| (e, pf_cnt[e])).collect();
            pcie_order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut swaps_capped = 0usize;
            let mut swaps_uncapped = 0usize;
            for &(eid, _) in &pcie_order {
                let idx = ml * HY4_E + eid;
                let (gc, dc) = exp_codes[idx];
                if swaps_capped < PREFILL_D2D_MAX_SWAPS_PER_LAYER {
                    if let Some(cmd) = vc_capped.try_promote_eid_with_active(
                        ml,
                        eid,
                        &mut res_capped,
                        exp_bytes[idx],
                        2048,
                        gc,
                        dc,
                        Some(&active_mask),
                    ) {
                        if let Some((eml, eeid)) = cmd.evicted {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                chunk as u64,
                                !(eml == ml && hy4_active_mask_has(&active_mask, eeid)),
                                "prefill D2D promotion respects active_mask guard",
                                || format!("ml={ml} ev=({eml},{eeid})"),
                            )?;
                        }
                        trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                            ((cmd.vslot as u64) << 16) ^ ((cmd.ml as u64) << 10) ^ (cmd.eid as u64),
                        );
                        pend_capped.push(cmd);
                        swaps_capped += 1;
                    }
                }
                if swaps_uncapped < PREFILL_D2D_MAX_SWAPS_PER_LAYER {
                    if let Some(cmd) = vc_uncapped.try_promote_eid_with_active(
                        ml,
                        eid,
                        &mut res_uncapped,
                        exp_bytes[idx],
                        2048,
                        gc,
                        dc,
                        Some(&active_mask),
                    ) {
                        pend_uncapped.push(cmd);
                        swaps_uncapped += 1;
                    }
                }
            }
        }

        vc_capped.advance_step();
        vc_uncapped.advance_step();

        audit_hy4_vcache_state(
            scenario,
            seed,
            chunk as u64,
            &vc_capped,
            &res_capped,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            prefill_score_cap,
        )?;
        checks += 1;
    }

    for cmd in pend_capped.drain(..) {
        vc_capped.complete_promotion(&cmd, &mut res_capped);
    }
    for cmd in pend_uncapped.drain(..) {
        vc_uncapped.complete_promotion(&cmd, &mut res_uncapped);
    }

    let mut max_capped_filler = 0.0f32;
    let mut max_uncapped_filler = 0.0f32;
    for ml in 0..moe_layers {
        for eid in 0..12usize {
            max_capped_filler = max_capped_filler.max(vc_capped.score(ml, eid));
            max_uncapped_filler = max_uncapped_filler.max(vc_uncapped.score(ml, eid));
        }
    }
    let filler_res_capped = res_capped
        .iter()
        .enumerate()
        .filter(|&(idx, e)| e.is_some() && (idx % HY4_E) < 24)
        .count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        prefill_chunks as u64,
        filler_res_capped == n_slots
            && max_capped_filler > 0.0
            && max_capped_filler <= 70.0
            && max_uncapped_filler > max_capped_filler * 20.0,
        "32K prefill log-cap bounds filler vscore <= 70 while uncapped blows up >20x",
        || {
            format!(
                "filler_res={filler_res_capped}/{n_slots} max_cap={max_capped_filler:.2} max_uncap={max_uncapped_filler:.2}"
            )
        },
    )?;
    checks += 1;

    let decode_steps = ticks.clamp(96, 160);
    let decode_score_cap = 350.0f32;
    let mut chat_promotes_capped = 0u64;
    let mut chat_promotes_uncapped = 0u64;
    let mut seen_noise = vec![false; moe_layers * HY4_E];

    for step in 0..decode_steps {
        let tick = prefill_chunks as u64 + step;
        for cmd in pend_capped.drain(..) {
            vc_capped.complete_promotion(&cmd, &mut res_capped);
        }
        for cmd in pend_uncapped.drain(..) {
            vc_uncapped.complete_promotion(&cmd, &mut res_uncapped);
        }

        for ml in 0..moe_layers {
            let mut active_mask = [0u64; 8];
            let mut misses_capped: Vec<(usize, f32)> = Vec::new();
            let mut misses_uncapped: Vec<(usize, f32)> = Vec::new();

            for j in 0..3usize {
                let eid = 200 + ml * 3 + j;
                let rw = 0.45 + rng.next_f32() * 0.55;
                hy4_active_mask_set(&mut active_mask, eid);
                vc_capped.record_access(ml, eid, rw);
                vc_uncapped.record_access(ml, eid, rw);
                let idx = ml * HY4_E + eid;
                if res_capped[idx].is_none() {
                    misses_capped.push((eid, rw));
                }
                if res_uncapped[idx].is_none() {
                    misses_uncapped.push((eid, rw));
                }
            }
            for _ in 0..2usize {
                let eid = rng.range_usize(212, 223);
                let rw = 0.25 + rng.next_f32() * 0.5;
                hy4_active_mask_set(&mut active_mask, eid);
                vc_capped.record_access(ml, eid, rw);
                vc_uncapped.record_access(ml, eid, rw);
                let idx = ml * HY4_E + eid;
                if res_capped[idx].is_none() {
                    misses_capped.push((eid, rw));
                }
                if res_uncapped[idx].is_none() {
                    misses_uncapped.push((eid, rw));
                }
            }
            let noise_eid = 300 + ((step as usize * 7 + ml * 31) % 180);
            let noise_idx = ml * HY4_E + noise_eid;
            if !seen_noise[noise_idx] {
                seen_noise[noise_idx] = true;
                hy4_active_mask_set(&mut active_mask, noise_eid);
                vc_capped.record_access(ml, noise_eid, 1.0);
                misses_capped.push((noise_eid, 1.0));
            }

            let cmds_c = vc_capped.plan_layer_promotions_with_active(
                ml,
                &misses_capped,
                &mut res_capped,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                VPROM_MAX_PER_LAYER,
                Some(&active_mask),
            );
            for cmd in cmds_c {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    !(300..480).contains(&cmd.eid),
                    "1-hit decode noise expert never bypasses W-TinyLFU 2-hit admission filter",
                    || format!("noise promoted cmd={cmd:?}"),
                )?;
                if let Some((eml, eeid)) = cmd.evicted {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        !(eml == ml && hy4_active_mask_has(&active_mask, eeid)),
                        "post-32K decode promotion respects active_mask guard",
                        || format!("ml={ml} ev=({eml},{eeid})"),
                    )?;
                }
                if (200..224).contains(&cmd.eid) {
                    chat_promotes_capped += 1;
                }
                trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                    ((cmd.vslot as u64) << 16) ^ ((cmd.ml as u64) << 10) ^ (cmd.eid as u64),
                );
                pend_capped.push(cmd);
            }

            let cmds_u = vc_uncapped.plan_layer_promotions_with_active(
                ml,
                &misses_uncapped,
                &mut res_uncapped,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                VPROM_MAX_PER_LAYER,
                Some(&active_mask),
            );
            for cmd in cmds_u {
                if (200..224).contains(&cmd.eid) {
                    chat_promotes_uncapped += 1;
                }
                pend_uncapped.push(cmd);
            }
        }

        if step > 0 && step % 16 == 0 {
            let rcmds = vc_capped.plan_global_rebalance(
                &mut res_capped,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                3,
            );
            for cmd in rcmds {
                if (200..224).contains(&cmd.eid) {
                    chat_promotes_capped += 1;
                }
                pend_capped.push(cmd);
            }
        }

        vc_capped.advance_step();
        vc_uncapped.advance_step();

        audit_hy4_vcache_state(
            scenario,
            seed,
            tick,
            &vc_capped,
            &res_capped,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            decode_score_cap,
        )?;
        checks += 1;
    }

    for cmd in pend_capped.drain(..) {
        vc_capped.complete_promotion(&cmd, &mut res_capped);
    }
    for cmd in pend_uncapped.drain(..) {
        vc_uncapped.complete_promotion(&cmd, &mut res_uncapped);
    }

    let chat_res_capped = res_capped
        .iter()
        .enumerate()
        .filter(|&(idx, e)| e.is_some() && (200..224).contains(&(idx % HY4_E)))
        .count();
    let chat_res_uncapped = res_uncapped
        .iter()
        .enumerate()
        .filter(|&(idx, e)| e.is_some() && (200..224).contains(&(idx % HY4_E)))
        .count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        prefill_chunks as u64 + decode_steps,
        chat_promotes_capped >= 8
            && chat_res_capped >= 8
            && chat_promotes_uncapped == 0
            && chat_res_uncapped == 0,
        "log-capped prefill prevents W-TinyLFU lock-out on post-32K chat/tool burst while uncapped locks out",
        || {
            format!(
                "capped_prom={chat_promotes_capped} capped_res={chat_res_capped}/{n_slots} uncapped_prom={chat_promotes_uncapped} uncapped_res={chat_res_uncapped}"
            )
        },
    )?;
    checks += 1;

    let mut vc_norm = AdaptiveVcache::new(1, 4, 4_005_888, 8192);
    let mut saw_renorm = false;
    let mut prev_inv = vc_norm.inv_scale;
    for step in 0..3600u64 {
        if step % 20 == 0 {
            for _ in 0..4 {
                vc_norm.record_access(0, (step as usize / 20) % 16, 0.0625);
            }
        }
        vc_norm.advance_step();
        if vc_norm.inv_scale < prev_inv {
            saw_renorm = true;
        }
        prev_inv = vc_norm.inv_scale;
    }
    let norm_all_bounded = (0..16usize).all(|e| {
        let s = vc_norm.score(0, e);
        s.is_finite() && s >= 0.0 && s <= prefill_score_cap
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        3600,
        saw_renorm && vc_norm.inv_scale.is_finite() && vc_norm.inv_scale >= 1.0 && norm_all_bounded,
        "AdaptiveVcache inv_scale > 1e12 renormalization preserves finite bounded scores",
        || format!("saw_renorm={saw_renorm} inv_scale={}", vc_norm.inv_scale),
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

pub(super) fn run_hy4_two_tier_vcache_w3_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_two_tier_vcache_w3_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_000A);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x271E_0003;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        (VCACHE_PREFILL_SCORE_CAP - 56.0).abs() < 1e-6
            && (VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT - 0.08).abs() < 1e-6
            && (VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT - 0.10).abs() < 1e-6
            && (VCACHE_STALE_PREFILL_VICTIM_DISCOUNT - 0.25).abs() < 1e-6,
        "Hy4 Wave-3 two-tier AdaptiveVcache constants exact",
        || "two-tier vcache constant mismatch".to_string(),
    )?;
    checks += 1;

    {
        let mut vc = AdaptiveVcache::new_with_slots(
            3,
            vec![8192, 8192 + 4_005_888],
            vec![4_005_888, 4_005_888],
            8192,
        );
        let mut res = vec![None; 3 * HY4_E];

        vc.record_prefill_chunk_access(0, 5, 0, None);
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            vc.score(0, 5) == 0.0,
            "record_prefill_chunk_access(cnt=0) is an exact no-op",
            || format!("score={}", vc.score(0, 5)),
        )?;

        vc.record_prefill_chunk_access(0, 10, 4, None);
        let sc4 = vc.score(0, 10);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            1,
            "record_prefill_chunk_access(cnt=4) boost == 7.0",
            sc4 as f64,
            7.0,
            1e-3,
            1e-3,
        )?;

        for _ in 0..5 {
            vc.record_prefill_chunk_access(0, 11, 1000, None);
        }
        check_close_f64(
            SUITE,
            scenario,
            seed,
            2,
            "record_prefill_chunk_access caps score at VCACHE_PREFILL_SCORE_CAP=56.0",
            vc.score(0, 11) as f64,
            VCACHE_PREFILL_SCORE_CAP as f64,
            1e-3,
            1e-3,
        )?;

        vc.seed_expert(0, 12, 80.0, 4);
        vc.record_prefill_chunk_access(0, 12, 100, None);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            3,
            "record_prefill_chunk_access preserves higher pre-existing decode score > 56.0",
            vc.score(0, 12) as f64,
            80.0,
            1e-3,
            1e-3,
        )?;

        vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 10 };
        res[10] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 0,
        });
        vc.seed_expert(0, 10, 40.0, 4);

        let pf_fill = vc.try_promote_prefill_eid_with_active(
            0,
            11,
            &mut res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            pf_fill.map_or(false, |c| c.vslot == 1 && c.evicted.is_none())
                && !vc.slot_is_prefill_only(0)
                && vc.slot_is_prefill_only(1),
            "try_promote_prefill_eid_with_active marks slot_is_prefill_only(1)==true while decode slot 0 stays false",
            || format!("pf_fill={pf_fill:?} s0={} s1={}", vc.slot_is_prefill_only(0), vc.slot_is_prefill_only(1)),
        )?;
        vc.complete_promotion(&pf_fill.unwrap(), &mut res);

        vc.record_prefill_chunk_access(1, 70, 3, None);
        let one_hit_block = vc.try_promote_prefill_eid_with_active(
            1,
            70,
            &mut res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            one_hit_block.is_none(),
            "record_prefill_chunk_access(cnt=3) adds only 1 hit and cannot evict full cache",
            || format!("one_hit={one_hit_block:?}"),
        )?;

        for _ in 0..5 {
            vc.record_access(1, 50, 1.0);
        }
        let dec_cmds = vc.plan_layer_promotions_with_active(
            1,
            &[(50, 1.0)],
            &mut res,
            |_, _| Some((4_005_888, 1024, SkCode::S5K, SkCode::S5K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            dec_cmds.len() == 1
                && dec_cmds[0].vslot == 1
                && dec_cmds[0].evicted == Some((0, 11))
                && !vc.slot_is_prefill_only(1)
                && res[10].is_some(),
            "decode promotion applies 0.08x discount to prefill_only slot (56.0->4.48), spares decode slot 0 (40.0), and clears slot_is_prefill_only",
            || format!("dec_cmds={dec_cmds:?} s1={}", vc.slot_is_prefill_only(1)),
        )?;
        vc.complete_promotion(&dec_cmds[0], &mut res);

        let mut vc_touch = AdaptiveVcache::new_with_slots(
            2,
            vec![8192, 8192 + 4_005_888],
            vec![4_005_888, 4_005_888],
            8192,
        );
        let mut res_touch = vec![None; 2 * HY4_E];
        for _ in 0..4 {
            vc_touch.record_prefill_chunk_access(0, 20, 500, None);
        }
        let c20 = vc_touch
            .try_promote_prefill_eid_with_active(
                0,
                20,
                &mut res_touch,
                4_005_888,
                1024,
                SkCode::S5K,
                SkCode::S5K,
                None,
            )
            .unwrap();
        vc_touch.complete_promotion(&c20, &mut res_touch);
        vc_touch.slots[1] = VcacheSlotState::Ready { ml: 0, eid: 21 };
        res_touch[21] = Some(GpuExpertEntry {
            dev_offset: 8192 + 4_005_888,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 1,
        });
        vc_touch.seed_expert(0, 21, 30.0, 4);

        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            vc_touch.slot_is_prefill_only(0) && !vc_touch.slot_is_prefill_only(1),
            "initial prefill_only flags before touch_decode_hit",
            || format!("s0={} s1={}", vc_touch.slot_is_prefill_only(0), vc_touch.slot_is_prefill_only(1)),
        )?;
        vc_touch.touch_decode_hit(0, 20, 1.0, Some(0));
        vc_touch.touch_decode_hit(0, 21, 1.0, Some(1));
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            !vc_touch.slot_is_prefill_only(0)
                && !vc_touch.slot_is_prefill_only(1)
                && (vc_touch.score(0, 20) - 9.5).abs() < 1e-2
                && (vc_touch.score(0, 21) - 31.5).abs() < 1e-2,
            "touch_decode_hit promotes prefill_only slot to decode tier with 8.0 score clamp while preserving true decode slot score",
            || {
                format!(
                    "s0={} sc20={} sc21={}",
                    vc_touch.slot_is_prefill_only(0),
                    vc_touch.score(0, 20),
                    vc_touch.score(0, 21)
                )
            },
        )?;

        let mut vc_stale = AdaptiveVcache::new_with_slots(
            2,
            vec![8192, 8192 + 4_005_888],
            vec![4_005_888, 4_005_888],
            8192,
        );
        let mut res_stale = vec![None; 2 * HY4_E];
        vc_stale.record_prefill_chunk_access(0, 30, 200, None);
        vc_stale.record_prefill_chunk_access(0, 31, 200, None);
        let p0 = vc_stale
            .try_promote_prefill_eid_with_active(
                0,
                30,
                &mut res_stale,
                4_005_888,
                1024,
                SkCode::S5K,
                SkCode::S5K,
                None,
            )
            .unwrap();
        let p1 = vc_stale
            .try_promote_prefill_eid_with_active(
                0,
                31,
                &mut res_stale,
                4_005_888,
                1024,
                SkCode::S5K,
                SkCode::S5K,
                None,
            )
            .unwrap();
        vc_stale.complete_promotion(&p0, &mut res_stale);
        vc_stale.complete_promotion(&p1, &mut res_stale);

        vc_stale.advance_step();
        vc_stale.advance_step();
        vc_stale.record_prefill_chunk_access(0, 30, 4, Some(0));

        vc_stale.record_prefill_chunk_access(1, 60, 40, None);
        let ev_stale = vc_stale.try_promote_prefill_eid_with_active(
            1,
            60,
            &mut res_stale,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            ev_stale.map_or(false, |c| c.vslot == 1 && c.evicted == Some((0, 31)))
                && vc_stale.slot_is_prefill_only(1)
                && res_stale[30].is_some(),
            "prefill eviction applies 0.25x stale discount (age>=2) to slot 1 while protecting fresh prefill slot 0",
            || format!("ev_stale={ev_stale:?} res30={:?}", res_stale[30]),
        )?;
        checks += 8;
    }

    const SQ96_CLASSES: [usize; 3] = [3_121_152, 4_005_888, 4_890_624];
    let moe_layers = 4usize;
    let slots_per_class = 4usize;
    let n_slots = SQ96_CLASSES.len() * slots_per_class;
    let mut slot_offsets = Vec::with_capacity(n_slots);
    let mut slot_caps = Vec::with_capacity(n_slots);
    let mut cursor = 16_384usize;
    for &cap in &SQ96_CLASSES {
        for _ in 0..slots_per_class {
            slot_offsets.push(cursor);
            slot_caps.push(cap);
            cursor += cap;
        }
    }
    let mut exp_bytes = vec![0usize; moe_layers * HY4_E];
    let mut exp_codes = vec![(SkCode::S4K, SkCode::S4K); moe_layers * HY4_E];
    for ml in 0..moe_layers {
        for eid in 0..HY4_E {
            let idx = ml * HY4_E + eid;
            let cls = SQ96_CLASSES[eid % SQ96_CLASSES.len()];
            let code = match cls {
                3_121_152 => SkCode::S4K,
                4_005_888 => SkCode::S5K,
                _ => SkCode::S6K,
            };
            exp_bytes[idx] = cls;
            exp_codes[idx] = (code, code);
        }
    }

    let mut vc =
        AdaptiveVcache::new_with_slots(moe_layers, slot_offsets.clone(), slot_caps.clone(), 16_384);
    let mut resident: Vec<Option<GpuExpertEntry>> = vec![None; moe_layers * HY4_E];
    let mut pending: Vec<VcachePromoteCmd> = Vec::new();
    let score_cap = 350.0f32;

    for chunk in 0..16u64 {
        for cmd in pending.drain(..) {
            vc.complete_promotion(&cmd, &mut resident);
        }
        let filler_base = if chunk < 8 { 0usize } else { 32usize };
        for ml in 0..moe_layers {
            let mut active_mask = [0u64; 8];
            for j in 0..12usize {
                let eid = filler_base + j;
                let cnt = rng.range_usize(120, 400) as u16;
                let idx = ml * HY4_E + eid;
                let rslot = resident[idx].map(|e| e.vcache_slot as usize);
                hy4_active_mask_set(&mut active_mask, eid);
                vc.record_prefill_chunk_access(ml, eid, cnt, rslot);
            }
            for j in 0..6usize {
                let eid = filler_base + j;
                let idx = ml * HY4_E + eid;
                let (gc, dc) = exp_codes[idx];
                if let Some(cmd) = vc.try_promote_prefill_eid_with_active(
                    ml,
                    eid,
                    &mut resident,
                    exp_bytes[idx],
                    2048,
                    gc,
                    dc,
                    Some(&active_mask),
                ) {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        chunk,
                        vc.slot_is_prefill_only(cmd.vslot)
                            && cmd.evicted.map_or(true, |(eml, eeid)| {
                                !(eml == ml && hy4_active_mask_has(&active_mask, eeid))
                            }),
                        "two-tier prefill promotion marks slot prefill_only and respects active_mask",
                        || format!("cmd={cmd:?}"),
                    )?;
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                        ((cmd.vslot as u64) << 16) ^ ((cmd.ml as u64) << 10) ^ (cmd.eid as u64),
                    );
                    pending.push(cmd);
                }
            }
        }
        if chunk == 4 || chunk == 10 {
            let rcmds = vc.plan_prefill_global_rebalance(
                &mut resident,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                4,
            );
            for cmd in rcmds {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    chunk,
                    vc.slot_is_prefill_only(cmd.vslot),
                    "plan_prefill_global_rebalance marks promoted slots prefill_only",
                    || format!("rcmd={cmd:?}"),
                )?;
                pending.push(cmd);
            }
        }
        vc.advance_step();
        audit_hy4_vcache_state(
            scenario,
            seed,
            chunk,
            &vc,
            &resident,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            score_cap,
        )?;
        checks += 1;
    }

    for cmd in pending.drain(..) {
        vc.complete_promotion(&cmd, &mut resident);
    }
    let pf_only_after_32k = (0..n_slots).filter(|&s| vc.slot_is_prefill_only(s)).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        16,
        pf_only_after_32k == n_slots,
        "all 32K prefill-filled slots carry slot_is_prefill_only==true",
        || format!("pf_only={pf_only_after_32k}/{n_slots}"),
    )?;

    let dec_steps = ticks.clamp(32, 64);
    let mut first_reclaim_step: Option<u64> = None;
    let mut chat_promotes = 0u64;
    for step in 0..dec_steps {
        let tick = 20 + step;
        for cmd in pending.drain(..) {
            vc.complete_promotion(&cmd, &mut resident);
        }
        for ml in 0..moe_layers {
            let mut active_mask = [0u64; 8];
            let mut misses = Vec::new();
            for j in 0..3usize {
                let eid = 200 + ml * 3 + j;
                let rw = 0.5 + rng.next_f32() * 0.5;
                let idx = ml * HY4_E + eid;
                let rslot = resident[idx].map(|e| e.vcache_slot as usize);
                hy4_active_mask_set(&mut active_mask, eid);
                vc.touch_decode_hit(ml, eid, rw, rslot);
                if resident[idx].is_none() {
                    misses.push((eid, rw));
                }
            }
            let cmds = vc.plan_layer_promotions_with_active(
                ml,
                &misses,
                &mut resident,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                VPROM_MAX_PER_LAYER,
                Some(&active_mask),
            );
            for cmd in cmds {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    !vc.slot_is_prefill_only(cmd.vslot),
                    "decode promotion clears slot_is_prefill_only on reclaimed slot",
                    || format!("cmd={cmd:?}"),
                )?;
                if first_reclaim_step.is_none() {
                    first_reclaim_step = Some(step);
                }
                chat_promotes += 1;
                trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                    ((cmd.vslot as u64) << 16) ^ ((cmd.ml as u64) << 10) ^ (cmd.eid as u64),
                );
                pending.push(cmd);
            }
        }
        vc.advance_step();
        audit_hy4_vcache_state(
            scenario,
            seed,
            tick,
            &vc,
            &resident,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            score_cap,
        )?;
        checks += 1;
    }
    for cmd in pending.drain(..) {
        vc.complete_promotion(&cmd, &mut resident);
    }
    let decode_slots_final = (0..n_slots).filter(|&s| !vc.slot_is_prefill_only(s)).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        100,
        first_reclaim_step.map_or(false, |s| s <= 12)
            && chat_promotes >= n_slots as u64
            && decode_slots_final == n_slots,
        "two-tier 0.08x discount lets post-32K chat decode start reclaiming prefill_only slots within <=12 steps and convert all slots to decode tier",
        || {
            format!(
                "first_reclaim={first_reclaim_step:?} chat_promotes={chat_promotes} decode_slots={decode_slots_final}/{n_slots}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

pub(super) fn run_hy4_w4_c2_cross_class_vcache_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w4_c2_cross_class_vcache_spillover_dst";
    let mut rng = SimRng::new(seed ^ 0x4744_C202);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0xC205_5C1A_5501;

    const SQ96_CLASSES: [usize; 3] = [3_121_152, 4_005_888, 4_890_624];
    const SQ128_CLASSES: [usize; 3] = [4_005_888, 4_890_624, 6_070_272];

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        (VCACHE_CROSS_CLASS_PENALTY - 1.5).abs() < 1e-6
            && (VCACHE_HYST_WARMUP - 1.05).abs() < 1e-6
            && (VCACHE_HYST_STEADY - 1.25).abs() < 1e-6
            && VCACHE_WARMUP_STEPS == 128,
        "VCACHE_CROSS_CLASS_PENALTY == 1.5 and hysteresis constants exact",
        || {
            format!(
                "penalty={} warmup={} steady={} steps={}",
                VCACHE_CROSS_CLASS_PENALTY,
                VCACHE_HYST_WARMUP,
                VCACHE_HYST_STEADY,
                VCACHE_WARMUP_STEPS
            )
        },
    )?;
    checks += 1;

    {
        let small = SQ96_CLASSES[0];
        let mid = SQ96_CLASSES[1];
        let large = SQ96_CLASSES[2];
        let offs = vec![8192usize, 8192 + small, 8192 + small + mid];
        let caps = vec![small, mid, large];
        let make_pool = |v_small: f32, v_mid: f32, v_large: f32, steps: u64| {
            let mut vc = AdaptiveVcache::new_with_slots(3, offs.clone(), caps.clone(), 8192);
            for _ in 0..steps {
                vc.advance_step();
            }
            let mut res = vec![None; 3 * HY4_E];
            let init_scores = [v_small, v_mid, v_large];
            for s in 0..3usize {
                let eid = 10 + s;
                vc.slots[s] = VcacheSlotState::Ready { ml: 0, eid };
                res[eid] = Some(GpuExpertEntry {
                    dev_offset: offs[s],
                    dn_off: 1024,
                    gu_code: SkCode::S4K,
                    dn_code: SkCode::S5K,
                    vcache_slot: s as i32,
                });
                vc.seed_expert(0, eid, init_scores[s], 4);
            }
            (vc, res)
        };

        let (mut vc_exact, mut res_exact) = make_pool(8.0, 0.2, 0.1, 0);
        vc_exact.seed_expert(1, 40, 10.0, 4);
        let cmd_exact = vc_exact.try_promote_eid_with_active(
            1,
            40,
            &mut res_exact,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            cmd_exact.as_ref().is_some_and(|c| {
                c.vslot == 0 && c.evicted == Some((0, 10)) && caps[c.vslot] == small
            }),
            "exact-class qualifying victim strictly beats cheaper larger-class victim",
            || format!("cmd_exact={cmd_exact:?}"),
        )?;

        let (mut vc_gap, mut res_gap) = make_pool(20.0, 8.0, 7.0, 0);
        vc_gap.seed_expert(1, 41, 10.0, 4);
        let cmd_gap_try = vc_gap.try_promote_eid_with_active(
            1,
            41,
            &mut res_gap,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        let cmd_gap_layer = vc_gap.plan_layer_promotions_with_active(
            1,
            &[(41, 1.0)],
            &mut res_gap,
            |_, _| Some((small, 1024, SkCode::S3K, SkCode::S4K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        let cmd_gap_rebal = vc_gap.plan_global_rebalance(
            &mut res_gap,
            |_, _| Some((small, 1024, SkCode::S3K, SkCode::S4K)),
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            cmd_gap_try.is_none() && cmd_gap_layer.is_empty() && cmd_gap_rebal.is_empty(),
            "cross-class penalty gap (between hyst and hyst*1.5) blocks spillover across try, layer, and global rebalance",
            || {
                format!(
                    "try={cmd_gap_try:?} layer={cmd_gap_layer:?} rebal={cmd_gap_rebal:?}"
                )
            },
        )?;

        let (mut vc_spill, mut res_spill) = make_pool(20.0, 6.0, 0.5, 0);
        vc_spill.seed_expert(1, 42, 10.0, 4);
        let cmd_spill = vc_spill.try_promote_eid_with_active(
            1,
            42,
            &mut res_spill,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            cmd_spill.as_ref().is_some_and(|c| {
                c.vslot == 1
                    && c.evicted == Some((0, 11))
                    && caps[c.vslot] == mid
                    && caps[c.vslot] > small
            }),
            "cross-class spillover prefers smallest qualifying larger slot (mid over large) to limit VRAM waste",
            || format!("cmd_spill={cmd_spill:?}"),
        )?;

        let (mut vc_layer, mut res_layer) = make_pool(20.0, 6.0, 1.0, 0);
        vc_layer.seed_expert(1, 43, 10.0, 4);
        let cmds_layer = vc_layer.plan_layer_promotions_with_active(
            1,
            &[(43, 1.0)],
            &mut res_layer,
            |_, _| Some((small, 1024, SkCode::S3K, SkCode::S4K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            cmds_layer.len() == 1
                && cmds_layer[0].vslot == 1
                && cmds_layer[0].evicted == Some((0, 11))
                && caps[cmds_layer[0].vslot] > small,
            "plan_layer_promotions_with_active fast-filter admits cross-class spillover above hyst*1.5",
            || format!("cmds_layer={cmds_layer:?}"),
        )?;

        let (mut vc_rebal, mut res_rebal) = make_pool(20.0, 5.5, 1.0, 0);
        vc_rebal.seed_expert(1, 44, 10.0, 4);
        let cmds_rebal = vc_rebal.plan_global_rebalance(
            &mut res_rebal,
            |_, _| Some((small, 1024, SkCode::S3K, SkCode::S4K)),
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            cmds_rebal.len() == 1
                && cmds_rebal[0].vslot == 2
                && cmds_rebal[0].evicted == Some((0, 12))
                && caps[cmds_rebal[0].vslot] > small,
            "plan_global_rebalance spills into lowest-score qualifying larger slot above hyst*1.5",
            || format!("cmds_rebal={cmds_rebal:?}"),
        )?;

        let (mut vc_oversize, mut res_oversize) = make_pool(0.01, 0.01, 2000.0, 0);
        vc_oversize.seed_expert(1, 45, 1000.0, 8);
        let cmd_over_try = vc_oversize.try_promote_eid_with_active(
            1,
            45,
            &mut res_oversize,
            large,
            1024,
            SkCode::S6K,
            SkCode::S8K,
            None,
        );
        let cmd_over_layer = vc_oversize.plan_layer_promotions_with_active(
            1,
            &[(45, 1.0)],
            &mut res_oversize,
            |_, _| Some((large, 1024, SkCode::S6K, SkCode::S8K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        let cmd_over_rebal = vc_oversize.plan_global_rebalance(
            &mut res_oversize,
            |_, _| Some((large, 1024, SkCode::S6K, SkCode::S8K)),
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            cmd_over_try.is_none() && cmd_over_layer.is_empty() && cmd_over_rebal.is_empty(),
            "large expert never spills downward into smaller slots (slot_bytes >= expert_bytes invariant)",
            || {
                format!(
                    "try={cmd_over_try:?} layer={cmd_over_layer:?} rebal={cmd_over_rebal:?}"
                )
            },
        )?;

        let (mut vc_steady_no, mut res_steady_no) = make_pool(20.0, 6.0, 6.0, VCACHE_WARMUP_STEPS);
        vc_steady_no.seed_expert(1, 46, 10.0, 4);
        let cmd_steady_no = vc_steady_no.try_promote_eid_with_active(
            1,
            46,
            &mut res_steady_no,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        let (mut vc_steady_yes, mut res_steady_yes) = make_pool(20.0, 5.0, 6.0, VCACHE_WARMUP_STEPS);
        vc_steady_yes.seed_expert(1, 47, 10.0, 4);
        let cmd_steady_yes = vc_steady_yes.try_promote_eid_with_active(
            1,
            47,
            &mut res_steady_yes,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            cmd_steady_no.is_none()
                && cmd_steady_yes
                    .as_ref()
                    .is_some_and(|c| c.vslot == 1 && caps[c.vslot] > small),
            "steady-state cross-class penalty uses VCACHE_HYST_STEADY * 1.5 (1.875)",
            || format!("no={cmd_steady_no:?} yes={cmd_steady_yes:?}"),
        )?;

        let (mut vc_same, mut res_same) = make_pool(20.0, 0.1, 6.0, VCACHE_WARMUP_STEPS);
        vc_same.seed_expert(0, 48, 10.0, 4);
        let mut active_mask = [0u64; 8];
        hy4_active_mask_set(&mut active_mask, 11);
        let cmd_same_blocked = vc_same.try_promote_eid_with_active(
            0,
            48,
            &mut res_same,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            Some(&active_mask),
        );
        vc_same.seed_expert(0, 12, 5.5, 4);
        let cmd_same_ok = vc_same.try_promote_eid_with_active(
            0,
            48,
            &mut res_same,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            Some(&active_mask),
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            cmd_same_blocked.is_none()
                && cmd_same_ok.as_ref().is_some_and(|c| {
                    c.vslot == 2 && c.evicted == Some((0, 12)) && caps[c.vslot] > small
                }),
            "same-layer cross-class spillover respects active_mask and same_hyst * 1.5 (1.725)",
            || format!("blocked={cmd_same_blocked:?} ok={cmd_same_ok:?}"),
        )?;
        checks += 4;
    }

    let classes = if (seed & 1) == 0 {
        SQ96_CLASSES
    } else {
        SQ128_CLASSES
    };
    let n_layers = 4usize;
    let mut slot_offsets = Vec::with_capacity(12);
    let mut slot_caps = Vec::with_capacity(12);
    let mut cursor = 8192usize;
    let layout: [usize; 12] = [0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2];
    for &cls in &layout {
        slot_offsets.push(cursor);
        slot_caps.push(classes[cls]);
        cursor += classes[cls];
    }

    let mut exp_bytes = vec![classes[0]; n_layers * HY4_E];
    let mut exp_codes = vec![(SkCode::S3K, SkCode::S4K); n_layers * HY4_E];
    for ml in 0..n_layers {
        for eid in 0..HY4_E {
            let cls = if eid < 64 {
                0
            } else if eid < 256 {
                1
            } else {
                2
            };
            exp_bytes[ml * HY4_E + eid] = classes[cls];
            exp_codes[ml * HY4_E + eid] = match cls {
                0 => (SkCode::S3K, SkCode::S4K),
                1 => (SkCode::S4K, SkCode::S5K),
                _ => (SkCode::S6K, SkCode::S8K),
            };
        }
    }

    let mut vc = AdaptiveVcache::new_with_slots(n_layers, slot_offsets.clone(), slot_caps.clone(), 8192);
    let mut resident = vec![None; n_layers * HY4_E];
    let mut inflight: Vec<VcachePromoteCmd> = Vec::new();
    let meta_of = |ml: usize, eid: usize| -> Option<(usize, usize, SkCode, SkCode)> {
        let idx = ml * HY4_E + eid;
        let (gu, dn) = exp_codes[idx];
        Some((exp_bytes[idx], 1024 + (eid & 3) * 64, gu, dn))
    };

    for s in 0..12usize {
        let (ml, eid, sc) = if s < 2 {
            (0usize, s, 35.0f32)
        } else if s < 7 {
            (0usize, 64 + s, 1.0f32)
        } else {
            (0usize, 256 + s, 1.0f32)
        };
        vc.slots[s] = VcacheSlotState::Ready { ml, eid };
        resident[ml * HY4_E + eid] = Some(GpuExpertEntry {
            dev_offset: slot_offsets[s],
            dn_off: 1024,
            gu_code: exp_codes[ml * HY4_E + eid].0,
            dn_code: exp_codes[ml * HY4_E + eid].1,
            vcache_slot: s as i32,
        });
        vc.seed_expert(ml, eid, sc, 6);
    }

    let mut spillover_promotes = 0u64;
    let mut large_reclaims = 0u64;

    for i in 0..4usize {
        let eid = 10 + i;
        vc.seed_expert(1, eid, 24.0 - (i as f32) * 1.5, 4);
    }
    let spill_cmds = vc.plan_layer_promotions_with_active(
        1,
        &[(10, 1.0), (11, 1.0), (12, 1.0), (13, 1.0)],
        &mut resident,
        meta_of,
        VPROM_MAX_PER_LAYER,
        None,
    );
    for cmd in spill_cmds {
        let bsz = exp_bytes[cmd.ml * HY4_E + cmd.eid];
        if slot_caps[cmd.vslot] > bsz {
            spillover_promotes += 1;
        }
        trace_hash = trace_hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((cmd.vslot as u64) << 16)
            ^ (cmd.eid as u64);
        vc.complete_promotion(&cmd, &mut resident);
    }
    audit_hy4_vcache_state(
        scenario,
        seed,
        20,
        &vc,
        &resident,
        &slot_offsets,
        &slot_caps,
        &exp_bytes,
        500.0,
    )?;

    let chaos_ticks = ticks.clamp(64, 140);
    let reclaim_tick = chaos_ticks / 2;
    for t in 0..chaos_ticks {
        vc.advance_step();
        if t == 16 && vc.step_count < VCACHE_WARMUP_STEPS {
            for _ in 0..(VCACHE_WARMUP_STEPS - vc.step_count) {
                vc.advance_step();
            }
        }

        if !inflight.is_empty() && (t % 2 == 0 || inflight.len() >= 4) {
            let pick = rng.next_usize(inflight.len());
            let cmd = inflight.swap_remove(pick);
            vc.complete_promotion(&cmd, &mut resident);
            trace_hash = trace_hash
                .wrapping_mul(0x517C_C1B7_2722_0A95)
                ^ ((cmd.vslot as u64) << 8)
                ^ (cmd.eid as u64);
        }

        let ml = rng.next_usize(n_layers);
        let mut active_mask = [0u64; 8];
        let mut layer_misses: Vec<(usize, f32)> = Vec::new();
        let n_routed = 8usize;
        for r in 0..n_routed {
            let eid = if t < reclaim_tick {
                if r < 5 {
                    rng.range_usize(0, 23)
                } else if r < 7 {
                    rng.range_usize(64, 87)
                } else {
                    rng.range_usize(256, 279)
                }
            } else if r < 6 {
                rng.range_usize(256, 271)
            } else {
                rng.range_usize(0, 15)
            };
            hy4_active_mask_set(&mut active_mask, eid);
            let idx = ml * HY4_E + eid;
            let res_slot = resident[idx].map(|e| e.vcache_slot as usize);
            if t % 7 == 0 {
                vc.record_prefill_chunk_access(ml, eid, 6, res_slot);
            } else {
                vc.touch_decode_hit(ml, eid, 0.5 + rng.next_f32() * 0.5, res_slot);
            }
            if res_slot.is_none() {
                layer_misses.push((eid, 1.0));
            }
        }

        if t == reclaim_tick {
            for cmd in inflight.drain(..) {
                vc.complete_promotion(&cmd, &mut resident);
            }
            let empty_mask = [0u64; 8];
            for k in 0..8usize {
                let lg_eid = 260 + k;
                if resident[2 * HY4_E + lg_eid].is_none() && !vc.promoting_mask[2 * HY4_E + lg_eid] {
                    vc.seed_expert(2, lg_eid, 200.0, 8);
                    if let Some(cmd) = vc.try_promote_eid_with_active(
                        2,
                        lg_eid,
                        &mut resident,
                        classes[2],
                        1024,
                        SkCode::S6K,
                        SkCode::S8K,
                        Some(&empty_mask),
                    ) {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            100 + t,
                            slot_caps[cmd.vslot] >= classes[2],
                            "large expert reclamation strictly lands in large-class slot",
                            || format!("vslot={} cap={} need={}", cmd.vslot, slot_caps[cmd.vslot], classes[2]),
                        )?;
                        large_reclaims += 1;
                        inflight.push(cmd);
                        if large_reclaims >= 2 {
                            break;
                        }
                    }
                }
            }
        }

        let new_cmds = if t % 5 == 0 {
            vc.plan_global_rebalance(&mut resident, meta_of, 2)
        } else if t % 7 == 0 {
            let mut out = Vec::new();
            if let Some(&(eid, _)) = layer_misses.first() {
                let (bsz, dn_off, gu, dn) = meta_of(ml, eid).unwrap();
                if let Some(cmd) = vc.try_promote_prefill_eid_with_active(
                    ml,
                    eid,
                    &mut resident,
                    bsz,
                    dn_off,
                    gu,
                    dn,
                    Some(&active_mask),
                ) {
                    out.push(cmd);
                }
            }
            out
        } else {
            vc.plan_layer_promotions_with_active(
                ml,
                &layer_misses,
                &mut resident,
                meta_of,
                VPROM_MAX_PER_LAYER,
                Some(&active_mask),
            )
        };

        for cmd in new_cmds {
            let bsz = exp_bytes[cmd.ml * HY4_E + cmd.eid];
            check_invariant(
                SUITE,
                scenario,
                seed,
                100 + t,
                slot_caps[cmd.vslot] >= bsz && cmd.dev_offset == slot_offsets[cmd.vslot],
                "every promotion command preserves slot_bytes >= expert_bytes and exact dev_offset",
                || format!("vslot={} cap={} bsz={}", cmd.vslot, slot_caps[cmd.vslot], bsz),
            )?;
            if t % 5 != 0 {
                if let Some((eml, eeid)) = cmd.evicted {
                    if eml == ml {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            100 + t,
                            !hy4_active_mask_has(&active_mask, eeid),
                            "active same-layer expert is never evicted during cross-class spillover",
                            || format!("t={t} ml={ml} evicted_active={eeid}"),
                        )?;
                    }
                }
            }
            if slot_caps[cmd.vslot] > bsz {
                spillover_promotes += 1;
            }
            if bsz == classes[2] {
                large_reclaims += 1;
            }
            trace_hash = trace_hash
                .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ ((cmd.vslot as u64) << 20)
                ^ ((cmd.ml as u64) << 12)
                ^ (cmd.eid as u64);
            inflight.push(cmd);
        }

        audit_hy4_vcache_state(
            scenario,
            seed,
            100 + t,
            &vc,
            &resident,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            500.0,
        )?;
    }

    for cmd in inflight.drain(..) {
        vc.complete_promotion(&cmd, &mut resident);
    }
    audit_hy4_vcache_state(
        scenario,
        seed,
        999,
        &vc,
        &resident,
        &slot_offsets,
        &slot_caps,
        &exp_bytes,
        500.0,
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        1000,
        spillover_promotes >= 3 && large_reclaims >= 1 && vc.step_count >= VCACHE_WARMUP_STEPS,
        "guaranteed cross-class spillover, large-slot reclamation, and warmup-to-steady transition occurred",
        || {
            format!(
                "spillover={spillover_promotes} large_reclaims={large_reclaims} steps={}",
                vc.step_count
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ spillover_promotes
        ^ (large_reclaims << 16)
        ^ vc.promotes_total;
    checks += 4;

    Ok((checks, trace_hash))
}

pub(super) fn run_hy4_w5_c7_knapsack_floor_and_layer_norm_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w5_c7_knapsack_floor_and_layer_norm_dst";
    let mut rng = SimRng::new(seed ^ 0x4745_00C7);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x4859_3457_3543_3701;

    const MOE_LAYERS: usize = 32;
    const CANDS_PER_LAYER: usize = 32;
    const BODY_CLASSES: [usize; 4] = [
        2_964 * 1024,
        3_870 * 1024,
        4_776 * 1024,
        5_928 * 1024,
    ];

    let mut candidates: Vec<(usize, usize, usize, u64)> =
        Vec::with_capacity(MOE_LAYERS * CANDS_PER_LAYER);
    let mut counts = vec![0u64; MOE_LAYERS * HY4_E];
    for ml in 0..MOE_LAYERS {
        let layer_scale: u64 = if ml < 16 { 10 } else { 1 };
        for eid in 0..CANDS_PER_LAYER {
            let cls = (ml + eid) % BODY_CLASSES.len();
            let body_bytes = BODY_CLASSES[cls];
            let base_c: u64 = match cls {
                3 => 900 + rng.range_usize(0, 350) as u64,
                2 => 800 + rng.range_usize(0, 300) as u64,
                1 => 620 + rng.range_usize(0, 220) as u64,
                _ => 560 + rng.range_usize(0, 180) as u64,
            };
            let c = if ml == 0 && (eid == 0 || eid == 1) {
                12_000
            } else {
                base_c * layer_scale
            };
            counts[ml * HY4_E + eid] = c;
            candidates.push((ml, eid, body_bytes, c));
        }
    }

    let mut ranked_c7: Vec<(u64, usize, usize, usize)> = candidates
        .iter()
        .map(|&(ml, eid, body_bytes, c)| (c, body_bytes, ml, eid))
        .collect();
    ranked_c7.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    for w in ranked_c7.windows(2) {
        let a = w[0];
        let b = w[1];
        let ord_ok = a.0 > b.0
            || (a.0 == b.0 && a.1 < b.1)
            || (a.0 == b.0 && a.1 == b.1 && (a.2, a.3) < (b.2, b.3));
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            ord_ok,
            "Wave-5 C7 raw count ranking enforces strict (count desc, body_bytes asc, ml asc, eid asc)",
            || format!("a={a:?} b={b:?}"),
        )?;
    }
    let tie_pos_0 = ranked_c7
        .iter()
        .position(|&(_, _, ml, eid)| ml == 0 && eid == 0)
        .unwrap();
    let tie_pos_1 = ranked_c7
        .iter()
        .position(|&(_, _, ml, eid)| ml == 0 && eid == 1)
        .unwrap();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        tie_pos_0 < tie_pos_1,
        "equal-count tie breaks toward smaller body_bytes first (2964 KiB before 3870 KiB)",
        || format!("pos0={tie_pos_0} pos1={tie_pos_1}"),
    )?;

    let mut ranked_density: Vec<(f64, u64, usize, usize, usize)> = candidates
        .iter()
        .map(|&(ml, eid, body_bytes, c)| {
            let dens = (c as f64) / (body_bytes.max(1) as f64);
            (dens, c, body_bytes, ml, eid)
        })
        .collect();
    ranked_density.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
    });

    let total_budget = 1400usize * 1024 * 1024;
    let vcache_frac = 0.74f32;
    let static_budget = ((total_budget as f64) * (1.0 - vcache_frac as f64)) as usize;

    let mut used_c7 = 0usize;
    let mut saved_ddr4_c7 = 0u128;
    let mut large_selected_c7 = 0usize;
    let mut is_static = vec![false; MOE_LAYERS * HY4_E];
    let mut static_spans: Vec<(usize, usize)> = Vec::new();
    for &(c, body_bytes, ml, eid) in &ranked_c7 {
        let aligned = (used_c7 + 255) & !255;
        if aligned + body_bytes <= static_budget {
            is_static[ml * HY4_E + eid] = true;
            static_spans.push((aligned, aligned + body_bytes));
            used_c7 = aligned + body_bytes;
            saved_ddr4_c7 += (c as u128) * (body_bytes as u128);
            if body_bytes >= 4_776 * 1024 {
                large_selected_c7 += 1;
            }
        }
    }

    let mut used_dens = 0usize;
    let mut saved_ddr4_dens = 0u128;
    for &(_, c, body_bytes, _, _) in &ranked_density {
        let aligned = (used_dens + 255) & !255;
        if aligned + body_bytes <= static_budget {
            used_dens = aligned + body_bytes;
            saved_ddr4_dens += (c as u128) * (body_bytes as u128);
        }
    }

    let mut prev_end = 0usize;
    let mut spans_ok = used_c7 <= static_budget;
    for &(st, en) in &static_spans {
        if !st.is_multiple_of(256) || st < prev_end || en <= st || en > static_budget {
            spans_ok = false;
        }
        prev_end = en;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        spans_ok
            && saved_ddr4_c7 > saved_ddr4_dens
            && large_selected_c7 >= 8,
        "DDR4-optimal raw count knapsack saves strictly more DDR4 bytes than 1/body_bytes density and avoids penalizing 4776/5928 KiB experts",
        || {
            format!(
                "spans_ok={spans_ok} saved_c7={saved_ddr4_c7} saved_dens={saved_ddr4_dens} large_c7={large_selected_c7}"
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (saved_ddr4_c7 as u64)
        ^ ((large_selected_c7 as u64) << 12);
    checks += 3;

    let vcache_base = align4k(used_c7);
    let vcache_budget = total_budget - vcache_base;
    let mut class_weights_bw: BTreeMap<usize, f64> = BTreeMap::new();
    let mut class_weights_cnt: BTreeMap<usize, f64> = BTreeMap::new();
    let mut total_w_bw = 0.0f64;
    let mut total_w_cnt = 0.0f64;
    for &(c, body_bytes, ml, eid) in &ranked_c7 {
        let idx = ml * HY4_E + eid;
        if is_static[idx] {
            continue;
        }
        let cap = align4k(body_bytes);
        let w_bw = (c.max(1) as f64) * (cap as f64);
        let w_cnt = c.max(1) as f64;
        *class_weights_bw.entry(cap).or_insert(0.0) += w_bw;
        *class_weights_cnt.entry(cap).or_insert(0.0) += w_cnt;
        total_w_bw += w_bw;
        total_w_cnt += w_cnt;
    }

    let largest_cap = align4k(5_928 * 1024);
    let floor_large_bw = (((vcache_budget as f64)
        * 0.15
        * (class_weights_bw[&largest_cap] / total_w_bw)) as usize
        / largest_cap)
        .max(1);
    let floor_large_cnt = (((vcache_budget as f64)
        * 0.15
        * (class_weights_cnt[&largest_cap] / total_w_cnt)) as usize
        / largest_cap)
        .max(1);

    let mut is_vcache = vec![false; MOE_LAYERS * HY4_E];
    let mut vcache_plan: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut cursor = vcache_base;
    let mut per_class_taken: BTreeMap<usize, usize> = BTreeMap::new();
    for (&cap, &cw) in &class_weights_bw {
        let floor_bytes = ((vcache_budget as f64) * 0.15 * (cw / total_w_bw)) as usize;
        let floor_slots = (floor_bytes / cap).max(1);
        let mut taken = 0usize;
        for &(_, body_bytes, ml, eid) in &ranked_c7 {
            if taken >= floor_slots || cursor + cap > total_budget {
                break;
            }
            let idx = ml * HY4_E + eid;
            if is_static[idx] || is_vcache[idx] || align4k(body_bytes) != cap {
                continue;
            }
            vcache_plan.push((ml, eid, cursor, cap));
            is_vcache[idx] = true;
            cursor += cap;
            taken += 1;
        }
        per_class_taken.insert(cap, taken);
    }
    for &(_, body_bytes, ml, eid) in &ranked_c7 {
        let idx = ml * HY4_E + eid;
        if is_static[idx] || is_vcache[idx] {
            continue;
        }
        let cap = align4k(body_bytes);
        if cursor + cap <= total_budget {
            vcache_plan.push((ml, eid, cursor, cap));
            is_vcache[idx] = true;
            cursor += cap;
        }
    }

    let mut prev_vc_end = vcache_base;
    let mut vc_layout_ok = cursor <= total_budget && !vcache_plan.is_empty();
    let mut seen_vc = BTreeSet::new();
    for &(ml, eid, off, cap) in &vcache_plan {
        let idx = ml * HY4_E + eid;
        if !off.is_multiple_of(4096)
            || !cap.is_multiple_of(4096)
            || off != prev_vc_end
            || off + cap > total_budget
            || is_static[idx]
            || !seen_vc.insert((ml, eid))
        {
            vc_layout_ok = false;
        }
        prev_vc_end = off + cap;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        vc_layout_ok
            && floor_large_bw > floor_large_cnt
            && class_weights_bw
                .keys()
                .all(|cap| per_class_taken.get(cap).copied().unwrap_or(0) >= 1),
        "byte-weighted c*cap size-class floor grants strictly more 5928 KiB slots than count-only floor with 4K-aligned disjoint layout",
        || {
            format!(
                "layout={vc_layout_ok} large_bw={floor_large_bw} large_cnt={floor_large_cnt} taken={per_class_taken:?}"
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ ((floor_large_bw as u64) << 16)
        ^ (vcache_plan.len() as u64);
    checks += 2;

    const SLOTS_PER_LAYER: usize = 4;
    const N_SLOTS: usize = MOE_LAYERS * SLOTS_PER_LAYER;
    let slot_cap = align4k(2_964 * 1024);
    let slot_offsets: Vec<usize> = (0..N_SLOTS).map(|s| s * slot_cap).collect();
    let slot_caps = vec![slot_cap; N_SLOTS];
    let exp_bytes = vec![slot_cap; MOE_LAYERS * HY4_E];

    let mut layer_max = [1.0f32; MOE_LAYERS];
    for (ml, lm) in layer_max.iter_mut().enumerate() {
        let start = ml * HY4_E;
        let end = start + HY4_E;
        *lm = counts[start..end].iter().copied().max().unwrap_or(1).max(1) as f32;
    }
    let global_max = counts.iter().copied().max().unwrap_or(1).max(1) as f32;

    let mut vc_c7 = AdaptiveVcache::new_with_slots(
        MOE_LAYERS,
        slot_offsets.clone(),
        slot_caps.clone(),
        0,
    );
    vc_c7.decay = 0.985;
    let mut vc_old = AdaptiveVcache::new_with_slots(
        MOE_LAYERS,
        slot_offsets.clone(),
        slot_caps.clone(),
        0,
    );
    vc_old.decay = 0.985;

    let mut res_c7: Vec<Option<GpuExpertEntry>> = vec![None; MOE_LAYERS * HY4_E];
    let mut res_old: Vec<Option<GpuExpertEntry>> = vec![None; MOE_LAYERS * HY4_E];

    for ml in 0..MOE_LAYERS {
        let mut layer_eids: Vec<(u64, usize)> = (0..CANDS_PER_LAYER)
            .map(|e| (counts[ml * HY4_E + e], e))
            .collect();
        layer_eids.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (k, &(cnt, eid)) in layer_eids.iter().take(SLOTS_PER_LAYER).enumerate() {
            let slot = ml * SLOTS_PER_LAYER + k;
            let entry = GpuExpertEntry {
                dev_offset: slot_offsets[slot],
                dn_off: 1024,
                gu_code: SkCode::S4K,
                dn_code: SkCode::S5K,
                vcache_slot: slot as i32,
            };
            res_c7[ml * HY4_E + eid] = Some(entry);
            res_old[ml * HY4_E + eid] = Some(entry);
            vc_c7.slots[slot] = VcacheSlotState::Ready { ml, eid };
            vc_old.slots[slot] = VcacheSlotState::Ready { ml, eid };

            let norm_layer = (cnt as f32) / layer_max[ml];
            let norm_global = (cnt as f32) / global_max;
            vc_c7.seed_expert(ml, eid, 0.35 + 0.65 * norm_layer, 1);
            vc_old.seed_expert(ml, eid, 1.0 + 3.0 * norm_global, 2);
        }
    }

    let mut early_sum_c7 = 0.0f64;
    let mut late_sum_c7 = 0.0f64;
    let mut late_max_old = 0.0f32;
    let mut early_max_old = 0.0f32;
    for ml in 0..MOE_LAYERS {
        let mut layer_top_c7 = 0.0f32;
        for k in 0..SLOTS_PER_LAYER {
            let slot = ml * SLOTS_PER_LAYER + k;
            if let VcacheSlotState::Ready { eid, .. } = vc_c7.slots[slot] {
                let sc_c7 = vc_c7.score(ml, eid);
                let sc_old = vc_old.score(ml, eid);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    10 + ml as u64,
                    (0.35 - 1e-5..=1.0 + 1e-5).contains(&sc_c7),
                    "per-layer normalized C7 vcache seed stays in [0.35, 1.0]",
                    || format!("ml={ml} eid={eid} sc={sc_c7}"),
                )?;
                layer_top_c7 = layer_top_c7.max(sc_c7);
                if ml < 16 {
                    early_sum_c7 += sc_c7 as f64;
                    early_max_old = early_max_old.max(sc_old);
                } else {
                    late_sum_c7 += sc_c7 as f64;
                    late_max_old = late_max_old.max(sc_old);
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ml as u64,
            (layer_top_c7 - 1.0).abs() < 1e-5,
            "every layer L0..L31 normalizes its peak resident seed to exact 1.0",
            || format!("ml={ml} top_c7={layer_top_c7}"),
        )?;
    }
    let mut vc_probe = AdaptiveVcache::new_with_slots(2, vec![0], vec![slot_cap], 0);
    let mut res_probe: Vec<Option<GpuExpertEntry>> = vec![None; 2 * HY4_E];
    vc_probe.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 0 };
    res_probe[0] = Some(GpuExpertEntry {
        dev_offset: 0,
        dn_off: 1024,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S5K,
        vcache_slot: 0,
    });
    vc_probe.seed_expert(0, 0, 0.35, 1);
    vc_probe.seed_expert(1, 5, 10.0, 1);
    let blocked_init1 = vc_probe.try_promote_eid(
        1,
        5,
        &mut res_probe,
        slot_cap,
        1024,
        SkCode::S4K,
        SkCode::S5K,
    );
    vc_probe.record_access(1, 5, 0.5);
    let admitted_after_hit = vc_probe.try_promote_eid(
        1,
        5,
        &mut res_probe,
        slot_cap,
        1024,
        SkCode::S4K,
        SkCode::S5K,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        49,
        blocked_init1.is_none() && admitted_after_hit.is_some(),
        "seed_expert with init_hits==1 gates admission below VCACHE_ADMIT_MIN_HITS=2 until one live hit arrives",
        || format!("init1_none={} after_hit_some={}", blocked_init1.is_none(), admitted_after_hit.is_some()),
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        ((early_sum_c7 - late_sum_c7).abs() / early_sum_c7.max(1.0)) < 0.15
            && early_max_old >= 3.9
            && late_max_old < 1.5,
        "per-layer C7 seeding equalizes L0..15 vs L16..31 while legacy global-max crushes L16..31",
        || {
            format!(
                "early_c7={early_sum_c7:.2} late_c7={late_sum_c7:.2} old_max=({early_max_old:.2},{late_max_old:.2})"
            )
        },
    )?;
    checks += 2;

    let meta_of = |_ml: usize, _eid: usize| Some((slot_cap, 1024usize, SkCode::S4K, SkCode::S5K));
    let sim_ticks = ticks.clamp(24, 48);
    let mut c7_promotes = 0u64;
    let mut early_late_res_c7 = 0usize;
    let mut early_late_res_old = 0usize;
    let mut early_starved_c7 = 0usize;
    for t in 0..sim_ticks {
        vc_c7.advance_step();
        vc_old.advance_step();
        let cold_shift_phase = t < 6;
        for ml in 0..MOE_LAYERS {
            let mut active = [0u64; 8];
            let mut misses_c7: Vec<(usize, f32)> = Vec::new();
            let mut misses_old: Vec<(usize, f32)> = Vec::new();
            let hot_new = 40 + ((ml + (t as usize / 8)) % 6);
            for r in 0..4usize {
                let eid = if cold_shift_phase {
                    40 + (r % 2)
                } else if r == 0 {
                    hot_new
                } else if r == 1 {
                    (ml + r + (t as usize)) % 8
                } else {
                    40 + rng.next_usize(12)
                };
                hy4_active_mask_set(&mut active, eid);
                let idx = ml * HY4_E + eid;
                let s_c7 = res_c7[idx].map(|e| e.vcache_slot as usize);
                let s_old = res_old[idx].map(|e| e.vcache_slot as usize);
                let rw = 0.35 + 0.15 * (r as f32);
                vc_c7.touch_decode_hit(ml, eid, rw, s_c7);
                vc_old.touch_decode_hit(ml, eid, rw, s_old);
                if s_c7.is_none() {
                    misses_c7.push((eid, rw));
                }
                if s_old.is_none() {
                    misses_old.push((eid, rw));
                }
            }
            if ml < 16 || (!cold_shift_phase && t % 2 == 0) {
                let cmds_c7 = vc_c7.plan_layer_promotions_with_active(
                    ml,
                    &misses_c7,
                    &mut res_c7,
                    meta_of,
                    2,
                    Some(&active),
                );
                for cmd in &cmds_c7 {
                    vc_c7.complete_promotion(cmd, &mut res_c7);
                    c7_promotes += 1;
                    trace_hash = trace_hash
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                        ^ ((cmd.ml as u64) << 12)
                        ^ (cmd.eid as u64);
                }
                let cmds_old = vc_old.plan_layer_promotions_with_active(
                    ml,
                    &misses_old,
                    &mut res_old,
                    meta_of,
                    2,
                    Some(&active),
                );
                for cmd in &cmds_old {
                    vc_old.complete_promotion(cmd, &mut res_old);
                }
            }
        }
        if t == 3 {
            let mut pl_c7 = [0usize; MOE_LAYERS];
            let mut pl_old = [0usize; MOE_LAYERS];
            for st in &vc_c7.slots {
                if let VcacheSlotState::Ready { ml, .. } = *st {
                    pl_c7[ml] += 1;
                }
            }
            for st in &vc_old.slots {
                if let VcacheSlotState::Ready { ml, .. } = *st {
                    pl_old[ml] += 1;
                }
            }
            early_late_res_c7 = pl_c7[16..32].iter().sum();
            early_late_res_old = pl_old[16..32].iter().sum();
            early_starved_c7 = pl_c7[16..32].iter().filter(|&&c| c == 0).count();
        }
        if t % 8 == 7 {
            let reb_c7 = vc_c7.plan_global_rebalance(&mut res_c7, meta_of, 4);
            for cmd in &reb_c7 {
                vc_c7.complete_promotion(cmd, &mut res_c7);
                c7_promotes += 1;
            }
            let reb_old = vc_old.plan_global_rebalance(&mut res_old, meta_of, 4);
            for cmd in &reb_old {
                vc_old.complete_promotion(cmd, &mut res_old);
            }
        }
        if t % 8 == 0 || t + 1 == sim_ticks {
            audit_hy4_vcache_state(
                scenario,
                seed,
                100 + t,
                &vc_c7,
                &res_c7,
                &slot_offsets,
                &slot_caps,
                &exp_bytes,
                250.0,
            )?;
        }
    }

    let mut per_layer_c7 = [0usize; MOE_LAYERS];
    for st in &vc_c7.slots {
        if let VcacheSlotState::Ready { ml, .. } = *st {
            per_layer_c7[ml] += 1;
        }
    }
    let late_res_c7: usize = per_layer_c7[16..32].iter().sum();
    let starved_late_c7 = per_layer_c7[16..32].iter().filter(|&&c| c == 0).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        200,
        early_starved_c7 == 0
            && early_late_res_c7 > early_late_res_old
            && starved_late_c7 == 0
            && late_res_c7 >= 36
            && c7_promotes >= 16,
        "per-layer normalized C7 seeding prevents cold-start and steady L16..31 starvation while adapting quickly to live decode misses",
        || {
            format!(
                "early_starved={early_starved_c7} early_late=({early_late_res_c7},{early_late_res_old}) steady_starved={starved_late_c7} steady_late={late_res_c7} promotes={c7_promotes}"
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ ((late_res_c7 as u64) << 16)
        ^ c7_promotes;
    checks += 2;

    Ok((checks, trace_hash))
}

pub(super) fn run_hy4_w8_vcache_policy_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w8_vcache_policy_global_seed_age_density_spec_dst";
    let mut rng = SimRng::new(seed ^ 0x4748_00C4);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x8A00_C401;

    const SMALL: usize = 3_121_152;
    const MID: usize = 4_005_888;
    const LARGE: usize = 6_070_272;

    {
        let mut vc = AdaptiveVcache::new_with_slots(
            3,
            vec![8192, 8192 + SMALL, 8192 + SMALL + MID],
            vec![SMALL, MID, LARGE],
            8192,
        );
        vc.enable_wave8_policy();
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            (vc.long_freq_weight() - VCACHE_LONG_FREQ_WEIGHT).abs() < 1e-6
                && vc.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
                && vc.byte_normalized_cross_class()
                && (VCACHE_LONG_DECAY - 0.996).abs() < 1e-6
                && VCACHE_HIT_HALVE_TOKENS == 64,
            "enable_wave8_policy configures long_freq_weight=0.25, min_evict_age=4, byte_normalized_cross_class=true",
            || {
                format!(
                    "lfw={} age={} bnorm={}",
                    vc.long_freq_weight(),
                    vc.min_evict_age(),
                    vc.byte_normalized_cross_class()
                )
            },
        )?;

        let mut res = vec![None; 3 * HY4_E];
        res[0 * HY4_E + 1] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: 0,
        });
        res[1 * HY4_E + 2] = Some(GpuExpertEntry {
            dev_offset: 8192 + SMALL,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 1,
        });
        vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
        vc.slots[1] = VcacheSlotState::Ready { ml: 1, eid: 2 };
        let mut counts = vec![0u64; 3 * HY4_E];
        counts[0 * HY4_E + 1] = 10_000;
        counts[1 * HY4_E + 2] = 1_000;
        vc.seed_profile_global(&counts, &res, 2);
        let eff_hot = vc.effective_score(0, 1);
        let eff_skew = vc.effective_score(1, 2);
        let long_hot = vc.long_score(0, 1);
        let long_skew = vc.long_score(1, 2);
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            eff_hot > eff_skew
                && long_hot > 3.9
                && long_skew < 0.5
                && (long_hot - 4.0).abs() < 1e-3
                && (long_skew - 0.4).abs() < 1e-3,
            "seed_profile_global preserves cross-layer rank under 10x skew and seeds persistent long_vscore prior",
            || format!("eff=({eff_hot},{eff_skew}) long=({long_hot},{long_skew})"),
        )?;

        let s0_before = vc.score(0, 1);
        let l0_before = vc.long_score(0, 1);
        vc.advance_step_tokens(4);
        let s0_after4 = vc.score(0, 1);
        let l0_after4 = vc.long_score(0, 1);
        let exp_s4 = (s0_before as f64) * VCACHE_DECAY.powi(4);
        let exp_l4 = (l0_before as f64) * VCACHE_LONG_DECAY.powi(4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            vc.token_count() == 4
                && ((s0_after4 as f64) - exp_s4).abs() < 1e-4
                && ((l0_after4 as f64) - exp_l4).abs() < 1e-4,
            "advance_step_tokens(4) applies decay.powi(4) to short and long scores and advances token_count",
            || format!("tok={} s={s0_after4}/{exp_s4} l={l0_after4}/{exp_l4}", vc.token_count()),
        )?;

        vc.advance_step_tokens(8);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            vc.token_count() == 12,
            "advance_step_tokens(8) advances token_count cleanly",
            || format!("tok={}", vc.token_count()),
        )?;

        let mut vc_tok = AdaptiveVcache::new(2, 1, SMALL, 8192);
        vc_tok.enable_wave8_policy();
        let mut res_tok = vec![None; 2 * HY4_E];
        vc_tok.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 5 };
        res_tok[5] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: 0,
        });
        vc_tok.seed_expert(0, 5, 0.05, 2);
        vc_tok.record_access(1, 9, 5.0);
        for _ in 0..8 {
            vc_tok.advance_step_tokens(8);
        }
        let blocked_after_halve = vc_tok.try_promote_eid_with_active(
            1,
            9,
            &mut res_tok,
            SMALL,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        vc_tok.record_access(1, 9, 5.0);
        vc_tok.record_access(1, 9, 5.0);
        let ok_after_rehit = vc_tok.try_promote_eid_with_active(
            1,
            9,
            &mut res_tok,
            SMALL,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            vc_tok.token_count() == VCACHE_HIT_HALVE_TOKENS
                && blocked_after_halve.is_none()
                && ok_after_rehit.is_some(),
            "token-counted access_hits halving fires at VCACHE_HIT_HALVE_TOKENS=64",
            || format!("tok={} blk={blocked_after_halve:?} ok={ok_after_rehit:?}", vc_tok.token_count()),
        )?;
        checks += 4;
    }

    {
        let mut vc = AdaptiveVcache::new_with_slots(2, vec![8192], vec![LARGE], 8192);
        vc.enable_wave8_policy();
        let mut res = vec![None; 2 * HY4_E];
        vc.seed_expert(0, 10, 5.0, 4);
        let cmd0 = vc
            .try_promote_eid_with_active(0, 10, &mut res, SMALL, 1024, SkCode::S4K, SkCode::S4K, None)
            .unwrap();
        vc.complete_promotion(&cmd0, &mut res);
        vc.set_slot_body_bytes(0, SMALL);

        vc.seed_expert(1, 20, 40.0, 6);
        let blocked_age0 = vc.try_promote_eid_with_active(
            1,
            20,
            &mut res,
            LARGE,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        for _ in 0..3 {
            vc.advance_step();
        }
        let blocked_age3 = vc.try_promote_eid_with_active(
            1,
            20,
            &mut res,
            LARGE,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        vc.advance_step();
        let reclaimed_age4 = vc.try_promote_eid_with_active(
            1,
            20,
            &mut res,
            LARGE,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            blocked_age0.is_none()
                && blocked_age3.is_none()
                && reclaimed_age4
                    .as_ref()
                    .is_some_and(|c| c.vslot == 0 && c.evicted == Some((0, 10))),
            "min_evict_age=4 protects freshly promoted decode slot until step_count-ready_step >= 4",
            || format!("age0={blocked_age0:?} age3={blocked_age3:?} age4={reclaimed_age4:?}"),
        )?;

        let mut vc_den = AdaptiveVcache::new_with_slots(2, vec![8192], vec![LARGE], 8192);
        vc_den.enable_wave8_policy();
        vc_den.set_min_evict_age(0);
        let mut res_den = vec![None; 2 * HY4_E];
        vc_den.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
        res_den[1] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: 0,
        });
        vc_den.set_slot_body_bytes(0, SMALL);
        vc_den.seed_expert(0, 1, 10.0, 4);
        vc_den.seed_expert(1, 2, 7.5, 4);
        let density_reclaim = vc_den.try_promote_eid_with_active(
            1,
            2,
            &mut res_den,
            LARGE,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            11,
            density_reclaim
                .as_ref()
                .is_some_and(|c| c.vslot == 0 && c.evicted == Some((0, 1))),
            "byte_normalized_cross_class allows 6 MiB expert (score 7.5) to reclaim large slot from 3 MiB spillover (score 10.0)",
            || format!("reclaim={density_reclaim:?}"),
        )?;

        let mut vc_sp = AdaptiveVcache::new(2, 2, SMALL, 8192);
        vc_sp.enable_wave8_policy();
        let tok0 = vc_sp.token_count();
        vc_sp.begin_spec_verify();
        vc_sp.record_spec_row_access(0, 0, 10, 1.0, None);
        vc_sp.record_spec_row_access(1, 0, 11, 1.0, None);
        vc_sp.record_spec_row_access(2, 0, 12, 1.0, None);
        vc_sp.record_spec_row_access(3, 0, 13, 1.0, None);
        let anchor_immediate = vc_sp.score(0, 10) > 0.5;
        let pending_hidden =
            vc_sp.score(0, 11) == 0.0 && vc_sp.score(0, 12) == 0.0 && vc_sp.score(0, 13) == 0.0;
        vc_sp.commit_spec_verify(1);
        let post_commit_ok = vc_sp.score(0, 11) > 0.5
            && vc_sp.score(0, 12) == 0.0
            && vc_sp.score(0, 13) == 0.0
            && vc_sp.long_score(0, 12) == 0.0
            && vc_sp.token_count() == tok0 + 2;
        vc_sp.begin_spec_verify();
        vc_sp.record_spec_row_access(1, 0, 14, 1.0, None);
        vc_sp.abort_spec_verify();
        let post_abort_ok = vc_sp.score(0, 14) == 0.0 && vc_sp.token_count() == tok0 + 2;
        check_invariant(
            SUITE,
            scenario,
            seed,
            12,
            anchor_immediate && pending_hidden && post_commit_ok && post_abort_ok,
            "begin/record/commit/abort_spec_verify isolates rejected draft rows from vcache scores and advances by 1+accepted",
            || {
                format!(
                    "imm={anchor_immediate} hid={pending_hidden} com={post_commit_ok} ab={post_abort_ok}"
                )
            },
        )?;
        checks += 3;
    }

    let n_layers = 4usize;
    let layout = [SMALL, SMALL, MID, MID, MID, LARGE, LARGE, LARGE];
    let mut slot_offsets = Vec::with_capacity(layout.len());
    let mut slot_caps = Vec::with_capacity(layout.len());
    let mut cursor = 8192usize;
    for &cap in &layout {
        slot_offsets.push(cursor);
        slot_caps.push(cap);
        cursor += cap;
    }
    let mut exp_bytes = vec![SMALL; n_layers * HY4_E];
    for ml in 0..n_layers {
        for eid in 0..HY4_E {
            exp_bytes[ml * HY4_E + eid] = if eid < 16 {
                SMALL
            } else if eid < 48 {
                MID
            } else {
                LARGE
            };
        }
    }
    let mut vc = AdaptiveVcache::new_with_slots(n_layers, slot_offsets.clone(), slot_caps.clone(), 8192);
    vc.enable_wave8_policy();
    let mut res = vec![None; n_layers * HY4_E];
    let mut inflight: Vec<VcachePromoteCmd> = Vec::new();
    let meta_of = |ml: usize, eid: usize| -> Option<(usize, usize, SkCode, SkCode)> {
        let bsz = exp_bytes[ml * HY4_E + eid];
        let c = if bsz == SMALL {
            SkCode::S4K
        } else if bsz == MID {
            SkCode::S5K
        } else {
            SkCode::S8K
        };
        Some((bsz, 1024, c, c))
    };

    let sim_ticks = ticks.clamp(32, 80);
    for t in 0..sim_ticks {
        if !inflight.is_empty() && (t % 2 == 0 || inflight.len() >= 3) {
            let pick = rng.next_usize(inflight.len());
            let cmd = inflight.swap_remove(pick);
            vc.complete_promotion(&cmd, &mut res);
            vc.set_slot_body_bytes(cmd.vslot, exp_bytes[cmd.ml * HY4_E + cmd.eid]);
        }
        let ml = rng.next_usize(n_layers);
        let mut misses = Vec::new();
        if t % 3 == 0 {
            vc.begin_spec_verify();
            for row in 0..4usize {
                let eid = rng.next_usize(80);
                let slot = res[ml * HY4_E + eid].map(|e: GpuExpertEntry| e.vcache_slot as usize);
                vc.record_spec_row_access(row, ml, eid, 0.7, slot);
                if row == 0 && slot.is_none() {
                    misses.push((eid, 0.7f32));
                }
            }
            let acc = rng.next_usize(4);
            vc.commit_spec_verify(acc);
        } else {
            let bt = if t % 5 == 0 { 4 } else { 8 };
            for _ in 0..6 {
                let eid = rng.next_usize(80);
                let slot = res[ml * HY4_E + eid].map(|e: GpuExpertEntry| e.vcache_slot as usize);
                vc.touch_decode_hit(ml, eid, 0.8, slot);
                if slot.is_none() {
                    misses.push((eid, 0.8f32));
                }
            }
            vc.advance_step_tokens(bt);
        }
        let cmds = vc.plan_layer_promotions_with_active(
            ml,
            &misses,
            &mut res,
            meta_of,
            VPROM_MAX_PER_LAYER,
            None,
        );
        for cmd in cmds {
            trace_hash = trace_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((cmd.vslot as u64) << 16)
                ^ ((cmd.ml as u64) << 8)
                ^ (cmd.eid as u64);
            inflight.push(cmd);
        }
        audit_hy4_vcache_state(
            scenario,
            seed,
            100 + t,
            &vc,
            &res,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            1000.0,
        )?;
    }
    for cmd in inflight.drain(..) {
        vc.complete_promotion(&cmd, &mut res);
    }
    audit_hy4_vcache_state(
        scenario,
        seed,
        999,
        &vc,
        &res,
        &slot_offsets,
        &slot_caps,
        &exp_bytes,
        1000.0,
    )?;
    trace_hash ^= vc.token_count() ^ (vc.promotes_total << 24);
    checks += 2;
    Ok((checks, trace_hash))
}

pub(super) fn run_hy4_w8_vram_budget_and_scratch_alias_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w8_vram_budget_and_scratch_alias_disjoint_lifetimes";
    let mut rng = SimRng::new(seed ^ 0x4748_72A1);
    let mut checks = 0u64;

    const MIB: usize = 1024 * 1024;
    let tracks: [(&str, usize, usize, usize); 4] = [
        ("hy4-sq96-off", 5_754 * MIB, 0, VRAM_RESERVE_OFF_BYTES),
        ("hy4-sq96-dfly2", 5_754 * MIB, 423 * MIB, VRAM_RESERVE_DFLY2_BYTES),
        ("hy4-sq128-off", 7_002 * MIB, 0, VRAM_RESERVE_OFF_BYTES),
        ("hy4-sq128-dfly2", 7_002 * MIB, 423 * MIB, VRAM_RESERVE_DFLY2_BYTES),
    ];
    for (ti, &(name, trunk, dfly, reserve)) in tracks.iter().enumerate() {
        let inp = Hy4VramBudgetInput {
            trunk_bytes: trunk,
            dsa_kv_bytes: 768 * MIB,
            swa_kv_bytes: 120 * MIB,
            scratch_bytes: 310 * MIB,
            dfly_bytes: dfly,
            pcie_scratch_bytes: 12 * MIB,
            cuda_runtime_reserve_bytes: reserve,
            requested_experts_mib: 16_000,
            peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
        };
        let plan = plan_hy4_vram_budget(&inp).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, ti as u64, "plan_hy4_vram_budget", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            plan.projected_peak_bytes <= VRAM_SAFE_PEAK_TARGET_BYTES
                && VRAM_DEFAULT_PEAK_CAP_BYTES == VRAM_SAFE_PEAK_TARGET_BYTES
                && VRAM_DEFAULT_SPLIT_W_F16
                && VRAM_RESERVE_OFF_BYTES == 436 * MIB
                && VRAM_RESERVE_DFLY2_BYTES == 496 * MIB
                && plan.projected_peak_bytes < VRAM_WATCHDOG_CAP_BYTES
                && plan.watchdog_headroom_bytes == VRAM_WATCHDOG_CAP_BYTES - plan.projected_peak_bytes
                && plan.watchdog_headroom_bytes >= 64 * MIB
                && plan.expert_budget_bytes > 10_000 * MIB,
            "plan_hy4_vram_budget caps all 4 Hy4 tracks <= 21,440 MiB safe target with >= 64 MiB watchdog headroom",
            || format!("track={name} plan={plan:?}"),
        )?;
        checks += 1;
    }

    let over_inp = Hy4VramBudgetInput {
        trunk_bytes: 21_200 * MIB,
        dsa_kv_bytes: 512 * MIB,
        swa_kv_bytes: 128 * MIB,
        scratch_bytes: 256 * MIB,
        dfly_bytes: 0,
        pcie_scratch_bytes: 16 * MIB,
        cuda_runtime_reserve_bytes: VRAM_RESERVE_OFF_BYTES,
        requested_experts_mib: 1024,
        peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        plan_hy4_vram_budget(&over_inp).is_err(),
        "plan_hy4_vram_budget rejects fixed VRAM exceeding safe cap",
        || "expected Err on over-budget input".to_string(),
    )?;
    checks += 1;

    for &split_w_f16 in &[false, true] {
        for &pcie_slot in &[4_890_624usize, 6_070_272usize] {
            let layout = Hy4ScratchAliasLayout::new(
                MAX_PREFILL_CHUNK,
                3072,
                64,
                9216,
                131_072,
                28_311_552,
                pcie_slot,
                split_w_f16,
            );
            let verify_res = layout.verify_disjoint_lifetimes();
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + (split_w_f16 as u64) * 2 + ((pcie_slot > 5_000_000) as u64),
                verify_res.is_ok()
                    && layout.pcie_aliased_in_qb
                    && layout.saved_bytes >= 50 * MIB
                    && layout.aliased_total_bytes + layout.saved_bytes == layout.unaliased_total_bytes,
                "Hy4ScratchAliasLayout (max_nh=64) aliases PCIe scratch in QB, verifies zero overlap across all 11 phases, and saves >= 50 MiB",
                || format!("split={split_w_f16} pcie={pcie_slot} qb_alias={} res={verify_res:?} saved={}", layout.pcie_aliased_in_qb, layout.saved_bytes),
            )?;
            checks += 1;
        }
    }

    for k in 0..8u64 {
        let split = (k & 1) == 1;
        let max_nh = if rng.chance(1, 2) { 32 } else { 64 };
        let pcie = rng.range_usize(2_000_000, 12_000_000);
        let w_elems = rng.range_usize(12_000_000, 36_000_000);
        let layout = Hy4ScratchAliasLayout::new(
            MAX_PREFILL_CHUNK,
            3072,
            max_nh,
            9216,
            131_072,
            w_elems,
            pcie,
            split,
        );
        let vr = layout.verify_disjoint_lifetimes();
        check_invariant(
            SUITE,
            scenario,
            seed,
            40 + k,
            vr.is_ok()
                && layout.aliased_total_bytes + layout.saved_bytes == layout.unaliased_total_bytes,
            "randomized Hy4ScratchAliasLayout preserves disjoint lifetimes and exact byte accounting",
            || format!("k={k} vr={vr:?}"),
        )?;
    }
    checks += 1;

    Ok(checks)
}

pub(super) fn run_hy4_w9a_vcache_policy_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w9a_vcache_batch_decay_budget_early_exit_dst";
    let mut rng = SimRng::new(seed ^ 0x4749_CACE);
    let mut checks = 0u64;
    let mut trace_hash = 0x5A5A_99A1_u64 ^ seed;

    let mut vc_w8 = AdaptiveVcache::new(2, 4, 4096, 4096);
    vc_w8.enable_wave8_policy();
    let mut vc_w9 = AdaptiveVcache::new(2, 4, 4096, 4096);
    vc_w9.enable_wave9_policy();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        (vc_w8.long_decay() - VCACHE_LONG_DECAY).abs() < 1e-12
            && (vc_w8.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
            && vc_w8.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
            && (vc_w9.long_decay() - VCACHE_LONG_DECAY).abs() < 1e-12
            && (vc_w9.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
            && vc_w9.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
            && vc_w9.step_swap_budget() == usize::MAX
            && vc_w9.byte_normalized_cross_class()
            && VCACHE_PREFILL_D2D_MIN_CNT == 8,
        "enable_wave9_policy configures non-starving Wave-9 defaults while enable_wave8_policy preserves legacy Wave-8 defaults",
        || {
            format!(
                "w8=({}, {}, {}) w9=({}, {}, {}, {})",
                vc_w8.long_decay(),
                vc_w8.hyst_steady(),
                vc_w8.min_evict_age(),
                vc_w9.long_decay(),
                vc_w9.hyst_steady(),
                vc_w9.min_evict_age(),
                vc_w9.step_swap_budget()
            )
        },
    )?;
    checks += 1;

    let mut vc_s = AdaptiveVcache::new(1, 4, 4096, 4096);
    let mut vc_t = AdaptiveVcache::new(1, 4, 4096, 4096);
    let mut vc_b = AdaptiveVcache::new(1, 4, 4096, 4096);
    vc_s.enable_wave9_policy();
    vc_t.enable_wave9_policy();
    vc_b.enable_wave9_policy();
    vc_s.seed_expert(0, 1, 10.0, 2);
    vc_t.seed_expert(0, 1, 10.0, 2);
    vc_b.seed_expert(0, 1, 10.0, 2);
    vc_s.seed_expert_long(0, 1, 10.0);
    vc_t.seed_expert_long(0, 1, 10.0);
    vc_b.seed_expert_long(0, 1, 10.0);
    let mut exp_b_short = 10.0f64;
    let mut exp_b_long = 10.0f64;
    let eff_exp8 = (8.0f64 / 8.0f64.sqrt()).clamp(1.0, 4.0);
    for _ in 0..30 {
        vc_s.advance_step_batch(8, 1);
        vc_t.advance_step_tokens(8);
        vc_b.advance_step_batch(8, 8);
        exp_b_short *= VCACHE_DECAY.powf(eff_exp8);
        exp_b_long *= VCACHE_LONG_DECAY.powi(8);
    }
    let single_bit_eq = vc_s.score(0, 1).to_bits() == vc_t.score(0, 1).to_bits()
        && vc_s.long_score(0, 1).to_bits() == vc_t.long_score(0, 1).to_bits();
    let batch_short_err = (vc_b.score(0, 1) as f64 - exp_b_short).abs();
    let batch_long_err = (vc_b.long_score(0, 1) as f64 - exp_b_long).abs();
    let admit_c8 = vc_b.admit_min_hits();
    let halve_u_b = vc_b.hit_halve_units();
    let halve_u_s = vc_s.hit_halve_units();
    let tok_cnt_b = vc_b.token_count();
    vc_b.set_batch_concurrency(1);
    let c1_fast_ok = (vc_b.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_b.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_b.step_swap_budget() == usize::MAX
        && vc_b.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    vc_b.set_batch_concurrency(2);
    let c2_nonstarving_ok = (vc_b.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_b.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_b.step_swap_budget() == usize::MAX
        && vc_b.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    let admit_c2 = vc_b.admit_min_hits();
    vc_b.set_batch_concurrency(4);
    let admit_c4 = vc_b.admit_min_hits();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        single_bit_eq
            && batch_short_err < 1e-4
            && batch_long_err < 1e-4
            && vc_b.score(0, 1) > vc_t.score(0, 1) * 1.5
            && c1_fast_ok
            && c2_nonstarving_ok
            && admit_c8 == VCACHE_ADMIT_MIN_HITS
            && admit_c4 == VCACHE_ADMIT_MIN_HITS
            && admit_c2 == VCACHE_ADMIT_MIN_HITS
            && halve_u_b == 30
            && halve_u_s == 240
            && tok_cnt_b == 240,
        "advance_step_batch matches f64 sqrt-softened decay oracle, keeps non-starving thresholds across c1/c4/c8, and scales hit_halve_units by distinct_seqs",
        || {
            format!(
                "eq={single_bit_eq} err=({batch_short_err:.3e},{batch_long_err:.3e}) sc_b={:.3} sc_t={:.3} c1={c1_fast_ok} c2={c2_nonstarving_ok} admit=({admit_c2},{admit_c4},{admit_c8}) hu=({halve_u_b},{halve_u_s}) tok={tok_cnt_b}",
                vc_b.score(0, 1),
                vc_t.score(0, 1)
            )
        },
    )?;
    checks += 1;

    let caps12: Vec<usize> = (1..=12usize).map(|k| k * 4096).collect();
    let mut offs12 = Vec::with_capacity(12);
    let mut off_cur12 = 4096usize;
    for &c in &caps12 {
        offs12.push(off_cur12);
        off_cur12 += c;
    }
    let mut vc12 = AdaptiveVcache::new_with_slots(2, offs12.clone(), caps12.clone(), 4096);
    vc12.enable_wave9_policy();
    let mut res12: Vec<Option<GpuExpertEntry>> = vec![None; 2 * HY4_E];
    for s in 0..12usize {
        vc12.slots[s] = VcacheSlotState::Ready { ml: 0, eid: s };
        res12[s] = Some(GpuExpertEntry {
            dev_offset: offs12[s],
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: s as i32,
        });
        vc12.seed_expert(0, s, 0.05, 2);
        vc12.set_slot_body_bytes(s, caps12[s]);
    }
    vc12.sync_free_slots();
    vc12.seed_expert(1, 9, 40.0, 4);
    let cmds12 = vc12.plan_layer_promotions(
        1,
        &[(9, 1.0)],
        &mut res12,
        |_, _| Some((11 * 4096, 1024, SkCode::S8K, SkCode::S8K)),
        1,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        15,
        cmds12.len() == 1 && cmds12[0].vslot == 10 && cmds12[0].dev_offset == offs12[10],
        "12-distinct-size-class vcache selects exact class slot without >8 class overflow",
        || format!("cmds={:?}", cmds12.iter().map(|c| (c.vslot, c.dev_offset)).collect::<Vec<_>>()),
    )?;
    checks += 1;

    let mut vc_reg = AdaptiveVcache::new(2, 1, 4096, 4096);
    vc_reg.enable_wave9_policy();
    vc_reg.set_step_regime(1, true);
    let pf_regime_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX
        && vc_reg.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    vc_reg.advance_step_prefill();
    let pf_after_adv_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX;
    vc_reg.set_step_regime(4, true);
    let pf4_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX
        && vc_reg.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    vc_reg.set_step_regime(4, false);
    let batch4_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX
        && vc_reg.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    vc_reg.set_step_regime(1, false);
    let dec_regime_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX
        && vc_reg.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    check_invariant(
        SUITE,
        scenario,
        seed,
        16,
        pf_regime_ok && pf_after_adv_ok && pf4_ok && batch4_ok && dec_regime_ok,
        "set_step_regime keeps non-starving adaptation across prefill, c1, and batched decode",
        || format!("pf={pf_regime_ok} adv={pf_after_adv_ok} pf4={pf4_ok} b4={batch4_ok} dec={dec_regime_ok}"),
    )?;
    checks += 1;

    let mut vc_hot = AdaptiveVcache::new(2, 1, 4096, 4096);
    vc_hot.enable_wave9_policy();
    vc_hot.set_step_regime(1, true);
    let mut res_hot: Vec<Option<GpuExpertEntry>> = vec![None; 2 * HY4_E];
    vc_hot.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
    res_hot[1] = Some(GpuExpertEntry {
        dev_offset: 4096,
        dn_off: 1024,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S4K,
        vcache_slot: 0,
    });
    vc_hot.sync_free_slots();
    vc_hot.seed_expert(0, 1, 20.0, 4);
    vc_hot.record_prefill_chunk_access(0, 1, 64, Some(0));
    vc_hot.seed_expert(1, 2, 12.0, 4);
    let evicted_hot = vc_hot.try_promote_prefill_eid_with_active(
        1,
        2,
        &mut res_hot,
        4096,
        1024,
        SkCode::S4K,
        SkCode::S4K,
        None,
    );
    let hot_prefill_only = vc_hot.slot_is_prefill_only(0);
    let mut vc_cold = AdaptiveVcache::new(2, 1, 4096, 4096);
    vc_cold.enable_wave9_policy();
    vc_cold.set_step_regime(1, true);
    let mut res_cold: Vec<Option<GpuExpertEntry>> = vec![None; 2 * HY4_E];
    vc_cold.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
    res_cold[1] = Some(GpuExpertEntry {
        dev_offset: 4096,
        dn_off: 1024,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S4K,
        vcache_slot: 0,
    });
    vc_cold.sync_free_slots();
    vc_cold.seed_expert(0, 1, 20.0, 4);
    vc_cold.record_prefill_chunk_access(0, 1, 4, Some(0));
    vc_cold.seed_expert(1, 2, 12.0, 4);
    let evicted_cold = vc_cold.try_promote_prefill_eid_with_active(
        1,
        2,
        &mut res_cold,
        4096,
        1024,
        SkCode::S4K,
        SkCode::S4K,
        None,
    );
    let cold_prefill_only = vc_cold.slot_is_prefill_only(0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        evicted_hot.is_some_and(|c| c.vslot == 0 && c.evicted == Some((0, 1)))
            && hot_prefill_only
            && evicted_cold.is_some_and(|c| c.vslot == 0 && c.evicted == Some((0, 1)))
            && cold_prefill_only,
        "decode slots under for_prefill=true uniformly evict at Wave-8 0.10x discount and convert to prefill-only tier",
        || {
            format!(
                "hot=({:?},{hot_prefill_only}) cold=({:?},{cold_prefill_only})",
                evicted_hot.map(|c| c.evicted),
                evicted_cold.map(|c| c.evicted)
            )
        },
    )?;
    checks += 1;

    let mut vc_bud = AdaptiveVcache::new(24, 24, 4096, 4096);
    vc_bud.enable_wave9_policy();
    vc_bud.set_step_swap_budget(VCACHE_STEP_SWAP_BUDGET);
    let mut res_bud: Vec<Option<GpuExpertEntry>> = vec![None; 24 * HY4_E];
    for s in 0..24usize {
        let idx = s * HY4_E;
        vc_bud.slots[s] = VcacheSlotState::Ready { ml: s, eid: 0 };
        res_bud[idx] = Some(GpuExpertEntry {
            dev_offset: 4096 + s * 4096,
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: s as i32,
        });
        vc_bud.seed_expert(s, 0, 0.1, 2);
    }
    vc_bud.sync_free_slots();
    let free_after_fill = vc_bud.n_free_slots();
    let unadmitted = vc_bud.plan_layer_promotions(
        0,
        &[(5, 1.0)],
        &mut res_bud,
        |_, _| Some((4096, 1024, SkCode::S4K, SkCode::S4K)),
        2,
    );
    let mut total_planned = 0usize;
    let mut post_cap_cmds = 0usize;
    for ml in 0..24usize {
        vc_bud.seed_expert(ml, 7, 50.0, 4);
        let cmds = vc_bud.plan_layer_promotions(
            ml,
            &[(7, 1.0)],
            &mut res_bud,
            |_, _| Some((4096, 1024, SkCode::S4K, SkCode::S4K)),
            1,
        );
        if total_planned >= VCACHE_STEP_SWAP_BUDGET {
            post_cap_cmds += cmds.len();
        }
        total_planned += cmds.len();
    }
    let used_at_cap = vc_bud.step_swaps_used();
    let rem_at_cap = vc_bud.remaining_step_swap_budget();
    vc_bud.reset_step_swap_budget();
    let rem_after_reset = vc_bud.remaining_step_swap_budget();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        free_after_fill == 0
            && unadmitted.is_empty()
            && total_planned == VCACHE_STEP_SWAP_BUDGET
            && used_at_cap == VCACHE_STEP_SWAP_BUDGET
            && rem_at_cap == 0
            && post_cap_cmds == 0
            && rem_after_reset == VCACHE_STEP_SWAP_BUDGET,
        "Wave-9 vcache enforces n_free_slots==0 early exit, global step_swap_budget=16 cap across layers, and clean budget reset",
        || {
            format!(
                "free={free_after_fill} unad={} tot={total_planned} used={used_at_cap} rem={rem_at_cap} post={post_cap_cmds} reset={rem_after_reset}",
                unadmitted.len()
            )
        },
    )?;
    checks += 1;

    let caps = vec![4096usize, 8192, 12288, 16384];
    let offs = vec![4096usize, 8192, 16384, 28672];
    let mut vc_rat = AdaptiveVcache::new_with_slots(1, offs, caps.clone(), 4096);
    let body_cases = [0usize, 3072, 12288, 20000];
    let mut ratio_ok = true;
    for (s, (&cap, &bb)) in caps.iter().zip(body_cases.iter()).enumerate() {
        vc_rat.set_slot_body_bytes(s, bb);
        let exp = (bb.clamp(1, cap) as f32) / (cap as f32);
        if vc_rat.slot_byte_ratio(s).to_bits() != exp.to_bits() {
            ratio_ok = false;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        ratio_ok && vc_rat.slot_byte_ratio(99) == 1.0,
        "precomputed slot_byte_ratio matches exact clamped body_bytes/cap bit-for-bit across edge sizes",
        || format!("ratio_ok={ratio_ok}"),
    )?;
    checks += 1;

    const SMALL: usize = 4096;
    const MID: usize = 8192;
    const LARGE: usize = 12288;
    let n_layers = 4usize;
    let slot_caps = vec![
        SMALL, SMALL, SMALL, SMALL, MID, MID, MID, MID, LARGE, LARGE, LARGE, LARGE,
    ];
    let mut slot_offsets = Vec::with_capacity(slot_caps.len());
    let mut cur = 8192usize;
    for &c in &slot_caps {
        slot_offsets.push(cur);
        cur += c;
    }
    let mut exp_bytes = vec![SMALL; n_layers * HY4_E];
    for ml in 0..n_layers {
        for eid in 0..HY4_E {
            exp_bytes[ml * HY4_E + eid] = if eid < 20 {
                SMALL
            } else if eid < 48 {
                MID
            } else {
                LARGE
            };
        }
    }
    let mut vc =
        AdaptiveVcache::new_with_slots(n_layers, slot_offsets.clone(), slot_caps.clone(), 8192);
    vc.enable_wave9_policy();
    vc.set_step_swap_budget(3);
    let mut res = vec![None; n_layers * HY4_E];
    let mut inflight: Vec<VcachePromoteCmd> = Vec::new();
    let meta_of = |ml: usize, eid: usize| -> Option<(usize, usize, SkCode, SkCode)> {
        let bsz = exp_bytes[ml * HY4_E + eid];
        let c = if bsz == SMALL {
            SkCode::S4K
        } else if bsz == MID {
            SkCode::S5K
        } else {
            SkCode::S8K
        };
        Some((bsz, 1024, c, c))
    };

    let sim_ticks = ticks.clamp(32, 80);
    for t in 0..sim_ticks {
        if !inflight.is_empty() && (t % 2 == 0 || inflight.len() >= 3) {
            let pick = rng.next_usize(inflight.len());
            let cmd = inflight.swap_remove(pick);
            vc.complete_promotion(&cmd, &mut res);
            vc.set_slot_body_bytes(cmd.vslot, exp_bytes[cmd.ml * HY4_E + cmd.eid]);
        }
        let ml = rng.next_usize(n_layers);
        let mut misses = Vec::new();
        if t % 3 == 0 {
            let seqs = 2 + rng.next_usize(3);
            let rows = (seqs * 2).min(8);
            vc.begin_spec_verify();
            for row in 0..rows {
                let eid = rng.next_usize(80);
                let slot = res[ml * HY4_E + eid].map(|e: GpuExpertEntry| e.vcache_slot as usize);
                vc.record_spec_row_access(row, ml, eid, 0.75, slot);
                if row < seqs && slot.is_none() {
                    misses.push((eid, 0.75f32));
                }
            }
            let mask = ((1u32 << seqs) - 1) | ((rng.next_u64() as u32) & ((1u32 << rows) - 1));
            let committed = (mask.count_ones() as usize).max(seqs);
            vc.commit_spec_rows_mask_batch(mask, committed, seqs);
        } else {
            let seqs = match t % 4 {
                0 => 1,
                1 => 4,
                _ => 8,
            };
            for _ in 0..6 {
                let eid = rng.next_usize(80);
                let slot = res[ml * HY4_E + eid].map(|e: GpuExpertEntry| e.vcache_slot as usize);
                vc.touch_decode_hit(ml, eid, 0.8, slot);
                if slot.is_none() {
                    misses.push((eid, 0.8f32));
                }
            }
            vc.advance_step_batch(seqs, seqs);
        }
        let cmds = vc.plan_layer_promotions_with_active(
            ml,
            &misses,
            &mut res,
            meta_of,
            VPROM_MAX_PER_LAYER,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + t,
            vc.step_swaps_used() <= vc.step_swap_budget(),
            "Wave-9 vcache never exceeds configured step_swap_budget in chaotic mixed-batch DST",
            || format!("t={t} used={} bud={}", vc.step_swaps_used(), vc.step_swap_budget()),
        )?;
        for cmd in cmds {
            trace_hash = trace_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((cmd.vslot as u64) << 16)
                ^ ((cmd.ml as u64) << 8)
                ^ (cmd.eid as u64);
            inflight.push(cmd);
        }
        let expected_free = vc
            .slots
            .iter()
            .filter(|st| matches!(st, VcacheSlotState::Free))
            .count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + t,
            vc.n_free_slots() == expected_free,
            "AdaptiveVcache n_free_slots stays exact at every tick",
            || format!("t={t} tracked={} actual={expected_free}", vc.n_free_slots()),
        )?;
        audit_hy4_vcache_state(
            scenario,
            seed,
            300 + t,
            &vc,
            &res,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            1000.0,
        )?;
    }
    for cmd in inflight.drain(..) {
        vc.complete_promotion(&cmd, &mut res);
    }
    audit_hy4_vcache_state(
        scenario,
        seed,
        999,
        &vc,
        &res,
        &slot_offsets,
        &slot_caps,
        &exp_bytes,
        1000.0,
    )?;
    trace_hash ^= vc.token_count() ^ (vc.promotes_total << 24) ^ (vc.n_free_slots() as u64);
    checks += 3;
    Ok((checks, trace_hash))
}
