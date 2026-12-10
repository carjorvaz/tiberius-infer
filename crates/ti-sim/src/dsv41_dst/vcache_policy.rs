use std::collections::BTreeSet;
use ti_dsv41::config::{Dsv41RuntimeConfig, NumaNode0Policy};
use ti_dsv41::cpu_iq::repack_r4::{run_one_idle_repack_chunk, R4ExpertCache, RawLayerDesc};
use ti_dsv41::vcache::{align256, align_page_range, compute_global_slot_allocation, effective_hysteresis, Dsv41Vcache, NewlyResidentQueue, PinnedHostDmaRegistry, VcacheMode, DEFAULT_MIN_SLOTS_PER_LAYER};
use ti_format::gguf::GgmlType;
use ti_moe::vcache_policy::{effective_score, PromoteCmd, VcachePolicy, VcachePolicyConfig};
use crate::harness::{check_invariant, SimClock, SimFailure, SimRng, ZipfSampler};
use super::r4_budget_engram::make_valid_iq_bytes;
use super::SUITE;

fn dsv41_iq2xxs_layer_strides() -> Vec<usize> {
    let iq1m = align256(46_080 * 56);
    let iq2xxs = align256(46_080 * 66);
    let iq2xs = align256(46_080 * 74);
    let mut strides = vec![3 * iq1m; 40];
    for &l in &[7, 8] {
        strides[l] = 2 * iq1m + iq2xxs;
    }
    for &l in &[11, 12, 15, 24, 29, 31, 32, 36, 37] {
        strides[l] = iq1m + 2 * iq2xxs;
    }
    for &l in &[10, 18, 22, 25, 28] {
        strides[l] = 3 * iq2xxs;
    }
    for &l in &[17, 19, 27, 34, 35] {
        strides[l] = iq1m + 2 * iq2xs;
    }
    for &l in &[23, 26, 33] {
        strides[l] = 2 * iq2xxs + iq2xs;
    }
    strides[38] = iq2xxs + 2 * iq2xs;
    strides[39] = 3 * iq2xs;
    strides
}

pub(super) fn run_vcache_allocation_and_mode_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "vcache_global_allocation_and_mode";
    let mut rng = SimRng::new(seed ^ 0x4CAC_0001);

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        VcacheMode::parse("global") == Some(VcacheMode::Global)
            && VcacheMode::parse("UNIFORM") == Some(VcacheMode::Uniform)
            && VcacheMode::parse("bogus").is_none(),
        "VcacheMode::parse accepts global/uniform and rejects bogus",
        || "VcacheMode::parse mismatch".to_string(),
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        align_page_range(0, 100).is_none()
            && align_page_range(4096, 0).is_none()
            && align_page_range(4100, 100) == Some((4096, 4096))
            && align_page_range(4096, 4097) == Some((4096, 8192)),
        "align_page_range edge cases",
        || "align_page_range mismatch".to_string(),
    )?;

    for step in 0..16u64 {
        let addr = rng.range_usize(1, 0x0FFF_FFFF);
        let len = rng.range_usize(1, 65_536);
        let (base, alen) = align_page_range(addr, len).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                step,
                "non-zero align_page_range returns Some",
                format!("addr={addr} len={len}"),
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            base % 4096 == 0 && alen % 4096 == 0 && base <= addr && base + alen >= addr + len,
            "aligned page range covers [addr, addr+len) on 4 KiB boundaries",
            || format!("addr={addr} len={len} base={base} alen={alen}"),
        )?;
    }

    let mut reg = PinnedHostDmaRegistry::new();
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        !reg.is_range_covered(0x1000_0000, 4096),
        "fresh PinnedHostDmaRegistry reports uncovered",
        || "empty registry reported covered".to_string(),
    )?;
    reg.insert_mock_range(0x1000_0100, 8192);
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        reg.is_range_covered(0x1000_0100, 8192)
            && reg.is_range_covered(0x1000_0000, 4096)
            && !reg.is_range_covered(0x2000_0000, 4096)
            && reg.registered_bytes == 12288,
        "PinnedHostDmaRegistry mock page-aligned range coverage exact",
        || format!("registered_bytes={}", reg.registered_bytes),
    )?;
    let r_addr = rng.range_usize(0x3000_0001, 0x3FFF_0000);
    let r_len = rng.range_usize(1, 16384);
    reg.insert_mock_range(r_addr, r_len);
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        reg.is_range_covered(r_addr, r_len)
            && !reg.is_range_covered(0x7000_0000, 4096),
        "PinnedHostDmaRegistry covers randomized inserted range",
        || format!("r_addr=0x{r_addr:x} r_len={r_len}"),
    )?;

    let e_v = rng.next_f32() * 5.0;
    let f_v = rng.next_f32() * 10.0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        (Dsv41Vcache::effective_score(VcacheMode::Uniform, e_v, f_v) - e_v).abs() < 1e-6
            && (Dsv41Vcache::effective_score(VcacheMode::Global, e_v, f_v) - (e_v + 0.25 * f_v))
                .abs()
                < 1e-5
            && (effective_hysteresis(VcacheMode::Uniform, true, 1.25) - 1.25).abs() < 1e-6
            && (effective_hysteresis(VcacheMode::Global, true, 1.25) - 1.15).abs() < 1e-5
            && (effective_hysteresis(VcacheMode::Global, false, 1.25) - 1.30).abs() < 1e-5,
        "Dsv41Vcache::effective_score and effective_hysteresis formulas exact",
        || format!("e={e_v} f={f_v}"),
    )?;

    let cfg_def = Dsv41RuntimeConfig::parse_from(|_| None).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 17, "Dsv41RuntimeConfig default parse", e)
    })?;
    let cfg_det = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_DETERMINISTIC" {
            Some("1".to_string())
        } else if k == "TI_DSV41_NUMA_NODE0" {
            Some("off".to_string())
        } else {
            None
        }
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 17, "Dsv41RuntimeConfig det parse", e))?;
    let cfg_bad_th = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_THREADS" {
            Some("0".to_string())
        } else {
            None
        }
    });
    let cfg_bad_sw = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_VCACHE_MAX_SWAPS" {
            Some("99".to_string())
        } else {
            None
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        !cfg_def.deterministic
            && cfg_def.r4_async
            && cfg_def.vcache_mode == VcacheMode::Global
            && (cfg_def.vcache_admit_min_score - 1.5).abs() < 1e-6
            && cfg_det.deterministic
            && !cfg_det.r4_async
            && cfg_det.numa_node0 == NumaNode0Policy::Off
            && cfg_bad_th.is_err()
            && cfg_bad_sw.is_err()
            && NumaNode0Policy::parse("bogus").is_none(),
        "Dsv41RuntimeConfig deterministic freeze and validation invariants",
        || format!("det={} r4_async={}", cfg_det.deterministic, cfg_det.r4_async),
    )?;

    let mut q = NewlyResidentQueue::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        q.drain_all().is_empty(),
        "fresh NewlyResidentQueue drains empty",
        || "expected empty drain".to_string(),
    )?;
    q.push(3, 42);
    q.push(7, 19);
    q.push(3, 42);
    q.push(12, 99);
    q.remove(7, 19);
    q.remove(0, 0);
    let drained = q.drain_all();
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        drained.len() == 2
            && drained.contains(&(3, 42))
            && drained.contains(&(12, 99))
            && !drained.contains(&(7, 19))
            && q.drain_all().is_empty(),
        "NewlyResidentQueue dedups pushes, removes evicted, and drains cleanly",
        || format!("drained={drained:?}"),
    )?;
    let mut oracle_q: BTreeSet<(usize, usize)> = BTreeSet::new();
    for step in 0..64u64 {
        let il = rng.next_usize(6);
        let eid = rng.next_usize(16);
        match rng.next_usize(5) {
            0..=2 => {
                q.push(il, eid);
                oracle_q.insert((il, eid));
            }
            3 => {
                q.remove(il, eid);
                oracle_q.remove(&(il, eid));
            }
            _ => {
                let got = q.drain_all();
                let got_set: BTreeSet<(usize, usize)> = got.iter().copied().collect();
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    got.len() == got_set.len() && got_set == oracle_q && q.drain_all().is_empty(),
                    "NewlyResidentQueue chaotic push/remove/drain matches set oracle without dups",
                    || format!("got={got:?} exp={oracle_q:?}"),
                )?;
                oracle_q.clear();
            }
        }
    }

    let strides = dsv41_iq2xxs_layer_strides();
    let nl = strides.len();
    let ne = 384usize;
    let budget_gib = rng.range_usize(10, 16);
    let budget = budget_gib * 1024 * 1024 * 1024;
    let mut counts = vec![0u64; nl * ne];
    let skew_base = 0.7 + rng.next_f64() * 0.25;
    for il in 0..nl {
        let alpha = skew_base + 0.55 * (((il + (seed as usize)) % 7) as f64 / 6.0);
        for e in 0..ne {
            counts[il * ne + e] = (100_000.0 / ((e + 1) as f64).powf(alpha)) as u64;
        }
    }

    let u_slots = compute_global_slot_allocation(
        &strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Uniform,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let g_slots = compute_global_slot_allocation(
        &strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Global,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );

    let u_bytes: usize = u_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();
    let g_bytes: usize = g_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();
    check_invariant(
        SUITE,
        scenario,
        seed,
        18,
        u_bytes <= budget && g_bytes <= budget && g_bytes >= u_bytes,
        "global slot allocation respects budget and reclaims truncation waste",
        || format!("u_bytes={u_bytes} g_bytes={g_bytes} budget={budget}"),
    )?;
    for (il, &s) in g_slots.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            19,
            s >= DEFAULT_MIN_SLOTS_PER_LAYER && s <= ne,
            "global allocation enforces per-layer safety floor and <= n_expert",
            || format!("layer={il} slots={s} floor={DEFAULT_MIN_SLOTS_PER_LAYER} ne={ne}"),
        )?;
    }
    let hit_rate = |slots: &[usize]| -> f64 {
        let mut hits = 0u64;
        let mut tot = 0u64;
        for il in 0..nl {
            let mut row = counts[il * ne..(il + 1) * ne].to_vec();
            row.sort_unstable_by(|a, b| b.cmp(a));
            hits += row[..slots[il]].iter().sum::<u64>();
            tot += row.iter().sum::<u64>();
        }
        hits as f64 / tot as f64
    };
    let u_hr = hit_rate(&u_slots);
    let g_hr = hit_rate(&g_slots);
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        g_hr >= u_hr,
        "global allocation matches or beats uniform hit rate on skewed heterogeneous layers",
        || format!("g_hr={g_hr:.5} u_hr={u_hr:.5} g_bytes={g_bytes} u_bytes={u_bytes}"),
    )?;

    let uni_strides = vec![strides[0]; nl];
    let uu_slots = compute_global_slot_allocation(
        &uni_strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Uniform,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let ug_slots = compute_global_slot_allocation(
        &uni_strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Global,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let uu_tot: usize = uu_slots.iter().sum();
    let ug_tot: usize = ug_slots.iter().sum();
    let uu_hr = hit_rate(&uu_slots);
    let ug_hr = hit_rate(&ug_slots);
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        ug_hr >= uu_hr && ug_tot >= uu_tot,
        "global allocation beats uniform hit rate and preserves total slots on equal strides",
        || format!("ug_hr={ug_hr:.5} uu_hr={uu_hr:.5} ug_tot={ug_tot} uu_tot={uu_tot}"),
    )?;

    let tiny_per_layer = rng.range_usize(1, 12);
    let tiny_strides = vec![8 * 1024 * 1024; 40];
    let tiny_budget = 40 * tiny_per_layer * 8 * 1024 * 1024;
    let tiny_slots = compute_global_slot_allocation(
        &tiny_strides,
        384,
        tiny_budget,
        None,
        VcacheMode::Global,
        28,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        21,
        tiny_slots.iter().sum::<usize>() == 40 * tiny_per_layer
            && tiny_slots.iter().all(|&s| s == tiny_per_layer),
        "tiny budget clamps floor gracefully without exceeding budget",
        || format!("tiny_per_layer={tiny_per_layer} got={tiny_slots:?}"),
    )?;

    Ok(22)
}

pub(super) fn run_wtinylfu_vcache_chaos_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "wtinylfu_vcache_workloads_dst";
    let mut rng = SimRng::new(seed ^ 0x4CAC_0002);
    let mut clock = SimClock::new();

    let n_layers = 4usize;
    let ne = 64usize;
    let floor = 4usize;
    let init_per_layer = 8usize;
    let n_slots = n_layers * init_per_layer;
    let strides = vec![4096usize; n_layers];
    let per_layer_slots = vec![init_per_layer; n_layers];

    let mut policy = VcachePolicy::from_per_layer_slots(
        &strides,
        &per_layer_slots,
        ne,
        None,
        VcachePolicyConfig {
            mode: VcacheMode::Global,
            min_floor_slots: floor,
            max_swaps_per_layer: 2,
            admit_min_score: 0.0,
            ema_decay_override: None,
            deterministic: false,
        },
    );
    policy.verify_invariants().map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "initial VcachePolicy invariants", e)
    })?;

    let zipf_hot = ZipfSampler::new(ne, 1.35);
    let zipf_flat = ZipfSampler::new(ne, 0.25);
    let mut phase_offset = 0usize;
    let mut trace_hash = seed;
    let mut checks = 0u64;
    let dma_ring_cap = 4usize;
    let mut pending_dma: Vec<(u64, PromoteCmd)> = Vec::new();
    let mut delayed_dma_completed = 0u64;

    let sim_steps = ticks.min(200).max(80);
    for step in 0..sim_steps {
        let regime = (step / 25) % 4;
        if step > 0 && step % 25 == 0 {
            phase_offset = (phase_offset + 17) % ne;
        }
        for il in 0..n_layers {
            let tick = clock.step();

            let mut ready_indices: Vec<usize> = pending_dma
                .iter()
                .enumerate()
                .filter_map(|(i, &(ready_t, _))| if ready_t <= tick { Some(i) } else { None })
                .collect();
            while !ready_indices.is_empty() {
                let pick = rng.next_usize(ready_indices.len());
                let idx = ready_indices.swap_remove(pick);
                let (_, cmd) = pending_dma.swap_remove(idx);
                let last_idx = pending_dma.len();
                for r in &mut ready_indices {
                    if *r == last_idx {
                        *r = idx;
                    }
                }
                policy.complete_promotion(cmd);
                delayed_dma_completed += 1;
                policy.verify_invariants().map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        "VcachePolicy invariants after delayed/reordered complete_promotion",
                        e,
                    )
                })?;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    policy.lookup_slot(cmd.new_il, cmd.new_eid) == Some((cmd.pool_idx, cmd.slot))
                        && !policy.pools()[cmd.pool_idx].promoting_slot[cmd.slot]
                        && !policy.layers()[cmd.new_il].promoting_exp[cmd.new_eid],
                    "completed promotion becomes immediately resident and clears promoting flags",
                    || format!("cmd={cmd:?} lookup={:?}", policy.lookup_slot(cmd.new_il, cmd.new_eid)),
                )?;
                trace_hash = trace_hash
                    .wrapping_mul(131)
                    .wrapping_add(((cmd.slot << 12) ^ (cmd.new_il << 8) ^ cmd.new_eid) as u64);
            }

            let mut eids = [0usize; 6];
            for k in 0..6 {
                eids[k] = match regime {
                    0 => {
                        if il == 0 {
                            (zipf_hot.sample(&mut rng) + phase_offset) % ne
                        } else {
                            k % 3
                        }
                    }
                    1 => {
                        if step % 5 == 0 {
                            (rng.next_usize(12) + phase_offset) % ne
                        } else {
                            (zipf_hot.sample(&mut rng)) % ne
                        }
                    }
                    2 => (zipf_hot.sample(&mut rng) + phase_offset + il * 7) % ne,
                    _ => zipf_flat.sample(&mut rng),
                };
            }

            if step == 10 && il == 0 {
                let sw_before = policy.swaps;
                let tk_before = policy.tick();
                policy.set_deterministic(true);
                let frozen = policy.record_and_plan_promotions(il, &eids, true, dma_ring_cap, 0.995, 1.25);
                policy.set_deterministic(false);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    frozen.is_empty() && policy.swaps == sw_before && policy.tick() == tk_before,
                    "deterministic mode freezes VcachePolicy promotions and tick",
                    || format!("frozen={} swaps={}/{}", frozen.len(), policy.swaps, sw_before),
                )?;
            }

            let free_ring = dma_ring_cap.saturating_sub(pending_dma.len());
            let cmds = policy.record_and_plan_promotions(il, &eids, true, free_ring, 0.995, 1.25);
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                cmds.len() <= free_ring,
                "planned promotions never exceed free DMA ring slots",
                || format!("planned={} free_ring={free_ring}", cmds.len()),
            )?;
            policy.verify_invariants().map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    "VcachePolicy invariants while promotions are in-flight",
                    e,
                )
            })?;

            for cmd in cmds {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    policy.lookup_slot(cmd.victim_il, cmd.victim_eid).is_none()
                        && policy.lookup_slot(cmd.new_il, cmd.new_eid).is_none()
                        && policy.pools()[cmd.pool_idx].promoting_slot[cmd.slot]
                        && policy.layers()[cmd.new_il].promoting_exp[cmd.new_eid],
                    "in-flight PromoteCmd evicts victim immediately and marks slot+expert promoting",
                    || format!("cmd={cmd:?}"),
                )?;
                trace_hash = trace_hash
                    .wrapping_mul(31)
                    .wrapping_add(((cmd.slot << 12) ^ (cmd.new_il << 8) ^ cmd.new_eid) as u64);
                let delay = rng.next_usize(4) as u64;
                if delay == 0 {
                    policy.complete_promotion(cmd);
                    policy.verify_invariants().map_err(|e| {
                        SimFailure::new(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            "VcachePolicy invariants after immediate complete_promotion",
                            e,
                        )
                    })?;
                } else {
                    pending_dma.push((tick + delay, cmd));
                }
            }

            if tick % 7 == 0 {
                let drained = policy.drain_newly_resident();
                let mut seen_nr = BTreeSet::new();
                for (nil, neid) in drained {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        seen_nr.insert((nil, neid)) && policy.lookup_slot(nil, neid).is_some(),
                        "drain_newly_resident returns unique currently-resident experts only",
                        || format!("nil={nil} neid={neid} lookup={:?}", policy.lookup_slot(nil, neid)),
                    )?;
                }
            }

            let counts = policy.per_layer_resident_counts();
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                counts.iter().sum::<usize>() == n_slots && counts.iter().all(|&c| c >= floor),
                "exact global slot conservation and per-layer safety floor",
                || format!("counts={counts:?} n_slots={n_slots} floor={floor}"),
            )?;
            checks += 1;
        }
    }

    while !pending_dma.is_empty() {
        let pick = rng.next_usize(pending_dma.len());
        let (_, cmd) = pending_dma.swap_remove(pick);
        policy.complete_promotion(cmd);
        delayed_dma_completed += 1;
        policy.verify_invariants().map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                clock.now(),
                "VcachePolicy invariants during final DMA drain",
                e,
            )
        })?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        clock.now(),
        policy.swaps > 0
            && delayed_dma_completed > 0
            && policy.pools().iter().all(|p| p.promoting_slot.iter().all(|&f| !f))
            && policy.layers().iter().all(|l| l.promoting_exp.iter().all(|&f| !f)),
        "multi-regime chaos exercised delayed/reordered DMA promotions and drained cleanly",
        || format!("swaps={} delayed={delayed_dma_completed}", policy.swaps),
    )?;

    let mut skew_policy = VcachePolicy::from_per_layer_slots(
        &[4096, 4096],
        &[8, 8],
        ne,
        None,
        VcachePolicyConfig {
            mode: VcacheMode::Global,
            min_floor_slots: floor,
            max_swaps_per_layer: 1,
            admit_min_score: 0.0,
            ema_decay_override: None,
            deterministic: false,
        },
    );
    let mut skew_pending: Vec<PromoteCmd> = Vec::new();
    for step in 0..80usize {
        while let Some(cmd) = skew_pending.pop() {
            skew_policy.complete_promotion(cmd);
            skew_policy.verify_invariants().map_err(|e| {
                SimFailure::new(
                    SUITE,
                    "wtinylfu_cross_layer_rebalance",
                    seed,
                    step as u64,
                    "skew VcachePolicy invariants after complete_promotion",
                    e,
                )
            })?;
        }
        let l0_eids = [step % 12, (step + 3) % 12, (step + 6) % 12];
        let l1_eids = [0, 1, 2];
        for (il, eids) in [(0usize, &l0_eids[..]), (1usize, &l1_eids[..])] {
            let cmds = skew_policy.record_and_plan_promotions(il, eids, true, 2, 0.995, 1.25);
            skew_policy.verify_invariants().map_err(|e| {
                SimFailure::new(
                    SUITE,
                    "wtinylfu_cross_layer_rebalance",
                    seed,
                    step as u64,
                    "skew VcachePolicy invariants after record_and_plan_promotions",
                    e,
                )
            })?;
            skew_pending.extend(cmds);
        }
        let skew_res = skew_policy.per_layer_resident_counts();
        check_invariant(
            SUITE,
            "wtinylfu_cross_layer_rebalance",
            seed,
            step as u64,
            skew_res[0] >= floor && skew_res[1] >= floor && skew_res[0] + skew_res[1] == 16,
            "cross-layer rebalance preserves safety floor and conservation",
            || format!("skew_res={skew_res:?}"),
        )?;
    }
    while let Some(cmd) = skew_pending.pop() {
        skew_policy.complete_promotion(cmd);
        skew_policy.verify_invariants().map_err(|e| {
            SimFailure::new(
                SUITE,
                "wtinylfu_cross_layer_rebalance",
                seed,
                80,
                "skew VcachePolicy invariants after final drain",
                e,
            )
        })?;
    }
    let skew_res = skew_policy.per_layer_resident_counts();
    check_invariant(
        SUITE,
        "wtinylfu_cross_layer_rebalance",
        seed,
        80,
        skew_policy.cross_layer_swaps >= 4 && skew_res[0] == 12 && skew_res[1] == floor,
        "hot layer captures 12 slots while peer stops at exact floor",
        || {
            format!(
                "cross_swaps={} skew_res={skew_res:?}",
                skew_policy.cross_layer_swaps
            )
        },
    )?;

    Ok((checks + 3, trace_hash))
}

fn dsv41_w5_vcache_batch_decays(eids_len: usize, decay: f32) -> (i32, f32, f32) {
    let base_ema_decay = decay.min(0.992);
    let batch_toks = if eids_len <= 48 {
        (eids_len / 6).clamp(1, 8) as i32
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
    (batch_toks, ema_decay, freq_decay)
}

pub(super) fn run_dsv41_w5_vcache_batch_decay_and_sust_c4_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w5_vcache_batch_decay_and_sust_c4_dst";
    let mut rng = SimRng::new(seed ^ 0xD545_0002);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x5745_0002_5643_4143;

    let decay_in = 0.995f32;
    let mut prev_ema = 1.0f32;
    let mut prev_freq = 1.0f32;
    for len in 0..=64usize {
        let (bt, ed, fd) = dsv41_w5_vcache_batch_decays(len, decay_in);
        let exp_bt = if len <= 48 {
            (len / 6).clamp(1, 8) as i32
        } else {
            1
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            len as u64,
            bt == exp_bt
                && ed.is_finite()
                && fd.is_finite()
                && ed > 0.0
                && ed < 1.0
                && fd > 0.0
                && fd < 1.0
                && ed < fd,
            "Wave-5 vcache batch_toks scaling is exact on 0..=64 with strict 0 < ema_decay < freq_decay < 1",
            || format!("len={len} bt={bt} exp_bt={exp_bt} ed={ed} fd={fd}"),
        )?;
        if len > 0 && len <= 48 && len % 6 == 0 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                len as u64,
                ed < prev_ema && fd < prev_freq,
                "batch-scaled ema_decay and freq_decay decrease strictly across batch_toks 1..=8",
                || format!("len={len} ed={ed} prev_ema={prev_ema} fd={fd} prev_freq={prev_freq}"),
            )?;
            prev_ema = ed;
            prev_freq = fd;
        }
        trace_hash = trace_hash
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (bt as u64)
            ^ (ed.to_bits() as u64);
    }
    let (bt_prefill, ed_prefill, fd_prefill) = dsv41_w5_vcache_batch_decays(256, decay_in);
    check_invariant(
        SUITE,
        scenario,
        seed,
        70,
        bt_prefill == 1 && (ed_prefill - 0.992).abs() < 1e-6 && (fd_prefill - 0.996).abs() < 1e-6,
        "prefill batches (eids.len() > 48) clamp batch_toks to 1 with base decays (0.992 / 0.996)",
        || format!("bt={bt_prefill} ed={ed_prefill} fd={fd_prefill}"),
    )?;
    checks += 2;

    for (ci, &(eids_len, hits_per_step)) in
        [(6usize, 1.0f32), (24, 4.0), (48, 8.0), (96, 1.0)].iter().enumerate()
    {
        let (_, ed, fd) = dsv41_w5_vcache_batch_decays(eids_len, decay_in);
        let mut ema = 0.25f32;
        let mut freq = 0.20f32;
        let ema_ceil = hits_per_step / (1.0 - ed);
        let freq_ceil = hits_per_step / (1.0 - fd);
        for _ in 0..400usize {
            ema = ema * ed + hits_per_step;
            freq = freq * fd + hits_per_step;
        }
        let eff = Dsv41Vcache::effective_score(VcacheMode::Global, ema, freq);
        check_invariant(
            SUITE,
            scenario,
            seed,
            80 + ci as u64,
            ema.is_finite()
                && freq.is_finite()
                && eff.is_finite()
                && ema >= 0.0
                && freq >= 0.0
                && ema <= ema_ceil + 1e-2
                && freq <= freq_ceil + 1e-2
                && (eids_len > 48 || (ema_ceil - 125.0).abs() <= 4.0),
            "batch-scaled vcache scores remain finite, non-negative, and regime-invariant under c1/c4/c8/prefill",
            || {
                format!(
                    "len={eids_len} ema={ema:.3}/{ema_ceil:.3} freq={freq:.3}/{freq_ceil:.3} eff={eff:.3}"
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (eff.to_bits() as u64);
    }
    checks += 1;

    let n_layers = 4usize;
    let ne = 64usize;
    let floor = 4usize;
    let init_per_layer = 8usize;
    let n_slots = n_layers * init_per_layer;
    let admit_min_score = Dsv41RuntimeConfig::default().vcache_admit_min_score;

    let mut policy = VcachePolicy::from_per_layer_slots(
        &vec![4096usize; n_layers],
        &vec![init_per_layer; n_layers],
        ne,
        None,
        VcachePolicyConfig {
            mode: VcacheMode::Global,
            min_floor_slots: floor,
            max_swaps_per_layer: 2,
            admit_min_score,
            ema_decay_override: None,
            deterministic: false,
        },
    );
    policy.verify_invariants().map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 200, "initial sust->c4 VcachePolicy invariants", e)
    })?;

    let zipf_sust = ZipfSampler::new(16, 1.35);
    let zipf_c4 = ZipfSampler::new(16, 1.25);
    let sim_steps = ticks.clamp(96, 180);
    let switch_step = sim_steps / 2;
    let mut tick = 0u64;
    let mut one_shot_admitted = 0u64;
    let mut one_shot_rejected = 0u64;
    let mut c4_adapt_swaps = 0u64;
    let mut stale_sust_ema_sum = 0.0f64;
    let mut pending_c4: Vec<PromoteCmd> = Vec::new();

    for step in 0..sim_steps {
        let in_c4 = step >= switch_step;
        let c4_idx = step.saturating_sub(switch_step) as usize;
        let noise_eid = if in_c4 && c4_idx < 16 {
            Some(48 + c4_idx)
        } else {
            None
        };
        for il in 0..n_layers {
            tick += 1;
            while let Some(cmd) = pending_c4.pop() {
                policy.complete_promotion(cmd);
                policy.verify_invariants().map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        200 + tick,
                        "sust->c4 VcachePolicy invariants after complete_promotion",
                        e,
                    )
                })?;
            }
            let mut eids: Vec<usize> = Vec::with_capacity(24);
            if !in_c4 {
                for _ in 0..6 {
                    eids.push(zipf_sust.sample(&mut rng));
                }
            } else {
                let hot_count = if noise_eid.is_some() { 23 } else { 24 };
                for k in 0..hot_count {
                    let e = if k % 4 == 0 {
                        16 + zipf_c4.sample(&mut rng)
                    } else {
                        16 + ((il * 3 + (k % 8)) % 12)
                    };
                    eids.push(e);
                }
                if let Some(neid) = noise_eid {
                    eids.push(neid);
                }
            }
            let cmds = policy.record_and_plan_promotions(il, &eids, true, 4, decay_in, 1.35);
            policy.verify_invariants().map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    200 + tick,
                    "sust->c4 VcachePolicy invariants after record_and_plan_promotions",
                    e,
                )
            })?;
            let mut noise_promoted = false;
            for cmd in cmds {
                if in_c4 {
                    if cmd.new_eid >= 48 {
                        one_shot_admitted += 1;
                        noise_promoted = true;
                    } else if (16..32).contains(&cmd.new_eid) {
                        c4_adapt_swaps += 1;
                    }
                }
                trace_hash = trace_hash
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ ((cmd.slot as u64) << 12)
                    ^ ((cmd.new_il as u64) << 8)
                    ^ (cmd.new_eid as u64);
                if rng.next_usize(2) == 0 {
                    policy.complete_promotion(cmd);
                    policy.verify_invariants().map_err(|e| {
                        SimFailure::new(
                            SUITE,
                            scenario,
                            seed,
                            200 + tick,
                            "sust->c4 VcachePolicy invariants after inline complete_promotion",
                            e,
                        )
                    })?;
                } else {
                    pending_c4.push(cmd);
                }
            }
            if let Some(neid) = noise_eid {
                if !noise_promoted && policy.lookup_slot(il, neid).is_none() {
                    let lm = &policy.layers()[il];
                    let sc = effective_score(VcacheMode::Global, lm.ema_score[neid], lm.freq_score[neid]);
                    if sc < admit_min_score {
                        one_shot_rejected += 1;
                    }
                }
            }

            let counts = policy.per_layer_resident_counts();
            for (l, lm) in policy.layers().iter().enumerate() {
                let bounded = lm
                    .ema_score
                    .iter()
                    .zip(&lm.freq_score)
                    .all(|(&e, &f)| e.is_finite() && f.is_finite() && e <= 250.0 && f <= 400.0);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    200 + tick,
                    bounded && counts[l] >= floor && counts.iter().sum::<usize>() == n_slots,
                    "sust->c4 batch-scaled VcachePolicy preserves bounded finite scores and safety floor",
                    || format!("l={l} count={} floor={floor}", counts[l]),
                )?;
            }
        }
        if step + 1 == sim_steps {
            for lm in policy.layers() {
                for &v in &lm.ema_score[..8] {
                    stale_sust_ema_sum += v as f64;
                }
            }
        }
    }
    while let Some(cmd) = pending_c4.pop() {
        policy.complete_promotion(cmd);
        policy.verify_invariants().map_err(|e| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                900,
                "sust->c4 VcachePolicy invariants after final drain",
                e,
            )
        })?;
    }

    let c4_steps = (sim_steps - switch_step) as i32;
    let scaled_residual = (0.992f64).powi(4 * c4_steps);
    let unscaled_residual = (0.995f64).powi(c4_steps);
    check_invariant(
        SUITE,
        scenario,
        seed,
        900,
        one_shot_admitted == 0
            && one_shot_rejected >= 8
            && c4_adapt_swaps >= 4
            && scaled_residual < unscaled_residual * 0.5
            && stale_sust_ema_sum.is_finite(),
        "admit_min_score=1.5 blocks one-shot c4 noise while batch-scaled decay adapts cleanly on sust->c4 switch",
        || {
            format!(
                "one_shot_adm={one_shot_admitted} one_shot_rej={one_shot_rejected} c4_swaps={c4_adapt_swaps} scaled={scaled_residual:.4} unscaled={unscaled_residual:.4}"
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ (one_shot_rejected << 16)
        ^ c4_adapt_swaps;
    checks += 2;

    Ok((checks, trace_hash))
}

fn dsv41_iq2xs_layer_strides() -> Vec<usize> {
    let iq2xxs = align256(46_080 * 66);
    let iq2xs = align256(46_080 * 74);
    let iq2s = align256(46_080 * 82);
    let iq3xxs = align256(46_080 * 98);
    let mut strides = vec![3 * iq2xxs; 40];
    for &l in &[7, 8, 11, 12, 15, 17, 19, 23, 24] {
        strides[l] = 2 * iq2xxs + iq2xs;
    }
    for &l in &[25, 26, 27, 28, 29, 31, 32, 33, 34] {
        strides[l] = iq2xxs + 2 * iq2xs;
    }
    for &l in &[35, 36] {
        strides[l] = iq2xxs + iq2xs + iq2s;
    }
    for &l in &[10, 18, 22, 37] {
        strides[l] = iq2xxs + 2 * iq2s;
    }
    strides[38] = 2 * iq2s + iq2s;
    strides[39] = 2 * iq2s + iq3xxs;
    strides
}

pub(super) fn run_dsv41_iq2xs_vcache_and_r4_sizeclass_dst(seed: u64, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_iq2xs_vcache_sizeclass_and_r4_eviction_dst";
    let mut rng = SimRng::new(seed ^ 0xD541_255C);
    let mut checks = 0u64;

    let strides = dsv41_iq2xs_layer_strides();
    let nl = strides.len();
    let ne = 384usize;
    let floor_bytes: usize = strides.iter().map(|&st| st * DEFAULT_MIN_SLOTS_PER_LAYER).sum();
    let budget_gib = rng.range_usize(12, 17);
    let budget = budget_gib * 1024 * 1024 * 1024;
    let mut counts = vec![0u64; nl * ne];
    let skew_base = 0.72 + rng.next_f64() * 0.22;
    for il in 0..nl {
        let alpha = skew_base + 0.55 * (((il + (seed as usize)) % 7) as f64 / 6.0);
        for e in 0..ne {
            counts[il * ne + e] = (100_000.0 / ((e + 1) as f64).powf(alpha)) as u64;
        }
    }

    let u_slots = compute_global_slot_allocation(
        &strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Uniform,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let g_slots = compute_global_slot_allocation(
        &strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Global,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let u_bytes: usize = u_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();
    let g_bytes: usize = g_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();

    let mut by_stride: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (il, &st) in strides.iter().enumerate() {
        by_stride.entry(st).or_default().push(il);
    }
    let class_bytes_sum: usize = by_stride
        .iter()
        .map(|(&st, members)| {
            let pool_slots: usize = members.iter().map(|&il| g_slots[il]).sum();
            pool_slots * st
        })
        .sum();
    let hit_rate = |slots: &[usize]| -> f64 {
        let mut hits = 0u64;
        let mut tot = 0u64;
        for il in 0..nl {
            let mut row = counts[il * ne..(il + 1) * ne].to_vec();
            row.sort_unstable_by(|a, b| b.cmp(a));
            hits += row[..slots[il]].iter().sum::<u64>();
            tot += row.iter().sum::<u64>();
        }
        hits as f64 / tot as f64
    };
    let u_hr = hit_rate(&u_slots);
    let g_hr = hit_rate(&g_slots);
    let all_floors_ok = budget >= floor_bytes
        && g_slots
            .iter()
            .all(|&s| s >= DEFAULT_MIN_SLOTS_PER_LAYER && s <= ne);
    let subfloor_budget = floor_bytes.saturating_sub(1024 * 1024 * 1024);
    let subfloor_slots = compute_global_slot_allocation(
        &strides,
        ne,
        subfloor_budget,
        Some(&counts),
        VcacheMode::Global,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let subfloor_bytes: usize = subfloor_slots
        .iter()
        .zip(&strides)
        .map(|(&s, &st)| s * st)
        .sum();
    let subfloor_ok = subfloor_bytes <= subfloor_budget
        && subfloor_slots.iter().all(|&s| s >= 1 && s <= ne);
    let max_stride = strides.iter().copied().max().unwrap_or(0);
    let iq3_stride = 2 * align256(46_080 * 82) + align256(46_080 * 98);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        u_bytes <= budget
            && g_bytes <= budget
            && g_bytes >= u_bytes
            && class_bytes_sum == g_bytes
            && all_floors_ok
            && subfloor_ok
            && g_hr >= u_hr
            && max_stride == iq3_stride
            && by_stride.len() == 7,
        "DSv4.1 IQ2_XS mixed IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS vcache SizeClassPool grouping, floors, sub-floor clamp, budget, and hit-rate invariants hold",
        || {
            format!(
                "u_b={u_bytes} g_b={g_bytes} cls_b={class_bytes_sum} budget={budget} floor_b={floor_bytes} sub_ok={subfloor_ok} u_hr={u_hr:.5} g_hr={g_hr:.5} classes={}",
                by_stride.len()
            )
        },
    )?;
    checks += 1;

    if !is_heavy {
        return Ok(checks);
    }

    let d_sm = 256usize;
    let ff_sm = 256usize;
    let ne_sm = 4usize;
    let iq2xxs_rb = GgmlType::IQ2_XXS.nbytes(d_sm).unwrap();
    let iq2xs_rb = GgmlType::IQ2_XS.nbytes(d_sm).unwrap();
    let iq2s_rb = GgmlType::IQ2_S.nbytes(d_sm).unwrap();
    let iq3xxs_rb = GgmlType::IQ3_XXS.nbytes(d_sm).unwrap();
    let b_iq2xxs = make_valid_iq_bytes(GgmlType::IQ2_XXS, ne_sm * d_sm * iq2xxs_rb, &mut rng);
    let b_iq2xs = make_valid_iq_bytes(GgmlType::IQ2_XS, ne_sm * d_sm * iq2xs_rb, &mut rng);
    let b_iq2s = make_valid_iq_bytes(GgmlType::IQ2_S, ne_sm * d_sm * iq2s_rb, &mut rng);
    let b_iq3xxs = make_valid_iq_bytes(GgmlType::IQ3_XXS, ne_sm * d_sm * iq3xxs_rb, &mut rng);
    let mk_desc = |g: (&[u8], GgmlType, usize),
                   u: (&[u8], GgmlType, usize),
                   dn: (&[u8], GgmlType, usize)| RawLayerDesc {
        gate_ptr: g.0.as_ptr(),
        gate_ty: g.1,
        gate_mat_bytes: d_sm * g.2,
        gate_fd: -1,
        gate_file_off: 0,
        up_ptr: u.0.as_ptr(),
        up_ty: u.1,
        up_mat_bytes: d_sm * u.2,
        up_fd: -1,
        up_file_off: 0,
        down_ptr: dn.0.as_ptr(),
        down_ty: dn.1,
        down_mat_bytes: d_sm * dn.2,
        down_fd: -1,
        down_file_off: 0,
    };
    let d_iq2xxs = mk_desc(
        (&b_iq2xxs, GgmlType::IQ2_XXS, iq2xxs_rb),
        (&b_iq2xxs, GgmlType::IQ2_XXS, iq2xxs_rb),
        (&b_iq2xxs, GgmlType::IQ2_XXS, iq2xxs_rb),
    );
    let d_iq2xs = mk_desc(
        (&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb),
        (&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb),
        (&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb),
    );
    let d_iq2s = mk_desc(
        (&b_iq2s, GgmlType::IQ2_S, iq2s_rb),
        (&b_iq2s, GgmlType::IQ2_S, iq2s_rb),
        (&b_iq2s, GgmlType::IQ2_S, iq2s_rb),
    );
    let d_iq3xxs = mk_desc(
        (&b_iq3xxs, GgmlType::IQ3_XXS, iq3xxs_rb),
        (&b_iq3xxs, GgmlType::IQ3_XXS, iq3xxs_rb),
        (&b_iq3xxs, GgmlType::IQ3_XXS, iq3xxs_rb),
    );
    let d_mixed = mk_desc(
        (&b_iq2s, GgmlType::IQ2_S, iq2s_rb),
        (&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb),
        (&b_iq3xxs, GgmlType::IQ3_XXS, iq3xxs_rb),
    );

    let probe = R4ExpertCache::with_limits_mode(4, ne_sm, d_sm, ff_sm, usize::MAX, 1, 8, true);
    let sz_2xxs = probe.expert_r4_bytes(&d_iq2xxs).unwrap();
    let sz_2xs = probe.expert_r4_bytes(&d_iq2xs).unwrap();
    let sz_2s = probe.expert_r4_bytes(&d_iq2s).unwrap();
    let sz_3xxs = probe.expert_r4_bytes(&d_iq3xxs).unwrap();
    let sz_mixed = probe.expert_r4_bytes(&d_mixed).unwrap();
    let ng = d_sm / 4;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        sz_2s == 3 * ng * 328
            && sz_3xxs == 3 * ng * 408
            && sz_mixed == ng * (328 + 312 + 408)
            && sz_2xxs < sz_2xs
            && sz_2xs < sz_2s
            && sz_2s < sz_3xxs,
        "R4ExpertCache computes exact BlockIq2SR4 (328B), BlockIq3XxsR4 (408B), and mixed-layer byte footprints",
        || {
            format!(
                "sz_2xxs={sz_2xxs} sz_2xs={sz_2xs} sz_2s={sz_2s} sz_3xxs={sz_3xxs} sz_mixed={sz_mixed}"
            )
        },
    )?;

    let drain_r4 = |c: &R4ExpertCache, step: u64| -> Result<(), SimFailure> {
        let mut spins = 0usize;
        while c.async_in_flight() > 0 {
            if !run_one_idle_repack_chunk() {
                spins += 1;
                if spins > 64 {
                    return Err(SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        "drain R4 async repack",
                        "stalled".to_string(),
                    ));
                }
            }
        }
        Ok(())
    };

    let c_2s = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, sz_2s, 1, 8, true)
        .with_evict_policy(160, 0);
    c_2s.prepare_async_stage(0, 0, d_iq2s).unwrap().enqueue();
    drain_r4(&c_2s, 2)?;
    for _ in 0..160 {
        c_2s.advance_epoch();
    }
    let rej_3_in_2s = c_2s.prepare_async_stage(1, 0, d_iq3xxs);
    let ok_2xxs_in_2s = c_2s.prepare_async_stage(1, 0, d_iq2xxs);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        rej_3_in_2s.is_none()
            && ok_2xxs_in_2s.is_some()
            && c_2s.evictions() == 1
            && c_2s.arena_bytes() == sz_2s,
        "R4 eviction rejects oversized IQ3_XXS in IQ2_S slot while accepting 1.17x IQ2_S->IQ2_XXS reuse",
        || format!("evicts={} arena={}", c_2s.evictions(), c_2s.arena_bytes()),
    )?;
    ok_2xxs_in_2s.unwrap().enqueue();
    drain_r4(&c_2s, 3)?;

    let c_3 = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, sz_3xxs, 1, 8, true)
        .with_evict_policy(160, 0);
    c_3.prepare_async_stage(0, 0, d_iq3xxs).unwrap().enqueue();
    drain_r4(&c_3, 4)?;
    for _ in 0..160 {
        c_3.advance_epoch();
    }
    let rej_2xxs_in_3 = c_3.prepare_async_stage(1, 0, d_iq2xxs);
    let ok_2s_in_3 = c_3.prepare_async_stage(1, 0, d_iq2s);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        rej_2xxs_in_3.is_none()
            && ok_2s_in_3.is_some()
            && c_3.evictions() == 1
            && c_3.arena_bytes() == sz_3xxs,
        "R4 eviction rejects >1.25x waste (1.46x IQ3_XXS->IQ2_XXS) while accepting 1.24x IQ3_XXS->IQ2_S reuse",
        || format!("evicts={} arena={}", c_3.evictions(), c_3.arena_bytes()),
    )?;
    ok_2s_in_3.unwrap().enqueue();
    drain_r4(&c_3, 5)?;

    checks += 3;
    Ok(checks)
}
