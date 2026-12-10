use std::collections::{BTreeMap, BTreeSet};
use ti_cpu::HY4_E;
use ti_hy4::dfly2::{dfly_should_accept_conf, dfly_tensor_candidates, resolve_dfly_tensor, DflyAdaptiveController, DflyLoopCtrl, DflyLoopOut, DflyPreDraftAction, DraftMode, DFLY_BMAX, DFLY_DEFAULT_MAX_K, DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS, DFLY_HY4_SHARE_SLOPE_CURVE, DFLY_HY4_VERIFY_PRIOR_RATIOS, DFLY_J1_SINGLE_ROW_MIN_P1, DFLY_KMAX, DFLY_LOOP_CTRL_BYTES, DFLY_LOOP_OUT_BYTES, DFLY_LOOP_OUT_GREEDY_BYTES, DFLY_MASK_ID, DFLY_SINGLE_MAX_VERIFY_M, DFLY_TARGET_KV_LAYERS, DFLY_TOPN_CANDS, DFLY_WAVE10_BASE_MAX_K, DFLY_WAVE8_EXPAND_MAX_K};
use ti_hy4::fast_moe::{decode_schedule_mode, DecodeScheduleMode};
use ti_hy4::gpu_runtime::{audit_ptx, compute_hy4_runtime_reserve_bytes, load_or_compile_ptx, plan_hy4_vram_budget, Hy4PhaseTelemetry, Hy4ScratchAliasLayout, Hy4ScratchPoolId, Hy4VramBudgetInput, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, MAX_PREFILL_CHUNK, PCIE_ROOFLINE_BPS, VRAM_PINNED_ARENA_BASE_GIB, VRAM_PINNED_ARENA_PER_GIB_BYTES, VRAM_RESERVE_DFLY2_BYTES, VRAM_RESERVE_OFF_BYTES, VRAM_RESERVE_OFF_EXTRA_BYTES, VRAM_SAFE_PEAK_TARGET_BYTES, VRAM_WATCHDOG_CAP_BYTES};
use ti_hy4::npy::{argmax_f32, compare_f32, parse_npy_f32};
use ti_hy4::profile::{load_expert_profile, rank_experts_by_profile, save_expert_profile, HY4_MOE_LAYERS};
use ti_sched::VERIFY_COST_MAX_M;
use crate::harness::{check_close_f64, check_invariant, SimFailure, SimRng, TempDirGuard, TempFileGuard, ENV_MUTEX};
use super::SUITE;

pub(super) fn run_dfly2_ptx_npy_profile_checks(seed: u64, run_io: bool) -> Result<u64, SimFailure> {
    let scenario = "hy4_dfly2_ptx_npy_profile";
    let mut rng = SimRng::new(seed ^ 0x4740_0004);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DFLY_TARGET_KV_LAYERS == [25, 29, 33, 37, 41]
            && DFLY_MASK_ID == 120009
            && DFLY_KMAX == 7
            && DFLY_BMAX == 8
            && DraftMode::parse("off").ok() == Some(DraftMode::Off)
            && DraftMode::parse("DFLY2").ok() == Some(DraftMode::Dfly2)
            && DraftMode::parse("invalid").is_err(),
        "DFly2 constants and DraftMode::parse",
        || "DFly2 constants/parse mismatch".to_string(),
    )?;

    let mut map: BTreeMap<String, usize> = BTreeMap::new();
    for l in 0..5usize {
        map.insert(format!("model.dfly_layers.{l}.input_layernorm.weight"), 100 + l);
    }
    for l in 0..5usize {
        let cands = dfly_tensor_candidates(l, "input_layernorm.weight");
        let refs = [cands[0].as_str(), cands[1].as_str()];
        let resolved = resolve_dfly_tensor(&map, &refs).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, l as u64, "resolve_dfly_tensor", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            l as u64,
            resolved == 100 + l,
            "resolve_dfly_tensor resolves canonical layer name",
            || format!("l={l} got={resolved}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        resolve_dfly_tensor(&map, &["missing.a", "missing.b"]).is_err(),
        "resolve_dfly_tensor returns Err on missing tensor",
        || "missing tensor unexpectedly succeeded".to_string(),
    )?;
    checks += 7;

    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        audit_ptx("clean", b".version 7.0\n.target sm_75\nfma.rn.f32 %f0, %f1, %f2, %f3;\n").is_ok(),
        "ti-hy4 audit_ptx accepts clean sm_75 PTX",
        || "audit_ptx rejected clean PTX".to_string(),
    )?;
    for bad in ["m16n8k16", "cp.async", ".bf16"] {
        let src = format!(".version 7.5\n.target sm_80\n// {bad}\n");
        let err = audit_ptx("bad", src.as_bytes());
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            err.as_ref().err().map_or(false, |e| e.contains(bad)),
            "ti-hy4 audit_ptx rejects forbidden sm_80 opcodes",
            || format!("bad={bad} res={err:?}"),
        )?;
    }
    checks += 4;

    let rows = rng.range_usize(2, 5);
    let cols = rng.range_usize(2, 6);
    let n = rows * cols;
    let mut dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}").into_bytes();
    while (10 + dict.len() + 1) % 64 != 0 {
        dict.push(b' ');
    }
    dict.push(b'\n');
    let mut buf = Vec::new();
    buf.extend_from_slice(b"\x93NUMPY\x01\x00");
    buf.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    buf.extend_from_slice(&dict);
    let vals: Vec<f32> = (0..n).map(|_| rng.signed_f32(50.0)).collect();
    let perturbed: Vec<f32> = vals.iter().map(|&v| v + rng.signed_f32(0.05)).collect();
    for &v in &vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let parsed = parse_npy_f32(&buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 8, "parse_npy_f32", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        parsed.shape == vec![rows, cols] && parsed.data == vals,
        "npy f32 roundtrip shape and payload exact",
        || format!("shape={:?}", parsed.shape),
    )?;
    let st_id = compare_f32(&parsed.data, &vals);
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        st_id.max_abs == 0.0 && st_id.rel_l2 == 0.0 && (st_id.cosine - 1.0).abs() < 1e-12,
        "compare_f32 identity metrics exact",
        || format!("{st_id:?}"),
    )?;
    let st_p = compare_f32(&vals, &perturbed);
    let mut ref_max = 0.0f64;
    let mut ref_d2 = 0.0f64;
    let mut ref_a2 = 0.0f64;
    let mut ref_b2 = 0.0f64;
    let mut ref_dot = 0.0f64;
    for (&a, &b) in vals.iter().zip(&perturbed) {
        let da = (a as f64 - b as f64).abs();
        ref_max = ref_max.max(da);
        ref_d2 += da * da;
        ref_a2 += (a as f64) * (a as f64);
        ref_b2 += (b as f64) * (b as f64);
        ref_dot += (a as f64) * (b as f64);
    }
    let ref_rel_l2 = (ref_d2 / ref_b2.max(1e-30)).sqrt();
    let ref_cos = ref_dot / ((ref_a2 * ref_b2).sqrt().max(1e-30));
    check_close_f64(SUITE, scenario, seed, 10, "compare_f32 max_abs", st_p.max_abs, ref_max, 1e-6, 1e-6)?;
    check_close_f64(SUITE, scenario, seed, 10, "compare_f32 rel_l2", st_p.rel_l2, ref_rel_l2, 1e-6, 1e-6)?;
    check_close_f64(SUITE, scenario, seed, 10, "compare_f32 cosine", st_p.cosine, ref_cos, 1e-6, 1e-6)?;

    let mut exp_argmax = 0usize;
    let mut exp_max = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > exp_max {
            exp_max = v;
            exp_argmax = i;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        argmax_f32(&vals).0 == exp_argmax && parse_npy_f32(b"NOT_NPY").is_err(),
        "argmax_f32 exact and corrupt npy rejected",
        || format!("got={} exp={exp_argmax}", argmax_f32(&vals).0),
    )?;
    checks += 6;

    if run_io {
        let dir = TempDirGuard::new("hy4_ptx", seed).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 12, "create temp ptx dir", e)
        })?;
        let stem = "ti_sim_ptx_kernel";
        let ptx_path = dir.path().join(format!("{stem}.ptx"));
        {
            let _env_guard = ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::env::var_os("TI_PTX_DIR");
            std::fs::write(&ptx_path, b".version 7.0\n.target sm_75\nret;\n").map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 12, "write clean ptx", e.to_string())
            })?;
            std::env::set_var("TI_PTX_DIR", dir.path());
            let loaded = load_or_compile_ptx(stem);
            std::fs::write(&ptx_path, b".version 7.5\ncp.async.ca.shared.global [%r0], [%r1], 16;\n").map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 12, "write bad ptx", e.to_string())
            })?;
            let bad_res = load_or_compile_ptx(stem);
            match prev {
                Some(v) => std::env::set_var("TI_PTX_DIR", v),
                None => std::env::remove_var("TI_PTX_DIR"),
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                12,
                loaded
                    .as_ref()
                    .map_or(false, |b| String::from_utf8_lossy(b).contains("sm_75"))
                    && bad_res
                        .as_ref()
                        .err()
                        .map_or(false, |e| e.contains("cp.async")),
                "load_or_compile_ptx honors TI_PTX_DIR and rejects forbidden opcodes",
                || format!("loaded_ok={} bad={bad_res:?}", loaded.is_ok()),
            )?;
        }

        let mut counts = vec![0u64; HY4_MOE_LAYERS * HY4_E];
        counts[3 * HY4_E + 7] = 500;
        counts[10 * HY4_E + 2] = 500;
        counts[0 * HY4_E + 1] = 1200;
        let prof_guard = TempFileGuard::new("hy4_exprof", seed, "bin");
        save_expert_profile(prof_guard.path(), &counts).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "save_expert_profile", e)
        })?;
        let loaded_prof = load_expert_profile(prof_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "load_expert_profile", e)
        })?;
        let mut bad_bytes = std::fs::read(prof_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "read exprof", e.to_string())
        })?;
        bad_bytes[0] = b'X';
        let bad_guard = TempFileGuard::new("hy4_exprof_bad", seed, "bin");
        std::fs::write(bad_guard.path(), &bad_bytes).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "write bad exprof", e.to_string())
        })?;
        let items = vec![
            (3, 7, 6_070_272),
            (10, 2, 4_005_888),
            (0, 1, 4_890_624),
            (5, 9, 3_121_152),
        ];
        let ranked = rank_experts_by_profile(&counts, &items);
        check_invariant(
            SUITE,
            scenario,
            seed,
            13,
            loaded_prof == counts
                && load_expert_profile(bad_guard.path()).is_err()
                && ranked == vec![(0, 1), (10, 2), (3, 7), (5, 9)],
            "Hy4 TIEXPROF save/load, corrupt magic rejection, and ranking tie-break",
            || format!("ranked={ranked:?}"),
        )?;
        checks += 2;
    }

    Ok(checks)
}

pub(super) fn run_hy4_phase_telemetry_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_phase_telemetry_property_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_0006);

    let zero = Hy4PhaseTelemetry::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        zero.total_us() == 0
            && zero.vcache_hit_ratio() == 0.0
            && zero.gddr6_roofline_util() == 0.0
            && zero.ddr4_roofline_util() == 0.0
            && zero.pcie_roofline_util() == 0.0,
        "zero Hy4PhaseTelemetry produces exact 0.0 ratios without NaN/div-by-zero",
        || format!("{zero:?}"),
    )?;

    let bytes_only = Hy4PhaseTelemetry {
        vram_bytes_moved: u64::MAX,
        ddr4_bytes_moved: u64::MAX,
        pcie_bytes_moved: u64::MAX,
        vcache_hits: 1,
        vcache_misses: 0,
        ..Hy4PhaseTelemetry::default()
    };
    let time_only = Hy4PhaseTelemetry {
        gpu_trunk_us: 1,
        cpu_moe_us: 1,
        pcie_dma_us: 1,
        kv_attn_us: 1,
        dfly2_us: 1,
        vcache_hits: 0,
        vcache_misses: 1,
        ..Hy4PhaseTelemetry::default()
    };
    let dfly_only = Hy4PhaseTelemetry {
        dfly2_us: 1_000_000,
        vram_bytes_moved: GDDR6_ROOFLINE_BPS as u64,
        ..Hy4PhaseTelemetry::default()
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        bytes_only.gddr6_roofline_util() == 0.0
            && bytes_only.ddr4_roofline_util() == 0.0
            && bytes_only.pcie_roofline_util() == 0.0
            && (bytes_only.vcache_hit_ratio() - 1.0).abs() < 1e-12
            && time_only.gddr6_roofline_util() == 0.0
            && time_only.ddr4_roofline_util() == 0.0
            && time_only.pcie_roofline_util() == 0.0
            && time_only.vcache_hit_ratio() == 0.0
            && (dfly_only.gddr6_roofline_util() - 1.0).abs() < 1e-6,
        "Hy4PhaseTelemetry zero-bytes/zero-time/dfly2 boundary ratios exact",
        || format!("dfly_util={}", dfly_only.gddr6_roofline_util()),
    )?;

    let mut checks = 2u64;
    let boundary_vals = [
        0u64,
        1,
        2,
        1_000,
        u64::MAX / 4,
        u64::MAX / 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    let pick_extreme = |r: &mut SimRng| -> Hy4PhaseTelemetry {
        let mut p = || boundary_vals[r.next_usize(boundary_vals.len())];
        Hy4PhaseTelemetry {
            prefill_tokens: p(),
            decode_tokens: p(),
            steps: p(),
            gpu_trunk_us: p(),
            cpu_moe_us: p(),
            pcie_dma_us: p(),
            kv_attn_us: p(),
            engram_us: p(),
            dfly2_us: p(),
            other_us: p(),
            vcache_hits: p(),
            vcache_misses: p(),
            vram_bytes_moved: p(),
            ddr4_bytes_moved: p(),
            pcie_bytes_moved: p(),
        }
    };

    for step in 0..32u64 {
        let a = pick_extreme(&mut rng);
        let b = pick_extreme(&mut rng);
        let mut ab = a;
        ab.add_assign(&b);
        let mut ba = b;
        ba.add_assign(&a);

        let exp_tot_a = a
            .gpu_trunk_us
            .saturating_add(a.cpu_moe_us)
            .saturating_add(a.pcie_dma_us)
            .saturating_add(a.kv_attn_us)
            .saturating_add(a.engram_us)
            .saturating_add(a.dfly2_us)
            .saturating_add(a.other_us);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 2,
            a.total_us() == exp_tot_a
                && ab == ba
                && ab.gpu_trunk_us == a.gpu_trunk_us.saturating_add(b.gpu_trunk_us)
                && ab.cpu_moe_us == a.cpu_moe_us.saturating_add(b.cpu_moe_us)
                && ab.pcie_dma_us == a.pcie_dma_us.saturating_add(b.pcie_dma_us)
                && ab.kv_attn_us == a.kv_attn_us.saturating_add(b.kv_attn_us)
                && ab.engram_us == a.engram_us.saturating_add(b.engram_us)
                && ab.dfly2_us == a.dfly2_us.saturating_add(b.dfly2_us)
                && ab.other_us == a.other_us.saturating_add(b.other_us)
                && ab.vcache_hits == a.vcache_hits.saturating_add(b.vcache_hits)
                && ab.vcache_misses == a.vcache_misses.saturating_add(b.vcache_misses)
                && ab.vram_bytes_moved == a.vram_bytes_moved.saturating_add(b.vram_bytes_moved)
                && ab.ddr4_bytes_moved == a.ddr4_bytes_moved.saturating_add(b.ddr4_bytes_moved)
                && ab.pcie_bytes_moved == a.pcie_bytes_moved.saturating_add(b.pcie_bytes_moved),
            "Hy4PhaseTelemetry extreme saturation add_assign and total_us never wrap",
            || format!("a={a:?} b={b:?} ab={ab:?}"),
        )?;

        for t in [a, b, ab] {
            let hr = t.vcache_hit_ratio();
            let g = t.gddr6_roofline_util();
            let d = t.ddr4_roofline_util();
            let p = t.pcie_roofline_util();
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 2,
                hr.is_finite()
                    && (0.0..=1.0).contains(&hr)
                    && g.is_finite()
                    && g >= 0.0
                    && d.is_finite()
                    && d >= 0.0
                    && p.is_finite()
                    && p >= 0.0,
                "Hy4PhaseTelemetry ratios always finite and non-negative under extreme bounds",
                || format!("hr={hr} g={g} d={d} p={p} t={t:?}"),
            )?;
        }
        checks += 1;
    }

    for step in 0..32u64 {
        let mask = (1u64 << 44) - 1;
        let a = Hy4PhaseTelemetry {
            prefill_tokens: rng.next_u64() & mask,
            decode_tokens: rng.next_u64() & mask,
            steps: rng.next_u64() & mask,
            gpu_trunk_us: rng.next_u64() & mask,
            cpu_moe_us: rng.next_u64() & mask,
            pcie_dma_us: rng.next_u64() & mask,
            kv_attn_us: rng.next_u64() & mask,
            engram_us: rng.next_u64() & mask,
            dfly2_us: rng.next_u64() & mask,
            other_us: rng.next_u64() & mask,
            vcache_hits: rng.next_u64() & mask,
            vcache_misses: rng.next_u64() & mask,
            vram_bytes_moved: rng.next_u64() & mask,
            ddr4_bytes_moved: rng.next_u64() & mask,
            pcie_bytes_moved: rng.next_u64() & mask,
        };
        let b = Hy4PhaseTelemetry {
            prefill_tokens: rng.next_u64() & mask,
            decode_tokens: rng.next_u64() & mask,
            steps: rng.next_u64() & mask,
            gpu_trunk_us: rng.next_u64() & mask,
            cpu_moe_us: rng.next_u64() & mask,
            pcie_dma_us: rng.next_u64() & mask,
            kv_attn_us: rng.next_u64() & mask,
            engram_us: rng.next_u64() & mask,
            dfly2_us: rng.next_u64() & mask,
            other_us: rng.next_u64() & mask,
            vcache_hits: rng.next_u64() & mask,
            vcache_misses: rng.next_u64() & mask,
            vram_bytes_moved: rng.next_u64() & mask,
            ddr4_bytes_moved: rng.next_u64() & mask,
            pcie_bytes_moved: rng.next_u64() & mask,
        };
        let mut c = a;
        c.add_assign(&b);
        let mut id_check = a;
        id_check.add_assign(&zero);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 40,
            id_check == a && c.total_us() == a.total_us() + b.total_us(),
            "Hy4PhaseTelemetry exact non-overflowing additivity and zero identity",
            || format!("c_tot={} a+b={}", c.total_us(), a.total_us() + b.total_us()),
        )?;

        let exp_hr = if c.vcache_hits + c.vcache_misses == 0 {
            0.0
        } else {
            c.vcache_hits as f64 / (c.vcache_hits + c.vcache_misses) as f64
        };
        let gpu_us = c.gpu_trunk_us + c.kv_attn_us + c.dfly2_us;
        let exp_g = if gpu_us == 0 || c.vram_bytes_moved == 0 {
            0.0
        } else {
            (c.vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6) / GDDR6_ROOFLINE_BPS
        };
        let exp_d = if c.cpu_moe_us == 0 || c.ddr4_bytes_moved == 0 {
            0.0
        } else {
            (c.ddr4_bytes_moved as f64) / ((c.cpu_moe_us as f64) * 1e-6) / DDR4_ROOFLINE_BPS
        };
        let exp_p = if c.pcie_dma_us == 0 || c.pcie_bytes_moved == 0 {
            0.0
        } else {
            (c.pcie_bytes_moved as f64) / ((c.pcie_dma_us as f64) * 1e-6) / PCIE_ROOFLINE_BPS
        };
        check_close_f64(SUITE, scenario, seed, step + 40, "hy4 vcache_hit_ratio", c.vcache_hit_ratio(), exp_hr, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "hy4 gddr6_roofline_util", c.gddr6_roofline_util(), exp_g, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "hy4 ddr4_roofline_util", c.ddr4_roofline_util(), exp_d, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "hy4 pcie_roofline_util", c.pcie_roofline_util(), exp_p, 1e-12, 1e-12)?;
        checks += 1;
    }

    Ok(checks)
}

fn simulate_dfly_conf_prefix(confs: &[f32], threshold: f32, k_req: usize) -> usize {
    let conf_enabled = threshold > 0.0;
    let mut drafted = 0usize;
    for j in 1..=k_req {
        if conf_enabled {
            let conf_val = confs[j - 1];
            if !dfly_should_accept_conf(conf_val, threshold) {
                break;
            }
        }
        drafted += 1;
    }
    drafted
}

pub(super) fn run_hy4_w4_dfly_conf_and_schedule_mode_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w4_dfly_conf_and_schedule_mode_diff";
    let mut rng = SimRng::new(seed ^ 0x4744_000E);
    let mut checks = 0u64;

    let thresholds: [f32; 13] = [
        -1.0,
        -0.0,
        0.0,
        1e-6,
        0.15,
        0.35,
        0.50,
        0.70,
        0.90,
        1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let edge_confs: [f32; 8] = [
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.0,
        1.05,
        f32::NAN,
        f32::INFINITY,
    ];

    for (ti, &thr) in thresholds.iter().enumerate() {
        let mut conf_grid: Vec<f32> = Vec::with_capacity(115);
        conf_grid.extend_from_slice(&edge_confs);
        conf_grid.push(f32::NEG_INFINITY);
        for step in 0..=100usize {
            conf_grid.push((step as f32) / 100.0);
        }
        if thr.is_finite() && thr > 0.0 {
            let bits = thr.to_bits();
            conf_grid.push(thr);
            if bits > 0 {
                conf_grid.push(f32::from_bits(bits - 1));
            }
            if bits < u32::MAX {
                conf_grid.push(f32::from_bits(bits + 1));
            }
        }
        for &c in &conf_grid {
            let got = dfly_should_accept_conf(c, thr);
            let exp = if !thr.is_finite() || thr <= 0.0 {
                true
            } else {
                c.is_finite() && c >= thr
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                ti as u64,
                got == exp,
                "dfly_should_accept_conf matches exact threshold and NaN/Inf oracle",
                || format!("thr={thr} conf={c} got={got} exp={exp}"),
            )?;
        }
        if thr.is_finite() && thr > 0.0 {
            for s in 0..100usize {
                let c_lo = (s as f32) / 100.0;
                let c_hi = ((s + 1) as f32) / 100.0;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + ti as u64,
                    !dfly_should_accept_conf(c_lo, thr) || dfly_should_accept_conf(c_hi, thr),
                    "dfly_should_accept_conf is monotone non-decreasing in conf",
                    || format!("thr={thr} c_lo={c_lo} c_hi={c_hi}"),
                )?;
            }
        }
    }
    checks += 2;

    for thr in [0.25f32, 0.35, 0.50, 0.70, 0.80] {
        let low_j1_high_tail = [thr - 0.01, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99];
        let nan_j1_high_tail = [f32::NAN, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99];
        let high_4 = [0.95f32, 0.92, 0.88, 0.82];
        for k_req in 1..=8usize {
            let d_low = simulate_dfly_conf_prefix(&low_j1_high_tail, thr, k_req);
            let d_nan = simulate_dfly_conf_prefix(&nan_j1_high_tail, thr, k_req);
            check_invariant(
                SUITE,
                scenario,
                seed,
                40 + k_req as u64,
                d_low == 0 && d_nan == 0,
                "j==1 confidence gating rejects low-confidence and NaN single-token drafts to block k=1 net-loss verifies",
                || format!("thr={thr} k_req={k_req} d_low={d_low} d_nan={d_nan}"),
            )?;
        }
        let d_max4 = simulate_dfly_conf_prefix(&high_4, thr, 4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            50,
            d_max4 == 4,
            "high-confidence sequence up to max_k=4 accepts all 4 tokens",
            || format!("thr={thr} d_max4={d_max4}"),
        )?;

        for k_req in 1..=8usize {
            for break_at in 0..=k_req {
                let mut seq = [0.0f32; 8];
                for j in 0..k_req {
                    seq[j] = if j < break_at {
                        (thr + 0.05).min(1.0)
                    } else if j == break_at && (seed as usize + j) % 3 == 0 {
                        f32::NAN
                    } else {
                        (thr - 0.05).max(0.0)
                    };
                }
                let got_k = simulate_dfly_conf_prefix(&seq, thr, k_req);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    60 + (k_req * 16 + break_at) as u64,
                    got_k == break_at,
                    "dfly_should_accept_conf stops at exact first failing j in 1..=8",
                    || format!("thr={thr} k_req={k_req} break_at={break_at} got_k={got_k}"),
                )?;
            }
        }
    }

    for k_req in 1..=8usize {
        let all_zero = [0.0f32; 8];
        let all_nan = [f32::NAN; 8];
        check_invariant(
            SUITE,
            scenario,
            seed,
            190 + k_req as u64,
            simulate_dfly_conf_prefix(&all_zero, 0.0, k_req) == k_req
                && simulate_dfly_conf_prefix(&all_nan, 0.0, k_req) == k_req
                && simulate_dfly_conf_prefix(&all_zero, -0.5, k_req) == k_req,
            "non-positive threshold disables confidence gating across j=1..=8",
            || format!("k_req={k_req}"),
        )?;
    }

    for case in 0..32u64 {
        let k_req = rng.range_usize(1, 8);
        let thr = if rng.chance(1, 5) {
            0.0
        } else {
            0.05 + rng.next_f32() * 0.90
        };
        let mut seq = [0.0f32; 8];
        for j in 0..k_req {
            seq[j] = if rng.chance(1, 12) {
                f32::NAN
            } else {
                rng.next_f32()
            };
        }
        let got_k = simulate_dfly_conf_prefix(&seq, thr, k_req);
        let exp_k = if thr <= 0.0 {
            k_req
        } else {
            seq[..k_req]
                .iter()
                .take_while(|&&c| c.is_finite() && c >= thr)
                .count()
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + case,
            got_k == exp_k && got_k <= k_req,
            "randomized j=1..=8 dfly_should_accept_conf prefix matches oracle",
            || format!("k_req={k_req} thr={thr} got={got_k} exp={exp_k}"),
        )?;
    }
    checks += 3;

    let thread_counts: [usize; 12] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64];
    for &nt in &thread_counts {
        let thr = nt.max(1).saturating_mul(3);
        check_invariant(
            SUITE,
            scenario,
            seed,
            300 + nt as u64,
            decode_schedule_mode(0, nt) == DecodeScheduleMode::SuperblockAligned
                && decode_schedule_mode(thr - 1, nt) == DecodeScheduleMode::SuperblockAligned
                && decode_schedule_mode(thr, nt) == DecodeScheduleMode::WholeExpert
                && decode_schedule_mode(thr + 1, nt) == DecodeScheduleMode::WholeExpert
                && decode_schedule_mode(512, nt) == DecodeScheduleMode::WholeExpert,
            "decode_schedule_mode switches cleanly at exact nact == 3 * n_threads.max(1) boundary",
            || format!("nt={nt} thr={thr}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        390,
        decode_schedule_mode(35, 12) == DecodeScheduleMode::SuperblockAligned
            && decode_schedule_mode(36, 12) == DecodeScheduleMode::WholeExpert
            && decode_schedule_mode(usize::MAX - 1, usize::MAX)
                == DecodeScheduleMode::SuperblockAligned
            && decode_schedule_mode(usize::MAX, usize::MAX) == DecodeScheduleMode::WholeExpert
            && decode_schedule_mode(usize::MAX, 12) == DecodeScheduleMode::WholeExpert,
        "decode_schedule_mode matches 12-thread boundary (35 vs 36) and saturates safely at usize::MAX",
        || "boundary/saturation mismatch".to_string(),
    )?;
    for case in 0..32u64 {
        let nt = rng.range_usize(0, 64);
        let nact = rng.range_usize(0, 256);
        let m = decode_schedule_mode(nact, nt);
        let exp = if nact >= nt.max(1) * 3 {
            DecodeScheduleMode::WholeExpert
        } else {
            DecodeScheduleMode::SuperblockAligned
        };
        let m_more_act = decode_schedule_mode(nact + 1, nt);
        let m_more_thr = decode_schedule_mode(nact, nt + 1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            400 + case,
            m == exp
                && (m != DecodeScheduleMode::WholeExpert
                    || m_more_act == DecodeScheduleMode::WholeExpert)
                && (m != DecodeScheduleMode::SuperblockAligned
                    || m_more_thr == DecodeScheduleMode::SuperblockAligned),
            "decode_schedule_mode satisfies exact threshold, monotonicity in nact, and anti-monotonicity in n_threads",
            || format!("nt={nt} nact={nact} m={m:?} exp={exp:?}"),
        )?;
    }
    checks += 2;

    Ok(checks)
}

pub(super) fn run_hy4_w8_dfly_adaptive_controller_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w8_dfly_adaptive_controller_dst";
    let mut rng = SimRng::new(seed ^ 0x4748_DF12);
    let mut checks = 0u64;

    let mut det = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.55,
        true,
    );
    let act_det = det.plan_pre_draft(0, &[1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5], 6, DFLY_KMAX);
    let j1_det = det.decide_after_j1(0.60, 3);
    let j1_det_abort = det.decide_after_j1(0.40, 3);
    let k_det = det.select_post_draft_k(&[0.80, 0.60, 0.40, 0.90]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        act_det == DflyPreDraftAction::RunDfly { k_req: 3, min_conf_j1: 0.55 }
            && !j1_det.abort_all
            && j1_det.lm_head_rows == 3
            && j1_det_abort.abort_all
            && j1_det_abort.lm_head_rows == 0
            && k_det == 2,
        "DflyAdaptiveController deterministic freeze preserves exact legacy threshold behavior",
        || format!("act={act_det:?} j1={j1_det:?} ab={j1_det_abort:?} k={k_det}"),
    )?;
    checks += 1;

    let mut ctrl = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.45,
        false,
    );
    let rep_hist = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30, 40, 50, 60];
    let suf_act = ctrl.plan_pre_draft(1, &rep_hist, 70, DFLY_KMAX);
    let suf_ok = matches!(suf_act, DflyPreDraftAction::SuffixDraft(sm) if sm.len >= 1 && sm.tokens[0] == 80);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        suf_ok && ctrl.suffix_drafts_total == 1,
        "DflyAdaptiveController triggers SuffixDraft cascade on >=6-token repeating suffix",
        || format!("suf_act={suf_act:?} total={}", ctrl.suffix_drafts_total),
    )?;

    ctrl.reset_slot(1);
    for _ in 0..8 {
        ctrl.observe_step(3, 0, &[0.55, 0.50, 0.48], 4, 48.0, 3.0, 3.6, false);
    }
    let skip_act = ctrl.plan_pre_draft(1, &[1, 2, 3, 4], 5, DFLY_KMAX);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        skip_act == DflyPreDraftAction::Skip && ctrl.entropy_skips_total >= 1,
        "DflyAdaptiveController gates off drafting via entropy/zero-accept cooldown",
        || format!("skip_act={skip_act:?} skips={}", ctrl.entropy_skips_total),
    )?;

    let mut ctrl2 = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.30,
        false,
    );
    for _ in 0..6 {
        ctrl2.observe_step(1, 1, &[0.90], 1, 30.0, 2.0, 0.3, false);
        ctrl2.observe_step(1, 1, &[0.90], 2, 42.0, 2.0, 0.3, false);
        ctrl2.observe_step(2, 2, &[0.90, 0.90], 3, 95.0, 2.0, 0.3, false);
    }
    let dec_abort_low = ctrl2.decide_after_j1(0.25, 3);
    let dec_abort_roi = ctrl2.decide_after_j1(0.32, 3);
    let dec_one_row = ctrl2.decide_after_j1(0.85, 3);
    let k_hi = ctrl2.select_post_draft_k(&[0.95, 0.92, 0.90]);
    let k_lo = ctrl2.select_post_draft_k(&[0.20, 0.95]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        dec_abort_low.abort_all
            && dec_abort_roi.abort_all
            && !dec_one_row.abort_all
            && dec_one_row.lm_head_rows == 1
            && k_hi >= 1
            && k_lo == 0,
        "decide_after_j1 enforces threshold abort, ROI abort, and 1-row lm_head cap; select_post_draft_k respects cost curve",
        || format!("low={dec_abort_low:?} roi={dec_abort_roi:?} one={dec_one_row:?} k_hi={k_hi} k_lo={k_lo}"),
    )?;

    for c in 2..=4usize {
        let thr = ctrl2.min_batched_k1_conf(c, 0.8 + rng.next_f32() * 1.5);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + c as u64,
            thr.is_finite() && (0.45..=0.95).contains(&thr),
            "min_batched_k1_conf returns finite clamped threshold in [0.45, 0.95]",
            || format!("c={c} thr={thr}"),
        )?;
    }
    checks += 4;
    Ok(checks)
}

pub(super) fn run_hy4_w9a_dfly_isolation_and_roi_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w9a_dfly_cost_isolation_and_batched_roi_dst";
    let mut rng = SimRng::new(seed ^ 0x4749_DF12);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DFLY_SINGLE_MAX_VERIFY_M == 6
            && (DFLY_J1_SINGLE_ROW_MIN_P1 - 0.45).abs() < 1e-6
            && DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS[1] == 1.0
            && DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS[8] > DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS[4],
        "Wave-9A DFly2 constants match single-slot M<=6 cap and monotonic batched priors",
        || {
            format!(
                "max_m={DFLY_SINGLE_MAX_VERIFY_M} p1={DFLY_J1_SINGLE_ROW_MIN_P1} priors={DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS:?}"
            )
        },
    )?;
    checks += 1;

    let mut ctrl = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.40,
        false,
    );
    let single_ms = [0.0f32, 31.0, 41.0, 50.0, 60.0, 68.0, 76.0];
    for _ in 0..8 {
        for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
            ctrl.observe_single_verify_ms(m, single_ms[m]);
        }
        ctrl.cost_tracker.observe_draft_ms(3.0);
    }
    let mut single_snap = [0u32; DFLY_SINGLE_MAX_VERIFY_M + 1];
    for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
        single_snap[m] = ctrl.single_cost_tracker().cost_ms(m).to_bits();
    }
    let batched_m4_before = ctrl.batched_cost_tracker().cost_ms(4);
    for _ in 0..12 {
        ctrl.observe_batched_verify_ms(4, 92.0 + rng.next_f32() * 4.0);
        ctrl.observe_batched_verify_ms(6, 124.0 + rng.next_f32() * 4.0);
        ctrl.observe_batched_verify_ms(8, 158.0 + rng.next_f32() * 6.0);
        ctrl.observe_single_verify_ms(7, 210.0);
        ctrl.observe_single_verify_ms(8, 260.0);
    }
    let mut single_isolated = true;
    for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
        if ctrl.single_cost_tracker().cost_ms(m).to_bits() != single_snap[m] {
            single_isolated = false;
        }
    }
    let batched_m4_after = ctrl.batched_cost_tracker().cost_ms(4);
    let k_after_batch = ctrl.select_post_draft_k(&[0.86, 0.84, 0.82, 0.80, 0.78]);
    let single_m1_before = ctrl.single_cost_tracker().cost_ms(1);
    let batched_m1_before = ctrl.batched_cost_tracker().cost_ms(1);
    for _ in 0..6 {
        ctrl.observe_single_verify_ms(1, 28.0);
    }
    let m1_synced = ctrl.single_cost_tracker().cost_ms(1) < single_m1_before
        && ctrl.batched_cost_tracker().cost_ms(1) < batched_m1_before
        && (ctrl.single_cost_tracker().cost_ms(1) - ctrl.batched_cost_tracker().cost_ms(1)).abs()
            < 1e-4;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        single_isolated
            && batched_m4_after > batched_m4_before
            && batched_m4_after > ctrl.single_cost_tracker().cost_ms(4) + 15.0
            && k_after_batch >= 3
            && m1_synced,
        "single_cost_tracker is strictly isolated from c>=2 batched verify_ms and m>6 while m=1 anchors both trackers",
        || {
            format!(
                "iso={single_isolated} bm4=({batched_m4_before:.2}->{batched_m4_after:.2}) sm4={:.2} k={k_after_batch} m1_sync={m1_synced}",
                ctrl.single_cost_tracker().cost_ms(4)
            )
        },
    )?;
    checks += 1;

    let mut j1_ctrl = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.40,
        false,
    );
    for _ in 0..6 {
        for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
            j1_ctrl.observe_single_verify_ms(m, single_ms[m]);
        }
        j1_ctrl.cost_tracker.observe_draft_ms(3.0);
    }
    let dec_hi = j1_ctrl.decide_after_j1(0.75, 5);
    let dec_top = j1_ctrl.decide_after_j1(0.92, 5);
    let dec_mid = j1_ctrl.decide_after_j1(0.42, 5);
    let mut ab_ok = true;
    for _ in 0..3 {
        let ab = j1_ctrl.decide_after_j1(0.20, 5);
        if !ab.abort_all || ab.lm_head_rows != 0 {
            ab_ok = false;
        }
    }
    let skip1 = j1_ctrl.plan_pre_draft(7, &[1, 2, 3, 4], 5, DFLY_KMAX);
    let skip2 = j1_ctrl.plan_pre_draft(7, &[1, 2, 3, 4, 5], 6, DFLY_KMAX);
    let rec3 = j1_ctrl.plan_pre_draft(7, &[1, 2, 3, 4, 5, 6], 7, DFLY_KMAX);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        !dec_hi.abort_all
            && dec_hi.lm_head_rows >= 2
            && !dec_top.abort_all
            && dec_top.lm_head_rows == 5
            && !dec_mid.abort_all
            && dec_mid.lm_head_rows == 1
            && ab_ok
            && j1_ctrl.j1_aborts_total == 3
            && skip1 == DflyPreDraftAction::Skip
            && skip2 == DflyPreDraftAction::Skip
            && matches!(rec3, DflyPreDraftAction::RunDfly { k_req, .. } if k_req >= 1),
        "decide_after_j1 graduates rows across p1>=0.45..0.92, caps to 1 row when p1<0.45, and 3 consecutive j1 aborts trigger 2-step skip + recovery",
        || {
            format!(
                "hi={dec_hi:?} top={dec_top:?} mid={dec_mid:?} ab_ok={ab_ok} aborts={} s1={skip1:?} s2={skip2:?} r3={rec3:?}",
                j1_ctrl.j1_aborts_total
            )
        },
    )?;
    checks += 1;

    let mut det_ctrl = DflyAdaptiveController::new(3, 5, 0.40, true);
    let det_disallowed = (2..=4).all(|c| !det_ctrl.allow_batched_dfly(c));
    let mut roi_ctrl = DflyAdaptiveController::new(3, 5, 0.40, false);
    let oob_disallowed = !roi_ctrl.allow_batched_dfly(0)
        && !roi_ctrl.allow_batched_dfly(1)
        && !roi_ctrl.allow_batched_dfly(5);
    let init_allowed = (2..=4).all(|c| roi_ctrl.allow_batched_dfly(c));
    for _ in 0..8 {
        roi_ctrl.observe_batched_verify_ms(4, 80.0);
    }
    for _ in 0..5 {
        roi_ctrl.observe_batched_spec_outcome(4, 8, 132.0, 6.0, 4, 1);
    }
    let bad_gain = roi_ctrl.batched_net_gain_ms_per_tok(4);
    let mut cd_skips = 0usize;
    for _ in 0..8 {
        if !roi_ctrl.allow_batched_dfly(4) {
            cd_skips += 1;
        }
    }
    let clean_probe = roi_ctrl.allow_batched_dfly(4);
    for _ in 0..6 {
        roi_ctrl.observe_batched_spec_outcome(4, 7, 90.0, 1.5, 4, 3);
    }
    let good_gain = roi_ctrl.batched_net_gain_ms_per_tok(4);
    let stays_allowed = roi_ctrl.allow_batched_dfly(4);
    let suf_thr_ok = (2..=4).all(|c| {
        let p = roi_ctrl.batched_suffix_min_accept(c);
        p.is_finite() && (0.35..=0.96).contains(&p)
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        det_disallowed
            && oob_disallowed
            && init_allowed
            && bad_gain < -0.05
            && cd_skips == 8
            && roi_ctrl.batched_dfly_roi_skips >= 8
            && clean_probe
            && good_gain > 0.0
            && stays_allowed
            && suf_thr_ok,
        "allow_batched_dfly enforces deterministic/bounds guards, enters 8-step cooldown on negative ROI, resets on clean probe, and stays active on positive ROI",
        || {
            format!(
                "det={det_disallowed} oob={oob_disallowed} init={init_allowed} bad={bad_gain:.3} cd={cd_skips} skips={} probe={clean_probe} good={good_gain:.3} stay={stays_allowed}",
                roi_ctrl.batched_dfly_roi_skips
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

pub(super) fn run_hy4_w10a_dfly_and_vram_alias_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w10a_dfly_slope2_graduated_j1_cold_guard_and_vram_alias_dst";
    let mut rng = SimRng::new(seed ^ 0x474A_10A1);
    let mut checks = 0u64;
    let mut trace_hash = 0x5A10_474Au64 ^ seed;
    let fold_u64 = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01B3);
    };

    let ctrl_def = DflyLoopCtrl::default();
    let out_def = DflyLoopOut::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DFLY_TOPN_CANDS == 64
            && DFLY_WAVE10_BASE_MAX_K == 3
            && DFLY_LOOP_CTRL_BYTES == 48
            && core::mem::size_of::<DflyLoopCtrl>() == 48
            && DFLY_LOOP_OUT_BYTES == 3680
            && core::mem::size_of::<DflyLoopOut>() == 3680
            && DFLY_LOOP_OUT_GREEDY_BYTES == 64
            && ctrl_def.u_draws.iter().all(|&u| u < 0.0)
            && out_def.stop_flag == 0
            && out_def.draft_n == 0
            && (DFLY_HY4_VERIFY_PRIOR_RATIOS[2] - 1.38).abs() < 1e-6
            && (DFLY_HY4_SHARE_SLOPE_CURVE[2] - 1.00).abs() < 1e-6
            && (2..VERIFY_COST_MAX_M)
                .all(|k| DFLY_HY4_SHARE_SLOPE_CURVE[k + 1] > DFLY_HY4_SHARE_SLOPE_CURVE[k]),
        "Wave-10 DFly2 loop ABI (48 B ctrl / 3680 B out / 64 B greedy prefix) and empirical priors match contract",
        || {
            format!(
                "topn={DFLY_TOPN_CANDS} ctrl={DFLY_LOOP_CTRL_BYTES} out={DFLY_LOOP_OUT_BYTES}"
            )
        },
    )?;
    checks += 1;

    let mut ctrl_96 = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.30,
        false,
    );
    let mut ctrl_128 = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.30,
        false,
    );
    for _ in 0..3 {
        ctrl_96.observe_single_verify_ms(1, 29.64);
        ctrl_96.observe_single_verify_ms(2, 40.014);
        ctrl_128.observe_single_verify_ms(1, 37.65);
        ctrl_128.observe_single_verify_ms(2, 54.216);
    }
    let s2_96 = (ctrl_96.single_cost_tracker().ema_ms[2] / ctrl_96.single_cost_tracker().ema_ms[1]
        - 1.0)
        .clamp(0.22, 0.45);
    let s2_128 = (ctrl_128.single_cost_tracker().ema_ms[2]
        / ctrl_128.single_cost_tracker().ema_ms[1]
        - 1.0)
        .clamp(0.22, 0.45);
    let mut slope_ok = (s2_96 - 0.35).abs() < 1e-4 && (s2_128 - 0.44).abs() < 1e-4;
    for k in 3..=VERIFY_COST_MAX_M {
        let exp96 = 1.0 + s2_96 * DFLY_HY4_SHARE_SLOPE_CURVE[k];
        let exp128 = 1.0 + s2_128 * DFLY_HY4_SHARE_SLOPE_CURVE[k];
        let got96 = ctrl_96.single_cost_tracker().prior_ratios[k];
        let got128 = ctrl_128.single_cost_tracker().prior_ratios[k];
        let ema96 = ctrl_96.single_cost_tracker().ema_ms[k];
        let ema128 = ctrl_128.single_cost_tracker().ema_ms[k];
        if (got96 - exp96).abs() > 1e-5
            || (got128 - exp128).abs() > 1e-5
            || (ema96 - ctrl_96.single_cost_tracker().ema_ms[1] * exp96).abs() > 1e-3
            || (ema128 - ctrl_128.single_cost_tracker().ema_ms[1] * exp128).abs() > 1e-3
            || got128 <= got96
        {
            slope_ok = false;
        }
        fold_u64(&mut trace_hash, got96.to_bits() as u64 ^ ((got128.to_bits() as u64) << 16));
    }
    let sq96_band_ok = (ctrl_96.single_cost_tracker().prior_ratios[6] - 2.55).abs() < 0.02
        && (ctrl_128.single_cost_tracker().prior_ratios[6] - 2.94).abs() < 0.02;

    for _ in 0..3 {
        ctrl_96.observe_single_verify_ms(4, 58.0);
    }
    let p4_locked = ctrl_96.single_cost_tracker().prior_ratios[4];
    let e4_before_nonstale = ctrl_96.single_cost_tracker().ema_ms[4];
    ctrl_96.observe_single_verify_ms(2, 43.0);
    let locked_preserved = (ctrl_96.single_cost_tracker().prior_ratios[4] - p4_locked).abs() < 1e-7
        && (ctrl_96.single_cost_tracker().ema_ms[4] - e4_before_nonstale).abs() < 1e-5;

    let mut ctrl_relax = DflyAdaptiveController::new(3, 5, 0.30, false);
    for _ in 0..3 {
        ctrl_relax.observe_single_verify_ms(1, 30.0);
        ctrl_relax.observe_single_verify_ms(2, 40.5);
        ctrl_relax.observe_single_verify_ms(3, 72.0);
    }
    let p3_relax_locked = ctrl_relax.single_cost_tracker().prior_ratios[3];
    let e3_stale_before = ctrl_relax.single_cost_tracker().ema_ms[3];
    for _ in 0..4 {
        ctrl_relax.observe_single_verify_ms(1, 30.0);
        ctrl_relax.observe_single_verify_ms(2, 40.5);
    }
    let e3_stale_after = ctrl_relax.single_cost_tracker().ema_ms[3];
    let stale_relax_ok = e3_stale_after < e3_stale_before - 5.0
        && (ctrl_relax.single_cost_tracker().prior_ratios[3] - p3_relax_locked).abs() < 1e-7;

    let mut ctrl_lo = DflyAdaptiveController::new(3, 5, 0.30, false);
    let mut ctrl_hi = DflyAdaptiveController::new(3, 5, 0.30, false);
    for _ in 0..3 {
        ctrl_lo.observe_single_verify_ms(1, 30.0);
        ctrl_lo.observe_single_verify_ms(2, 31.0);
        ctrl_hi.observe_single_verify_ms(1, 30.0);
        ctrl_hi.observe_single_verify_ms(2, 60.0);
    }
    let clamp_ok = (ctrl_lo.single_cost_tracker().prior_ratios[3] - (1.0 + 0.22 * 1.94)).abs()
        < 1e-4
        && (ctrl_hi.single_cost_tracker().prior_ratios[3] - (1.0 + 0.45 * 1.94)).abs() < 1e-4;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        slope_ok && sq96_band_ok && locked_preserved && stale_relax_ok && clamp_ok,
        "DflyAdaptiveController auto-scales unobserved prior_ratios[3..=8] from live slope_2 in [0.22, 0.45], locks observed prior_ratios, and relaxes stale cold ema_ms[k>2] > 1.12*target_k",
        || {
            format!(
                "slope={slope_ok} band={sq96_band_ok} lock={locked_preserved} relax={stale_relax_ok}({e3_stale_before:.1}->{e3_stale_after:.1}) clamp={clamp_ok} s2=({s2_96:.3},{s2_128:.3}) p6=({:.3},{:.3})",
                ctrl_96.single_cost_tracker().prior_ratios[6],
                ctrl_128.single_cost_tracker().prior_ratios[6]
            )
        },
    )?;
    checks += 1;

    let mut ctrl_grad = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.40,
        false,
    );
    let grad_ms = [0.0f32, 30.0, 40.5, 51.0, 60.3, 68.7, 76.2];
    for _ in 0..8 {
        for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
            ctrl_grad.observe_single_verify_ms(m, grad_ms[m]);
        }
        ctrl_grad.cost_tracker.observe_draft_ms(1.6);
    }
    let pre_act = ctrl_grad.plan_pre_draft(0, &[1, 2, 3, 4], 5, DFLY_KMAX);
    let pre_ok = matches!(
        pre_act,
        DflyPreDraftAction::RunDfly { k_req: 3, min_conf_j1 } if (min_conf_j1 - 0.32).abs() < 1e-6
    );
    let mut ctrl_probe = DflyAdaptiveController::new(3, 5, 0.40, false);
    for _ in 0..8 {
        ctrl_probe.entropy_gate.observe_entropy(0.70);
        ctrl_probe.entropy_gate.observe_spec_outcome(4, 4);
    }
    let probe_act = ctrl_probe.plan_pre_draft(1, &[10, 20, 30, 40], 50, DFLY_KMAX);
    let probe_ok = matches!(probe_act, DflyPreDraftAction::RunDfly { k_req: 5, .. });

    let ab_raw = ctrl_grad.decide_after_j1(0.30, 5);
    let ab_roi = ctrl_grad.decide_after_j1(0.35, 5);
    let warm_unlock = ctrl_grad.decide_after_j1(0.68, 3);
    let mut seen_rows = BTreeSet::new();
    let mut prev_rows = 0usize;
    let mut mono_rows = true;
    for c_i in 40..=95usize {
        let conf = (c_i as f32) / 100.0;
        let dec = ctrl_grad.decide_after_j1(conf, 5);
        if dec.abort_all || dec.lm_head_rows < prev_rows || dec.lm_head_rows > 5 {
            mono_rows = false;
        }
        prev_rows = dec.lm_head_rows;
        seen_rows.insert(dec.lm_head_rows);
        fold_u64(&mut trace_hash, ((c_i as u64) << 8) | (dec.lm_head_rows as u64));
    }
    let all_five_populated = (1..=5usize).all(|k| seen_rows.contains(&k));
    let k_boot = ctrl_grad.select_post_draft_k(&[0.78, 0.68, 0.65]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        pre_ok
            && probe_ok
            && ab_raw.abort_all
            && ab_roi.abort_all
            && !warm_unlock.abort_all
            && warm_unlock.lm_head_rows >= 2
            && mono_rows
            && all_five_populated
            && k_boot >= 2,
        "Stage 10F plan_pre_draft keeps base k_req=3 with raw_floor=0.32, expands to 5 at H<0.85, enforces strict raw+ROI j1 abort, unlocks warm lm_head_rows>=2 at p1=0.68, graduates k=1..=5, and bootstraps cold tail",
        || {
            format!(
                "pre={pre_ok} probe={probe_ok} ab=({},{}) warm=({},{}) mono={mono_rows} seen={seen_rows:?} boot={k_boot}",
                ab_raw.abort_all, ab_roi.abort_all, warm_unlock.abort_all, warm_unlock.lm_head_rows
            )
        },
    )?;
    checks += 1;

    let mut ctrl_cold = DflyAdaptiveController::new(3, 5, 0.30, false);
    for step_i in 0..4usize {
        ctrl_cold.observe_batched_spec_outcome(4, 6, 123.0, 1.5, 2, 1);
        if step_i == 1 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                3,
                ctrl_cold.needs_batched_baseline_probe(4),
                "needs_batched_baseline_probe triggers after 2 batched spec outcomes without real M=4 baseline",
                || {
                    format!(
                        "base_s={} spec_s={}",
                        ctrl_cold.batched_cost_tracker().samples[4],
                        ctrl_cold.batched_spec_samples[4]
                    )
                },
            )?;
        }
    }
    let cold_not_tripped = ctrl_cold.batched_cost_tracker().samples[4] == 0
        && ctrl_cold.batched_dfly_cooldown[4] == 0
        && ctrl_cold.allow_batched_dfly(4);

    let mut ctrl_cat = DflyAdaptiveController::new(3, 5, 0.30, false);
    for _ in 0..4 {
        ctrl_cat.observe_batched_spec_outcome(4, 6, 150.0, 2.0, 2, 1);
    }
    let cat_cd = ctrl_cat.batched_dfly_cooldown[4];

    for _ in 0..2 {
        ctrl_cold.observe_batched_verify_ms(4, 92.0);
    }
    let probe_cleared = !ctrl_cold.needs_batched_baseline_probe(4);
    ctrl_cold.observe_batched_spec_outcome(4, 6, 123.0, 1.5, 2, 1);
    let tier1_cd = ctrl_cold.batched_dfly_cooldown[4];
    let mut tier1_skips = 0usize;
    for _ in 0..4 {
        if !ctrl_cold.allow_batched_dfly(4) {
            tier1_skips += 1;
        }
    }
    let tier1_rec = ctrl_cold.allow_batched_dfly(4);

    for _ in 0..6 {
        ctrl_cold.observe_batched_spec_outcome(4, 8, 160.0, 2.0, 4, 1);
    }
    let tier2_cd = ctrl_cold.batched_dfly_cooldown[4];
    ctrl_cold.observe_batched_conf(0.50, true);
    let marg_conf = ctrl_cold.min_batched_k1_marginal_conf(4, 5);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        cold_not_tripped
            && cat_cd == 4
            && probe_cleared
            && tier1_cd == 4
            && tier1_skips == 4
            && tier1_rec
            && tier2_cd == 8
            && marg_conf.is_finite()
            && (0.42..=0.72).contains(&marg_conf),
        "c4 cold-prior baseline guard prevents premature 1.03x trip until samples[4]>=2, enforces 1.18x catastrophic guard and 1.03x->4 / 1.12x->8 tiered cooldown",
        || {
            format!(
                "cold={cold_not_tripped} cat_cd={cat_cd} clr={probe_cleared} t1=({tier1_cd},{tier1_skips},{tier1_rec}) t2={tier2_cd} mc={marg_conf:.3}"
            )
        },
    )?;
    checks += 2;

    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * MIB;
    let res_96_off = compute_hy4_runtime_reserve_bytes(false, 84 * GIB);
    let res_96_dfly = compute_hy4_runtime_reserve_bytes(true, 84 * GIB);
    let res_128_off = compute_hy4_runtime_reserve_bytes(false, 113 * GIB);
    let res_128_dfly = compute_hy4_runtime_reserve_bytes(true, 113 * GIB);
    let exp_128_extra = (113 - VRAM_PINNED_ARENA_BASE_GIB) * VRAM_PINNED_ARENA_PER_GIB_BYTES;
    let mut res_mono = true;
    let mut prev_r = 0usize;
    for gib in (0..=160usize).step_by(8) {
        let r = compute_hy4_runtime_reserve_bytes(false, gib * GIB);
        if r < prev_r {
            res_mono = false;
        }
        prev_r = r;
    }
    let plan_128_dfly = plan_hy4_vram_budget(&Hy4VramBudgetInput {
        trunk_bytes: 7_002 * MIB,
        dsa_kv_bytes: 768 * MIB,
        swa_kv_bytes: 120 * MIB,
        scratch_bytes: 302 * MIB,
        dfly_bytes: 423 * MIB,
        pcie_scratch_bytes: 12 * MIB,
        cuda_runtime_reserve_bytes: res_128_dfly,
        requested_experts_mib: 16_000,
        peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "plan_128_dfly", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        VRAM_SAFE_PEAK_TARGET_BYTES == 21_432 * MIB
            && res_96_off == VRAM_RESERVE_OFF_BYTES + VRAM_RESERVE_OFF_EXTRA_BYTES
            && res_96_dfly == VRAM_RESERVE_DFLY2_BYTES
            && res_128_off == res_96_off + exp_128_extra
            && res_128_dfly == res_96_dfly + exp_128_extra
            && res_mono
            && plan_128_dfly.projected_peak_bytes <= 21_432 * MIB
            && plan_128_dfly.watchdog_headroom_bytes >= 72 * MIB,
        "compute_hy4_runtime_reserve_bytes scales SQ-96/SQ-128 reserves monotonically and guarantees >= 72 MiB headroom below 21,504 MiB",
        || {
            format!(
                "r96=({res_96_off},{res_96_dfly}) r128=({res_128_off},{res_128_dfly}) plan={plan_128_dfly:?}"
            )
        },
    )?;
    checks += 1;

    let base_layout = Hy4ScratchAliasLayout::new(
        MAX_PREFILL_CHUNK,
        3072,
        64,
        9216,
        131_072,
        28_311_552,
        6_070_272,
        true,
    );
    let idx_max_g = 8192usize + (rng.next_usize(3) * 32);
    let idx_layout = base_layout.with_indexer_scratch(MAX_PREFILL_CHUNK, 512, idx_max_g);
    let idx_saved_delta = idx_layout.saved_bytes.saturating_sub(base_layout.saved_bytes);
    let idx_aligned_ok = idx_layout.idx_top_g.offset == 0
        && (idx_layout.idx_u_groups.offset & 255) == 0
        && (idx_layout.idx_u_masks.offset & 255) == 0
        && idx_layout.idx_u_masks.offset + idx_layout.idx_u_masks.bytes <= idx_layout.z_in_bytes;

    let fallback_layout = base_layout.with_indexer_scratch(MAX_PREFILL_CHUNK, 1024, 32_768);
    let mut overlap_bad = idx_layout;
    overlap_bad.idx_u_groups.offset = overlap_bad.idx_top_g.offset + 256;
    let mut oob_bad = idx_layout;
    oob_bad.idx_u_masks.offset = oob_bad.z_in_bytes;
    fold_u64(
        &mut trace_hash,
        (idx_saved_delta as u64) ^ ((idx_layout.idx_u_masks.offset as u64) << 24),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        idx_layout.idx_aliased_in_zin
            && idx_layout.idx_top_g.pool == Hy4ScratchPoolId::ZIn
            && idx_layout.idx_u_groups.pool == Hy4ScratchPoolId::ZIn
            && idx_layout.idx_u_masks.pool == Hy4ScratchPoolId::ZIn
            && idx_aligned_ok
            && idx_saved_delta >= 8 * MIB
            && idx_layout.aliased_total_bytes == base_layout.aliased_total_bytes
            && idx_layout.aliased_total_bytes + idx_layout.saved_bytes
                == idx_layout.unaliased_total_bytes
            && idx_layout.verify_disjoint_lifetimes().is_ok()
            && !fallback_layout.idx_aliased_in_zin
            && fallback_layout.idx_top_g.pool == Hy4ScratchPoolId::Dedicated
            && fallback_layout.verify_disjoint_lifetimes().is_ok()
            && overlap_bad.verify_disjoint_lifetimes().is_err()
            && oob_bad.verify_disjoint_lifetimes().is_err(),
        "Hy4ScratchAliasLayout::with_indexer_scratch packs >= 8 MiB indexer scratch inside ZIn with disjoint PartA/PartB lifetimes, clean fallback, and overlap/OOB rejection",
        || {
            format!(
                "aliased={} saved_delta={idx_saved_delta} align={idx_aligned_ok} vr={:?} fb={} ov={:?} oob={:?}",
                idx_layout.idx_aliased_in_zin,
                idx_layout.verify_disjoint_lifetimes(),
                fallback_layout.idx_aliased_in_zin,
                overlap_bad.verify_disjoint_lifetimes(),
                oob_bad.verify_disjoint_lifetimes()
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}
