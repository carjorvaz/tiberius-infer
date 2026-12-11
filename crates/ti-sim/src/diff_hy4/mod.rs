mod attn_mla;
mod kernels;
mod spec_dfly2;
mod vram_vcache;

use ti_cpu::MoePool;
use ti_hy4::fast_moe::{EngramFetchPool, FastMoePool};
use ti_hy4::RowPool;

use crate::harness::{check_invariant, SimConfig, SimFailure, SimReport};

pub(super) const SUITE: &str = "diff_hy4";

pub(super) fn rel_l2_f32(got: &[f32], expected: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        let d = (a as f64) - (b as f64);
        diff_sq += d * d;
        ref_sq += (b as f64) * (b as f64);
    }
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_vc_hash: Option<(u64, u64)> = None;
    let mut first_sc_hash: Option<(u64, u64)> = None;
    let mut first_al_hash: Option<(u64, u64)> = None;
    let mut first_tt_hash: Option<(u64, u64)> = None;
    let mut first_cc_hash: Option<(u64, u64)> = None;
    let mut first_w5_c7_hash: Option<(u64, u64)> = None;
    let mut first_w8_vc_hash: Option<(u64, u64)> = None;
    let mut first_w9a_vc_hash: Option<(u64, u64)> = None;
    let mut first_w9_dsa_hash: Option<(u64, u64)> = None;
    let mut first_w10a_dfly_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += kernels::run_mhc_diff(seed)?;
        checks += kernels::run_router_and_rope_and_fp16_diff(seed)?;
        checks += spec_dfly2::run_dfly2_ptx_npy_profile_checks(seed, is_heavy)?;
        checks += spec_dfly2::run_hy4_w4_dfly_conf_and_schedule_mode_diff(seed)?;
        checks += kernels::run_hy4_w4_c2_4w_gemv_dispatch_diff(seed)?;
        checks += kernels::run_hy4_w6_c4_multirow_gemv_and_launch_geometry_diff(seed, idx == 0, is_heavy)?;
        checks += spec_dfly2::run_hy4_phase_telemetry_dst(seed)?;
        let (vc_checks, vc_hash) = vram_vcache::run_hy4_vcache_dst(seed)?;
        checks += vc_checks;
        if first_vc_hash.is_none() {
            first_vc_hash = Some((seed, vc_hash));
        }
        let (sc_checks, sc_hash) = vram_vcache::run_hy4_size_class_vcache_chaos_dst(seed, cfg.ticks)?;
        checks += sc_checks;
        if first_sc_hash.is_none() {
            first_sc_hash = Some((seed, sc_hash));
        }
        let (al_checks, al_hash) = vram_vcache::run_hy4_prefill_wtinylfu_antilock_dst(seed, cfg.ticks)?;
        checks += al_checks;
        if first_al_hash.is_none() {
            first_al_hash = Some((seed, al_hash));
        }
        let (tt_checks, tt_hash) = vram_vcache::run_hy4_two_tier_vcache_w3_dst(seed, cfg.ticks)?;
        checks += tt_checks;
        if first_tt_hash.is_none() {
            first_tt_hash = Some((seed, tt_hash));
        }
        let (cc_checks, cc_hash) = vram_vcache::run_hy4_w4_c2_cross_class_vcache_dst(seed, cfg.ticks)?;
        checks += cc_checks;
        if first_cc_hash.is_none() {
            first_cc_hash = Some((seed, cc_hash));
        }
        let (w5_checks, w5_hash) =
            vram_vcache::run_hy4_w5_c7_knapsack_floor_and_layer_norm_dst(seed, cfg.ticks)?;
        checks += w5_checks;
        if first_w5_c7_hash.is_none() {
            first_w5_c7_hash = Some((seed, w5_hash));
        }
        let (w8_vc_checks, w8_vc_hash) = vram_vcache::run_hy4_w8_vcache_policy_dst(seed, cfg.ticks)?;
        checks += w8_vc_checks;
        if first_w8_vc_hash.is_none() {
            first_w8_vc_hash = Some((seed, w8_vc_hash));
        }
        checks += vram_vcache::run_hy4_w8_vram_budget_and_scratch_alias_diff(seed)?;
        checks += spec_dfly2::run_hy4_w8_dfly_adaptive_controller_dst(seed)?;
        checks += spec_dfly2::run_hy4_w9a_dfly_isolation_and_roi_dst(seed)?;
        let (w9a_vc_checks, w9a_vc_hash) = vram_vcache::run_hy4_w9a_vcache_policy_dst(seed, cfg.ticks)?;
        checks += w9a_vc_checks;
        if first_w9a_vc_hash.is_none() {
            first_w9a_vc_hash = Some((seed, w9a_vc_hash));
        }
        let (w9_dsa_checks, w9_dsa_hash) = attn_mla::run_hy4_w9_dsa_indexer_oracle_dst(seed)?;
        checks += w9_dsa_checks;
        if first_w9_dsa_hash.is_none() {
            first_w9_dsa_hash = Some((seed, w9_dsa_hash));
        }
        let (w10a_dfly_checks, w10a_dfly_hash) = spec_dfly2::run_hy4_w10a_dfly_and_vram_alias_dst(seed)?;
        checks += w10a_dfly_checks;
        if first_w10a_dfly_hash.is_none() {
            first_w10a_dfly_hash = Some((seed, w10a_dfly_hash));
        }
        checks += attn_mla::run_hy4_w11_long_ctx_vram_alias_and_rope_f64_dst(seed)?;
        checks += kernels::run_hy4_prefill_pcie_and_fp16_boundary_diff(seed)?;
        report.seeds_run += 1;
        report.ticks_total += 80
            + cfg.ticks.min(96) * 2
            + 16
            + cfg.ticks.clamp(96, 160)
            + 16
            + cfg.ticks.clamp(32, 64)
            + cfg.ticks.clamp(64, 140)
            + cfg.ticks.clamp(24, 48)
            + cfg.ticks.clamp(32, 80)
            + 16
            + 12
            + 8;
        report.checks_passed += checks;
    }

    let heavy = cfg.heavy_seeds();
    if !heavy.is_empty() {
        {
            let row2 = RowPool::new(2);
            for &seed in heavy {
                report.checks_passed += kernels::run_dyn_act_and_row_pool_diff(seed, &row2)?;
            }
        }
        for (idx, &seed) in heavy.iter().enumerate() {
            report.checks_passed += kernels::run_hy4_w4_row_dot_4r_diff(seed, idx == 0)?;
        }
        {
            let pool_we = FastMoePool::new(2);
            let pool_sb = FastMoePool::new(3);
            let ref3 = MoePool::new(3);
            for (idx, &seed) in heavy.iter().enumerate() {
                report.checks_passed +=
                    kernels::run_fast_moe_pool_diff(seed, idx == 0, &pool_we, &pool_sb, &ref3)?;
            }
        }
        {
            let ref4 = MoePool::new(4);
            {
                let pool8 = FastMoePool::new(8);
                let pool4 = FastMoePool::new(4);
                for (idx, &seed) in heavy.iter().enumerate() {
                    report.checks_passed +=
                        kernels::run_hy4_w5_c7_fast_moe_schedule_and_prefill_diff(
                            seed,
                            idx == 0,
                            &pool8,
                            &pool4,
                            &ref4,
                        )?;
                }
            }
            {
                let pool12 = FastMoePool::new(12);
                for (idx, &seed) in heavy.iter().enumerate() {
                    report.checks_passed += kernels::run_hy4_w8_odd_batch_12t_cpu_moe_diff(
                        seed,
                        idx == 0,
                        &pool12,
                        &ref4,
                    )?;
                }
            }
            for &seed in heavy {
                report.checks_passed += attn_mla::run_hy4_attn_and_engram_layer_f64_diff(seed)?;
            }
            {
                let pool8 = FastMoePool::new(8);
                let pool12 = FastMoePool::new(12);
                let local_pool = EngramFetchPool::new();
                let row12 = RowPool::new(12);
                for (idx, &seed) in heavy.iter().enumerate() {
                    report.checks_passed +=
                        kernels::run_hy4_w8_cpu_moe_prefill_engram_and_rowpool_diff(
                            seed,
                            idx == 0,
                            &pool8,
                            &pool12,
                            &ref4,
                            &local_pool,
                            &row12,
                        )?;
                }
            }
            {
                let pool1 = FastMoePool::new(1);
                let pool12 = FastMoePool::new(12);
                for (idx, &seed) in heavy.iter().enumerate() {
                    report.checks_passed +=
                        kernels::run_hy4_w9a_fast_moe_f16_out_and_tiled_prefill_diff(
                            seed,
                            idx == 0,
                            &pool1,
                            &pool12,
                            &ref4,
                        )?;
                }
            }
            {
                let pool11 = FastMoePool::new(11);
                let pool1 = FastMoePool::new(1);
                for (idx, &seed) in heavy.iter().enumerate() {
                    report.checks_passed += kernels::run_hy4_w10a_fast_moe_r4_parity_diff(
                        seed,
                        idx == 0,
                        &pool11,
                        &pool1,
                        &ref4,
                    )?;
                }
            }
        }
    }

    if let Some((seed, exp_hash)) = first_vc_hash {
        let (_, replay_hash) = vram_vcache::run_hy4_vcache_dst(seed)?;
        check_invariant(
            SUITE,
            "hy4_vcache_deterministic_replay",
            seed,
            80,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 AdaptiveVcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_sc_hash {
        let (_, replay_hash) = vram_vcache::run_hy4_size_class_vcache_chaos_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_size_class_vcache_deterministic_replay",
            seed,
            cfg.ticks.min(96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 size-class AdaptiveVcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_al_hash {
        let (_, replay_hash) = vram_vcache::run_hy4_prefill_wtinylfu_antilock_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_prefill_antilock_deterministic_replay",
            seed,
            16 + cfg.ticks.clamp(96, 160),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 32K prefill anti-lock trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_tt_hash {
        let (_, replay_hash) = vram_vcache::run_hy4_two_tier_vcache_w3_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_two_tier_vcache_w3_deterministic_replay",
            seed,
            16 + cfg.ticks.clamp(32, 64),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-3 two-tier AdaptiveVcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_cc_hash {
        let (_, replay_hash) = vram_vcache::run_hy4_w4_c2_cross_class_vcache_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_w4_c2_cross_class_vcache_deterministic_replay",
            seed,
            cfg.ticks.clamp(64, 140),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-4 C2 cross-class spillover AdaptiveVcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w5_c7_hash {
        let (_, replay_hash) =
            vram_vcache::run_hy4_w5_c7_knapsack_floor_and_layer_norm_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_w5_c7_knapsack_floor_layer_norm_deterministic_replay",
            seed,
            cfg.ticks.clamp(24, 48),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-5 C7 knapsack, byte-weighted floor, and per-layer vcache seeding trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w8_vc_hash {
        let (_, replay_hash) = vram_vcache::run_hy4_w8_vcache_policy_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_w8_vcache_policy_deterministic_replay",
            seed,
            cfg.ticks.clamp(32, 80),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-8 AdaptiveVcache policy trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w9a_vc_hash {
        let (_, replay_hash) = vram_vcache::run_hy4_w9a_vcache_policy_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_w9a_vcache_policy_deterministic_replay",
            seed,
            cfg.ticks.clamp(32, 80),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-9A AdaptiveVcache batch-decay/budget trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w9_dsa_hash {
        let (_, replay_hash) = attn_mla::run_hy4_w9_dsa_indexer_oracle_dst(seed)?;
        check_invariant(
            SUITE,
            "hy4_w9_dsa_indexer_oracle_deterministic_replay",
            seed,
            12,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-9 DSA compressed_indexer block-union and paged-tail trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w10a_dfly_hash {
        let (_, replay_hash) = spec_dfly2::run_hy4_w10a_dfly_and_vram_alias_dst(seed)?;
        check_invariant(
            SUITE,
            "hy4_w10a_dfly_and_vram_alias_deterministic_replay",
            seed,
            8,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-10A DFly2 slope_2, graduated j1, cold-prior guard, and VRAM alias trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
