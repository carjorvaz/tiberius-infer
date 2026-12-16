mod attn_mhc;
mod dspark_soa;
mod moe_r4;
mod quants;

pub use moe_r4::{check_moe_r4_vs_raw_with_tie_slack, inward_align_4k_range, MoeRawWeights};

use ti_dsv41::cpu_iq::Dsv41CpuPool;

use crate::harness::{
    run_seeds_parallel, sim_threads, try_par_map_indexed, with_pinned_pool, SimConfig, SimFailure,
    SimReport,
};

pub(super) const SUITE: &str = "diff_dsv41";

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let heavy_len = cfg.heavy_seeds().len();

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |idx, seed| {
        let is_heavy = idx < heavy_len;
        let exhaustive = idx == 0;
        let mut checks = 0u64;
        checks += quants::run_iq_quants_and_dot_mt_diff(seed)?;
        let (c_iq, iota_len) = quants::run_cpu_iq_r4_nolut_pure(seed, exhaustive, is_heavy)?;
        checks += c_iq;
        let (c_dm, dm_payload) = dspark_soa::run_dspark_math_and_q2_k_pure(seed, is_heavy)?;
        checks += c_dm;
        let (c_dq, dq_rng) =
            dspark_soa::run_dspark_q2k_r4_and_q8_soa_pure(seed, exhaustive, is_heavy)?;
        checks += c_dq;
        let (c_eng, eng_payload) = attn_mhc::run_dsv41_engram_pure(seed, is_heavy)?;
        checks += c_eng;
        checks += attn_mhc::run_dsv41_spec_k_selection_and_page_align_diff(seed)?;
        checks += dspark_soa::run_dsv41_w3_fused_2row_and_q2k_r4_diff(seed, exhaustive, is_heavy)?;
        checks += attn_mhc::run_dsv41_w4_compact_sampler_and_live_roi_diff(seed)?;
        checks += quants::run_dsv41_w4_4row_raw_iq_and_q2k_r4_f64_diff(seed, exhaustive, is_heavy)?;
        checks += quants::run_dsv41_wave_d3_mxfp4_q3k_f64_diff(seed, exhaustive, is_heavy)?;
        let (c_w5, w5_rng) = moe_r4::run_dsv41_w5_pure(seed, is_heavy)?;
        checks += c_w5;
        let (c_w6, w6_rng) = dspark_soa::run_dsv41_w6_pure(seed, exhaustive, is_heavy)?;
        checks += c_w6;
        let (c_w7, w7_rng) = moe_r4::run_dsv41_w7_part1(seed, exhaustive, is_heavy)?;
        checks += c_w7;
        Ok((
            seed,
            is_heavy,
            exhaustive,
            checks,
            iota_len,
            dm_payload,
            dq_rng,
            eng_payload,
            w5_rng,
            w6_rng,
            w7_rng,
        ))
    })?;

    let mut iota_jobs = Vec::new();
    let mut dm_jobs = Vec::new();
    let mut dq_jobs = Vec::new();
    let mut eng_jobs = Vec::new();
    let mut w5_jobs = Vec::new();
    let mut w6_jobs = Vec::new();
    let mut w7_heavy_jobs = Vec::new();
    let mut w7_light_rngs = Vec::new();

    for (
        seed,
        is_heavy,
        exhaustive,
        checks,
        iota_len,
        dm_payload,
        dq_rng,
        eng_payload,
        w5_rng,
        w6_rng,
        w7_rng,
    ) in phase1
    {
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
        if let Some(len) = iota_len {
            iota_jobs.push((seed, len));
        }
        if let Some(p) = dm_payload {
            dm_jobs.push((seed, p));
        }
        if let Some(r) = dq_rng {
            dq_jobs.push((seed, r));
        }
        if let Some(p) = eng_payload {
            eng_jobs.push((seed, p));
        }
        if let Some(r) = w5_rng {
            w5_jobs.push((seed, exhaustive, r));
        }
        if let Some(r) = w6_rng {
            w6_jobs.push((seed, r));
        }
        if is_heavy {
            w7_heavy_jobs.push((seed, exhaustive, w7_rng));
        } else {
            w7_light_rngs.push((seed, w7_rng));
        }
    }

    let heavy = cfg.heavy_seeds();
    if !heavy.is_empty() {
        report.checks_passed += with_pinned_pool(2, || -> Result<u64, SimFailure> {
            let pool2 = Dsv41CpuPool::new(2);
            let mut c = 0u64;
            for (seed, (raw_row, ys, m)) in dm_jobs {
                c += dspark_soa::run_dspark_math_expert_with_pool(seed, &raw_row, &ys, m, &pool2)?;
            }
            for (seed, (tbl, ids, gathered)) in eng_jobs {
                c += attn_mhc::run_dsv41_engram_pread_with_pool(
                    seed, &tbl, &ids, &gathered, &pool2,
                )?;
            }
            for &seed in heavy {
                c += moe_r4::run_moe_r4_batch_and_f64_oracle_diff(seed, &pool2)?;
                c += moe_r4::run_dsv41_iq2s_iq3xxs_mixed_moe_diff(seed, &pool2)?;
                c += moe_r4::run_dsv41_iq3s_mxfp4_moe_r4_f64_diff(seed, &pool2)?;
            }
            Ok(c)
        })?;

        report.checks_passed += with_pinned_pool(4, || -> Result<u64, SimFailure> {
            let pool4 = Dsv41CpuPool::new(4);
            let mut c = 0u64;
            for (seed, len) in iota_jobs {
                c += quants::run_cpu_iq_pool_iota_check(seed, len, &pool4)?;
            }
            for (seed, rng) in dq_jobs {
                c += dspark_soa::run_dspark_q2k_r4_layer_with_pool(seed, rng, &pool4)?;
            }
            for (seed, rng) in w6_jobs {
                c += dspark_soa::run_dsv41_w6_heavy_with_pool(seed, rng, &pool4)?;
            }
            for (idx, &seed) in heavy.iter().enumerate() {
                c += moe_r4::run_moe_fused_m1_and_nolut_diff(seed, &pool4)?;
                c += moe_r4::run_dsv41_w4_moe_lpt_scatter_diff(seed, idx == 0, &pool4)?;
            }
            Ok(c)
        })?;

        if !w5_jobs.is_empty() {
            report.checks_passed += moe_r4::run_dsv41_w5_heavy_batch(w5_jobs)?;
        }
    }

    let (w7_heavy_checks, w7_heavy_post_rngs) = if !w7_heavy_jobs.is_empty() {
        let heavy_seeds_copy: Vec<u64> = w7_heavy_jobs.iter().map(|x| x.0).collect();
        let (c, rngs) = moe_r4::run_dsv41_w7_heavy_batch(w7_heavy_jobs)?;
        let paired: Vec<(u64, bool, crate::harness::SimRng)> = heavy_seeds_copy
            .into_iter()
            .zip(rngs.into_iter())
            .map(|(s, r)| (s, true, r))
            .collect();
        (c, paired)
    } else {
        (0u64, Vec::new())
    };
    report.checks_passed += w7_heavy_checks;

    let mut w7_part3_inputs = w7_heavy_post_rngs;
    for (s, r) in w7_light_rngs {
        w7_part3_inputs.push((s, false, r));
    }
    let w7_p3_checks = try_par_map_indexed(w7_part3_inputs.len(), sim_threads(), |i| {
        let (seed, is_heavy, ref rng) = w7_part3_inputs[i];
        moe_r4::run_dsv41_w7_part3(seed, is_heavy, rng.clone())
    })?;
    report.checks_passed += w7_p3_checks.into_iter().sum::<u64>();

    Ok(report)
}
