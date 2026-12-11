mod dflash2_prefill;
mod mixers_ple;
pub mod oracle;
mod quants_r4;
mod synth_gguf_e2e;

pub use oracle::build_mini_qwen4_model;

use ti_qwen4::cpu_iq::Qwen4CpuPool;

use crate::harness::{
    run_seeds_parallel, sim_threads, with_pinned_pool, SimConfig, SimFailure, SimReport,
};

pub(super) const SUITE: &str = "diff_qwen4";

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let heavy_len = cfg.heavy_seeds().len();

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |idx, seed| {
        let is_heavy = idx < heavy_len;
        let mut checks = 0u64;
        checks += quants_r4::run_all_16_quants_and_q8_act_diff(seed)?;
        checks += quants_r4::run_r4_unrepack_roundtrip_diff(seed)?;
        let (c_ulp, ulp_rng) = quants_r4::run_r4_zero_ulp_pure(seed, is_heavy)?;
        checks += c_ulp;
        let (c_w13, w13_rng) = dflash2_prefill::run_wave13_pure(seed, is_heavy)?;
        checks += c_w13;
        let (c_w14, w14_rng) = dflash2_prefill::run_wave14_pure(seed, is_heavy)?;
        checks += c_w14;
        checks += dflash2_prefill::run_wave15_prefill_split_and_r4_span_diff(seed, is_heavy)?;
        checks += mixers_ple::run_hc_split_vs_fused_diff(seed)?;
        checks += mixers_ple::run_qsa_imrope_1m_and_indexer_diff(seed, is_heavy)?;
        checks += mixers_ple::run_ple_3gram_table_and_dilated_conv_diff(seed)?;
        if is_heavy {
            checks += quants_r4::run_r4_vs_raw_and_avx512_vs_scalar_diff(seed)?;
            checks += mixers_ple::run_gdn_step_vs_chunked_wy_diff(seed)?;
            checks += mixers_ple::run_output_hc_and_mtp_oracle_diff(seed)?;
        }
        Ok((seed, checks, ulp_rng, w13_rng, w14_rng))
    })?;

    let mut ulp_jobs = Vec::new();
    let mut w13_jobs = Vec::new();
    let mut w14_jobs = Vec::new();
    for (seed, checks, ulp_rng, w13_rng, w14_rng) in phase1 {
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
        if let Some(r) = ulp_rng {
            ulp_jobs.push((seed, r));
        }
        if let Some(r) = w13_rng {
            w13_jobs.push((seed, r));
        }
        if let Some(r) = w14_rng {
            w14_jobs.push((seed, r));
        }
    }

    let heavy = cfg.heavy_seeds();
    if !heavy.is_empty() {
        report.checks_passed += with_pinned_pool(4, || -> Result<u64, SimFailure> {
            let pool4 = Qwen4CpuPool::new(4);
            let mut c = 0u64;
            for (seed, rng) in ulp_jobs {
                c += quants_r4::run_r4_zero_ulp_moe_with_pool(seed, rng, &pool4)?;
            }
            for (seed, rng) in w13_jobs {
                c += dflash2_prefill::run_wave13_moe_with_pool(seed, rng, &pool4)?;
            }
            for (seed, rng) in w14_jobs {
                c += dflash2_prefill::run_wave14_moe_with_pool(seed, rng, &pool4)?;
            }
            for &seed in heavy {
                c += quants_r4::run_cpu_moe_mixed_quant_diff(seed, &pool4)?;
            }
            Ok(c)
        })?;

        report.checks_passed += synth_gguf_e2e::run_synth_gguf_e2e_diff_batch(heavy)?;
    }

    Ok(report)
}
