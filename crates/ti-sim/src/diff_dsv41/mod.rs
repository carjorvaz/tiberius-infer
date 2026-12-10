mod attn_mhc;
mod dspark_soa;
mod moe_r4;
mod quants;

pub use moe_r4::{check_moe_r4_vs_raw_with_tie_slack, inward_align_4k_range, MoeRawWeights};

use crate::harness::{SimConfig, SimFailure, SimReport};

pub(super) const SUITE: &str = "diff_dsv41";

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let exhaustive = idx == 0;
        let mut checks = 0u64;
        checks += quants::run_iq_quants_and_dot_mt_diff(seed)?;
        checks += quants::run_cpu_iq_r4_nolut_and_pool_diff(seed, exhaustive, is_heavy)?;
        checks += dspark_soa::run_dspark_math_and_q2_k_diff(seed, is_heavy)?;
        checks += dspark_soa::run_dspark_q2k_r4_and_q8_soa_diff(seed, exhaustive, is_heavy)?;
        checks += attn_mhc::run_dsv41_engram_diff(seed, is_heavy)?;
        checks += attn_mhc::run_dsv41_spec_k_selection_and_page_align_diff(seed)?;
        checks += dspark_soa::run_dsv41_w3_fused_2row_and_q2k_r4_diff(seed, exhaustive, is_heavy)?;
        checks += attn_mhc::run_dsv41_w4_compact_sampler_and_live_roi_diff(seed)?;
        checks += quants::run_dsv41_w4_4row_raw_iq_and_q2k_r4_f64_diff(seed, exhaustive, is_heavy)?;
        checks += moe_r4::run_dsv41_w5_down_row_plan_and_stage1_order_diff(seed, exhaustive, is_heavy)?;
        checks += dspark_soa::run_dsv41_w6_dspark_lut4_and_2row_dispatch_diff(seed, exhaustive, is_heavy)?;
        checks += moe_r4::run_dsv41_w7_c3_cpu_iq_moe_and_2row_diff(seed, exhaustive, is_heavy)?;
        if is_heavy {
            checks += moe_r4::run_moe_r4_batch_and_f64_oracle_diff(seed)?;
            checks += moe_r4::run_dsv41_iq2s_iq3xxs_mixed_moe_diff(seed)?;
            checks += moe_r4::run_dsv41_iq3s_mxfp4_moe_r4_f64_diff(seed)?;
            checks += moe_r4::run_moe_fused_m1_and_nolut_diff(seed)?;
            checks += moe_r4::run_dsv41_w4_moe_lpt_scatter_diff(seed, exhaustive)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
    }

    Ok(report)
}
