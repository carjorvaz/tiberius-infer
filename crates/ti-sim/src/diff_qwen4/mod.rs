mod dflash2_prefill;
mod mixers_ple;
pub mod oracle;
mod quants_r4;
mod synth_gguf_e2e;

pub use oracle::build_mini_qwen4_model;

use crate::harness::{SimConfig, SimFailure, SimReport};

pub(super) const SUITE: &str = "diff_qwen4";

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += quants_r4::run_all_16_quants_and_q8_act_diff(seed)?;
        checks += quants_r4::run_r4_unrepack_roundtrip_diff(seed)?;
        checks += quants_r4::run_r4_zero_ulp_determinism_diff(seed, is_heavy)?;
        checks += dflash2_prefill::run_wave13_m4_m8_and_dflash2_diff(seed, is_heavy)?;
        checks += dflash2_prefill::run_wave14_dflash2_causal_vocab_m3_m6_minimax_diff(seed, is_heavy)?;
        checks += dflash2_prefill::run_wave15_prefill_split_and_r4_span_diff(seed, is_heavy)?;
        checks += mixers_ple::run_hc_split_vs_fused_diff(seed)?;
        checks += mixers_ple::run_qsa_imrope_1m_and_indexer_diff(seed, is_heavy)?;
        checks += mixers_ple::run_ple_3gram_table_and_dilated_conv_diff(seed)?;
        if is_heavy {
            checks += quants_r4::run_r4_vs_raw_and_avx512_vs_scalar_diff(seed)?;
            checks += quants_r4::run_cpu_moe_mixed_quant_diff(seed)?;
            checks += mixers_ple::run_gdn_step_vs_chunked_wy_diff(seed)?;
            checks += mixers_ple::run_output_hc_and_mtp_oracle_diff(seed)?;
            checks += synth_gguf_e2e::run_synth_gguf_e2e_diff(seed, true)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
    }

    Ok(report)
}
