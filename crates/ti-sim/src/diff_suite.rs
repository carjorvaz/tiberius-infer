use crate::harness::{SimConfig, SimFailure, SimReport};
use crate::{
    diff_cpu, diff_dsv41, diff_engram, diff_ergo, diff_glm53, diff_hy4, diff_inkling2, diff_lora,
    diff_muse, diff_nemochonk, diff_qwen4, diff_roofline_cuda, hy41_gguf_oracle, nemochonk_oracle,
    nemosand_oracle, ortho_proj_oracle, ptxgen_oracle, router_steer_oracle, wave_a10_oracle,
    wave_a13a_oracle,
};

pub fn run(cfg: &SimConfig) -> Result<Vec<SimReport>, SimFailure> {
    let mut reports = Vec::with_capacity(20);
    reports.push(diff_cpu::run(cfg)?);
    reports.push(diff_dsv41::run(cfg)?);
    reports.push(diff_engram::run(cfg)?);
    reports.push(diff_ergo::run(cfg)?);
    reports.push(diff_glm53::run(cfg)?);
    reports.push(diff_hy4::run(cfg)?);
    reports.push(diff_inkling2::run(cfg)?);
    reports.push(diff_lora::run(cfg)?);
    reports.push(diff_muse::run(cfg)?);
    reports.push(diff_nemochonk::run(cfg)?);
    reports.push(diff_qwen4::run(cfg)?);
    reports.push(diff_roofline_cuda::run(cfg)?);
    reports.push(nemosand_oracle::run(cfg)?);
    reports.push(ortho_proj_oracle::run(cfg)?);
    reports.push(router_steer_oracle::run(cfg)?);
    reports.push(wave_a10_oracle::run(cfg)?);
    reports.push(hy41_gguf_oracle::run(cfg)?);
    reports.push(nemochonk_oracle::run(cfg)?);
    reports.push(ptxgen_oracle::run(cfg)?);
    reports.push(wave_a13a_oracle::run(cfg)?);
    Ok(reports)
}
