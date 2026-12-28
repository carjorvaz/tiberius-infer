#![forbid(unsafe_code)]

use ti_sim::harness::SimConfig;
use ti_sim::{
    diff_cpu, diff_dsv41, diff_engram, diff_ergo, diff_glm53, diff_hy4, diff_inkling2, diff_lora,
    diff_muse, diff_nemochonk, diff_qwen4, diff_roofline_cuda, hy41_gguf_oracle, nemochonk_oracle,
    nemosand_oracle, ortho_proj_oracle, ptxgen_oracle, router_steer_oracle, wave_a10_oracle,
    wave_a13a_oracle,
};

#[test]
fn diff_cpu_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_cpu::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_dsv41_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_dsv41::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_engram_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_engram::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_hy4_core_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_hy4::run_core(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_hy4_fast_moe_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_hy4::run_fast_moe(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_hy4_w8_prefill_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_hy4::run_w8_prefill(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_hy4_w9a_f16_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_hy4::run_w9a_f16(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_hy4_w10a_r4_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_hy4::run_w10a_r4(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_roofline_cuda_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_roofline_cuda::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_qwen4_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_qwen4::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_ergo_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_ergo::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_inkling2_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_inkling2::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_glm53_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_glm53::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_nemochonk_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_nemochonk::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_muse_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_muse::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_lora_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = diff_lora::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_ortho_proj_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = ortho_proj_oracle::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_nemosand_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = nemosand_oracle::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_router_steer_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = router_steer_oracle::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_wave_a10_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = wave_a10_oracle::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_hy41_gguf_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = hy41_gguf_oracle::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_nemochonk_col_wdown_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = nemochonk_oracle::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_ptxgen_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = ptxgen_oracle::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn diff_wave_a13a_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = wave_a13a_oracle::run(&cfg) {
        panic!("{err}");
    }
}
