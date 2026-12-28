#![forbid(unsafe_code)]

pub mod bmc_dsv41;
pub mod bmc_dst;
pub mod bmc_glm53;
pub mod bmc_hy4;
pub mod bmc_inkling2;
pub mod bmc_muse;
pub mod bmc_nemochonk;
pub mod bmc_qwen4;
pub mod bmc_server;
pub mod diff_cpu;
pub mod diff_dsv41;
pub mod diff_engram;
pub mod diff_ergo;
pub mod diff_glm53;
pub mod diff_hy4;
pub mod diff_inkling2;
pub mod diff_lora;
pub mod diff_muse;
pub mod diff_nemochonk;
pub mod diff_qwen4;
pub mod diff_roofline_cuda;
pub mod diff_suite;
pub mod dsv41_dst;
pub mod ergo_dst;
pub mod format_dst;
pub mod glm53_dst;
pub mod harness;
pub mod hy41_gguf_oracle;
pub mod inkling2_dst;
pub mod kv_dst;
pub mod lora_dst;
pub mod miri_unsafe;
pub mod muse_dst;
pub mod nemochonk_dst;
pub mod nemochonk_oracle;
pub mod nemosand_oracle;
pub mod oracle_quants;
pub mod ortho_proj_oracle;
pub mod protocol_dst;
pub mod ptxgen_oracle;
pub mod qwen4_dst;
pub mod router_steer_oracle;
pub mod sched_dst;
pub mod wave_a10_oracle;
pub mod wave_a13a_oracle;

use harness::{SimConfig, SimFailure, SimReport};

pub const SUITE_NAMES: &[&str] = &[
    "all",
    "dst",
    "diff",
    "kv_dst",
    "sched_dst",
    "dsv41_dst",
    "ergo_dst",
    "format_dst",
    "glm53_dst",
    "inkling2_dst",
    "lora_dst",
    "muse_dst",
    "nemochonk_dst",
    "qwen4_dst",
    "protocol_dst",
    "miri_unsafe",
    "bmc_dsv41",
    "bmc_dst",
    "bmc_glm53",
    "bmc_hy4",
    "bmc_inkling2",
    "bmc_muse",
    "bmc_nemochonk",
    "bmc_qwen4",
    "bmc_server",
    "diff_suite",
    "diff_cpu",
    "diff_dsv41",
    "diff_engram",
    "diff_ergo",
    "diff_glm53",
    "diff_hy4",
    "diff_inkling2",
    "diff_lora",
    "diff_muse",
    "diff_nemochonk",
    "diff_qwen4",
    "diff_roofline_cuda",
    "hy41_gguf_oracle",
    "nemochonk_oracle",
    "nemosand_oracle",
    "ortho_proj_oracle",
    "ptxgen_oracle",
    "router_steer_oracle",
    "wave_a10_oracle",
    "wave_a13a_oracle",
];

pub fn run_dst(cfg: &SimConfig) -> Result<Vec<SimReport>, SimFailure> {
    Ok(vec![
        kv_dst::run(cfg)?,
        sched_dst::run(cfg)?,
        dsv41_dst::run(cfg)?,
        ergo_dst::run(cfg)?,
        format_dst::run(cfg)?,
        glm53_dst::run(cfg)?,
        inkling2_dst::run(cfg)?,
        lora_dst::run(cfg)?,
        muse_dst::run(cfg)?,
        nemochonk_dst::run(cfg)?,
        qwen4_dst::run(cfg)?,
        protocol_dst::run(cfg)?,
        miri_unsafe::run(cfg)?,
        bmc_dst::run(cfg)?,
    ])
}

pub fn run_suite(name: &str, cfg: &SimConfig) -> Result<Vec<SimReport>, SimFailure> {
    match name {
        "all" => {
            let mut out = run_dst(cfg)?;
            out.extend(diff_suite::run(cfg)?);
            Ok(out)
        }
        "dst" => run_dst(cfg),
        "diff" | "diff_suite" => diff_suite::run(cfg),
        "kv_dst" => Ok(vec![kv_dst::run(cfg)?]),
        "sched_dst" => Ok(vec![sched_dst::run(cfg)?]),
        "dsv41_dst" => Ok(vec![dsv41_dst::run(cfg)?]),
        "ergo_dst" => Ok(vec![ergo_dst::run(cfg)?]),
        "format_dst" => Ok(vec![format_dst::run(cfg)?]),
        "glm53_dst" => Ok(vec![glm53_dst::run(cfg)?]),
        "inkling2_dst" => Ok(vec![inkling2_dst::run(cfg)?]),
        "lora_dst" => Ok(vec![lora_dst::run(cfg)?]),
        "muse_dst" => Ok(vec![muse_dst::run(cfg)?]),
        "nemochonk_dst" => Ok(vec![nemochonk_dst::run(cfg)?]),
        "qwen4_dst" => Ok(vec![qwen4_dst::run(cfg)?]),
        "protocol_dst" => Ok(vec![protocol_dst::run(cfg)?]),
        "miri_unsafe" => Ok(vec![miri_unsafe::run(cfg)?]),
        "bmc_dsv41" => Ok(vec![bmc_dsv41::run(cfg)?]),
        "bmc_dst" => Ok(vec![bmc_dst::run(cfg)?]),
        "bmc_glm53" => Ok(vec![bmc_glm53::run(cfg)?]),
        "bmc_hy4" => Ok(vec![bmc_hy4::run(cfg)?]),
        "bmc_inkling2" => Ok(vec![bmc_inkling2::run(cfg)?]),
        "bmc_muse" => Ok(vec![bmc_muse::run(cfg)?]),
        "bmc_nemochonk" => Ok(vec![bmc_nemochonk::run(cfg)?]),
        "bmc_qwen4" => Ok(vec![bmc_qwen4::run(cfg)?]),
        "bmc_server" => Ok(vec![bmc_server::run(cfg)?]),
        "diff_cpu" => Ok(vec![diff_cpu::run(cfg)?]),
        "diff_dsv41" => Ok(vec![diff_dsv41::run(cfg)?]),
        "diff_engram" => Ok(vec![diff_engram::run(cfg)?]),
        "diff_ergo" => Ok(vec![diff_ergo::run(cfg)?]),
        "diff_glm53" => Ok(vec![diff_glm53::run(cfg)?]),
        "hy4_dst" | "diff_hy4" => Ok(vec![diff_hy4::run(cfg)?]),
        "diff_inkling2" => Ok(vec![diff_inkling2::run(cfg)?]),
        "diff_lora" => Ok(vec![diff_lora::run(cfg)?]),
        "diff_muse" => Ok(vec![diff_muse::run(cfg)?]),
        "diff_nemochonk" => Ok(vec![diff_nemochonk::run(cfg)?]),
        "diff_qwen4" => Ok(vec![diff_qwen4::run(cfg)?]),
        "diff_roofline_cuda" => Ok(vec![diff_roofline_cuda::run(cfg)?]),
        "hy41_gguf_oracle" => Ok(vec![hy41_gguf_oracle::run(cfg)?]),
        "nemochonk_oracle" => Ok(vec![nemochonk_oracle::run(cfg)?]),
        "nemosand_oracle" => Ok(vec![nemosand_oracle::run(cfg)?]),
        "ortho_proj_oracle" => Ok(vec![ortho_proj_oracle::run(cfg)?]),
        "ptxgen_oracle" => Ok(vec![ptxgen_oracle::run(cfg)?]),
        "router_steer_oracle" => Ok(vec![router_steer_oracle::run(cfg)?]),
        "wave_a10_oracle" => Ok(vec![wave_a10_oracle::run(cfg)?]),
        "wave_a13a_oracle" => Ok(vec![wave_a13a_oracle::run(cfg)?]),
        other => Err(SimFailure::new(
            "ti_sim",
            "cli_dispatch",
            cfg.seeds.first().copied().unwrap_or(0),
            0,
            "unknown suite name",
            format!("unknown suite '{other}'; valid suites: {:?}", SUITE_NAMES),
        )),
    }
}
