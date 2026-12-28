#![forbid(unsafe_code)]

use ti_sim::bmc_dst::{
    run_bmc_dax_cache_prior, run_bmc_dax_throttle, run_bmc_dsv41, run_bmc_glm53, run_bmc_hy4,
    run_bmc_hy41_gguf, run_bmc_inkling2, run_bmc_kv, run_bmc_lora, run_bmc_moe, run_bmc_muse,
    run_bmc_nemochonk, run_bmc_nemochonk_col_wdown, run_bmc_nemosand, run_bmc_ortho_proj,
    run_bmc_ptxgen, run_bmc_qwen4, run_bmc_router_steer, run_bmc_sched,
    run_bmc_server_anthropic_sse, run_bmc_server_openai_sse, run_bmc_wave_a10, run_bmc_wave_a13a,
};

#[test]
fn bmc_kv_exhaustive() {
    if let Err(err) = run_bmc_kv() {
        panic!("{err}");
    }
}

#[test]
fn bmc_sched_exhaustive() {
    if let Err(err) = run_bmc_sched() {
        panic!("{err}");
    }
}

#[test]
fn bmc_moe_exhaustive() {
    if let Err(err) = run_bmc_moe() {
        panic!("{err}");
    }
}

#[test]
fn bmc_dax_throttle_exhaustive() {
    if let Err(err) = run_bmc_dax_throttle() {
        panic!("{err}");
    }
}

#[test]
fn bmc_dax_cache_prior_exhaustive() {
    if let Err(err) = run_bmc_dax_cache_prior() {
        panic!("{err}");
    }
}

#[test]
fn bmc_inkling2_exhaustive() {
    if let Err(err) = run_bmc_inkling2() {
        panic!("{err}");
    }
}

#[test]
fn bmc_glm53_exhaustive() {
    if let Err(err) = run_bmc_glm53() {
        panic!("{err}");
    }
}

#[test]
fn bmc_server_openai_sse_exhaustive() {
    if let Err(err) = run_bmc_server_openai_sse() {
        panic!("{err}");
    }
}

#[test]
fn bmc_server_anthropic_sse_exhaustive() {
    if let Err(err) = run_bmc_server_anthropic_sse() {
        panic!("{err}");
    }
}

#[test]
fn bmc_qwen4_exhaustive() {
    if let Err(err) = run_bmc_qwen4() {
        panic!("{err}");
    }
}

#[test]
fn bmc_dsv41_exhaustive() {
    if let Err(err) = run_bmc_dsv41() {
        panic!("{err}");
    }
}

#[test]
fn bmc_hy4_exhaustive() {
    if let Err(err) = run_bmc_hy4() {
        panic!("{err}");
    }
}

#[test]
fn bmc_nemochonk_exhaustive() {
    if let Err(err) = run_bmc_nemochonk() {
        panic!("{err}");
    }
}

#[test]
fn bmc_muse_exhaustive() {
    if let Err(err) = run_bmc_muse() {
        panic!("{err}");
    }
}

#[test]
fn bmc_lora_exhaustive() {
    if let Err(err) = run_bmc_lora() {
        panic!("{err}");
    }
}

#[test]
fn bmc_ortho_proj_exhaustive() {
    if let Err(err) = run_bmc_ortho_proj() {
        panic!("{err}");
    }
}

#[test]
fn bmc_nemosand_exhaustive() {
    if let Err(err) = run_bmc_nemosand() {
        panic!("{err}");
    }
}

#[test]
fn bmc_router_steer_exhaustive() {
    if let Err(err) = run_bmc_router_steer() {
        panic!("{err}");
    }
}

#[test]
fn bmc_wave_a10_exhaustive() {
    if let Err(err) = run_bmc_wave_a10() {
        panic!("{err}");
    }
}

#[test]
fn bmc_hy41_gguf_exhaustive() {
    if let Err(err) = run_bmc_hy41_gguf() {
        panic!("{err}");
    }
}

#[test]
fn bmc_nemochonk_col_wdown_exhaustive() {
    if let Err(err) = run_bmc_nemochonk_col_wdown() {
        panic!("{err}");
    }
}

#[test]
fn bmc_ptxgen_exhaustive() {
    if let Err(err) = run_bmc_ptxgen() {
        panic!("{err}");
    }
}

#[test]
fn bmc_wave_a13a_exhaustive() {
    if let Err(err) = run_bmc_wave_a13a() {
        panic!("{err}");
    }
}
