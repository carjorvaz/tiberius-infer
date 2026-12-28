#![forbid(unsafe_code)]

use ti_sim::harness::SimConfig;
use ti_sim::miri_unsafe::{
    run_miri_inkling2_q2_0, run_miri_lora_and_radix, run_miri_muse_quants,
    run_miri_nemochonk_mxfp4_r4_and_col_wdown, run_miri_nemochonk_wave_a4,
    run_miri_r4_repack_and_matmul, run_miri_ti_cpu_q8_and_gemm,
    run_miri_wave_a10_mailbox_and_hist, run_miri_wave_a11_hy41_gguf,
    run_miri_wave_a12_ptxgen_and_col_wdown, run_miri_wave_a13a_cassette_and_draft_head,
    run_miri_wave_a9_nemosand_and_steer, run_miri_worker_pool_and_zstd,
};

#[test]
fn miri_ti_cpu_q8_and_gemm() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_ti_cpu_q8_and_gemm(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_r4_repack_and_matmul() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_r4_repack_and_matmul(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_worker_pool_and_zstd() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_worker_pool_and_zstd(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_nemochonk_mxfp4_r4_and_col_wdown() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_nemochonk_mxfp4_r4_and_col_wdown(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_muse_quants() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_muse_quants(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_lora_and_radix() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_lora_and_radix(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_inkling2_q2_0() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_inkling2_q2_0(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_nemochonk_wave_a4() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_nemochonk_wave_a4(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_wave_a9_nemosand_and_steer() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_wave_a9_nemosand_and_steer(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_wave_a10_mailbox_and_hist() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_wave_a10_mailbox_and_hist(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_wave_a11_hy41_gguf() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_wave_a11_hy41_gguf(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_wave_a12_ptxgen_and_col_wdown() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_wave_a12_ptxgen_and_col_wdown(seed) {
            panic!("{err}");
        }
    }
}

#[test]
fn miri_wave_a13a_cassette_and_draft_head() {
    let cfg = SimConfig::from_env();
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(4) };
    for &seed in cfg.seeds.iter().take(max_seeds) {
        if let Err(err) = run_miri_wave_a13a_cassette_and_draft_head(seed) {
            panic!("{err}");
        }
    }
}
