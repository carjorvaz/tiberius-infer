#![forbid(unsafe_code)]

use ti_sim::bmc_dst::{
    run_bmc_dax_throttle, run_bmc_glm53, run_bmc_inkling2, run_bmc_kv, run_bmc_moe, run_bmc_sched,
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
