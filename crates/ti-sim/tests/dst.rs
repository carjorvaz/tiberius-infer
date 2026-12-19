#![forbid(unsafe_code)]

use ti_sim::harness::SimConfig;
use ti_sim::{
    dsv41_dst, ergo_dst, format_dst, glm53_dst, inkling2_dst, kv_dst, lora_dst, muse_dst,
    nemochonk_dst, protocol_dst, qwen4_dst, sched_dst,
};

#[test]
fn dst_kv_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = kv_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_sched_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = sched_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_dsv41_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = dsv41_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_protocol_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = protocol_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_format_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = format_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_qwen4_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = qwen4_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_ergo_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = ergo_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_inkling2_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = inkling2_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_glm53_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = glm53_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_nemochonk_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = nemochonk_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_muse_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = muse_dst::run(&cfg) {
        panic!("{err}");
    }
}

#[test]
fn dst_lora_suite() {
    let cfg = SimConfig::from_env();
    if let Err(err) = lora_dst::run(&cfg) {
        panic!("{err}");
    }
}
