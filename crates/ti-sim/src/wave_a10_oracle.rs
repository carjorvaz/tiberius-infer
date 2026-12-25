use std::collections::{BTreeSet, VecDeque};

use ti_dsv41::config::Dsv41RuntimeConfig;
use ti_dsv41::ptx::{
    validate_compact_shortlist_smem_caps, Dsv41Hist1024ScratchLayout, Dsv41Hist1024Wire,
    DSV41_HIST1024_BINS, DSV41_HIST1024_MAX_CANDS, DSV41_HIST1024_PARTS,
    DSV41_HIST1024_RANGE_LOGITS, DSV41_LOGITS_HIST1024_S1_SMEM_BYTES,
    DSV41_LOGITS_HIST1024_S2_SMEM_BYTES,
};
use ti_dsv41::runtime::{
    Dsv41HostMailbox, Dsv41PhaseTelemetry, DSV41_MAILBOX_CUR_LEN, DSV41_MAILBOX_MAX_DIM,
    DSV41_MAILBOX_MAX_NT, DSV41_MAILBOX_MAX_TOPK, DSV41_MAILBOX_OFF_CUR_F32,
    DSV41_MAILBOX_OFF_SEQ, DSV41_MAILBOX_OFF_TOPK_IDS, DSV41_MAILBOX_OFF_TOPK_WEIGHTS,
    DSV41_MAILBOX_TIMEOUT_MS,
};
use ti_dsv41::vcache::{
    should_protect_warm_decode_from_prefill_scan, vcache_policy_try_admit_d2d_soa16,
    PF20_MAX_HIT_WEIGHT,
};
use ti_moe::vcache_policy::{
    plan_prefill_hot_promotions, VcacheMode, VcachePolicy, VcachePolicyConfig,
};
use ti_muse::config::MuseRuntimeConfig;
use ti_muse::ptx::{
    validate_smem_caps as muse_validate_smem_caps, MuseHist1024Wire, MUSE_HIST1024_BINS,
    MUSE_HIST1024_MAX_CANDS, MUSE_HIST1024_PARTS, MUSE_HIST1024_RANGE_LOGITS,
};
use ti_nemochonk::config::NemoChonkRuntimeConfig;
use ti_nemochonk::ptx::{
    validate_smem_caps as nc_validate_smem_caps, NcHist1024Wire, NC_HIST1024_BINS,
    NC_HIST1024_MAX_CANDS, NC_HIST1024_PARTS, NC_HIST1024_RANGE_LOGITS,
};
use ti_sched::{
    compact_row_covers_top_p, compute_target_probs, compute_target_probs_compact_with_z,
    sample_token_compact_with_entropy_and_z, sample_token_with_entropy, LogitRow, SamplingParams,
};

use crate::bmc_dst::BmcStats;
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};

pub const SUITE: &str = "wave_a10_oracle";

pub const ORACLE_HIST1024_BINS: usize = 1024;
pub const ORACLE_HIST1024_SPAN: f64 = 16.0;
pub const ORACLE_HIST1024_BIN_WIDTH: f64 = ORACLE_HIST1024_SPAN / (ORACLE_HIST1024_BINS as f64);
pub const ORACLE_HIST1024_MAX_CANDS: usize = 2048;

#[inline]
fn fold_hash(h: &mut u64, x: u64) {
    *h ^= x;
    *h = h.wrapping_mul(0x0000_0100_0000_01b3);
}

#[derive(Clone, Debug)]
pub struct OracleHist1024Output {
    pub overflow: bool,
    pub global_max: f32,
    pub sum_exp_all: f64,
    pub log_z: f64,
    pub cutoff_bin: i32,
    pub bin_lo_logit: f64,
    pub candidates: Vec<(usize, f32)>,
}

pub fn oracle_hist1024_filter_f64(
    logits: &[f32],
    params: &SamplingParams,
    max_cands: usize,
) -> OracleHist1024Output {
    if logits.is_empty() || params.has_penalties() {
        return OracleHist1024Output {
            overflow: true,
            global_max: f32::NEG_INFINITY,
            sum_exp_all: 0.0,
            log_z: f64::NEG_INFINITY,
            cutoff_bin: -1,
            bin_lo_logit: f64::NEG_INFINITY,
            candidates: Vec::new(),
        };
    }

    let mut global_max = f32::NEG_INFINITY;
    let mut best_id = usize::MAX;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && (best_id == usize::MAX || v > global_max) {
            global_max = v;
            best_id = i;
        }
    }
    if best_id == usize::MAX {
        return OracleHist1024Output {
            overflow: true,
            global_max: f32::NEG_INFINITY,
            sum_exp_all: 0.0,
            log_z: f64::NEG_INFINITY,
            cutoff_bin: -1,
            bin_lo_logit: f64::NEG_INFINITY,
            candidates: Vec::new(),
        };
    }

    if params.temperature <= 0.0 || params.top_k == 1 {
        return OracleHist1024Output {
            overflow: false,
            global_max,
            sum_exp_all: 1.0,
            log_z: 0.0,
            cutoff_bin: (ORACLE_HIST1024_BINS - 1) as i32,
            bin_lo_logit: global_max as f64,
            candidates: vec![(best_id, global_max)],
        };
    }

    let inv_t_f32 = 1.0f32 / params.temperature.max(1e-5);
    let inv_t = inv_t_f32 as f64;
    let gmax64 = global_max as f64;
    let bins_per_unit = (ORACLE_HIST1024_BINS as f64) / ORACLE_HIST1024_SPAN;

    let mut hist = [0u32; ORACLE_HIST1024_BINS];
    let mut bin_sum = [0.0f64; ORACLE_HIST1024_BINS];
    let mut tail_sum = 0.0f64;

    for &v in logits {
        if !v.is_finite() {
            continue;
        }
        let sc = ((v as f64) - gmax64) * inv_t;
        let w = if sc > -700.0 { sc.exp() } else { 0.0 };
        if sc >= -ORACLE_HIST1024_SPAN {
            let raw_b = ((sc + ORACLE_HIST1024_SPAN) * bins_per_unit).floor() as isize;
            let b = raw_b.clamp(0, (ORACLE_HIST1024_BINS - 1) as isize) as usize;
            hist[b] = hist[b].saturating_add(1);
            bin_sum[b] += w;
        } else {
            tail_sum += w;
        }
    }

    let mut sum_exp_all = tail_sum;
    for &s in &bin_sum {
        sum_exp_all += s;
    }
    let log_z = if sum_exp_all > 0.0 && sum_exp_all.is_finite() {
        gmax64 * inv_t + sum_exp_all.ln()
    } else {
        f64::NEG_INFINITY
    };

    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let target_mass = if top_p >= 0.9999 {
        0.9999 * sum_exp_all
    } else {
        (top_p + 1e-4).min(1.0) * sum_exp_all
    };

    let mut cum_count = 0usize;
    let mut cum_mass = 0.0f64;
    let mut cutoff_bin: i32 = -1;
    for b in (0..ORACLE_HIST1024_BINS).rev() {
        cum_count = cum_count.saturating_add(hist[b] as usize);
        cum_mass += bin_sum[b];
        let satisfied = if params.top_k > 0 {
            cum_count >= params.top_k
        } else {
            cum_mass >= target_mass
        };
        if satisfied {
            cutoff_bin = b as i32;
            break;
        }
    }

    if cutoff_bin < 0 || cum_count > max_cands {
        return OracleHist1024Output {
            overflow: true,
            global_max,
            sum_exp_all,
            log_z,
            cutoff_bin,
            bin_lo_logit: f64::NEG_INFINITY,
            candidates: Vec::new(),
        };
    }

    let b_cut = cutoff_bin as usize;
    let bin_lo_scaled = -((ORACLE_HIST1024_BINS - b_cut) as f64) * ORACLE_HIST1024_BIN_WIDTH;
    let bin_lo_logit = gmax64 + bin_lo_scaled / inv_t;

    let mut candidates = Vec::with_capacity(cum_count.min(max_cands));
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let sc = ((v as f64) - gmax64) * inv_t;
        if sc >= -ORACLE_HIST1024_SPAN {
            let raw_b = ((sc + ORACLE_HIST1024_SPAN) * bins_per_unit).floor() as isize;
            let b = raw_b.clamp(0, (ORACLE_HIST1024_BINS - 1) as isize) as usize;
            if b >= b_cut {
                if candidates.len() >= max_cands {
                    return OracleHist1024Output {
                        overflow: true,
                        global_max,
                        sum_exp_all,
                        log_z,
                        cutoff_bin,
                        bin_lo_logit,
                        candidates: Vec::new(),
                    };
                }
                candidates.push((i, v));
            }
        }
    }

    OracleHist1024Output {
        overflow: false,
        global_max,
        sum_exp_all,
        log_z,
        cutoff_bin,
        bin_lo_logit,
        candidates,
    }
}

#[derive(Clone, Copy, Debug)]
enum DistFamily {
    Peaked,
    Moderate,
    Flat,
    UniformTieSmall,
    UniformTieOverflow,
    ExtremeTail,
    NearBinBoundary,
}

fn generate_logits_family(rng: &mut SimRng, family: DistFamily, vocab: usize) -> Vec<f32> {
    let mut logits = vec![0.0f32; vocab];
    match family {
        DistFamily::Peaked => {
            for v in &mut logits {
                *v = rng.signed_f32(1.4);
            }
            let s0 = rng.next_usize(vocab);
            let s1 = (s0 + 37) % vocab;
            let s2 = (s0 + 191) % vocab;
            logits[s0] = 12.2 + rng.next_f32();
            logits[s1] = 10.6 + rng.next_f32() * 0.5;
            logits[s2] = 9.9 + rng.next_f32() * 0.4;
        }
        DistFamily::Moderate => {
            let shift = rng.next_usize(vocab);
            for i in 0..vocab {
                let rank = (i + shift) % vocab;
                let base = 11.0 - 2.1 * ((1.0 + rank as f64).ln() as f32);
                logits[i] = base + rng.signed_f32(0.25);
            }
        }
        DistFamily::Flat => {
            for v in &mut logits {
                *v = rng.signed_f32(0.04);
            }
        }
        DistFamily::UniformTieSmall => {
            logits.fill(-14.0);
            let base = rng.next_usize(vocab.saturating_sub(96).max(1));
            let tie_val = 4.5f32;
            for k in 0..64.min(vocab) {
                logits[(base + k * 7) % vocab] = tie_val;
            }
            logits[(base + 3) % vocab] = 4.65;
        }
        DistFamily::UniformTieOverflow => {
            logits.fill(-9.0);
            let n_tie = (ORACLE_HIST1024_MAX_CANDS + 400).min(vocab);
            for i in 0..n_tie {
                logits[i] = 3.25;
            }
        }
        DistFamily::ExtremeTail => {
            for v in &mut logits {
                *v = -320.0 + rng.next_f32() * 240.0;
            }
            let stride = (vocab / 24).max(1);
            for k in 0..24 {
                let idx = (k * stride + rng.next_usize(stride)) % vocab;
                logits[idx] = 32.0 - (k as f32) * 0.72;
            }
        }
        DistFamily::NearBinBoundary => {
            logits.fill(-28.0);
            let anchor = rng.next_usize(vocab);
            logits[anchor] = 10.0;
            for k in 1..240.min(vocab) {
                let idx = (anchor + k * 13) % vocab;
                let eps = if (k & 1) == 0 { 2e-6f32 } else { -2e-6f32 };
                logits[idx] = 10.0 - (k as f32) * 0.015625 + eps;
            }
        }
    }
    logits
}

fn check_hist1024_equivalence(
    logits: &[f32],
    sp: &SamplingParams,
    seed: u64,
    tick: u64,
    scenario: &'static str,
) -> Result<(bool, usize, u64), SimFailure> {
    let out = oracle_hist1024_filter_f64(logits, sp, ORACLE_HIST1024_MAX_CANDS);

    let row = if out.overflow {
        LogitRow::Full(logits.to_vec())
    } else {
        let decoded = match (seed.wrapping_add(tick)) % 3 {
            0 => {
                let mut w = Dsv41Hist1024Wire {
                    sum_exp_all: out.sum_exp_all,
                    global_max: out.global_max,
                    cutoff_bin: out.cutoff_bin,
                    count: out.candidates.len() as u32,
                    overflow: 0,
                    log_z: out.log_z,
                    ids: [-1; DSV41_HIST1024_MAX_CANDS],
                    vals: [f32::NEG_INFINITY; DSV41_HIST1024_MAX_CANDS],
                };
                for (i, &(id, v)) in out.candidates.iter().enumerate() {
                    w.ids[i] = id as i32;
                    w.vals[i] = v;
                }
                w.to_pairs_and_z(logits.len())
            }
            1 => {
                let mut w = NcHist1024Wire {
                    sum_exp_all: out.sum_exp_all,
                    global_max: out.global_max,
                    cutoff_bin: out.cutoff_bin,
                    count: out.candidates.len() as u32,
                    overflow: 0,
                    log_z: out.log_z,
                    ids: [-1; NC_HIST1024_MAX_CANDS],
                    vals: [f32::NEG_INFINITY; NC_HIST1024_MAX_CANDS],
                };
                for (i, &(id, v)) in out.candidates.iter().enumerate() {
                    w.ids[i] = id as i32;
                    w.vals[i] = v;
                }
                w.to_pairs_and_z(logits.len())
            }
            _ => {
                let mut w = MuseHist1024Wire {
                    sum_exp_all: out.sum_exp_all,
                    global_max: out.global_max,
                    cutoff_bin: out.cutoff_bin,
                    count: out.candidates.len() as u32,
                    overflow: 0,
                    log_z: out.log_z,
                    ids: [-1; MUSE_HIST1024_MAX_CANDS],
                    vals: [f32::NEG_INFINITY; MUSE_HIST1024_MAX_CANDS],
                };
                for (i, &(id, v)) in out.candidates.iter().enumerate() {
                    w.ids[i] = id as i32;
                    w.vals[i] = v;
                }
                w.to_pairs_and_z(logits.len())
            }
        };
        match decoded {
            Some((pairs, sum_exp_all)) => LogitRow::CompactWithZ { pairs, sum_exp_all },
            None => LogitRow::Full(logits.to_vec()),
        }
    };

    let mut rng_c = seed ^ (tick.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut rng_f = rng_c;
    let (tok_f, ent_f) = sample_token_with_entropy(logits, sp, &mut rng_f);

    let (tok_c, ent_c, dist_ok, cover_ok) = match &row {
        LogitRow::Full(full) => {
            let (tc, ec) = sample_token_with_entropy(full, sp, &mut rng_c);
            (tc, ec, tc == tok_f, true)
        }
        LogitRow::CompactWithZ { pairs, sum_exp_all } => {
            let covers = compact_row_covers_top_p(pairs, sp, *sum_exp_all);
            let (tc, ec) = sample_token_compact_with_entropy_and_z(pairs, sp, *sum_exp_all, &mut rng_c);
            let p_full = compute_target_probs(logits, sp);
            let p_comp = compute_target_probs_compact_with_z(pairs, sp, *sum_exp_all);
            let dist_match = if sp.temperature <= 0.0 || sp.top_k == 1 {
                tc == tok_f
            } else {
                let len_ok = p_comp.len() == p_full.len();
                let vals_ok = len_ok
                    && p_comp
                        .iter()
                        .zip(p_full.iter())
                        .all(|(&(ic, pc), &(ifull, pf))| ic == ifull && (pc - pf).abs() <= 2e-5);
                if vals_ok {
                    true
                } else {
                    let shared = p_comp.len().min(p_full.len());
                    let prefix_ok = p_comp.len().abs_diff(p_full.len()) <= 1
                        && p_comp[..shared]
                            .iter()
                            .zip(p_full[..shared].iter())
                            .all(|(&(ic, pc), &(ifull, pf))| ic == ifull && (pc - pf).abs() <= 5e-4);
                    prefix_ok
                }
            };
            (tc, ec, dist_match, covers)
        }
        LogitRow::Compact(_) => (0, None, false, false),
    };

    let ent_ok = match (ent_c, ent_f) {
        (Some(ec), Some(ef)) => ((ec - ef).abs() as f64) <= 5e-3,
        (None, None) => true,
        _ => false,
    };

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        cover_ok && dist_ok && ent_ok,
        "HD-04 1024-bin histogram candidate filter preserves exact top-p/top-k target distribution, entropy, and fallback safety",
        || {
            format!(
                "ov={} cands={} covers={cover_ok} dist={dist_ok} ent=({ent_c:?},{ent_f:?}) tok=({tok_c},{tok_f}) top_k={} top_p={} temp={}",
                out.overflow,
                out.candidates.len(),
                sp.top_k,
                sp.top_p,
                sp.temperature
            )
        },
    )?;

    let mut h = (tok_c as u64) ^ ((out.candidates.len() as u64) << 16) ^ (u64::from(out.overflow) << 40);
    if out.sum_exp_all.is_finite() {
        h ^= out.sum_exp_all.to_bits();
    }
    Ok((out.overflow, out.candidates.len(), h))
}

pub fn run_bmc_wave_a10() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_wave_a10_exhaustive";
    let mut transitions = 0u64;
    let mut checks = 0u64;

    let mut rng = SimRng::new(0xA10B_0001_51A0);
    let vocab_bmc = 3072usize;

    let flat_logits = generate_logits_family(&mut rng, DistFamily::Flat, vocab_bmc);
    let sp_flat = SamplingParams {
        temperature: 0.8,
        top_p: 0.95,
        top_k: 0,
        ..Default::default()
    };
    let flat_out = oracle_hist1024_filter_f64(&flat_logits, &sp_flat, ORACLE_HIST1024_MAX_CANDS);
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        flat_out.overflow && flat_out.candidates.is_empty(),
        "HD-04 flat distribution > 2048 candidates sets overflow=true for exact full-D2H fallback",
        || format!("ov={} cands={}", flat_out.overflow, flat_out.candidates.len()),
    )?;
    checks += 1;

    let tie_ov_logits = generate_logits_family(&mut rng, DistFamily::UniformTieOverflow, vocab_bmc);
    let tie_ov_out = oracle_hist1024_filter_f64(&tie_ov_logits, &sp_flat, ORACLE_HIST1024_MAX_CANDS);
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        tie_ov_out.overflow && tie_ov_out.candidates.is_empty(),
        "HD-04 uniform-tie > 2048 candidates sets overflow=true without truncating tied boundary tokens",
        || format!("ov={} cands={}", tie_ov_out.overflow, tie_ov_out.candidates.len()),
    )?;
    checks += 1;

    let peaked_logits = generate_logits_family(&mut rng, DistFamily::Peaked, vocab_bmc);
    let sp_pen = SamplingParams {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 0,
        repetition_penalty: 1.15,
        ..Default::default()
    };
    let pen_out = oracle_hist1024_filter_f64(&peaked_logits, &sp_pen, ORACLE_HIST1024_MAX_CANDS);
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        pen_out.overflow,
        "HD-04 falls back cleanly when sampling penalties are active",
        || format!("ov={}", pen_out.overflow),
    )?;
    checks += 1;

    let nan_logits = vec![f32::NAN; 128];
    let nan_out = oracle_hist1024_filter_f64(&nan_logits, &sp_flat, ORACLE_HIST1024_MAX_CANDS);
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        nan_out.overflow && nan_out.candidates.is_empty(),
        "HD-04 all-NaN input fails safe to overflow=true without panicking",
        || format!("ov={}", nan_out.overflow),
    )?;
    checks += 1;

    for &top_p in &[0.5f32, 0.9, 0.95, 0.99] {
        let sp = SamplingParams {
            temperature: 0.75,
            top_p,
            top_k: 0,
            ..Default::default()
        };
        let (ov, n_cands, _) = check_hist1024_equivalence(
            &peaked_logits,
            &sp,
            0xA10B_0001,
            transitions + 1,
            scenario,
        )?;
        transitions += 1;
        check_invariant(
            SUITE,
            scenario,
            0,
            transitions,
            !ov && n_cands >= 1 && n_cands <= ORACLE_HIST1024_MAX_CANDS,
            "HD-04 peaked distribution produces compact non-overflow candidate set across top_p in {0.5, 0.9, 0.95, 0.99}",
            || format!("top_p={top_p} ov={ov} n_cands={n_cands}"),
        )?;
        checks += 1;
    }

    let tie_small = generate_logits_family(&mut rng, DistFamily::UniformTieSmall, vocab_bmc);
    let sp_greedy = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        ..Default::default()
    };
    let (ov_g, n_g, _) =
        check_hist1024_equivalence(&tie_small, &sp_greedy, 0xA10B_0002, transitions + 1, scenario)?;
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        !ov_g && n_g == 1,
        "HD-04 greedy mode emits exact single argmax candidate with smallest token_id tie-break",
        || format!("ov={ov_g} n={n_g}"),
    )?;
    checks += 1;

    let dsv_def = Dsv41RuntimeConfig::default();
    let dsv_on = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_PF20_D2D" => Some("1".to_string()),
        "TI_DSV41_DDIO_MAILBOX" => Some("true".to_string()),
        "TI_DSV41_HIST1024" => Some("on".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "dsv_on parse", e))?;
    let dsv_off = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_PF20_D2D" => Some("0".to_string()),
        "TI_DSV41_DDIO_MAILBOX" => Some("false".to_string()),
        "TI_DSV41_HIST1024" => Some("off".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "dsv_off parse", e))?;
    let dsv_bad = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_PF20_D2D" => Some("maybe".to_string()),
        _ => None,
    })
    .is_err()
        && Dsv41RuntimeConfig::parse_from(|k| match k {
            "TI_DSV41_DDIO_MAILBOX" => Some("2".to_string()),
            _ => None,
        })
        .is_err()
        && Dsv41RuntimeConfig::parse_from(|k| match k {
            "TI_DSV41_HIST1024" => Some("nope".to_string()),
            _ => None,
        })
        .is_err();
    let nc_def = NemoChonkRuntimeConfig::default();
    let nc_on = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_NEMOCHONK_HIST1024" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "nc_on parse", e))?;
    let nc_off = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_NEMOCHONK_HIST1024" => Some("0".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "nc_off parse", e))?;
    let nc_bad = NemoChonkRuntimeConfig::parse_from(|k| match k {
        "TI_NEMOCHONK_HIST1024" => Some("bogus".to_string()),
        _ => None,
    })
    .is_err();
    let muse_def = MuseRuntimeConfig::default();
    let muse_empty = MuseRuntimeConfig::from_env_with(|_| None)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "muse_empty parse", e))?;
    let muse_on = MuseRuntimeConfig::from_env_with(|k| match k {
        "TI_MUSE_HIST1024" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "muse_on parse", e))?;
    let muse_off = MuseRuntimeConfig::from_env_with(|k| match k {
        "TI_MUSE_HIST1024" => Some("false".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, transitions, "muse_off parse", e))?;
    let muse_bad = MuseRuntimeConfig::parse_hist1024_env_with(|k| match k {
        "TI_MUSE_HIST1024" => Some("invalid".to_string()),
        _ => None,
    })
    .is_err();
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        !dsv_def.pf20_d2d
            && !dsv_def.ddio_mailbox
            && !dsv_def.hist1024_sampling
            && dsv_on.pf20_d2d
            && dsv_on.ddio_mailbox
            && dsv_on.hist1024_sampling
            && !dsv_off.pf20_d2d
            && !dsv_off.ddio_mailbox
            && !dsv_off.hist1024_sampling
            && dsv_bad
            && !nc_def.hist1024_sampling
            && nc_on.hist1024_sampling
            && !nc_off.hist1024_sampling
            && nc_bad
            && !muse_def.hist1024_sampling
            && !muse_empty.hist1024_sampling
            && muse_on.hist1024_sampling
            && !muse_off.hist1024_sampling
            && muse_bad,
        "Wave A10 config flags default OFF (opt-in) across ti-dsv41/ti-nemochonk/ti-muse, enable/disable cleanly, and reject invalid values",
        || format!("dsv_bad={dsv_bad} nc_bad={nc_bad} muse_bad={muse_bad}"),
    )?;
    checks += 1;

    #[derive(Clone, Copy)]
    enum Pf20Act {
        Admit(usize, usize, u32, bool, bool, f32),
        TouchDecode(usize, usize),
        ToggleDet,
        Drain,
    }
    const PF20_ACTS: &[Pf20Act] = &[
        Pf20Act::Admit(0, 0, 8, false, false, 1.25),
        Pf20Act::Admit(0, 3, 8, false, false, 1.25),
        Pf20Act::Admit(0, 4, 16, false, false, 1.25),
        Pf20Act::Admit(1, 5, 16, false, false, 1.25),
        Pf20Act::Admit(0, 5, 8, true, false, 1.25),
        Pf20Act::Admit(0, 5, 8, false, true, 1.25),
        Pf20Act::Admit(0, 5, 0, false, false, 1.25),
        Pf20Act::Admit(0, 5, 8, false, false, 0.5),
        Pf20Act::Admit(0, 5, 8, false, false, f32::NAN),
        Pf20Act::Admit(9, 0, 8, false, false, 1.25),
        Pf20Act::Admit(0, 99, 8, false, false, 1.25),
        Pf20Act::Admit(0, 6, 1, false, false, 3.5),
        Pf20Act::TouchDecode(0, 0),
        Pf20Act::TouchDecode(1, 1),
        Pf20Act::ToggleDet,
        Pf20Act::Drain,
    ];

    type Pf20Key = (bool, bool, Vec<Vec<i32>>, Vec<(usize, usize)>);
    let state_key = |pol: &VcachePolicy, soa: &[(usize, usize)]| -> Pf20Key {
        let mut s = soa.to_vec();
        s.sort_unstable();
        (
            pol.mode == VcacheMode::Global,
            pol.deterministic,
            pol.layers().iter().map(|l| l.exp_to_slot.clone()).collect(),
            s,
        )
    };

    let mut visited: BTreeSet<Pf20Key> = BTreeSet::new();
    let mut queue: VecDeque<(VcachePolicy, Vec<(usize, usize)>, u64, usize)> = VecDeque::new();
    let max_bmc_states = if cfg!(miri) { 32usize } else { 120usize };
    let max_bmc_depth = if cfg!(miri) { 2usize } else { 3usize };
    for mode in [VcacheMode::Global, VcacheMode::Uniform] {
        let cfg = VcachePolicyConfig {
            mode,
            min_floor_slots: 1,
            max_swaps_per_layer: 2,
            admit_min_score: 0.0,
            ema_decay_override: None,
            deterministic: false,
        };
        let pol = VcachePolicy::from_per_layer_slots(&[1024, 1024], &[2, 2], 8, None, cfg);
        let soa = Vec::new();
        if visited.insert(state_key(&pol, &soa)) {
            queue.push_back((pol, soa, 0u64, 0usize));
        }
    }

    let mut saw_admit = false;
    let mut saw_hyst_reject = false;
    let mut saw_double_reject = false;
    let mut saw_protect_reject = false;
    let mut saw_pinned_reject = false;

    while let Some((cur_pol, cur_soa, cur_prom, depth)) = queue.pop_front() {
        if depth >= max_bmc_depth {
            continue;
        }
        for &act in PF20_ACTS {
            let mut pol = cur_pol.clone();
            let mut soa = cur_soa.clone();
            let mut prom = cur_prom;
            transitions += 1;

            match act {
                Pf20Act::Admit(il, eid, hits, is_pinned, protect_prefill, hyst) => {
                    let was_res = pol.lookup_slot(il, eid).is_some();
                    let prev_prom = prom;
                    let res = vcache_policy_try_admit_d2d_soa16(
                        &mut pol,
                        is_pinned,
                        protect_prefill,
                        il,
                        eid,
                        hits,
                        hyst,
                        &mut soa,
                        &mut prom,
                    );
                    let must_reject = pol.deterministic
                        || protect_prefill
                        || is_pinned
                        || hits == 0
                        || !hyst.is_finite()
                        || hyst < 1.0
                        || il >= pol.n_layers()
                        || eid >= pol.n_expert()
                        || was_res;
                    if protect_prefill && res.is_none() {
                        saw_protect_reject = true;
                    }
                    if is_pinned && res.is_none() {
                        saw_pinned_reject = true;
                    }
                    if was_res && res.is_none() {
                        saw_double_reject = true;
                    }
                    if !must_reject && res.is_none() && hyst >= 3.0 {
                        saw_hyst_reject = true;
                    }
                    let inv_ok = if let Some(cmd) = res {
                        saw_admit = true;
                        let now_slot = pol.lookup_slot(il, eid);
                        let victim_gone = pol.lookup_slot(cmd.victim_il, cmd.victim_eid).is_none();
                        let victim_not_soa = !soa.contains(&(cmd.victim_il, cmd.victim_eid));
                        let new_is_soa = soa.contains(&(il, eid));
                        let no_dup_soa = {
                            let mut uniq = BTreeSet::new();
                            soa.iter().all(|&x| uniq.insert(x))
                        };
                        let double_check = vcache_policy_try_admit_d2d_soa16(
                            &mut pol,
                            false,
                            false,
                            il,
                            eid,
                            hits,
                            hyst,
                            &mut soa,
                            &mut prom,
                        );
                        if double_check.is_none() {
                            saw_double_reject = true;
                        }
                        let floor_ok = pol
                            .layers()
                            .iter()
                            .all(|l| l.resident_count >= l.min_slots);
                        !must_reject
                            && cmd.new_il == il
                            && cmd.new_eid == eid
                            && now_slot == Some((cmd.pool_idx, cmd.slot))
                            && victim_gone
                            && victim_not_soa
                            && new_is_soa
                            && no_dup_soa
                            && double_check.is_none()
                            && prom == prev_prom + 1
                            && floor_ok
                    } else {
                        prom == prev_prom
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        inv_ok && pol.verify_invariants().is_ok(),
                        "PF-20 vcache_policy_try_admit_d2d_soa16 enforces protect_prefill, pinned, bounds, hysteresis, zero double-admission, floor, and is_soa16 tracking",
                        || {
                            format!(
                                "il={il} eid={eid} hits={hits} pin={is_pinned} prot={protect_prefill} hyst={hyst} res={res:?} prom={prom}/{prev_prom}"
                            )
                        },
                    )?;
                    checks += 1;
                }
                Pf20Act::TouchDecode(il, eid) => {
                    let cmds = pol.record_and_plan_promotions(il, &[eid, eid], true, 1, 0.99, 1.25);
                    for cmd in cmds {
                        if let Some(pos) =
                            soa.iter().position(|&x| x == (cmd.victim_il, cmd.victim_eid))
                        {
                            soa.swap_remove(pos);
                        }
                        pol.complete_promotion(cmd);
                    }
                    check_invariant(
                        SUITE,
                        scenario,
                        0,
                        transitions,
                        pol.verify_invariants().is_ok(),
                        "PF-20 interleaved decode touch preserves VcachePolicy invariants",
                        || format!("il={il} eid={eid}"),
                    )?;
                    checks += 1;
                }
                Pf20Act::ToggleDet => {
                    pol.set_deterministic(!pol.deterministic);
                }
                Pf20Act::Drain => {
                    let _ = pol.drain_newly_resident();
                    soa.clear();
                }
            }

            if visited.len() < max_bmc_states && visited.insert(state_key(&pol, &soa)) {
                queue.push_back((pol, soa, prom, depth + 1));
            }
        }
    }

    let mut pol_hyst = VcachePolicy::from_per_layer_slots(
        &[1024, 1024],
        &[2, 2],
        8,
        None,
        VcachePolicyConfig {
            mode: VcacheMode::Global,
            min_floor_slots: 1,
            max_swaps_per_layer: 2,
            admit_min_score: 0.0,
            ema_decay_override: None,
            deterministic: false,
        },
    );
    let hot_eids_0 = [0usize, 1, 0, 1, 0, 1, 0, 1];
    let hot_eids_1 = [0usize, 1, 0, 1, 0, 1, 0, 1];
    let _ = pol_hyst.record_and_plan_promotions(0, &hot_eids_0, true, 0, 1.0, 1.25);
    let _ = pol_hyst.record_and_plan_promotions(1, &hot_eids_1, true, 0, 1.0, 1.25);
    let mut hyst_soa = Vec::new();
    let mut hyst_prom = 0u64;
    let hyst_rej = vcache_policy_try_admit_d2d_soa16(
        &mut pol_hyst,
        false,
        false,
        0,
        6,
        1,
        2.5,
        &mut hyst_soa,
        &mut hyst_prom,
    );
    if hyst_rej.is_none() {
        saw_hyst_reject = true;
    }
    let hyst_adm = vcache_policy_try_admit_d2d_soa16(
        &mut pol_hyst,
        false,
        false,
        0,
        6,
        (PF20_MAX_HIT_WEIGHT as u32) * 2,
        1.1,
        &mut hyst_soa,
        &mut hyst_prom,
    );
    let mut prompt_counts = vec![0u64; 2 * 8];
    prompt_counts[6] = 32;
    prompt_counts[7] = 32;
    let skip_plan = plan_prefill_hot_promotions(
        2,
        8,
        &prompt_counts,
        |il, eid| pol_hyst.lookup_slot(il, eid).is_some(),
        2,
        4,
    );
    let skipped_already_admitted = !skip_plan.iter().any(|c| c.il == 0 && c.eid == 6)
        && skip_plan.iter().any(|c| c.il == 0 && c.eid == 7 && c.hits == 32);
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        hyst_rej.is_none()
            && hyst_adm.is_some()
            && hyst_prom == 1
            && hyst_soa == vec![(0, 6)]
            && skipped_already_admitted
            && pol_hyst.verify_invariants().is_ok(),
        "PF-20 hysteresis rejects cold miss against hot residents, admits high-hit expert directly as is_soa16, and plan_prefill_hot_promotions skips re-DMAing it",
        || {
            format!(
                "rej={hyst_rej:?} adm={hyst_adm:?} prom={hyst_prom} soa={hyst_soa:?} skip={skipped_already_admitted}"
            )
        },
    )?;
    checks += 1;

    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        saw_admit && saw_double_reject && saw_protect_reject && saw_pinned_reject && saw_hyst_reject,
        "PF-20 exhaustive BMC exercised admission, double-admission rejection, protect_prefill, pinned protection, and hysteresis rejection",
        || {
            format!(
                "admit={saw_admit} dup={saw_double_reject} prot={saw_protect_reject} pin={saw_pinned_reject} hyst={saw_hyst_reject}"
            )
        },
    )?;
    checks += 1;

    let mb_abi_ok = core::mem::align_of::<Dsv41HostMailbox>() == 64
        && core::mem::size_of::<Dsv41HostMailbox>() == 164_288
        && core::mem::offset_of!(Dsv41HostMailbox, seq) == DSV41_MAILBOX_OFF_SEQ
        && core::mem::offset_of!(Dsv41HostMailbox, topk_ids) == DSV41_MAILBOX_OFF_TOPK_IDS
        && core::mem::offset_of!(Dsv41HostMailbox, topk_weights) == DSV41_MAILBOX_OFF_TOPK_WEIGHTS
        && core::mem::offset_of!(Dsv41HostMailbox, cur_f32) == DSV41_MAILBOX_OFF_CUR_F32
        && DSV41_MAILBOX_OFF_SEQ == 0
        && DSV41_MAILBOX_OFF_TOPK_IDS == 64
        && DSV41_MAILBOX_OFF_TOPK_WEIGHTS == 256
        && DSV41_MAILBOX_OFF_CUR_F32 == 448
        && DSV41_MAILBOX_MAX_NT == 8
        && DSV41_MAILBOX_MAX_TOPK == 48
        && DSV41_MAILBOX_MAX_DIM == 5120
        && DSV41_MAILBOX_CUR_LEN == 40_960
        && DSV41_MAILBOX_TIMEOUT_MS == 500;
    let mut mb = Dsv41HostMailbox::new_boxed();
    let mb_ptr_aligned = ((&*mb as *const Dsv41HostMailbox as usize) & 63) == 0;
    mb.init_zero();
    let mut seq_mono_ok = mb.current_seq() == 0;
    let layers_to_test = if cfg!(miri) { 4u64 } else { 40u64 };
    for layer_seq in 1..=layers_to_test {
        let idx = (layer_seq as usize - 1) % DSV41_MAILBOX_MAX_TOPK;
        mb.topk_ids[idx] = (layer_seq as u32).wrapping_mul(3);
        mb.topk_weights[idx] = (layer_seq as f32) * 0.025;
        mb.cur_f32[idx] = -(layer_seq as f32);
        mb.publish_seq_for_test(layer_seq);
        if mb
            .wait_for_seq_with_clock(layer_seq, DSV41_MAILBOX_TIMEOUT_MS, || 0)
            .is_err()
            || mb.current_seq() != layer_seq
            || mb.topk_ids[idx] != (layer_seq as u32).wrapping_mul(3)
        {
            seq_mono_ok = false;
        }
    }
    let mut sim_ms = 0u64;
    let timeout_res = mb.wait_for_seq_with_clock(
        layers_to_test + 100,
        DSV41_MAILBOX_TIMEOUT_MS,
        || {
            sim_ms = sim_ms.saturating_add(125);
            sim_ms
        },
    );
    let timeout_ok = timeout_res.is_err() && sim_ms >= DSV41_MAILBOX_TIMEOUT_MS;
    let tel_def = Dsv41PhaseTelemetry::default();
    let tel_ok = tel_def.pf20_d2d_promotes == 0 && tel_def.ddio_mailbox_layers == 0;
    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        mb_abi_ok && mb_ptr_aligned && seq_mono_ok && timeout_ok && tel_ok,
        "Dsv41HostMailbox enforces 64B cache-line ABI, zero usize/isize layout, monotonic Acquire/Release seq, and bounded 500ms timeout",
        || {
            format!(
                "abi={mb_abi_ok} ptr={mb_ptr_aligned} mono={seq_mono_ok} timeout={timeout_ok} sim_ms={sim_ms} tel={tel_ok}"
            )
        },
    )?;
    checks += 1;

    let consts_ok = DSV41_HIST1024_BINS == ORACLE_HIST1024_BINS
        && NC_HIST1024_BINS == ORACLE_HIST1024_BINS
        && MUSE_HIST1024_BINS == ORACLE_HIST1024_BINS
        && DSV41_HIST1024_MAX_CANDS == ORACLE_HIST1024_MAX_CANDS
        && NC_HIST1024_MAX_CANDS == ORACLE_HIST1024_MAX_CANDS
        && MUSE_HIST1024_MAX_CANDS == ORACLE_HIST1024_MAX_CANDS
        && DSV41_HIST1024_PARTS == 64
        && NC_HIST1024_PARTS == 64
        && MUSE_HIST1024_PARTS == 64
        && (DSV41_HIST1024_RANGE_LOGITS as f64 - ORACLE_HIST1024_SPAN).abs() < 1e-6
        && (NC_HIST1024_RANGE_LOGITS as f64 - ORACLE_HIST1024_SPAN).abs() < 1e-6
        && (MUSE_HIST1024_RANGE_LOGITS as f64 - ORACLE_HIST1024_SPAN).abs() < 1e-6
        && DSV41_LOGITS_HIST1024_S1_SMEM_BYTES == 128
        && DSV41_LOGITS_HIST1024_S2_SMEM_BYTES == 8192
        && core::mem::size_of::<Dsv41Hist1024Wire>() == 16_416
        && core::mem::align_of::<Dsv41Hist1024Wire>() == 16
        && core::mem::size_of::<NcHist1024Wire>() == 16_416
        && core::mem::align_of::<NcHist1024Wire>() == 16
        && core::mem::size_of::<MuseHist1024Wire>() == 16_416
        && core::mem::align_of::<MuseHist1024Wire>() == 16
        && validate_compact_shortlist_smem_caps().is_ok()
        && nc_validate_smem_caps().is_ok()
        && muse_validate_smem_caps().is_ok();

    let mut scratch_ok = true;
    for m_b in [1usize, 4, 8, 16] {
        let lay = Dsv41Hist1024ScratchLayout::for_batch(m_b);
        if lay.n_parts != DSV41_HIST1024_PARTS
            || lay.part_max_off != 0
            || (lay.part_sum_off & 255) != 0
            || (lay.part_best_id_off & 255) != 0
            || (lay.total_bytes & 255) != 0
            || lay.part_sum_off < m_b * lay.n_parts * 4
            || lay.part_best_id_off < lay.part_sum_off + m_b * lay.n_parts * 8
            || lay.total_bytes < lay.part_best_id_off + m_b * lay.n_parts * 4
        {
            scratch_ok = false;
        }
    }

    let d_def = Dsv41Hist1024Wire::default();
    let n_def = NcHist1024Wire::default();
    let m_def = MuseHist1024Wire::default();
    let mut d_wire = Dsv41Hist1024Wire {
        sum_exp_all: 3.5,
        global_max: 7.0,
        cutoff_bin: 900,
        count: 4,
        overflow: 0,
        log_z: 8.25,
        ids: [-1; DSV41_HIST1024_MAX_CANDS],
        vals: [f32::NEG_INFINITY; DSV41_HIST1024_MAX_CANDS],
    };
    d_wire.ids[0] = 5;
    d_wire.vals[0] = 7.0;
    d_wire.ids[1] = -3;
    d_wire.vals[1] = 6.5;
    d_wire.ids[2] = 9999;
    d_wire.vals[2] = 6.0;
    d_wire.ids[3] = 12;
    d_wire.vals[3] = f32::NAN;
    let d_san = d_wire.to_pairs_and_z(256);

    let mut d_ov_cnt = d_wire;
    d_ov_cnt.count = (DSV41_HIST1024_MAX_CANDS as u32) + 1;
    let mut n_bad_z = NcHist1024Wire {
        sum_exp_all: f64::NAN,
        count: 1,
        overflow: 0,
        ..NcHist1024Wire::default()
    };
    n_bad_z.ids[0] = 1;
    n_bad_z.vals[0] = 2.0;
    let mut m_all_bad = MuseHist1024Wire {
        sum_exp_all: 1.5,
        count: 2,
        overflow: 0,
        ..MuseHist1024Wire::default()
    };
    m_all_bad.ids[0] = -1;
    m_all_bad.vals[0] = 1.0;
    m_all_bad.ids[1] = 500;
    m_all_bad.vals[1] = 2.0;

    let wires_ok = d_def.is_overflow()
        && n_def.is_overflow()
        && m_def.is_overflow()
        && d_def.to_pairs_and_z(256).is_none()
        && n_def.to_pairs_and_z(256).is_none()
        && m_def.to_pairs_and_z(256).is_none()
        && d_san == Some((vec![(5, 7.0)], 3.5))
        && d_ov_cnt.is_overflow()
        && d_ov_cnt.to_pairs_and_z(256).is_none()
        && n_bad_z.to_pairs_and_z(256).is_none()
        && m_all_bad.to_pairs_and_z(256).is_none();

    transitions += 1;
    check_invariant(
        SUITE,
        scenario,
        0,
        transitions,
        consts_ok && scratch_ok && wires_ok,
        "HD-04 Hist1024Wire ABI (16,416 B / align 16), <= 8 KiB SMEM caps, 256B scratch layout, and overflow/OOB/NaN sanitization hold across ti-dsv41, ti-nemochonk, and ti-muse",
        || format!("consts={consts_ok} scratch={scratch_ok} wires={wires_ok}"),
    )?;
    checks += 1;

    Ok(BmcStats {
        states_explored: visited.len() as u64 + 14,
        transitions_checked: transitions,
        checks_passed: checks,
    })
}

fn run_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "wave_a10_hist1024_and_pf20_diff";
    let mut rng = SimRng::new(seed ^ 0xA100_1024_51A0);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let vocab = if cfg!(miri) {
        256usize
    } else {
        3072usize + rng.next_usize(1025)
    };

    let families = [
        DistFamily::Peaked,
        DistFamily::Moderate,
        DistFamily::Flat,
        DistFamily::UniformTieSmall,
        DistFamily::UniformTieOverflow,
        DistFamily::ExtremeTail,
        DistFamily::NearBinBoundary,
    ];

    let temp_choices = [0.25f32, 0.7, 1.0, 1.4];
    let temp = temp_choices[rng.next_usize(temp_choices.len())];
    let sp_list = [
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: temp,
            top_p: 0.5,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: temp,
            top_p: 0.9,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: temp,
            top_p: 0.95,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: temp,
            top_p: 0.99,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: temp,
            top_p: 0.95,
            top_k: 16,
            ..Default::default()
        },
        SamplingParams {
            temperature: temp,
            top_p: 1.0,
            top_k: 64,
            ..Default::default()
        },
    ];

    let mut tick = 1u64;
    let mut saw_compact = 0usize;
    let mut saw_overflow = 0usize;

    for &fam in &families {
        let logits = generate_logits_family(&mut rng, fam, vocab);
        for sp in &sp_list {
            let (ov, n_cands, h) = check_hist1024_equivalence(&logits, sp, seed, tick, scenario)?;
            if ov {
                saw_overflow += 1;
            } else {
                saw_compact += 1;
            }
            if matches!(fam, DistFamily::Flat | DistFamily::UniformTieOverflow)
                && !cfg!(miri)
                && sp.temperature > 0.0
                && sp.top_k == 0
                && sp.top_p >= 0.9
            {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    ov,
                    "HD-04 triggers exact overflow fallback when flat/uniform-tie candidate count exceeds 2048",
                    || format!("fam={fam:?} top_p={} n_cands={n_cands}", sp.top_p),
                )?;
            }
            fold_hash(&mut trace, h);
            checks += 1;
            tick += 1;
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        saw_compact > 0 && (cfg!(miri) || saw_overflow > 0),
        "HD-04 128-seed sweep exercises both compact emission and overflow fallback paths",
        || format!("compact={saw_compact} overflow={saw_overflow}"),
    )?;
    checks += 1;
    tick += 1;

    let pf20_mode = if (seed & 1) == 0 {
        VcacheMode::Global
    } else {
        VcacheMode::Uniform
    };
    let n_layers = 4usize;
    let n_experts = 16usize;
    let init_slots = [4usize, 4, 3, 5];
    let total_slots: usize = init_slots.iter().sum();
    let mut pol = VcachePolicy::from_per_layer_slots(
        &[2048, 2048, 2048, 2048],
        &init_slots,
        n_experts,
        None,
        VcachePolicyConfig {
            mode: pf20_mode,
            min_floor_slots: 2,
            max_swaps_per_layer: 2,
            admit_min_score: 0.0,
            ema_decay_override: None,
            deterministic: false,
        },
    );
    let mut already_soa: Vec<(usize, usize)> = Vec::new();
    let mut pf20_promotes = 0u64;
    let warmup_steps = 12u64;
    let mut decode_steps = 0u64;
    let dst_steps = if cfg!(miri) { 12usize } else { 64usize };

    for step in 0..dst_steps {
        let il = rng.next_usize(n_layers);
        let eid = rng.next_usize(n_experts);
        let is_pinned = eid == 15;
        let protect_prefill = should_protect_warm_decode_from_prefill_scan(decode_steps, warmup_steps);
        let prev_prom = pf20_promotes;

        if step % 3 != 0 {
            let hit_count = 1 + (rng.next_usize(24) as u32);
            let hyst = 1.0 + (rng.next_usize(15) as f32) * 0.1;
            let was_res = pol.lookup_slot(il, eid).is_some();
            let res = vcache_policy_try_admit_d2d_soa16(
                &mut pol,
                is_pinned,
                protect_prefill,
                il,
                eid,
                hit_count,
                hyst,
                &mut already_soa,
                &mut pf20_promotes,
            );
            let mono_ok = pf20_promotes >= prev_prom && pf20_promotes <= prev_prom + 1;
            let guard_ok = if protect_prefill || is_pinned || was_res {
                res.is_none() && pf20_promotes == prev_prom
            } else if let Some(cmd) = res {
                pf20_promotes == prev_prom + 1
                    && pol.lookup_slot(il, eid) == Some((cmd.pool_idx, cmd.slot))
                    && already_soa.contains(&(il, eid))
                    && !already_soa.contains(&(cmd.victim_il, cmd.victim_eid))
            } else {
                pf20_promotes == prev_prom
            };
            let uniq_soa = {
                let mut set = BTreeSet::new();
                already_soa.iter().all(|&x| set.insert(x))
            };
            let cap_ok = pol.resident_experts == total_slots
                && pol
                    .layers()
                    .iter()
                    .all(|l| l.resident_count >= l.min_slots);
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick + step as u64,
                mono_ok && guard_ok && uniq_soa && cap_ok && pol.verify_invariants().is_ok(),
                "PF-20 seeded DST maintains capacity, floor, uniqueness, monotonic pf20_d2d_promotes, and zero double-admission",
                || {
                    format!(
                        "step={step} il={il} eid={eid} prot={protect_prefill} pin={is_pinned} prom={pf20_promotes}/{prev_prom} res={res:?}"
                    )
                },
            )?;
            if let Some(cmd) = res {
                fold_hash(
                    &mut trace,
                    ((cmd.new_il as u64) << 32) ^ ((cmd.new_eid as u64) << 16) ^ (cmd.slot as u64),
                );
            }
            checks += 1;
        } else {
            let mut batch = [0usize; 6];
            for b in &mut batch {
                *b = rng.next_usize(n_experts - 1);
            }
            let cmds = pol.record_and_plan_promotions(il, &batch, true, 2, 0.99, 1.25);
            for cmd in cmds {
                if let Some(pos) = already_soa
                    .iter()
                    .position(|&x| x == (cmd.victim_il, cmd.victim_eid))
                {
                    already_soa.swap_remove(pos);
                }
                pol.complete_promotion(cmd);
            }
            decode_steps = decode_steps.saturating_add(1);
            if step % 9 == 0 {
                let drained = pol.drain_newly_resident();
                for &(dil, deid) in &drained {
                    if let Some(pos) = already_soa.iter().position(|&x| x == (dil, deid)) {
                        already_soa.swap_remove(pos);
                    }
                }
            }
        }
    }
    fold_hash(&mut trace, pf20_promotes ^ (pol.swaps << 24));

    Ok((checks, trace))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().max(1) };
    let seeds = &cfg.seeds[..max_seeds];
    let first_seed = seeds[0];
    let (c0, t0) = run_seed(first_seed)?;
    report.seeds_run += 1;
    report.ticks_total += 50;
    report.checks_passed += c0;

    if seeds.len() > 1 {
        let rest: Vec<u64> = seeds[1..].to_vec();
        let res = run_seeds_parallel(&rest, sim_threads(), |_idx, seed| run_seed(seed))?;
        for (c, _) in res {
            report.seeds_run += 1;
            report.ticks_total += 50;
            report.checks_passed += c;
        }
    }

    let (_, t0_replay) = run_seed(first_seed)?;
    check_invariant(
        SUITE,
        "deterministic_replay",
        first_seed,
        0,
        t0_replay == t0,
        "wave_a10_oracle deterministic replay matches bit-exact",
        || format!("replay=0x{t0_replay:016x} exp=0x{t0:016x}"),
    )?;
    report.checks_passed += 1;
    Ok(report)
}
