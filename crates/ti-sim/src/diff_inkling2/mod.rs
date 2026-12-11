pub mod oracle;
mod synth_gguf_e2e;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::GgmlType;
use ti_inkling2::attention::{l2_clip_heads_f32, log_pos_scale_f32};
use ti_inkling2::attn_res::{attn_res_mix_f32, rmsnorm_no_gamma_f32};
use ti_inkling2::config::{
    INKLING2_DEFAULT_EXPERT_NORM_EPS, INKLING2_DEFAULT_RMS_EPS, INKLING2_DEFAULT_ROUTE_SCALE,
    INKLING2_DEFAULT_SITU_BETA, INKLING2_DEFAULT_SITU_LINEAR_BETA,
};
use ti_inkling2::loop_state::apply_loop_control_f32;
use ti_inkling2::moe::{
    dequantize_row_any, f32_to_f16, quant_dot_row_f32, route_sigmoid_bias_inkling2,
    situ_activation_f32,
};
use ti_inkling2::sconv::SConvSlotState;

use crate::harness::{
    check_close_f64, check_invariant, run_seeds_parallel, sim_threads, with_pinned_pool,
    SimConfig, SimFailure, SimReport, SimRng,
};
use crate::oracle_quants::independent_dequant_f64;

use oracle::{
    attn_res_mix_f64, l2_clip_heads_f64, log_pos_scale_f64, loop_control_f64, rmsnorm_nogamma_f64,
    route_sigmoid_bias_f64, situ_f64, OracleSConvBankF64,
};

pub(super) const SUITE: &str = "diff_inkling2";

pub(super) fn rel_l2_f64(got: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let d = g - e;
        diff_sq += d * d;
        ref_sq += e * e;
    }
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

fn fill_valid_quant_bytes(rng: &mut SimRng, ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let row_bytes = ty.nbytes(cols).unwrap();
    let mut raw = vec![0u8; rows * row_bytes];
    rng.fill_bytes(&mut raw);
    let (blk_elems, blk_bytes) = ty.block_info();
    let nb = cols / blk_elems;
    for r in 0..rows {
        for b in 0..nb {
            let off = r * row_bytes + b * blk_bytes;
            match ty {
                GgmlType::IQ3_S | GgmlType::IQ3_XXS | GgmlType::Q8_0 => {
                    let d = f32_to_f16(0.02 + 0.08 * rng.next_f32());
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                }
                GgmlType::Q4_K => {
                    let d = f32_to_f16(0.02 + 0.08 * rng.next_f32());
                    let dmin = f32_to_f16(0.01 + 0.04 * rng.next_f32());
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                }
                GgmlType::F16 => {
                    let h = f32_to_f16(rng.signed_f32(1.5));
                    raw[off..off + 2].copy_from_slice(&h.to_le_bytes());
                }
                GgmlType::BF16 => {
                    let bits = (rng.signed_f32(1.5).to_bits() >> 16) as u16;
                    raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
                _ => {}
            }
        }
    }
    raw
}

fn run_quants_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "inkling2_quants_diff";
    let mut rng = SimRng::new(seed ^ 0x1A2B_0001_1111);
    let mut checks = 0u64;
    let rows = 4usize;
    let cols = 256usize;
    let x_f32: Vec<f32> = (0..cols).map(|_| rng.signed_f32(1.5)).collect();

    for ty in [
        GgmlType::IQ3_S,
        GgmlType::IQ3_XXS,
        GgmlType::Q4_K,
        GgmlType::Q8_0,
        GgmlType::F16,
        GgmlType::BF16,
    ] {
        let raw = fill_valid_quant_bytes(&mut rng, ty, rows, cols);
        let row_bytes = ty.nbytes(cols).unwrap();
        for r in 0..rows {
            let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
            let mut got = vec![0.0f32; cols];
            dequantize_row_any(ty, slice, &mut got)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, r as u64, "dequantize_row_any", e))?;
            let exp = independent_dequant_f64(ty, slice, cols);
            let got64: Vec<f64> = got.iter().map(|&v| v as f64).collect();
            let err = rel_l2_f64(&got64, &exp);
            check_invariant(
                SUITE,
                scenario,
                seed,
                r as u64,
                err <= 1e-5,
                "dequantize_row_any matches independent_dequant_f64",
                || format!("ty={ty:?} row={r} rel_l2={err:.3e}"),
            )?;
            let got_dot = quant_dot_row_f32(ty, slice, &x_f32)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, r as u64, "quant_dot_row_f32", e))?;
            let exp_dot: f64 = exp
                .iter()
                .zip(x_f32.iter())
                .map(|(&w, &x)| w * (x as f64))
                .sum();
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (10 + r) as u64,
                "quant_dot_row_f32",
                got_dot as f64,
                exp_dot,
                1e-4,
                1e-4,
            )?;
            checks += 2;
        }
    }
    Ok(checks)
}

fn run_micro_ops_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "inkling2_micro_ops_diff";
    let mut rng = SimRng::new(seed ^ 0x1A2B_0002_2222);
    let mut checks = 0u64;

    let h = 32usize;
    let rank = 8usize;
    let x32: Vec<f32> = (0..h).map(|_| rng.signed_f32(3.0)).collect();
    let x64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
    let mut ng_got = vec![0.0f32; h];
    rmsnorm_no_gamma_f32(&x32, INKLING2_DEFAULT_RMS_EPS, &mut ng_got);
    let ng_exp = rmsnorm_nogamma_f64(&x64, INKLING2_DEFAULT_RMS_EPS as f64);
    let ng_got64: Vec<f64> = ng_got.iter().map(|&v| v as f64).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        rel_l2_f64(&ng_got64, &ng_exp) <= 1e-6,
        "gamma-less RMSNorm matches pure-f64",
        || format!("err={:.3e}", rel_l2_f64(&ng_got64, &ng_exp)),
    )?;

    let mut clip32 = x32.clone();
    let mut clip64 = x64.clone();
    let sc32: Vec<f32> = (0..h).map(|_| 0.5 + rng.next_f32()).collect();
    let sc64: Vec<f64> = sc32.iter().map(|&v| v as f64).collect();
    l2_clip_heads_f32(&mut clip32, Some(&sc32), 4, 8, 1.5);
    l2_clip_heads_f64(&mut clip64, Some(&sc64), 4, 8, 1.5);
    let clip32_64: Vec<f64> = clip32.iter().map(|&v| v as f64).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        rel_l2_f64(&clip32_64, &clip64) <= 1e-6,
        "L2-clip with per-channel scale matches pure-f64",
        || format!("err={:.3e}", rel_l2_f64(&clip32_64, &clip64)),
    )?;

    for pos in [0usize, 100, 8191, 8192, 65536] {
        let g = log_pos_scale_f32(pos, 8192, 0.1) as f64;
        let e = log_pos_scale_f64(pos, 8192, 0.1);
        check_close_f64(SUITE, scenario, seed, pos as u64, "log_pos_scale", g, e, 1e-6, 1e-6)?;
    }
    checks += 7;

    let b0: Vec<f32> = (0..h).map(|_| rng.signed_f32(1.5)).collect();
    let b1: Vec<f32> = (0..h).map(|_| rng.signed_f32(1.5)).collect();
    let cur: Vec<f32> = (0..h).map(|_| rng.signed_f32(1.5)).collect();
    let qs: Vec<f32> = (0..3 * h).map(|_| rng.signed_f32(1.0)).collect();
    let b0_64: Vec<f64> = b0.iter().map(|&v| v as f64).collect();
    let b1_64: Vec<f64> = b1.iter().map(|&v| v as f64).collect();
    let cur_64: Vec<f64> = cur.iter().map(|&v| v as f64).collect();
    let qs_64: Vec<f64> = qs.iter().map(|&v| v as f64).collect();
    let mix_got = attn_res_mix_f32(&[b0, b1], &cur, &qs, 3, INKLING2_DEFAULT_RMS_EPS);
    let mix_exp = attn_res_mix_f64(&[b0_64, b1_64], &cur_64, &qs_64, 3, INKLING2_DEFAULT_RMS_EPS as f64);
    for qi in 0..3 {
        let g64: Vec<f64> = mix_got[qi].iter().map(|&v| v as f64).collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            (20 + qi) as u64,
            rel_l2_f64(&g64, &mix_exp[qi]) <= 1e-5,
            "AttnRes mix matches pure-f64",
            || format!("qi={qi} err={:.3e}", rel_l2_f64(&g64, &mix_exp[qi])),
        )?;
    }
    checks += 3;

    let msg32: Vec<f32> = (0..h).map(|_| rng.signed_f32(1.5)).collect();
    let cd32: Vec<f32> = (0..rank * 2 * h).map(|_| rng.signed_f32(0.3)).collect();
    let cg32: Vec<f32> = (0..h * rank).map(|_| rng.signed_f32(0.3)).collect();
    let cf32: Vec<f32> = (0..h * rank).map(|_| rng.signed_f32(0.3)).collect();
    let mut ctrl_got = vec![0.0f32; h];
    apply_loop_control_f32(
        &cur,
        &msg32,
        &cd32,
        &cg32,
        &cf32,
        h,
        rank,
        INKLING2_DEFAULT_RMS_EPS,
        &mut ctrl_got,
    );
    let msg64: Vec<f64> = msg32.iter().map(|&v| v as f64).collect();
    let cd64: Vec<f64> = cd32.iter().map(|&v| v as f64).collect();
    let cg64: Vec<f64> = cg32.iter().map(|&v| v as f64).collect();
    let cf64: Vec<f64> = cf32.iter().map(|&v| v as f64).collect();
    let ctrl_exp = loop_control_f64(
        &cur_64,
        &msg64,
        &cd64,
        &cg64,
        &cf64,
        h,
        rank,
        INKLING2_DEFAULT_RMS_EPS as f64,
    );
    let ctrl_got64: Vec<f64> = ctrl_got.iter().map(|&v| v as f64).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        rel_l2_f64(&ctrl_got64, &ctrl_exp) <= 1e-5,
        "cross-pass low-rank controller matches pure-f64",
        || format!("err={:.3e}", rel_l2_f64(&ctrl_got64, &ctrl_exp)),
    )?;
    checks += 1;

    let mut sc_prod = SConvSlotState::new(4, 16)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "SConvSlotState::new", e))?;
    let mut sc_ref = OracleSConvBankF64::new(1, 4, 16);
    let sw32: Vec<f32> = (0..16 * 4).map(|_| rng.signed_f32(0.4)).collect();
    let sw64: Vec<f64> = sw32.iter().map(|&v| v as f64).collect();
    for step in 0..6usize {
        let in32: Vec<f32> = (0..16).map(|_| rng.signed_f32(1.2)).collect();
        let in64: Vec<f64> = in32.iter().map(|&v| v as f64).collect();
        let dt32: Vec<f32> = (0..2 * 4).map(|_| rng.signed_f32(0.4)).collect();
        let dt64: Vec<f64> = dt32.iter().map(|&v| v as f64).collect();
        let mut out32 = vec![0.0f32; 16];
        sc_prod
            .step_channel_slice(0, &in32, &sw32, Some((&dt32, 2)), &mut out32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 32, "sconv step", e))?;
        let out64 = sc_ref.step_slice(0, 0, &in64, &sw64, Some((&dt64, 2)));
        let got64: Vec<f64> = out32.iter().map(|&v| v as f64).collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            (40 + step) as u64,
            rel_l2_f64(&got64, &out64) <= 1e-5,
            "SConv4 static+dynamic matches pure-f64 across 6 sequential steps",
            || format!("step={step} err={:.3e}", rel_l2_f64(&got64, &out64)),
        )?;
        checks += 1;
    }

    for i in 0..16u64 {
        let g = rng.signed_f32(6.0);
        let u = rng.signed_f32(40.0);
        let got = situ_activation_f32(g, u, INKLING2_DEFAULT_SITU_BETA, INKLING2_DEFAULT_SITU_LINEAR_BETA);
        let exp = situ_f64(
            g as f64,
            u as f64,
            INKLING2_DEFAULT_SITU_BETA as f64,
            INKLING2_DEFAULT_SITU_LINEAR_BETA as f64,
        );
        check_close_f64(SUITE, scenario, seed, 60 + i, "situ", got as f64, exp, 1e-5, 1e-5)?;
    }
    checks += 16;

    let rlog32: Vec<f32> = (0..32).map(|_| rng.signed_f32(2.5)).collect();
    let rbias32: Vec<f32> = (0..32).map(|_| rng.signed_f32(0.5)).collect();
    let rlog64: Vec<f64> = rlog32.iter().map(|&v| v as f64).collect();
    let rbias64: Vec<f64> = rbias32.iter().map(|&v| v as f64).collect();
    let got_r = route_sigmoid_bias_inkling2(
        &rlog32,
        Some(&rbias32),
        8,
        INKLING2_DEFAULT_ROUTE_SCALE,
        INKLING2_DEFAULT_EXPERT_NORM_EPS,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 80, "route_sigmoid_bias", e))?;
    let exp_r = route_sigmoid_bias_f64(
        &rlog64,
        Some(&rbias64),
        8,
        INKLING2_DEFAULT_ROUTE_SCALE as f64,
        INKLING2_DEFAULT_EXPERT_NORM_EPS as f64,
    );
    for (i, (&(ge, gw), &(ee, ew))) in got_r.iter().zip(exp_r.iter()).enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            (90 + i) as u64,
            ge == ee,
            "Inkling2 sigmoid+bias router selects identical experts to pure-f64",
            || format!("slot={i} got={ge} exp={ee}"),
        )?;
        check_close_f64(SUITE, scenario, seed, (100 + i) as u64, "route_w", gw as f64, ew, 1e-5, 1e-5)?;
    }
    checks += 16;

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let mut checks = 0u64;
        checks += run_quants_diff(seed)?;
        checks += run_micro_ops_diff(seed)?;
        Ok(checks)
    })?;
    for checks in phase1 {
        report.seeds_run += 1;
        report.ticks_total += 32;
        report.checks_passed += checks;
    }

    let heavy = cfg.heavy_seeds();
    if !heavy.is_empty() {
        report.checks_passed += with_pinned_pool(2, || -> Result<u64, SimFailure> {
            let pool = PinnedWorkerPool::new(2);
            let mut c = 0u64;
            for &seed in heavy {
                c += synth_gguf_e2e::run_synth_gguf_e2e_diff(seed, &pool)?;
            }
            Ok(c)
        })?;
    }

    Ok(report)
}
