pub mod oracle;
mod synth_gguf_e2e;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_ergo::config::{ERGO_DEFAULT_RMS_EPS, ERGO_DEFAULT_ROUTED_SCALE};
use ti_ergo::dspark::MarkovConfidenceHead;
use ti_ergo::moe::route_sigmoid_bias;
use ti_ergo::quants::{
    dequantize_row_any, f32_to_f16, gated_residual_update_f32, quantize_row_q8_1, quantize_row_q8_k,
    relu2_inplace, rmsnorm_f32, rmsnorm_inplace_f32, BlockQ8K, BlockQ8_1, QK8_1, QK_K,
};
use ti_ergo::repack_col_wdown::{ColMajorStorage, ColMajorWDown, R4RowMatrix};
use ti_format::gguf::GgmlType;

use crate::harness::{
    check_close_f64, check_invariant, run_seeds_parallel, sim_threads, with_pinned_pool,
    SimConfig, SimFailure, SimReport, SimRng,
};
use crate::oracle_quants::independent_dequant_f64;

use oracle::{
    gated_residual_f64, markov_bias_f64, matvec_f64, relu2_vec_f64, rmsnorm_f64,
    route_sigmoid_bias_f64,
};

pub(super) const SUITE: &str = "diff_ergo";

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
            let d = f32_to_f16(0.02 + 0.08 * rng.next_f32());
            match ty {
                GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::Q8_0 => {
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                }
                GgmlType::Q4_K => {
                    let dmin = f32_to_f16(0.01 + 0.04 * rng.next_f32());
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                }
                _ => {}
            }
        }
    }
    raw
}

fn run_quants_and_r4_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "ergo_quants_and_r4_diff";
    let mut rng = SimRng::new(seed ^ 0xE260_0001_1111);
    let mut checks = 0u64;

    let rows = 8usize;
    let cols = 256usize;
    let x_f32: Vec<f32> = (0..cols).map(|_| rng.signed_f32(1.5)).collect();

    for ty in [
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::Q4_K,
        GgmlType::Q8_0,
    ] {
        let raw = fill_valid_quant_bytes(&mut rng, ty, rows, cols);
        let row_bytes = ty.nbytes(cols).unwrap();

        let mut oracle_w = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
            let mut got_row = vec![0.0f32; cols];
            dequantize_row_any(ty, slice, &mut got_row).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 0, "dequantize_row_any", e)
            })?;
            let exp_row = independent_dequant_f64(ty, slice, cols);
            let got_f64: Vec<f64> = got_row.iter().map(|&v| v as f64).collect();
            let err = rel_l2_f64(&got_f64, &exp_row);
            check_invariant(
                SUITE,
                scenario,
                seed,
                r as u64,
                err <= 1e-5,
                "dequantize_row_any matches independent_dequant_f64",
                || format!("ty={ty:?} row={r} rel_l2={err:.3e}"),
            )?;
            oracle_w.extend_from_slice(&exp_row);
            checks += 1;
        }

        let r4 = R4RowMatrix::from_row_major(ty, &raw, rows, cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "R4RowMatrix::from_row_major", e))?;
        let roundtrip = r4.unrepack_to_row_major();
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            roundtrip == raw,
            "R4RowMatrix repack/unrepack is bit-exact",
            || format!("ty={ty:?} roundtrip mismatch"),
        )?;

        let mut got_y = vec![0.0f32; rows];
        r4.matvec(&x_f32, &mut got_y);

        match ty {
            GgmlType::Q8_0 => {
                let mut q8_1 = vec![BlockQ8_1::default(); cols / QK8_1];
                quantize_row_q8_1(&x_f32, &mut q8_1);
                for r in 0..rows {
                    let row_w = &oracle_w[r * cols..(r + 1) * cols];
                    let mut exp = 0.0f64;
                    let mut l1 = 0.0f64;
                    for (bi, yb) in q8_1.iter().enumerate() {
                        let base = bi * QK8_1;
                        let mut s = 0.0f64;
                        let mut sa = 0.0f64;
                        for j in 0..QK8_1 {
                            let p = row_w[base + j] * (yb.qs[j] as f64);
                            s += p;
                            sa += p.abs();
                        }
                        exp += s * (yb.d as f64);
                        l1 += sa * (yb.d as f64).abs();
                    }
                    let abs_err = ((got_y[r] as f64) - exp).abs();
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (10 + r) as u64,
                        abs_err <= 1e-4 * (l1 + 1.0),
                        "Q8_0 R4RowMatrix matvec matches pure-f64 Q8_1 oracle within 1e-4 * L1",
                        || format!("row={r} got={} exp={exp} abs_err={abs_err:.3e} l1={l1:.3e}", got_y[r]),
                    )?;
                }
            }
            _ => {
                let mut q8_k = vec![BlockQ8K::default(); cols / QK_K];
                quantize_row_q8_k(&x_f32, &mut q8_k);
                for r in 0..rows {
                    let row_w = &oracle_w[r * cols..(r + 1) * cols];
                    let mut exp = 0.0f64;
                    let mut l1 = 0.0f64;
                    for (bi, yb) in q8_k.iter().enumerate() {
                        let base = bi * QK_K;
                        let mut s = 0.0f64;
                        let mut sa = 0.0f64;
                        for j in 0..QK_K {
                            let p = row_w[base + j] * (yb.qs[j] as f64);
                            s += p;
                            sa += p.abs();
                        }
                        exp += s * (yb.d as f64);
                        l1 += sa * (yb.d as f64).abs();
                    }
                    let abs_err = ((got_y[r] as f64) - exp).abs();
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (10 + r) as u64,
                        abs_err <= 1e-4 * (l1 + 1.0),
                        "K-quant R4RowMatrix matvec matches pure-f64 Q8_K oracle within 1e-4 * L1",
                        || format!("ty={ty:?} row={r} got={} exp={exp} abs_err={abs_err:.3e} l1={l1:.3e}", got_y[r]),
                    )?;
                }
            }
        }
        checks += 1 + rows as u64;
    }

    Ok(checks)
}

fn run_col_major_sparse_wdown_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "ergo_col_major_sparse_wdown_diff";
    let mut rng = SimRng::new(seed ^ 0xE260_0002_2222);
    let out_dim = 64usize;
    let inter_dim = 128usize;
    let mut checks = 0u64;

    let mut raw_f32_bytes = Vec::with_capacity(out_dim * inter_dim * 4);
    let mut oracle_w = Vec::with_capacity(out_dim * inter_dim);
    for _ in 0..(out_dim * inter_dim) {
        let v = rng.signed_f32(0.5);
        raw_f32_bytes.extend_from_slice(&v.to_le_bytes());
        oracle_w.push(v as f64);
    }

    let cm_f32 = ColMajorWDown::from_row_major_quant(
        GgmlType::F32,
        &raw_f32_bytes,
        out_dim,
        inter_dim,
        ColMajorStorage::F32,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "ColMajorWDown F32", e))?;

    let cm_q8 = ColMajorWDown::from_row_major_quant(
        GgmlType::F32,
        &raw_f32_bytes,
        out_dim,
        inter_dim,
        ColMajorStorage::Q8_0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "ColMajorWDown Q8_0", e))?;

    for (idx, &sparsity_pct) in [0usize, 25, 50, 75, 90, 95, 100].iter().enumerate() {
        let mut h_pre: Vec<f32> = Vec::with_capacity(inter_dim);
        for c in 0..inter_dim {
            let is_zero = ((c * 100) / inter_dim) < sparsity_pct;
            let v = if is_zero {
                -0.1 - rng.next_f32()
            } else {
                0.1 + rng.next_f32()
            };
            h_pre.push(v);
        }
        rng.shuffle(&mut h_pre);

        let h_pre_f64: Vec<f64> = h_pre.iter().map(|&v| v as f64).collect();
        let h_act_f64 = relu2_vec_f64(&h_pre_f64);
        let mut h_act_f32 = h_pre.clone();
        let active_cnt = relu2_inplace(&mut h_act_f32);

        let exp_y = matvec_f64(&oracle_w, out_dim, inter_dim, &h_act_f64);
        let mut got_f32 = vec![0.0f32; out_dim];
        let st_f32 = cm_f32.sparse_matvec_into(&h_act_f32, &mut got_f32);
        let got_f32_64: Vec<f64> = got_f32.iter().map(|&v| v as f64).collect();
        let err_f32 = rel_l2_f64(&got_f32_64, &exp_y);

        check_invariant(
            SUITE,
            scenario,
            seed,
            idx as u64,
            err_f32 <= 1e-5
                && st_f32.active_cols == active_cnt
                && st_f32.skipped_cols == inter_dim - active_cnt
                && st_f32.bytes_read == active_cnt * cm_f32.col_bytes,
            "F32 col-major sparse W_down matches dense pure-f64 across 0%..100% sparsity with exact skip counts",
            || {
                format!(
                    "sparsity={sparsity_pct}% err={err_f32:.3e} active={}/{} bytes={}/{}",
                    st_f32.active_cols, st_f32.total_cols, st_f32.bytes_read, st_f32.dense_bytes
                )
            },
        )?;

        let mut got_q8 = vec![0.0f32; out_dim];
        let st_q8 = cm_q8.sparse_matvec_into(&h_act_f32, &mut got_q8);
        let got_q8_64: Vec<f64> = got_q8.iter().map(|&v| v as f64).collect();
        let err_q8 = rel_l2_f64(&got_q8_64, &exp_y);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (idx + 16) as u64,
            err_q8 <= 2e-2 && st_q8.active_cols == active_cnt && st_q8.bytes_read == active_cnt * cm_q8.col_bytes,
            "Q8_0 col-major sparse W_down matches dense pure-f64 within Q8 bound across 0%..100% sparsity",
            || format!("sparsity={sparsity_pct}% err_q8={err_q8:.3e}"),
        )?;
        checks += 2;
    }

    Ok(checks)
}

fn run_norms_router_and_markov_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "ergo_norms_router_markov_diff";
    let mut rng = SimRng::new(seed ^ 0xE260_0003_3333);
    let mut checks = 0u64;

    let n = 64usize;
    let h_init: Vec<f32> = (0..n).map(|_| rng.signed_f32(2.0)).collect();
    let x_sub: Vec<f32> = (0..n).map(|_| rng.signed_f32(2.0)).collect();
    let w_norm: Vec<f32> = (0..n).map(|_| 0.5 + rng.next_f32()).collect();
    let gate_s: Vec<f32> = (0..n).map(|_| rng.signed_f32(3.0)).collect();

    let mut post_got = vec![0.0f32; n];
    rmsnorm_f32(&x_sub, &w_norm, ERGO_DEFAULT_RMS_EPS, &mut post_got);
    let mut post_inplace = x_sub.clone();
    rmsnorm_inplace_f32(&mut post_inplace, &w_norm, ERGO_DEFAULT_RMS_EPS);
    let mut h_got = h_init.clone();
    gated_residual_update_f32(&mut h_got, &post_got, &gate_s);

    let x_f64: Vec<f64> = x_sub.iter().map(|&v| v as f64).collect();
    let w_f64: Vec<f64> = w_norm.iter().map(|&v| v as f64).collect();
    let s_f64: Vec<f64> = gate_s.iter().map(|&v| v as f64).collect();
    let post_exp = rmsnorm_f64(&x_f64, &w_f64, ERGO_DEFAULT_RMS_EPS as f64);
    let mut h_exp: Vec<f64> = h_init.iter().map(|&v| v as f64).collect();
    gated_residual_f64(&mut h_exp, &post_exp, &s_f64);

    let post_got64: Vec<f64> = post_got.iter().map(|&v| v as f64).collect();
    let post_in64: Vec<f64> = post_inplace.iter().map(|&v| v as f64).collect();
    let h_got64: Vec<f64> = h_got.iter().map(|&v| v as f64).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        rel_l2_f64(&post_got64, &post_exp) <= 1e-6
            && rel_l2_f64(&post_in64, &post_exp) <= 1e-6
            && rel_l2_f64(&h_got64, &h_exp) <= 1e-6,
        "sandwich RMSNorm (eps=1e-12) and per-channel gated residual match pure-f64",
        || format!("h_err={:.3e}", rel_l2_f64(&h_got64, &h_exp)),
    )?;
    checks += 1;

    let n_exp = 64usize;
    let top_k = 8usize;
    let logits32: Vec<f32> = (0..n_exp).map(|_| rng.signed_f32(3.0)).collect();
    let bias32: Vec<f32> = (0..n_exp).map(|_| rng.signed_f32(0.4)).collect();
    let logits64: Vec<f64> = logits32.iter().map(|&v| v as f64).collect();
    let bias64: Vec<f64> = bias32.iter().map(|&v| v as f64).collect();

    let got_r = route_sigmoid_bias(&logits32, Some(&bias32), top_k, true, ERGO_DEFAULT_ROUTED_SCALE)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "route_sigmoid_bias", e))?;
    let exp_r = route_sigmoid_bias_f64(
        &logits64,
        Some(&bias64),
        top_k,
        true,
        ERGO_DEFAULT_ROUTED_SCALE as f64,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        got_r.len() == exp_r.len(),
        "router returns exact top_k experts",
        || format!("got={} exp={}", got_r.len(), exp_r.len()),
    )?;
    for (i, (&(ge, gw), &(ee, ew))) in got_r.iter().zip(exp_r.iter()).enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            (10 + i) as u64,
            ge == ee,
            "sigmoid+bias router selects identical expert IDs to pure-f64 oracle",
            || format!("slot={i} got={ge} exp={ee}"),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (20 + i) as u64,
            "router_weight",
            gw as f64,
            ew,
            1e-5,
            1e-5,
        )?;
    }
    checks += (top_k as u64) * 2 + 1;

    let vocab = 64usize;
    let rank = 32usize;
    let alpha = 1.0f32;
    let w1_32: Vec<f32> = (0..vocab * rank).map(|_| rng.signed_f32(0.25)).collect();
    let w2_32: Vec<f32> = (0..vocab * rank).map(|_| rng.signed_f32(0.25)).collect();
    let w1_64: Vec<f64> = w1_32.iter().map(|&v| v as f64).collect();
    let w2_64: Vec<f64> = w2_32.iter().map(|&v| v as f64).collect();
    let head = MarkovConfidenceHead::new(vocab, rank, alpha, w1_32, w2_32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "MarkovConfidenceHead::new", e))?;

    let block_len = 7usize;
    let mut base_blocks_32 = Vec::with_capacity(block_len);
    let mut base_blocks_64 = Vec::with_capacity(block_len);
    for _ in 0..block_len {
        let v32: Vec<f32> = (0..vocab).map(|_| rng.signed_f32(1.5)).collect();
        let v64: Vec<f64> = v32.iter().map(|&x| x as f64).collect();
        base_blocks_32.push(v32);
        base_blocks_64.push(v64);
    }

    let anchor = rng.next_usize(vocab);
    let drafted = head
        .draft_block_greedy(&base_blocks_32, anchor)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "draft_block_greedy", e))?;
    let mut prev = anchor;
    let mut out_buf = vec![0.0f32; vocab];
    for step in 0..block_len {
        let (gtok, gconf) = head
            .apply_markov_bias(prev, &base_blocks_32[step], &mut out_buf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (40 + step) as u64, "apply_markov_bias", e))?;
        let (exp_logits, etok, econf) = markov_bias_f64(
            &w1_64,
            &w2_64,
            vocab,
            rank,
            alpha as f64,
            prev,
            &base_blocks_64[step],
        );
        let got_l64: Vec<f64> = out_buf.iter().map(|&x| x as f64).collect();
        let l_err = rel_l2_f64(&got_l64, &exp_logits);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (50 + step) as u64,
            l_err <= 1e-5 && gtok == etok && drafted[step].0 == etok,
            "Ergo-dspark Markov head logits and greedy token match pure-f64 oracle",
            || format!("step={step} err={l_err:.3e} got={gtok} drafted={} exp={etok}", drafted[step].0),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (60 + step) as u64,
            "markov_confidence",
            gconf as f64,
            econf,
            1e-5,
            1e-5,
        )?;
        prev = etok;
        checks += 2;
    }

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let mut checks = 0u64;
        checks += run_quants_and_r4_diff(seed)?;
        checks += run_col_major_sparse_wdown_diff(seed)?;
        checks += run_norms_router_and_markov_diff(seed)?;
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
