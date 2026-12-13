mod exl3_diff;
pub mod exl3_oracle;
pub mod oracle;
mod synth_gguf_e2e;

use ti_cpu::worker_pool::PinnedWorkerPool;
use ti_format::gguf::GgmlType;
use ti_glm53::config::{
    GLM53_744B_ROPE_THETA, GLM53_DEFAULT_LN_EPS, GLM53_DEFAULT_RMS_EPS,
    GLM53_DEFAULT_ROUTED_SCALE, GLM53_FLASH_HC_EPS, GLM53_FLASH_HC_SINKHORN_ITERS,
    GLM53_FLASH_KDA_GATE_LOWER_BOUND, GLM53_FLASH_SWIGLU_LIMIT,
};
use ti_glm53::kda::{kda_step_layer, KdaLayerState, KdaLayerWeights};
use ti_glm53::mhc::{
    mhc_collapse_mean, mhc_init_streams, mhc_post, mhc_pre, MhcSublayerWeights, MHC_MIX_DIM,
};
use ti_glm53::mla_dsa::KpoolIndexerCache;
use ti_glm53::moe::route_sigmoid_bias;
use ti_glm53::quants::{
    apply_rope_interleaved_heads_f32, dequantize_row_any, f32_to_f16, l2_norm_fla_inplace_f32,
    layernorm_f32, quantize_row_q8_1, quantize_row_q8_k, rmsnorm_f32, swiglu_clamp_inplace_f32,
    BlockQ8K, BlockQ8_1, QK8_1, QK_K,
};
use ti_glm53::repack_r4::R4Matrix;

use crate::harness::{
    check_close_f64, check_invariant, run_seeds_parallel, sim_threads, with_pinned_pool,
    SimConfig, SimFailure, SimReport, SimRng,
};
use crate::oracle_quants::independent_dequant_f64;

use oracle::{
    apply_rope_interleaved_f64, l2_norm_fla_f64, layernorm_f64, oracle_kda_step_f64,
    oracle_mhc_collapse_mean_f64, oracle_mhc_post_f64, oracle_mhc_pre_f64, rmsnorm_f64,
    route_sigmoid_bias_f64, swiglu_clamp_f64, OracleKdaStateF64, OracleKdaWeightsF64,
    OracleKpoolCacheF64, OracleMhcSublayerF64,
};

pub(super) const SUITE: &str = "diff_glm53";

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

pub(super) fn fill_valid_quant_bytes(
    rng: &mut SimRng,
    ty: GgmlType,
    rows: usize,
    cols: usize,
) -> Vec<u8> {
    let row_bytes = ty.nbytes(cols).unwrap();
    let mut raw = vec![0u8; rows * row_bytes];
    rng.fill_bytes(&mut raw);
    let (blk_elems, blk_bytes) = ty.block_info();
    let nb = cols / blk_elems;
    for r in 0..rows {
        for b in 0..nb {
            let off = r * row_bytes + b * blk_bytes;
            let d = f32_to_f16(0.015 + 0.06 * rng.next_f32());
            match ty {
                GgmlType::IQ2_XXS
                | GgmlType::IQ2_XS
                | GgmlType::IQ3_S
                | GgmlType::IQ4_XS
                | GgmlType::Q8_0 => {
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                }
                GgmlType::Q4_K => {
                    let dmin = f32_to_f16(0.01 + 0.03 * rng.next_f32());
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
    let scenario = "glm53_quants_and_r4_diff";
    let mut rng = SimRng::new(seed ^ 0x6153_0001_1111);
    let mut checks = 0u64;

    let rows = 8usize;
    let cols = 256usize;
    let x_f32: Vec<f32> = (0..cols).map(|_| rng.signed_f32(1.5)).collect();

    for ty in [
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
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

        let r4 = R4Matrix::from_row_major(ty, &raw, rows, cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "R4Matrix::from_row_major", e))?;
        let roundtrip = r4.unrepack_to_row_major();
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            roundtrip == raw,
            "R4Matrix repack/unrepack is bit-exact",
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
                        "Q8_0 R4Matrix matvec matches pure-f64 Q8_1 oracle",
                        || format!("row={r} got={} exp={exp} abs_err={abs_err:.3e}", got_y[r]),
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
                        "IQ/K-quant R4Matrix matvec matches pure-f64 Q8_K oracle",
                        || format!("ty={ty:?} row={r} got={} exp={exp} abs_err={abs_err:.3e}", got_y[r]),
                    )?;
                }
            }
        }
        checks += 1 + rows as u64;
    }

    Ok(checks)
}

fn run_ops_kda_mhc_kpool_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "glm53_ops_kda_mhc_kpool_diff";
    let mut rng = SimRng::new(seed ^ 0x6153_0002_2222);
    let mut checks = 0u64;

    let n = 64usize;
    let gate_f32: Vec<f32> = (0..n).map(|_| rng.signed_f32(25.0)).collect();
    let up_f32: Vec<f32> = (0..n).map(|_| rng.signed_f32(25.0)).collect();
    for (ti, &limit) in [GLM53_FLASH_SWIGLU_LIMIT, 0.0f32].iter().enumerate() {
        let mut got = gate_f32.clone();
        swiglu_clamp_inplace_f32(&mut got, &up_f32, limit);
        let exp: Vec<f64> = (0..n)
            .map(|i| swiglu_clamp_f64(gate_f32[i] as f64, up_f32[i] as f64, limit as f64))
            .collect();
        let got64: Vec<f64> = got.iter().map(|&v| v as f64).collect();
        let err = rel_l2_f64(&got64, &exp);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            err <= 1e-5,
            "swiglu_clamp matches pure-f64 oracle for clamped and unclamped modes",
            || format!("limit={limit} err={err:.3e}"),
        )?;
        checks += 1;
    }

    let x_f32: Vec<f32> = (0..n).map(|_| rng.signed_f32(2.0)).collect();
    let w_f32: Vec<f32> = (0..n).map(|_| 0.5 + rng.next_f32()).collect();
    let b_f32: Vec<f32> = (0..n).map(|_| rng.signed_f32(0.5)).collect();
    let x64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
    let w64: Vec<f64> = w_f32.iter().map(|&v| v as f64).collect();
    let b64: Vec<f64> = b_f32.iter().map(|&v| v as f64).collect();

    let mut rms_got = vec![0.0f32; n];
    rmsnorm_f32(&x_f32, &w_f32, GLM53_DEFAULT_RMS_EPS, &mut rms_got);
    let rms_exp = rmsnorm_f64(&x64, &w64, GLM53_DEFAULT_RMS_EPS as f64);
    let rms_err = rel_l2_f64(&rms_got.iter().map(|&v| v as f64).collect::<Vec<_>>(), &rms_exp);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        rms_err <= 1e-5,
        "rmsnorm_f32 matches pure-f64 oracle",
        || format!("rms_err={rms_err:.3e}"),
    )?;

    let mut ln_got = vec![0.0f32; n];
    layernorm_f32(&x_f32, &w_f32, &b_f32, GLM53_DEFAULT_LN_EPS, &mut ln_got);
    let ln_exp = layernorm_f64(&x64, &w64, &b64, GLM53_DEFAULT_LN_EPS as f64);
    let ln_err = rel_l2_f64(&ln_got.iter().map(|&v| v as f64).collect::<Vec<_>>(), &ln_exp);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        ln_err <= 1e-5,
        "layernorm_f32 (eps=1e-6) matches pure-f64 oracle",
        || format!("ln_err={ln_err:.3e}"),
    )?;

    let mut l2_got = x_f32.clone();
    l2_norm_fla_inplace_f32(&mut l2_got, 1e-6);
    let l2_exp = l2_norm_fla_f64(&x64, 1e-6);
    let l2_err = rel_l2_f64(&l2_got.iter().map(|&v| v as f64).collect::<Vec<_>>(), &l2_exp);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        l2_err <= 1e-5,
        "l2_norm_fla_inplace_f32 matches pure-f64 oracle",
        || format!("l2_err={l2_err:.3e}"),
    )?;

    let mut rope_got: Vec<f32> = (0..4 * 128).map(|_| rng.signed_f32(1.5)).collect();
    let mut rope_exp: Vec<f64> = rope_got.iter().map(|&v| v as f64).collect();
    let pos = rng.range_usize(1, 512);
    apply_rope_interleaved_heads_f32(&mut rope_got, 4, 128, 64, pos, GLM53_744B_ROPE_THETA);
    apply_rope_interleaved_f64(&mut rope_exp, 4, 128, 64, pos, GLM53_744B_ROPE_THETA as f64);
    let rope_err = rel_l2_f64(&rope_got.iter().map(|&v| v as f64).collect::<Vec<_>>(), &rope_exp);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        rope_err <= 1e-5,
        "interleaved partial NORM RoPE (theta=8M, 64/128) matches pure-f64 oracle",
        || format!("rope_err={rope_err:.3e}"),
    )?;

    let logits_f32: Vec<f32> = (0..32).map(|_| rng.signed_f32(3.0)).collect();
    let bias_f32: Vec<f32> = (0..32).map(|_| rng.signed_f32(0.5)).collect();
    let got_r = route_sigmoid_bias(
        &logits_f32,
        Some(&bias_f32),
        8,
        true,
        GLM53_DEFAULT_ROUTED_SCALE,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "route_sigmoid_bias", e))?;
    let exp_r = route_sigmoid_bias_f64(
        &logits_f32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        Some(&bias_f32.iter().map(|&v| v as f64).collect::<Vec<_>>()),
        8,
        true,
        GLM53_DEFAULT_ROUTED_SCALE as f64,
    );
    for (k, (&(ge, gw), &(ee, ew))) in got_r.iter().zip(exp_r.iter()).enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            (10 + k) as u64,
            ge == ee,
            "2.5-scaled sigmoid+bias router selects exact expert ids",
            || format!("k={k} got={ge} exp={ee}"),
        )?;
        check_close_f64(SUITE, scenario, seed, (20 + k) as u64, "router_w", gw as f64, ew, 1e-5, 1e-5)?;
    }
    checks += 5 + 16;

    let n_embd = 16usize;
    let n_heads = 2usize;
    let head_dim = 8usize;
    let d_inner = n_heads * head_dim;
    fn rand_mat_pair(rng: &mut SimRng, r: usize, c: usize) -> (R4Matrix, Vec<f64>) {
        let v: Vec<f32> = (0..r * c).map(|_| rng.signed_f32(0.2)).collect();
        let v64: Vec<f64> = v.iter().map(|&x| x as f64).collect();
        (R4Matrix::from_f32_slice(&v, r, c).unwrap(), v64)
    }
    let (wq, wq64) = rand_mat_pair(&mut rng, d_inner, n_embd);
    let (wk, wk64) = rand_mat_pair(&mut rng, d_inner, n_embd);
    let (wv, wv64) = rand_mat_pair(&mut rng, d_inner, n_embd);
    let (wo, wo64) = rand_mat_pair(&mut rng, n_embd, d_inner);
    let (wfa, wfa64) = rand_mat_pair(&mut rng, head_dim, n_embd);
    let (wfb, wfb64) = rand_mat_pair(&mut rng, d_inner, head_dim);
    let (wbeta, wbeta64) = rand_mat_pair(&mut rng, n_heads, n_embd);
    let (wga, wga64) = rand_mat_pair(&mut rng, head_dim, n_embd);
    let (wgb, wgb64) = rand_mat_pair(&mut rng, d_inner, head_dim);
    let conv_q: Vec<f32> = (0..d_inner * 4).map(|_| rng.signed_f32(0.25)).collect();
    let conv_k: Vec<f32> = (0..d_inner * 4).map(|_| rng.signed_f32(0.25)).collect();
    let conv_v: Vec<f32> = (0..d_inner * 4).map(|_| rng.signed_f32(0.25)).collect();
    let dt_bias: Vec<f32> = (0..d_inner).map(|_| rng.signed_f32(0.4)).collect();
    let ssm_a: Vec<f32> = (0..n_heads).map(|_| -0.4 - rng.next_f32()).collect();
    let o_norm: Vec<f32> = (0..head_dim).map(|_| 0.7 + 0.6 * rng.next_f32()).collect();

    let kw = KdaLayerWeights {
        n_embd,
        n_heads,
        head_dim,
        d_conv: 4,
        w_q: wq,
        w_k: wk,
        w_v: wv,
        w_o: wo,
        conv_q: conv_q.clone(),
        conv_k: conv_k.clone(),
        conv_v: conv_v.clone(),
        w_f_a: wfa,
        w_f_b: wfb,
        dt_bias: dt_bias.clone(),
        ssm_a: ssm_a.clone(),
        w_beta: wbeta,
        w_g_a: wga,
        w_g_b: wgb,
        o_norm: o_norm.clone(),
    };
    let okw = OracleKdaWeightsF64 {
        n_embd,
        n_heads,
        head_dim,
        d_conv: 4,
        w_q: wq64,
        w_k: wk64,
        w_v: wv64,
        w_o: wo64,
        conv_q: conv_q.iter().map(|&v| v as f64).collect(),
        conv_k: conv_k.iter().map(|&v| v as f64).collect(),
        conv_v: conv_v.iter().map(|&v| v as f64).collect(),
        w_f_a: wfa64,
        w_f_b: wfb64,
        dt_bias: dt_bias.iter().map(|&v| v as f64).collect(),
        ssm_a: ssm_a.iter().map(|&v| v as f64).collect(),
        w_beta: wbeta64,
        w_g_a: wga64,
        w_g_b: wgb64,
        o_norm: o_norm.iter().map(|&v| v as f64).collect(),
    };

    for (bi, &bound) in [GLM53_FLASH_KDA_GATE_LOWER_BOUND, f32::NEG_INFINITY].iter().enumerate() {
        let mut st = KdaLayerState::new(n_heads, head_dim, 4).unwrap();
        let mut ost = OracleKdaStateF64::new(n_heads, head_dim, 4);
        for step in 0..5usize {
            let xt: Vec<f32> = (0..n_embd).map(|_| rng.signed_f32(0.8)).collect();
            let xt64: Vec<f64> = xt.iter().map(|&v| v as f64).collect();
            let mut got = vec![0.0f32; n_embd];
            kda_step_layer(&kw, &mut st, &xt, GLM53_DEFAULT_RMS_EPS, bound, &mut got).unwrap();
            let exp = oracle_kda_step_f64(&okw, &mut ost, &xt64, GLM53_DEFAULT_RMS_EPS as f64, bound as f64);
            let err = rel_l2_f64(&got.iter().map(|&v| v as f64).collect::<Vec<_>>(), &exp);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (30 + bi * 10 + step) as u64,
                err <= 1e-4,
                "KDA recurrence matches pure-f64 oracle for bounded and softplus decay modes",
                || format!("bound={bound} step={step} err={err:.3e}"),
            )?;
            checks += 1;
        }
    }

    let (hc_fn, hc_fn64) = rand_mat_pair(&mut rng, MHC_MIX_DIM, 4 * n_embd);
    let mut hc_base = [0.0f32; MHC_MIX_DIM];
    let mut hc_base64 = [0.0f64; MHC_MIX_DIM];
    for i in 0..MHC_MIX_DIM {
        let v = rng.signed_f32(0.5);
        hc_base[i] = v;
        hc_base64[i] = v as f64;
    }
    let hc_scale = [0.25f32, 0.3f32, 0.4f32];
    let hc_scale64 = [0.25f64, 0.3f64, 0.4f64];
    let mhc_w = MhcSublayerWeights {
        hc_fn,
        hc_base,
        hc_scale,
    };
    let omhc_w = OracleMhcSublayerF64 {
        hc_fn: hc_fn64,
        hc_base: hc_base64,
        hc_scale: hc_scale64,
    };
    let x0: Vec<f32> = (0..n_embd).map(|_| rng.signed_f32(1.0)).collect();
    let sub: Vec<f32> = (0..n_embd).map(|_| rng.signed_f32(0.7)).collect();
    let streams = mhc_init_streams(&x0);
    let streams64: Vec<f64> = streams.iter().map(|&v| v as f64).collect();
    let pre = mhc_pre(
        &streams,
        &mhc_w,
        n_embd,
        GLM53_DEFAULT_RMS_EPS,
        GLM53_FLASH_HC_SINKHORN_ITERS,
        GLM53_FLASH_HC_EPS,
    )
    .unwrap();
    let (omix, opost, ocomb) = oracle_mhc_pre_f64(
        &streams64,
        &omhc_w,
        n_embd,
        GLM53_DEFAULT_RMS_EPS as f64,
        GLM53_FLASH_HC_SINKHORN_ITERS,
        GLM53_FLASH_HC_EPS as f64,
    );
    let mut post_streams = vec![0.0f32; 4 * n_embd];
    mhc_post(&sub, &streams, &pre, n_embd, &mut post_streams).unwrap();
    let opost_streams = oracle_mhc_post_f64(
        &sub.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &streams64,
        &opost,
        &ocomb,
        n_embd,
    );
    let mut collapsed = vec![0.0f32; n_embd];
    mhc_collapse_mean(&post_streams, n_embd, &mut collapsed).unwrap();
    let ocollapsed = oracle_mhc_collapse_mean_f64(&opost_streams, n_embd);
    let mhc_err = rel_l2_f64(&collapsed.iter().map(|&v| v as f64).collect::<Vec<_>>(), &ocollapsed);
    let mix_err = rel_l2_f64(&pre.mixed.iter().map(|&v| v as f64).collect::<Vec<_>>(), &omix);
    check_invariant(
        SUITE,
        scenario,
        seed,
        60,
        mhc_err <= 1e-4 && mix_err <= 1e-4,
        "4-stream Sinkhorn-20 mHC pre/post/collapse matches pure-f64 oracle",
        || format!("mix_err={mix_err:.3e} mhc_err={mhc_err:.3e}"),
    )?;
    checks += 1;

    let hd = 8usize;
    let kpool = 4usize;
    let ape: Vec<f32> = (0..kpool * hd).map(|_| rng.signed_f32(0.4)).collect();
    let ape64: Vec<f64> = ape.iter().map(|&v| v as f64).collect();
    let mut kc = KpoolIndexerCache::new(hd, kpool).unwrap();
    let mut okc = OracleKpoolCacheF64::new(hd, kpool);
    for _ in 0..10 {
        let k: Vec<f32> = (0..hd).map(|_| rng.signed_f32(1.0)).collect();
        let g: Vec<f32> = (0..hd).map(|_| rng.signed_f32(0.8)).collect();
        kc.push_token(&k, &g, &ape).unwrap();
        okc.push(
            k.iter().map(|&v| v as f64).collect(),
            g.iter().map(|&v| v as f64).collect(),
            &ape64,
        );
    }
    let q_idx: Vec<f32> = (0..4 * hd).map(|_| rng.signed_f32(1.0)).collect();
    let wp_idx: Vec<f32> = (0..4).map(|_| 0.4 + rng.next_f32()).collect();
    let sel_got = kc.select_positions(&q_idx, &wp_idx, 4, 4, true).unwrap();
    let sel_exp = okc.select(
        &q_idx.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &wp_idx.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        4,
        4,
        true,
    );
    let pk_flat_exp: Vec<f64> = okc.pooled_k.iter().flat_map(|v| v.iter().copied()).collect();
    let pk_err = rel_l2_f64(&kc.pooled_k.iter().map(|&v| v as f64).collect::<Vec<_>>(), &pk_flat_exp);
    check_invariant(
        SUITE,
        scenario,
        seed,
        61,
        pk_err <= 1e-5 && sel_got == sel_exp,
        "kpool=4 key compression and top-k+tail selection match pure-f64 oracle",
        || format!("pk_err={pk_err:.3e} got={sel_got:?} exp={sel_exp:?}"),
    )?;
    checks += 1;

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    report.checks_passed += exl3_diff::run_exl3_static_tables_diff()?;

    let phase1 = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let mut checks = 0u64;
        checks += run_quants_and_r4_diff(seed)?;
        checks += run_ops_kda_mhc_kpool_diff(seed)?;
        checks += exl3_diff::run_exl3_seed_diff(seed)?;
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
