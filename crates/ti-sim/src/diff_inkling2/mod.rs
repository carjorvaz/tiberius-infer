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
    dequantize_row_any, dequantize_row_q2_0, dequantize_row_q2_0_scalar, dot_f32_slice,
    dot_q2_0_f32, dot_q2_0_f32_scalar, f32_to_f16, quant_dot_row_f32, route_sigmoid_bias_inkling2,
    situ_activation_f32, Inkling2ExpertBank, BLOCK_Q2_0_BYTES, QK2_0,
};
use ti_inkling2::sconv::SConvSlotState;

use crate::harness::{
    check_close_f64, check_invariant, run_seeds_parallel, sim_threads, with_pinned_pool,
    SimConfig, SimFailure, SimReport, SimRng,
};
use crate::oracle_quants::independent_dequant_f64;

use oracle::{
    attn_res_mix_f64, l2_clip_heads_f64, log_pos_scale_f64, loop_control_f64,
    oracle_dequant_q2_0_f64, oracle_dot_q2_0_f64, oracle_eval_expert_f64,
    oracle_eval_routed_moe_f64, rmsnorm_nogamma_f64, route_sigmoid_bias_f64, situ_f64,
    OracleExpertF64, OracleSConvBankF64,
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
            match ty {
                GgmlType::Q2_0
                | GgmlType::Q4_0
                | GgmlType::IQ4_NL
                | GgmlType::IQ4_XS
                | GgmlType::IQ3_S
                | GgmlType::IQ3_XXS
                | GgmlType::Q8_0 => {
                    let mag = 0.02 + 0.08 * rng.next_f32();
                    let signed = if rng.chance(1, 2) { mag } else { -mag };
                    let d = f32_to_f16(signed);
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                }
                GgmlType::Q2_K => {
                    let d = f32_to_f16(0.02 + 0.08 * rng.next_f32());
                    let dmin = f32_to_f16(0.01 + 0.04 * rng.next_f32());
                    raw[off + 80..off + 82].copy_from_slice(&d.to_le_bytes());
                    raw[off + 82..off + 84].copy_from_slice(&dmin.to_le_bytes());
                }
                GgmlType::Q4_K | GgmlType::Q5_K => {
                    let d = f32_to_f16(0.02 + 0.08 * rng.next_f32());
                    let dmin = f32_to_f16(0.01 + 0.04 * rng.next_f32());
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                }
                GgmlType::Q6_K => {
                    let d = f32_to_f16(0.005 + 0.02 * rng.next_f32());
                    raw[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
                }
                GgmlType::F16 => {
                    let h = f32_to_f16(rng.signed_f32(1.5));
                    raw[off..off + 2].copy_from_slice(&h.to_le_bytes());
                }
                GgmlType::BF16 => {
                    let bits = (rng.signed_f32(1.5).to_bits() >> 16) as u16;
                    raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
                GgmlType::F32 => {
                    let v = rng.signed_f32(1.5);
                    raw[off..off + 4].copy_from_slice(&v.to_le_bytes());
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
        GgmlType::Q2_0,
        GgmlType::Q4_0,
        GgmlType::Q2_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::IQ4_NL,
        GgmlType::IQ4_XS,
        GgmlType::IQ3_S,
        GgmlType::IQ3_XXS,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::F32,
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

fn build_oracle_experts_from_bank(
    ty_gu: GgmlType,
    gu_raw: &[u8],
    ty_dn: GgmlType,
    dn_raw: &[u8],
    n_expert: usize,
    n_embd: usize,
    n_ff_exp: usize,
) -> Vec<OracleExpertF64> {
    let gu_rb = ty_gu.nbytes(n_embd).unwrap();
    let dn_rb = ty_dn.nbytes(n_ff_exp).unwrap();
    let deq = |ty: GgmlType, slice: &[u8], k: usize| -> Vec<f64> {
        if ty == GgmlType::Q2_0 {
            oracle_dequant_q2_0_f64(slice, k)
        } else {
            independent_dequant_f64(ty, slice, k)
        }
    };
    let mut experts = Vec::with_capacity(n_expert);
    for e in 0..n_expert {
        let gu_base = e * 2 * n_ff_exp * gu_rb;
        let mut w_gate = Vec::with_capacity(n_ff_exp * n_embd);
        let mut w_up = Vec::with_capacity(n_ff_exp * n_embd);
        for j in 0..n_ff_exp {
            let g_off = gu_base + j * gu_rb;
            let u_off = gu_base + (n_ff_exp + j) * gu_rb;
            w_gate.extend_from_slice(&deq(ty_gu, &gu_raw[g_off..g_off + gu_rb], n_embd));
            w_up.extend_from_slice(&deq(ty_gu, &gu_raw[u_off..u_off + gu_rb], n_embd));
        }
        let dn_base = e * n_embd * dn_rb;
        let mut w_down = Vec::with_capacity(n_embd * n_ff_exp);
        for r in 0..n_embd {
            let r_off = dn_base + r * dn_rb;
            w_down.extend_from_slice(&deq(ty_dn, &dn_raw[r_off..r_off + dn_rb], n_ff_exp));
        }
        experts.push(OracleExpertF64 {
            w_gate,
            w_up,
            w_down,
        });
    }
    experts
}

fn run_q2_0_and_moe_diff(seed: u64, pool: Option<&PinnedWorkerPool>) -> Result<u64, SimFailure> {
    let scenario = "inkling2_q2_0_and_moe_diff";
    let mut rng = SimRng::new(seed ^ 0x1A2B_0200_7777);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        QK2_0 == 64 && BLOCK_Q2_0_BYTES == 18 && GgmlType::Q2_0.block_info() == (64, 18),
        "Q2_0 constants match GGML (64 elems, 18 bytes)",
        || format!("QK2_0={QK2_0} BLOCK_Q2_0_BYTES={BLOCK_Q2_0_BYTES}"),
    )?;
    checks += 1;

    let mut all_byte_blk = vec![0u8; 16 * BLOCK_Q2_0_BYTES];
    let scale_cases = [
        f32_to_f16(0.25),
        f32_to_f16(-0.125),
        f32_to_f16(0.0),
        f32_to_f16(1.5),
        f32_to_f16(-0.03125),
        f32_to_f16(0.0009765625),
        f32_to_f16(3.75),
        f32_to_f16(-2.5),
    ];
    for bi in 0..16usize {
        let off = bi * BLOCK_Q2_0_BYTES;
        let d16 = scale_cases[bi % scale_cases.len()];
        all_byte_blk[off..off + 2].copy_from_slice(&d16.to_le_bytes());
        for j in 0..16usize {
            all_byte_blk[off + 2 + j] = (bi * 16 + j) as u8;
        }
    }
    let cols_ex = 16 * QK2_0;
    let mut dq_simd = vec![0.0f32; cols_ex];
    let mut dq_scal = vec![0.0f32; cols_ex];
    let mut dq_any = vec![0.0f32; cols_ex];
    dequantize_row_q2_0(&all_byte_blk, &mut dq_simd)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "dequantize_row_q2_0", e))?;
    dequantize_row_q2_0_scalar(&all_byte_blk, &mut dq_scal)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "dequantize_row_q2_0_scalar", e))?;
    dequantize_row_any(GgmlType::Q2_0, &all_byte_blk, &mut dq_any)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "dequantize_row_any(Q2_0)", e))?;
    let ref_ex = oracle_dequant_q2_0_f64(&all_byte_blk, cols_ex);
    let simd64: Vec<f64> = dq_simd.iter().map(|&v| v as f64).collect();
    let ex_err = rel_l2_f64(&simd64, &ref_ex);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        dq_simd
            .iter()
            .zip(dq_scal.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && dq_simd
                .iter()
                .zip(dq_any.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && ex_err <= 1e-6,
        "Q2_0 exhaustive 0x00..=0xFF dequant matches scalar bit-exact and pure-f64 oracle <= 1e-6",
        || format!("ex_err={ex_err:.3e}"),
    )?;
    checks += 1;

    for (ci, &cols) in [64usize, 128, 256, 768, 2304].iter().enumerate() {
        let raw = fill_valid_quant_bytes(&mut rng, GgmlType::Q2_0, 1, cols);
        let x32: Vec<f32> = (0..cols).map(|_| rng.signed_f32(1.4)).collect();
        let x64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();

        let mut g_simd = vec![0.0f32; cols];
        let mut g_scal = vec![0.0f32; cols];
        dequantize_row_q2_0(&raw, &mut g_simd)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "dequant q2_0", e))?;
        dequantize_row_q2_0_scalar(&raw, &mut g_scal)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "dequant q2_0 sc", e))?;
        let exp_deq = oracle_dequant_q2_0_f64(&raw, cols);
        let g64: Vec<f64> = g_simd.iter().map(|&v| v as f64).collect();
        let dq_err = rel_l2_f64(&g64, &exp_deq);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            g_simd
                .iter()
                .zip(g_scal.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && dq_err <= 1e-5,
            "Q2_0 dequantize matches scalar bit-exact and pure-f64 oracle across Inkling2 widths",
            || format!("cols={cols} dq_err={dq_err:.3e}"),
        )?;

        let d_simd = dot_q2_0_f32(&raw, &x32)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + ci as u64, "dot_q2_0_f32", e))?;
        let d_scal = dot_q2_0_f32_scalar(&raw, &x32).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 20 + ci as u64, "dot_q2_0_f32_scalar", e)
        })?;
        let d_any = quant_dot_row_f32(GgmlType::Q2_0, &raw, &x32).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 20 + ci as u64, "quant_dot_row_f32(Q2_0)", e)
        })?;
        let d_ref = oracle_dot_q2_0_f64(&raw, &x64);
        let cond_scale = exp_deq
            .iter()
            .zip(x64.iter())
            .map(|(&w, &xv)| (w * xv).abs())
            .sum::<f64>();
        let simd_tol = (1e-5 * (cond_scale + 1.0)).min(1e-3);
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + ci as u64,
            d_simd.to_bits() == d_any.to_bits(),
            "quant_dot_row_f32(Q2_0) dispatches identically to dot_q2_0_f32",
            || format!("cols={cols} simd={d_simd} any={d_any}"),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            30 + ci as u64,
            "dot_q2_0_f32 vs pure-f64 oracle",
            d_simd as f64,
            d_ref,
            simd_tol,
            1e-5,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            40 + ci as u64,
            "dot_q2_0_f32_scalar vs pure-f64 oracle",
            d_scal as f64,
            d_ref,
            1e-5,
            1e-5,
        )?;
        checks += 4;
    }

    let mat_rows = 8usize;
    let mat_cols = 2304usize;
    let mat_raw = fill_valid_quant_bytes(&mut rng, GgmlType::Q2_0, mat_rows, mat_cols);
    let mat_rb = GgmlType::Q2_0.nbytes(mat_cols).unwrap();
    let mat_x32: Vec<f32> = (0..mat_cols).map(|_| rng.signed_f32(1.4)).collect();
    let mat_x64: Vec<f64> = mat_x32.iter().map(|&v| v as f64).collect();
    let mut mat_got = Vec::with_capacity(mat_rows);
    let mut mat_ref = Vec::with_capacity(mat_rows);
    for r in 0..mat_rows {
        let row = &mat_raw[r * mat_rb..(r + 1) * mat_rb];
        mat_got.push(
            dot_q2_0_f32(row, &mat_x32)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 48, "dot_q2_0_f32 matvec", e))?
                as f64,
        );
        mat_ref.push(oracle_dot_q2_0_f64(row, &mat_x64));
    }
    let mat_err = rel_l2_f64(&mat_got, &mat_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        49,
        mat_err <= 1e-5,
        "Q2_0 8x2304 matvec matches pure-f64 oracle rel_l2 <= 1e-5",
        || format!("mat_err={mat_err:.3e}"),
    )?;
    checks += 1;

    for (ti, &len) in [1usize, 7, 15, 16, 17, 31, 32, 33, 64, 137].iter().enumerate() {
        let a: Vec<f32> = (0..len).map(|_| rng.signed_f32(1.5)).collect();
        let b: Vec<f32> = (0..len).map(|_| rng.signed_f32(1.5)).collect();
        let got = dot_f32_slice(&a, &b)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50 + ti as u64, "dot_f32_slice", e))?;
        let exp: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
        let l1: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| ((x as f64) * (y as f64)).abs()).sum();
        let dot_tol = (1e-5 * (l1 + 1.0)).min(1e-3);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            50 + ti as u64,
            "dot_f32_slice vs pure-f64",
            got as f64,
            exp,
            dot_tol,
            1e-5,
        )?;
        checks += 1;
    }

    let moe_cases = [
        (GgmlType::Q2_0, GgmlType::Q2_0, 64usize, 64usize, 6usize, 3usize),
        (GgmlType::Q2_0, GgmlType::Q8_0, 128, 64, 6, 3),
        (GgmlType::Q2_0, GgmlType::F16, 64, 64, 4, 2),
        (GgmlType::Q4_K, GgmlType::Q2_0, 256, 64, 4, 2),
    ];
    for (mi, &(ty_gu, ty_dn, n_embd, n_ff_exp, n_expert, top_k)) in moe_cases.iter().enumerate() {
        let gu_raw = fill_valid_quant_bytes(&mut rng, ty_gu, n_expert * 2 * n_ff_exp, n_embd);
        let dn_raw = fill_valid_quant_bytes(&mut rng, ty_dn, n_expert * n_embd, n_ff_exp);
        let oracle_experts = build_oracle_experts_from_bank(
            ty_gu, &gu_raw, ty_dn, &dn_raw, n_expert, n_embd, n_ff_exp,
        );
        let bank = Inkling2ExpertBank::from_raw(
            ty_gu, gu_raw, ty_dn, dn_raw, n_expert, n_embd, n_ff_exp,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70 + mi as u64, "bank::from_raw", e))?;

        let x32: Vec<f32> = (0..n_embd).map(|_| rng.signed_f32(1.2)).collect();
        let x64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let beta = INKLING2_DEFAULT_SITU_BETA;
        let lbeta = INKLING2_DEFAULT_SITU_LINEAR_BETA;

        let eid = (seed as usize + mi) % n_expert;
        let mut single_got = vec![0.0f32; n_embd];
        bank.eval_single_expert(eid, &x32, beta, lbeta, &mut single_got).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80 + mi as u64, "eval_single_expert", e)
        })?;
        let single_ref = oracle_eval_expert_f64(
            &oracle_experts[eid].w_gate,
            &oracle_experts[eid].w_up,
            &oracle_experts[eid].w_down,
            n_embd,
            n_ff_exp,
            &x64,
            beta as f64,
            lbeta as f64,
        );
        let single_got64: Vec<f64> = single_got.iter().map(|&v| v as f64).collect();
        let s_err = rel_l2_f64(&single_got64, &single_ref);
        check_invariant(
            SUITE,
            scenario,
            seed,
            80 + mi as u64,
            s_err <= 1e-5,
            "Inkling2ExpertBank Q2_0 eval_single_expert matches pure-f64 oracle <= 1e-5",
            || format!("case={mi} ({ty_gu:?}/{ty_dn:?}) rel_l2={s_err:.3e}"),
        )?;

        let rlog32: Vec<f32> = (0..n_expert).map(|_| rng.signed_f32(2.0)).collect();
        let rbias32: Vec<f32> = (0..n_expert).map(|_| rng.signed_f32(0.4)).collect();
        let rlog64: Vec<f64> = rlog32.iter().map(|&v| v as f64).collect();
        let rbias64: Vec<f64> = rbias32.iter().map(|&v| v as f64).collect();
        let sel_prod = route_sigmoid_bias_inkling2(
            &rlog32,
            Some(&rbias32),
            top_k,
            INKLING2_DEFAULT_ROUTE_SCALE,
            INKLING2_DEFAULT_EXPERT_NORM_EPS,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 90 + mi as u64, "route", e))?;
        let sel_ref = route_sigmoid_bias_f64(
            &rlog64,
            Some(&rbias64),
            top_k,
            INKLING2_DEFAULT_ROUTE_SCALE as f64,
            INKLING2_DEFAULT_EXPERT_NORM_EPS as f64,
        );

        let mut moe_ser = vec![0.0f32; n_embd];
        bank.eval_routed_moe(&sel_prod, &x32, beta, lbeta, None, &mut moe_ser)
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 95 + mi as u64, "eval_routed_moe ser", e)
            })?;
        let moe_ref = oracle_eval_routed_moe_f64(
            &oracle_experts,
            &sel_ref,
            n_embd,
            n_ff_exp,
            &x64,
            beta as f64,
            lbeta as f64,
        );
        let moe_ser64: Vec<f64> = moe_ser.iter().map(|&v| v as f64).collect();
        let m_err = rel_l2_f64(&moe_ser64, &moe_ref);
        check_invariant(
            SUITE,
            scenario,
            seed,
            95 + mi as u64,
            m_err <= 1e-5,
            "Inkling2ExpertBank Q2_0 eval_routed_moe matches pure-f64 oracle <= 1e-5",
            || format!("case={mi} ({ty_gu:?}/{ty_dn:?}) rel_l2={m_err:.3e}"),
        )?;

        if let Some(p) = pool {
            let mut moe_par = vec![0.0f32; n_embd];
            bank.eval_routed_moe(&sel_prod, &x32, beta, lbeta, Some(p), &mut moe_par)
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 100 + mi as u64, "eval_routed_moe par", e)
                })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                100 + mi as u64,
                moe_par
                    .iter()
                    .zip(moe_ser.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Inkling2ExpertBank Q2_0 parallel eval_routed_moe matches serial bit-exact",
                || format!("case={mi} ({ty_gu:?}/{ty_dn:?}) parallel mismatch"),
            )?;
            checks += 1;
        }
        checks += 2;
    }

    let mut bad60 = vec![0.0f32; 60];
    let mut bad64 = vec![0.0f32; 64];
    let x64_dummy = vec![0.0f32; 64];
    let errs_ok = dequantize_row_q2_0(&[0u8; 18], &mut bad60).is_err()
        && dequantize_row_q2_0_scalar(&[0u8; 18], &mut bad60).is_err()
        && dequantize_row_q2_0(&[0u8; 17], &mut bad64).is_err()
        && dot_q2_0_f32(&[0u8; 18], &bad60).is_err()
        && dot_q2_0_f32_scalar(&[0u8; 17], &x64_dummy).is_err()
        && dot_f32_slice(&bad60, &bad64).is_err()
        && Inkling2ExpertBank::from_raw(GgmlType::Q2_0, vec![0u8; 10], GgmlType::Q2_0, vec![0u8; 10], 1, 64, 64).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        120,
        errs_ok,
        "Q2_0 APIs reject malformed dims and truncated slices explicitly",
        || "expected Err on malformed Q2_0 inputs".to_string(),
    )?;
    checks += 1;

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
        checks += run_q2_0_and_moe_diff(seed, None)?;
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
                c += run_q2_0_and_moe_diff(seed, Some(&pool))?;
                c += synth_gguf_e2e::run_synth_gguf_e2e_diff(seed, &pool)?;
                c += synth_gguf_e2e::run_synth_q2_0_gguf_e2e_diff(seed, &pool)?;
            }
            Ok(c)
        })?;
    }

    Ok(report)
}
