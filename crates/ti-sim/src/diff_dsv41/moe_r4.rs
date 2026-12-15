use std::collections::BTreeSet;
use ti_dsv41::cpu_iq::repack_r4::AlignedR4Buf;
use ti_dsv41::cpu_iq::{matmul_r4_m1_ext, matmul_r4_packed_ext, matmul_r4_scalar_ext, matmul_rows_packed, Dsv41CpuPool};
use ti_dsv41::dspark::{dot_q2_k_q8_k_mt_scalar, f32_to_f16, repack_q8_0_grouped_to_soa_into};
use ti_dsv41::moe::{CpuMoeExperts, OwnedCpuMoe};
use ti_dsv41::quants::{
    dequantize_row_q8_0, dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar,
    dot_iq2_xxs_q8_k_scalar, dot_iq3_s_q8_k_scalar, dot_iq3_xxs_q8_k_scalar, dot_mxfp4_q8_k_scalar,
    dot_q3_k_q8_k_scalar, f16_to_f32, quantize_row_q8_k, BlockQ8K, QK_K,
};
use ti_dsv41::tables::{IQ2S_GRID, IQ3XXS_GRID};
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use crate::harness::{
    check_close_f64, check_invariant, sim_threads, try_par_map_indexed, with_pinned_pool,
    SimFailure, SimRng, TempFileGuard,
};
use crate::oracle_quants::{independent_dequant_iq1_m_f64, independent_dequant_iq2_s_f64, independent_dequant_iq2_xs_f64, independent_dequant_iq2_xxs_f64, independent_dequant_iq3_s_f64, independent_dequant_iq3_xxs_f64, independent_dequant_mxfp4_f64, independent_dequant_q2_k_f64};
use super::attn_mhc::dummy_dsv41_engram_cfg;
use super::dspark_soa::Dsv41Mt2RowKernel;
use super::quants::{
    dot_f64_with_q8k, independent_dequant_q3_k_f64, make_random_iq_mat, make_random_iq_row,
};
use super::SUITE;

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub struct MoeRawWeights<'a> {
    pub d: usize,
    pub ff: usize,
    pub gate_ty: GgmlType,
    pub gate_all: &'a [u8],
    pub up_ty: GgmlType,
    pub up_all: &'a [u8],
    pub down_ty: GgmlType,
    pub down_all: &'a [u8],
    pub clamp: f32,
}

fn dot_moe_row_scalar(ty: GgmlType, row: &[u8], y: &[BlockQ8K]) -> f32 {
    match ty {
        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, y),
        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, y),
        GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, y),
        GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, y),
        GgmlType::IQ3_S => dot_iq3_s_q8_k_scalar(row, y),
        GgmlType::Q3_K => dot_q3_k_q8_k_scalar(row, y),
        GgmlType::MXFP4 => dot_mxfp4_q8_k_scalar(row, y),
        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, y),
        GgmlType::Q2_K => {
            let mut out = [0.0f32; 1];
            dot_q2_k_q8_k_mt_scalar(row, &[y], &mut out);
            out[0]
        }
        _ => unreachable!(),
    }
}

fn dequant_moe_row_f64(ty: GgmlType, row: &[u8], nb: usize) -> Vec<f64> {
    match ty {
        GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(row, nb),
        GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(row, nb),
        GgmlType::IQ2_S => independent_dequant_iq2_s_f64(row, nb),
        GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(row, nb),
        GgmlType::IQ3_S => independent_dequant_iq3_s_f64(row, nb),
        GgmlType::Q3_K => independent_dequant_q3_k_f64(row, nb),
        GgmlType::MXFP4 => independent_dequant_mxfp4_f64(row, nb),
        GgmlType::IQ1_M => independent_dequant_iq1_m_f64(row, nb),
        GgmlType::Q2_K => independent_dequant_q2_k_f64(row, nb),
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn check_moe_r4_vs_raw_with_tie_slack(
    suite: &'static str,
    scenario: &'static str,
    seed: u64,
    tick: u64,
    label: &str,
    weights: &MoeRawWeights<'_>,
    cur: &[f32],
    nt: usize,
    jobs: &[(usize, Vec<(usize, f32)>)],
    out_r4: &[f32],
    out_raw: &[f32],
    atol: f64,
    rtol: f64,
) -> Result<(), SimFailure> {
    let d = weights.d;
    let ff = weights.ff;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;
    assert_eq!(cur.len(), nt * d);
    assert_eq!(out_r4.len(), nt * d);
    assert_eq!(out_raw.len(), nt * d);

    let g_rb = weights.gate_ty.nbytes(d).unwrap();
    let u_rb = weights.up_ty.nbytes(d).unwrap();
    let d_rb = weights.down_ty.nbytes(ff).unwrap();
    let mut tok_ties: Vec<Option<Vec<(usize, Vec<(usize, f64)>)>>> = vec![None; nt];

    for t in 0..nt {
        for r in 0..d {
            let idx = t * d + r;
            let got = out_r4[idx] as f64;
            let exp = out_raw[idx] as f64;
            if got.is_finite() && exp.is_finite() && (got - exp).abs() <= atol + rtol * exp.abs() {
                continue;
            }
            if tok_ties[t].is_none() {
                let mut x_q8 = vec![BlockQ8K::default(); nb_x];
                quantize_row_q8_k(&cur[t * d..(t + 1) * d], &mut x_q8);
                let mut per_exp = Vec::new();
                let mut mid_f32 = vec![0.0f32; ff];
                let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
                for (eid, pairs) in jobs {
                    for &(tok, wt) in pairs {
                        if tok != t {
                            continue;
                        }
                        for k in 0..ff {
                            let g_off = (*eid * ff + k) * g_rb;
                            let u_off = (*eid * ff + k) * u_rb;
                            let g = dot_moe_row_scalar(
                                weights.gate_ty,
                                &weights.gate_all[g_off..g_off + g_rb],
                                &x_q8,
                            );
                            let u = dot_moe_row_scalar(
                                weights.up_ty,
                                &weights.up_all[u_off..u_off + u_rb],
                                &x_q8,
                            )
                            .clamp(-weights.clamp, weights.clamp);
                            let silu_g = (g / (1.0f32 + (-g).exp())).min(weights.clamp);
                            mid_f32[k] = silu_g * u;
                        }
                        quantize_row_q8_k(&mid_f32, &mut mid_q8);
                        let mut ties = Vec::new();
                        for k in 0..ff {
                            let bd = mid_q8[k / QK_K].d as f64;
                            if bd != 0.0 {
                                let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                if (frac - 0.5).abs() < 1e-2 {
                                    ties.push((k, (wt as f64).abs() * bd.abs()));
                                }
                            }
                        }
                        if !ties.is_empty() {
                            per_exp.push((*eid, ties));
                        }
                    }
                }
                tok_ties[t] = Some(per_exp);
            }
            let mut tie_slack = 0.0f64;
            if let Some(ref per_exp) = tok_ties[t] {
                for (eid, ties) in per_exp {
                    let dn_off = (*eid * d + r) * d_rb;
                    let dn_w = dequant_moe_row_f64(
                        weights.down_ty,
                        &weights.down_all[dn_off..dn_off + d_rb],
                        nb_ff,
                    );
                    for &(k, wt_bd) in ties {
                        tie_slack += wt_bd * dn_w[k].abs();
                    }
                }
            }
            check_close_f64(
                suite,
                scenario,
                seed,
                tick,
                label,
                got,
                exp,
                atol + tie_slack,
                rtol,
            )?;
        }
    }
    Ok(())
}

pub(super) fn run_moe_r4_batch_and_f64_oracle_diff(
    seed: u64,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_moe_r4_m1_to_m12_vs_raw_and_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xD541_0004);
    let d = 512usize;
    let ff = 512usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    let g_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let u_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let d_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();
    let mut g_all = Vec::with_capacity(n_exp * ff * g_rb);
    let mut u_all = Vec::with_capacity(n_exp * ff * u_rb);
    let mut d_all = Vec::with_capacity(n_exp * d * d_rb);
    for _ in 0..n_exp * ff {
        g_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        u_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_x, &mut rng));
    }
    for _ in 0..n_exp * d {
        d_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_ff, &mut rng));
    }

    let guard = TempFileGuard::new("dsv41_moe_diff", seed, "gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 3] = [
        ("blk.0.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XXS as u32, &g_all),
        ("blk.0.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XS as u32, &u_all),
        ("blk.0.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], GgmlType::IQ1_M as u32, &d_all),
    ];
    let mut offsets = [0usize; 3];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write moe diff gguf", e.to_string())
    })?;

    let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
    cfg.block_count = 1;
    cfg.n_embd = d;
    cfg.n_ff_exp = ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = 6;
    cfg.swiglu_clamp_exp = vec![7.0];
    cfg.swiglu_clamp_shexp = vec![7.0];

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "open moe diff gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "from_gguf raw", e.to_string())
    })?;
    moe_raw.set_use_r4(false);
    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "from_gguf r4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 16);

    let weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_all,
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_all,
        down_ty: GgmlType::IQ1_M,
        down_all: &d_all,
        clamp: 7.0,
    };
    let mut checks = 0u64;

    for m_tok in [1usize, 2, 3, 4, 6, 8, 12] {
        let cur: Vec<f32> = (0..m_tok * d).map(|_| rng.signed_f32(1.2)).collect();
        let mut jobs = Vec::new();
        jobs.push((0usize, (0..m_tok).map(|t| (t, 0.25 + 0.03 * (t as f32))).collect()));
        if m_tok >= 2 {
            jobs.push((1usize, (0..m_tok).step_by(2).map(|t| (t, 0.4)).collect()));
            jobs.push((2usize, vec![(m_tok - 1, 0.35)]));
        }
        let mut out_raw = vec![0.0f32; m_tok * d];
        let mut out_r4 = vec![0.0f32; m_tok * d];
        let mut out_r4_bg = vec![0.0f32; m_tok * d];
        moe_raw.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_raw, pool);
        moe_r4.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_r4, pool);
        moe_r4.eval_cpu_jobs_bg_sync(0, &cur, m_tok, &jobs, 7.0, &mut out_r4_bg, pool);

        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            m_tok as u64,
            &format!("M={m_tok} raw vs R4 MoE"),
            &weights,
            &cur,
            m_tok,
            &jobs,
            &out_r4,
            &out_raw,
            1e-4,
            1e-4,
        )?;
        for i in 0..out_raw.len() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                m_tok as u64,
                out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
                "MoE R4 bg_sync matches fg bit-exact",
                || format!("M={m_tok} i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
            )?;
        }

        if m_tok == 1 {
            let mut x_q8 = vec![BlockQ8K::default(); nb_x];
            quantize_row_q8_k(&cur, &mut x_q8);
            let mut mid_f32 = vec![0.0f32; ff];
            for r in 0..ff {
                let g_w = independent_dequant_iq2_xxs_f64(&g_all[r * g_rb..(r + 1) * g_rb], nb_x);
                let u_w = independent_dequant_iq2_xs_f64(&u_all[r * u_rb..(r + 1) * u_rb], nb_x);
                let g = dot_f64_with_q8k(&g_w, &x_q8);
                let u = dot_f64_with_q8k(&u_w, &x_q8).clamp(-7.0, 7.0);
                let silu_g = (g / (1.0 + (-g).exp())).min(7.0);
                mid_f32[r] = (silu_g * u) as f32;
            }
            let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
            quantize_row_q8_k(&mid_f32, &mut mid_q8);
            for r in 0..d {
                let dn_w = independent_dequant_iq1_m_f64(&d_all[r * d_rb..(r + 1) * d_rb], nb_ff);
                let exp_v = 0.25 * dot_f64_with_q8k(&dn_w, &mid_q8);
                let mut tie_slack = 0.0f64;
                for k in 0..ff {
                    let bd = mid_q8[k / QK_K].d as f64;
                    if bd != 0.0 {
                        let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                        if (frac - 0.5).abs() < 1e-2 {
                            tie_slack += 0.25 * bd.abs() * dn_w[k].abs();
                        }
                    }
                }
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    r as u64,
                    "M=1 R4 MoE vs independent f64 IQ SwiGLU oracle",
                    out_r4[r] as f64,
                    exp_v,
                    5e-3 + tie_slack,
                    5e-3,
                )?;
            }
        }
        checks += 1;
    }

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}

pub(super) fn run_moe_fused_m1_and_nolut_diff(
    seed: u64,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "moe_fused_m1_general_bg_and_r4_nolut_diff";
    let mut rng = SimRng::new(seed ^ 0x40E0_0006);
    let d = 512usize;
    let ff = 512usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    let (g_all, _) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * ff, nb_x, &mut rng);
    let (u_all, _) = make_random_iq_mat(GgmlType::IQ2_XS, n_exp * ff, nb_x, &mut rng);
    let (d_all, _) = make_random_iq_mat(GgmlType::IQ1_M, n_exp * d, nb_ff, &mut rng);

    let mut own_raw = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ2_XXS,
        g_all.clone(),
        GgmlType::IQ2_XS,
        u_all.clone(),
        GgmlType::IQ1_M,
        d_all.clone(),
        false,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "OwnedCpuMoe raw", e))?;
    let mut own_r4 = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ2_XXS,
        g_all.clone(),
        GgmlType::IQ2_XS,
        u_all.clone(),
        GgmlType::IQ1_M,
        d_all.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "OwnedCpuMoe r4", e))?;
    let mut own_nl = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ2_XXS,
        g_all.clone(),
        GgmlType::IQ2_XS,
        u_all.clone(),
        GgmlType::IQ1_M,
        d_all.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "OwnedCpuMoe nolut", e))?;
    let weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_all,
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_all,
        down_ty: GgmlType::IQ1_M,
        down_all: &d_all,
        clamp: 7.0,
    };

    own_r4.moe.set_r4_limits_mode_ext(usize::MAX, 1, 8, false, false);
    own_nl.moe.set_r4_limits_mode_ext(usize::MAX, 1, 8, false, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        !own_r4.moe.r4_iq1m_nolut()
            && own_nl.moe.r4_iq1m_nolut()
            && own_r4.moe.r4_repacked_experts() == 0
            && own_r4.moe.r4_arena_bytes() == 0,
        "OwnedCpuMoe compact vs nolut mode flags and clean initial state",
        || format!("cmp_nl={} nl={}", own_r4.moe.r4_iq1m_nolut(), own_nl.moe.r4_iq1m_nolut()),
    )?;

    let cur: Vec<f32> = (0..d).map(|_| rng.signed_f32(1.4)).collect();
    let mut checks = 1u64;

    for n_cpu in [1usize, 2, 3, 4, 5, 6] {
        let jobs: Vec<(usize, Vec<(usize, f32)>)> = (0..n_cpu)
            .map(|j| (j, vec![(0usize, 0.1 + 0.07 * (j as f32))]))
            .collect();
        let mut out_fused_raw = vec![999.0f32; d];
        own_raw.moe.eval_cpu_jobs_m1_fused_fg(0, &cur, &jobs, 7.0, &mut out_fused_raw, pool);

        let mut out_fused_r4 = vec![888.0f32; d];
        own_r4.moe.eval_cpu_jobs_m1_fused_fg(0, &cur, &jobs, 7.0, &mut out_fused_r4, pool);
        check_invariant(
            SUITE,
            scenario,
            seed,
            n_cpu as u64,
            own_r4.moe.r4_repacked_experts() == n_cpu,
            "fused M=1 repacks exact count of touched experts",
            || format!("n_cpu={n_cpu} repacked={}", own_r4.moe.r4_repacked_experts()),
        )?;

        let mut out_bg_r4 = vec![777.0f32; d];
        own_r4.moe.eval_cpu_jobs_bg_sync(0, &cur, 1, &jobs, 7.0, &mut out_bg_r4, pool);

        let mut cur2 = Vec::with_capacity(2 * d);
        cur2.extend_from_slice(&cur);
        cur2.extend_from_slice(&cur);
        let mut out_gen = vec![0.0f32; 2 * d];
        own_raw.moe.eval_cpu_jobs(0, &cur2, 2, &jobs, 7.0, &mut out_gen, pool);

        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            n_cpu as u64,
            "fused M=1 R4 vs general path",
            &weights,
            &cur,
            1,
            &jobs,
            &out_fused_r4,
            &out_gen[..d],
            1e-5,
            1e-5,
        )?;
        for i in 0..d {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                n_cpu as u64,
                "fused M=1 raw vs general path",
                out_fused_raw[i] as f64,
                out_gen[i] as f64,
                1e-5,
                1e-5,
            )?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                n_cpu as u64,
                out_bg_r4[i].to_bits() == out_fused_r4[i].to_bits(),
                "fused M=1 bg_sync matches fg bit-exact",
                || format!("n_cpu={n_cpu} i={i} bg={} fg={}", out_bg_r4[i], out_fused_r4[i]),
            )?;
        }
        checks += 3;
    }

    for m_tok in [1usize, 2, 4, 8] {
        let cur_m: Vec<f32> = (0..m_tok * d).map(|_| rng.signed_f32(1.25)).collect();
        let jobs: Vec<(usize, Vec<(usize, f32)>)> = if m_tok == 1 {
            vec![(0, vec![(0, 0.6)]), (1, vec![(0, 0.4)])]
        } else {
            vec![
                (0, (0..m_tok).map(|t| (t, 0.3 + 0.02 * (t as f32))).collect()),
                (1, (0..m_tok).step_by(2).map(|t| (t, 0.5)).collect()),
            ]
        };
        let mut out_raw = vec![0.0f32; m_tok * d];
        let mut out_cmp = vec![0.0f32; m_tok * d];
        let mut out_nl = vec![0.0f32; m_tok * d];
        let mut out_nl_bg = vec![0.0f32; m_tok * d];
        own_raw.moe.eval_cpu_jobs(0, &cur_m, m_tok, &jobs, 7.0, &mut out_raw, pool);
        own_r4.moe.eval_cpu_jobs(0, &cur_m, m_tok, &jobs, 7.0, &mut out_cmp, pool);
        own_nl.moe.eval_cpu_jobs(0, &cur_m, m_tok, &jobs, 7.0, &mut out_nl, pool);
        own_nl.moe.eval_cpu_jobs_bg_sync(0, &cur_m, m_tok, &jobs, 7.0, &mut out_nl_bg, pool);

        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            m_tok as u64,
            "MoE R4 NOLUT vs raw",
            &weights,
            &cur_m,
            m_tok,
            &jobs,
            &out_nl,
            &out_raw,
            1e-5,
            1e-5,
        )?;
        for i in 0..out_raw.len() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                m_tok as u64,
                out_cmp[i].to_bits() == out_nl[i].to_bits()
                    && out_nl[i].to_bits() == out_nl_bg[i].to_bits(),
                "MoE R4 NOLUT matches compact and bg_sync bit-exact",
                || {
                    format!(
                        "M={m_tok} i={i} cmp={} nl={} bg={}",
                        out_cmp[i], out_nl[i], out_nl_bg[i]
                    )
                },
            )?;
        }
        checks += 2;
    }

    Ok(checks)
}

pub fn inward_align_4k_range(offset: u64, len: usize) -> Option<(u64, u64)> {
    const PAGE: u64 = 4096;
    let raw_end = offset.checked_add(len as u64)?;
    let start = offset.checked_add(PAGE - 1)? & !(PAGE - 1);
    let end = raw_end & !(PAGE - 1);
    if end > start {
        Some((start, end - start))
    } else {
        None
    }
}

fn oracle_eval_moe_jobs_scalar(
    weights: &MoeRawWeights<'_>,
    cur: &[f32],
    nt: usize,
    jobs: &[(usize, Vec<(usize, f32)>)],
) -> Vec<f32> {
    let d = weights.d;
    let ff = weights.ff;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;
    let g_rb = weights.gate_ty.nbytes(d).unwrap();
    let u_rb = weights.up_ty.nbytes(d).unwrap();
    let d_rb = weights.down_ty.nbytes(ff).unwrap();
    let mut x_q8_all = vec![vec![BlockQ8K::default(); nb_x]; nt];
    for t in 0..nt {
        quantize_row_q8_k(&cur[t * d..(t + 1) * d], &mut x_q8_all[t]);
    }
    let mut out = vec![0.0f32; nt * d];
    let mut mid_f32 = vec![0.0f32; ff];
    let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
    for (eid, pairs) in jobs {
        for &(t, wt) in pairs {
            for k in 0..ff {
                let g_off = (*eid * ff + k) * g_rb;
                let u_off = (*eid * ff + k) * u_rb;
                let g = dot_moe_row_scalar(
                    weights.gate_ty,
                    &weights.gate_all[g_off..g_off + g_rb],
                    &x_q8_all[t],
                );
                let u = dot_moe_row_scalar(
                    weights.up_ty,
                    &weights.up_all[u_off..u_off + u_rb],
                    &x_q8_all[t],
                )
                .clamp(-weights.clamp, weights.clamp);
                let silu_g = (g / (1.0f32 + (-g).exp())).min(weights.clamp);
                mid_f32[k] = silu_g * u;
            }
            quantize_row_q8_k(&mid_f32, &mut mid_q8);
            for r in 0..d {
                let dn_off = (*eid * d + r) * d_rb;
                let dv = dot_moe_row_scalar(
                    weights.down_ty,
                    &weights.down_all[dn_off..dn_off + d_rb],
                    &mid_q8,
                );
                out[t * d + r] += wt * dv;
            }
        }
    }
    out
}

pub(super) fn run_dsv41_w4_moe_lpt_scatter_diff(
    seed: u64,
    exhaustive: bool,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w4_moe_lpt_sort_and_scatter_nt_gt8_diff";
    let mut rng = SimRng::new(seed ^ 0xD544_1690);
    let d = 256usize;
    let ff = 256usize;
    let n_exp = 8usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    let g0_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let u0_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let d0_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();
    let g1_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let u1_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let d1_rb = GgmlType::IQ2_XS.nbytes(ff).unwrap();

    let mut g0_all = Vec::with_capacity(n_exp * ff * g0_rb);
    let mut u0_all = Vec::with_capacity(n_exp * ff * u0_rb);
    let mut d0_all = Vec::with_capacity(n_exp * d * d0_rb);
    let mut g1_all = Vec::with_capacity(n_exp * ff * g1_rb);
    let mut u1_all = Vec::with_capacity(n_exp * ff * u1_rb);
    let mut d1_all = Vec::with_capacity(n_exp * d * d1_rb);
    for _ in 0..n_exp * ff {
        g0_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        u0_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        g1_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        u1_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_x, &mut rng));
    }
    for _ in 0..n_exp * d {
        d0_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_ff, &mut rng));
        d1_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_ff, &mut rng));
    }

    let guard = TempFileGuard::new("dsv41_lpt_scatter", seed, "gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&6u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 6] = [
        (
            "blk.0.ffn_gate_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            GgmlType::IQ2_XXS as u32,
            &g0_all,
        ),
        (
            "blk.0.ffn_up_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            GgmlType::IQ2_XXS as u32,
            &u0_all,
        ),
        (
            "blk.0.ffn_down_exps.weight",
            [ff as u64, d as u64, n_exp as u64],
            GgmlType::IQ1_M as u32,
            &d0_all,
        ),
        (
            "blk.1.ffn_gate_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            GgmlType::IQ2_XXS as u32,
            &g1_all,
        ),
        (
            "blk.1.ffn_up_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            GgmlType::IQ2_XS as u32,
            &u1_all,
        ),
        (
            "blk.1.ffn_down_exps.weight",
            [ff as u64, d as u64, n_exp as u64],
            GgmlType::IQ2_XS as u32,
            &d1_all,
        ),
    ];
    let mut offsets = [0usize; 6];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write lpt scatter gguf", e.to_string())
    })?;

    let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
    cfg.block_count = 2;
    cfg.n_embd = d;
    cfg.n_ff_exp = ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = 4;
    cfg.swiglu_clamp_exp = vec![7.0, 7.0];
    cfg.swiglu_clamp_shexp = vec![7.0, 7.0];

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "open lpt scatter gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "from_gguf raw", e.to_string())
    })?;
    moe_raw.set_use_r4(false);
    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "from_gguf r4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 16);

    let layer_weights = [
        MoeRawWeights {
            d,
            ff,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &g0_all,
            up_ty: GgmlType::IQ2_XXS,
            up_all: &u0_all,
            down_ty: GgmlType::IQ1_M,
            down_all: &d0_all,
            clamp: 7.0,
        },
        MoeRawWeights {
            d,
            ff,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &g1_all,
            up_ty: GgmlType::IQ2_XS,
            up_all: &u1_all,
            down_ty: GgmlType::IQ2_XS,
            down_all: &d1_all,
            clamp: 7.0,
        },
    ];

    let nt_list: &[usize] = if exhaustive {
        &[5, 8, 11, 13, 20]
    } else {
        &[8, 11, 13, 20]
    };
    let mut checks = 0u64;

    for (il, weights) in layer_weights.iter().enumerate() {
        for &nt in nt_list {
            let cur: Vec<f32> = (0..nt * d).map(|_| rng.signed_f32(1.3)).collect();
            let counts: [usize; 8] = if nt >= 20 {
                [1, 2, 1, 3, 2, 4, 1, 10]
            } else if nt >= 11 {
                [1, 2, 1, 3, 2, 4, 1, 3]
            } else {
                [1, 2, 1, 3, 2, 4, 1, 2]
            };
            let mut jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_exp);
            for eid in 0..n_exp {
                let m = counts[eid].min(nt);
                let mut pairs = Vec::with_capacity(m);
                let mut used_t = BTreeSet::new();
                for j in 0..m {
                    let mut tok = (eid * 3 + j * 5 + (seed as usize)) % nt;
                    while !used_t.insert(tok) {
                        tok = (tok + 1) % nt;
                    }
                    let wt = 0.15 + 0.07 * ((eid + j) % 5) as f32;
                    pairs.push((tok, wt));
                }
                jobs.push((eid, pairs));
            }
            let oracle_out = oracle_eval_moe_jobs_scalar(weights, &cur, nt, &jobs);
            let mut out_raw = vec![0.0f32; nt * d];
            let mut out_r4 = vec![0.0f32; nt * d];
            let mut out_r4_bg = vec![0.0f32; nt * d];
            moe_raw.eval_cpu_jobs(il, &cur, nt, &jobs, 7.0, &mut out_raw, pool);
            moe_r4.eval_cpu_jobs(il, &cur, nt, &jobs, 7.0, &mut out_r4, pool);
            moe_r4.eval_cpu_jobs_bg_sync(il, &cur, nt, &jobs, 7.0, &mut out_r4_bg, pool);

            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 8) | nt) as u64,
                &format!("layer={il} nt={nt} raw heterogeneous-m LPT scatter vs independent scalar oracle"),
                weights,
                &cur,
                nt,
                &jobs,
                &out_raw,
                &oracle_out,
                5e-4,
                5e-4,
            )?;
            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 8) | nt) as u64,
                &format!("layer={il} nt={nt} R4 heterogeneous-m LPT scatter vs independent scalar oracle"),
                weights,
                &cur,
                nt,
                &jobs,
                &out_r4,
                &oracle_out,
                5e-4,
                5e-4,
            )?;
            for i in 0..out_r4.len() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((il << 8) | nt) as u64,
                    out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
                    "heterogeneous-m LPT R4 bg_sync matches fg bit-exact",
                    || format!("layer={il} nt={nt} i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
                )?;
            }

            let mut jobs_rev = jobs.clone();
            jobs_rev.reverse();
            let mut out_rev = vec![0.0f32; nt * d];
            moe_raw.eval_cpu_jobs(il, &cur, nt, &jobs_rev, 7.0, &mut out_rev, pool);
            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 8) | nt | 0x80) as u64,
                &format!("layer={il} nt={nt} reversed-job-order LPT scatter vs independent scalar oracle"),
                weights,
                &cur,
                nt,
                &jobs_rev,
                &out_rev,
                &oracle_out,
                5e-4,
                5e-4,
            )?;
            checks += 3;
        }
    }

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}

#[derive(Clone, Copy)]
struct OracleDownRowPlan {
    n_chunks: usize,
    q_rg: usize,
    rem_rg: usize,
    fixed_chunk: usize,
    d: usize,
}

impl OracleDownRowPlan {
    fn new(d: usize, n_workers: usize, max_chunk: usize) -> Self {
        if d.is_multiple_of(4) && n_workers > 1 && max_chunk >= 4 {
            let ng = d / 4;
            let min_chunks = d.div_ceil(max_chunk);
            let aligned = min_chunks.div_ceil(n_workers) * n_workers;
            if aligned > 0 && aligned <= ng {
                let q_rg = ng / aligned;
                let rem_rg = ng % aligned;
                let max_rows = (q_rg + usize::from(rem_rg > 0)) * 4;
                if max_rows <= max_chunk {
                    return Self {
                        n_chunks: aligned,
                        q_rg,
                        rem_rg,
                        fixed_chunk: 0,
                        d,
                    };
                }
            }
        }
        Self {
            n_chunks: d.div_ceil(max_chunk),
            q_rg: 0,
            rem_rg: 0,
            fixed_chunk: max_chunk,
            d,
        }
    }

    fn range(&self, ci: usize) -> (usize, usize) {
        if self.fixed_chunk > 0 {
            let r0 = ci * self.fixed_chunk;
            (r0, (r0 + self.fixed_chunk).min(self.d))
        } else {
            let (rg0, rg1) = if ci < self.rem_rg {
                (ci * (self.q_rg + 1), (ci + 1) * (self.q_rg + 1))
            } else {
                let base = self.rem_rg * (self.q_rg + 1) + (ci - self.rem_rg) * self.q_rg;
                (base, base + self.q_rg)
            };
            (rg0 * 4, rg1 * 4)
        }
    }
}

fn check_down_row_plan_invariants(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    d: usize,
    n_workers: usize,
    max_chunk: usize,
) -> Result<OracleDownRowPlan, SimFailure> {
    let plan = OracleDownRowPlan::new(d, n_workers, max_chunk);
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        plan.n_chunks >= 1 && plan.n_chunks <= d,
        "DownRowPlan chunk count stays within [1, d]",
        || format!("d={d} nw={n_workers} max_chunk={max_chunk} n_chunks={}", plan.n_chunks),
    )?;
    let mut prev_r1 = 0usize;
    let mut min_len = usize::MAX;
    let mut max_len = 0usize;
    for ci in 0..plan.n_chunks {
        let (r0, r1) = plan.range(ci);
        let len = r1.saturating_sub(r0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            r0 == prev_r1 && r0 < r1 && r1 <= d && len <= max_chunk,
            "DownRowPlan chunks are contiguous, non-empty, <= max_chunk, with zero gaps or overlaps",
            || format!("d={d} nw={n_workers} max_chunk={max_chunk} ci={ci} prev={prev_r1} r=({r0},{r1})"),
        )?;
        if plan.fixed_chunk == 0 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                r0.is_multiple_of(4) && len.is_multiple_of(4),
                "balanced DownRowPlan chunks stay aligned to 4-row R4 groups",
                || format!("d={d} nw={n_workers} ci={ci} r=({r0},{r1})"),
            )?;
        }
        min_len = min_len.min(len);
        max_len = max_len.max(len);
        prev_r1 = r1;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        prev_r1 == d
            && (plan.fixed_chunk > 0
                || (plan.n_chunks.is_multiple_of(n_workers) && max_len - min_len <= 4)),
        "DownRowPlan covers exact [0..d) and balances row-groups within <=4 rows across worker-aligned chunks",
        || {
            format!(
                "d={d} nw={n_workers} max_chunk={max_chunk} prev_r1={prev_r1} n_chunks={} min={min_len} max={max_len}",
                plan.n_chunks
            )
        },
    )?;
    Ok(plan)
}

fn write_single_layer_moe_gguf(
    guard: &TempFileGuard,
    scenario: &'static str,
    seed: u64,
    n_exp: usize,
    weights: &MoeRawWeights<'_>,
) -> Result<(), SimFailure> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 3] = [
        (
            "blk.0.ffn_gate_exps.weight",
            [weights.d as u64, weights.ff as u64, n_exp as u64],
            weights.gate_ty as u32,
            weights.gate_all,
        ),
        (
            "blk.0.ffn_up_exps.weight",
            [weights.d as u64, weights.ff as u64, n_exp as u64],
            weights.up_ty as u32,
            weights.up_all,
        ),
        (
            "blk.0.ffn_down_exps.weight",
            [weights.ff as u64, weights.d as u64, n_exp as u64],
            weights.down_ty as u32,
            weights.down_all,
        ),
    ];
    let mut offsets = [0usize; 3];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write w5 moe gguf", e.to_string()))
}

pub(super) fn run_dsv41_w5_pure(
    seed: u64,
    is_heavy: bool,
) -> Result<(u64, Option<SimRng>), SimFailure> {
    let scenario = "dsv41_w5_down_row_plan_and_stage1_order_diff";
    let mut rng = SimRng::new(seed ^ 0xD545_1680);
    let mut checks = 0u64;

    let prod_plan = check_down_row_plan_invariants(scenario, seed, 0, 5120, 12, 32)?;
    let mut cnt_32 = 0usize;
    let mut cnt_28 = 0usize;
    for ci in 0..prod_plan.n_chunks {
        let (r0, r1) = prod_plan.range(ci);
        let len = r1 - r0;
        if len == 32 {
            cnt_32 += 1;
        } else if len == 28 {
            cnt_28 += 1;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        prod_plan.n_chunks == 168
            && prod_plan.fixed_chunk == 0
            && prod_plan.q_rg == 7
            && prod_plan.rem_rg == 104
            && cnt_32 == 104
            && cnt_28 == 64
            && cnt_32 * 32 + cnt_28 * 28 == 5120,
        "DSv4.1 production DownRowPlan(5120, 12, 32) yields exact 168 balanced chunks (104x32 + 64x28)",
        || {
            format!(
                "n_chunks={} q={} rem={} cnt32={cnt_32} cnt28={cnt_28}",
                prod_plan.n_chunks, prod_plan.q_rg, prod_plan.rem_rg
            )
        },
    )?;
    checks += 1;

    let grid_d = [4usize, 16, 32, 34, 63, 256, 512, 768, 1024, 1536, 5120, 7168];
    let grid_nw = [1usize, 2, 3, 4, 6, 8, 12, 16];
    let grid_mc = [1usize, 3, 4, 16, 32, 64];
    for (di, &d) in grid_d.iter().enumerate() {
        for &nw in &grid_nw {
            let mc = grid_mc[(di + nw + (seed as usize)) % grid_mc.len()];
            let _ = check_down_row_plan_invariants(scenario, seed, 10 + di as u64, d, nw, mc)?;
        }
    }
    for r in 0..32u64 {
        let d = if rng.chance(3, 4) {
            rng.range_usize(1, 2048) * 4
        } else {
            rng.range_usize(1, 4096)
        };
        let nw = rng.range_usize(1, 24);
        let mc = rng.range_usize(1, 64);
        let _ = check_down_row_plan_invariants(scenario, seed, 50 + r, d, nw, mc)?;
    }
    checks += 2;

    for case in 0..16u64 {
        let n_sb = rng.range_usize(2, 24);
        let r4_flags: Vec<bool> = (0..n_sb).map(|_| rng.chance(1, 2)).collect();
        let ms: Vec<usize> = (0..n_sb).map(|_| rng.range_usize(1, 16)).collect();
        let mut ord: Vec<usize> = (0..n_sb).collect();
        ord.sort_unstable_by(|&a, &b| {
            r4_flags[a]
                .cmp(&r4_flags[b])
                .then_with(|| ms[b].cmp(&ms[a]))
                .then_with(|| a.cmp(&b))
        });
        let seen: BTreeSet<usize> = ord.iter().copied().collect();
        let mut seen_r4 = false;
        let mut ordered_ok = seen.len() == n_sb;
        for w in ord.windows(2) {
            let a = w[0];
            let b = w[1];
            if r4_flags[a] {
                seen_r4 = true;
            }
            if seen_r4 && !r4_flags[b] {
                ordered_ok = false;
            }
            if r4_flags[a] == r4_flags[b] && (ms[a] < ms[b] || (ms[a] == ms[b] && a >= b)) {
                ordered_ok = false;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + case,
            ordered_ok,
            "raw-first LPT stage1_order forms an exact bijection with raw strictly before R4 and descending m",
            || format!("case={case} n_sb={n_sb} ord={ord:?}"),
        )?;
    }
    checks += 1;

    if !is_heavy {
        return Ok((checks, None));
    }

    Ok((checks, Some(rng)))
}

pub(super) fn run_dsv41_w5_heavy_batch(
    items: Vec<(u64, bool, SimRng)>,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w5_down_row_plan_and_stage1_order_diff";
    let d = 512usize;
    let ff = 256usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;
    let g_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let u_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let d_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();
    const NTS: [usize; 5] = [1, 2, 4, 6, 8];
    let mut checks = 0u64;

    struct W5NtCase {
        nt: usize,
        cur: Vec<f32>,
        jobs: Vec<(usize, Vec<(usize, f32)>)>,
        oracle: Vec<f32>,
    }

    struct W5SeedPrep {
        seed: u64,
        exhaustive: bool,
        g_all: Vec<u8>,
        u_all: Vec<u8>,
        d_all: Vec<u8>,
        guard: TempFileGuard,
        cfg: ti_dsv41::config::Dsv41Config,
        cases: Vec<W5NtCase>,
        rng_after: SimRng,
    }

    struct W5Pool4Res {
        pw_cnt: usize,
        repacked: usize,
        arena_bytes: usize,
        half_cap: usize,
        fg4: Vec<Vec<f32>>,
        bg4: Vec<Vec<f32>>,
        m1: Vec<f32>,
    }

    struct W5Pool3Res {
        fg3: Vec<Vec<f32>>,
        bg3: Vec<Vec<f32>>,
    }

    let mut exhaustive_followups: Vec<(u64, SimRng)> = Vec::new();
    let mut item_iter = items.into_iter();
    loop {
        let mut chunk = Vec::with_capacity(16);
        for _ in 0..16 {
            if let Some(it) = item_iter.next() {
                chunk.push(it);
            } else {
                break;
            }
        }
        if chunk.is_empty() {
            break;
        }
        let preps: Vec<W5SeedPrep> = try_par_map_indexed(chunk.len(), sim_threads(), |ci| {
            let (seed, exhaustive, mut rng) = (chunk[ci].0, chunk[ci].1, chunk[ci].2.clone());
            let mut g_all = Vec::with_capacity(n_exp * ff * g_rb);
            let mut u_all = Vec::with_capacity(n_exp * ff * u_rb);
            let mut d_all = Vec::with_capacity(n_exp * d * d_rb);
            for _ in 0..n_exp * ff {
                g_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
                u_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_x, &mut rng));
            }
            for _ in 0..n_exp * d {
                d_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_ff, &mut rng));
            }
            let weights = MoeRawWeights {
                d,
                ff,
                gate_ty: GgmlType::IQ2_XXS,
                gate_all: &g_all,
                up_ty: GgmlType::IQ2_XS,
                up_all: &u_all,
                down_ty: GgmlType::IQ1_M,
                down_all: &d_all,
                clamp: 7.0,
            };
            let guard = TempFileGuard::new("dsv41_w5_stage1_order", seed, "gguf");
            write_single_layer_moe_gguf(&guard, scenario, seed, n_exp, &weights)?;
            let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
            cfg.block_count = 1;
            cfg.n_embd = d;
            cfg.n_ff_exp = ff;
            cfg.n_expert = n_exp;
            cfg.n_expert_used = 6;
            cfg.swiglu_clamp_exp = vec![7.0];
            cfg.swiglu_clamp_shexp = vec![7.0];
            let mut cases = Vec::with_capacity(NTS.len());
            for &nt in &NTS {
                let cur: Vec<f32> = (0..nt * d).map(|_| rng.signed_f32(1.25)).collect();
                let mut jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_exp);
                for eid in 0..n_exp {
                    let m = if nt == 1 { 1 } else { ((eid % 3) + 1).min(nt) };
                    let mut pairs = Vec::with_capacity(m);
                    let mut used_t = BTreeSet::new();
                    for j in 0..m {
                        let mut tok = (eid * 2 + j * 3 + (seed as usize)) % nt;
                        while !used_t.insert(tok) {
                            tok = (tok + 1) % nt;
                        }
                        let wt = 0.14 + 0.05 * ((eid + j) % 5) as f32;
                        pairs.push((tok, wt));
                    }
                    jobs.push((eid, pairs));
                }
                let oracle = oracle_eval_moe_jobs_scalar(&weights, &cur, nt, &jobs);
                cases.push(W5NtCase {
                    nt,
                    cur,
                    jobs,
                    oracle,
                });
            }
            Ok(W5SeedPrep {
                seed,
                exhaustive,
                g_all,
                u_all,
                d_all,
                guard,
                cfg,
                cases,
                rng_after: rng,
            })
        })?;

        let p4_res: Vec<W5Pool4Res> = with_pinned_pool(4, || -> Result<Vec<W5Pool4Res>, SimFailure> {
            let pool4 = Dsv41CpuPool::new(4);
            let mut out = Vec::with_capacity(preps.len());
            let profile_even = [100u64, 0, 90, 0, 80, 0];
            let vram_mask = [false; 6];
            for p in &preps {
                let gm = GgufModel::open(p.guard.path()).map_err(|e| {
                    SimFailure::new(SUITE, scenario, p.seed, 200, "open w5 stage1 gguf", e.to_string())
                })?;
                let mut moe_mixed = CpuMoeExperts::from_gguf(&gm, &p.cfg, 16).map_err(|e| {
                    SimFailure::new(SUITE, scenario, p.seed, 200, "from_gguf mixed", e.to_string())
                })?;
                moe_mixed.set_use_r4(true);
                let exp_bytes = moe_mixed.r4_expert_bytes(0).ok_or_else(|| {
                    SimFailure::new(SUITE, scenario, p.seed, 200, "r4_expert_bytes", "None".to_string())
                })?;
                let half_cap = exp_bytes * 3;
                moe_mixed.set_r4_evict_policy(16_000, 200);
                moe_mixed.set_r4_limits_mode_ext(half_cap, 1, 16, true, false);
                let (pw_cnt, _) = moe_mixed.prewarm_r4_from_profile(
                    &profile_even,
                    &vram_mask,
                    half_cap,
                    2_000,
                    0,
                    &pool4,
                );
                let repacked = moe_mixed.r4_repacked_experts();
                let arena_bytes = moe_mixed.r4_arena_bytes();
                let mut fg4 = Vec::with_capacity(p.cases.len());
                let mut bg4 = Vec::with_capacity(p.cases.len());
                let mut m1 = Vec::new();
                for c in &p.cases {
                    let mut out_fg4 = vec![0.0f32; c.nt * d];
                    let mut out_bg4 = vec![0.0f32; c.nt * d];
                    moe_mixed.eval_cpu_jobs(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_fg4, &pool4);
                    moe_mixed.eval_cpu_jobs_bg_sync(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_bg4, &pool4);
                    if c.nt == 1 {
                        let mut out_m1 = vec![0.0f32; d];
                        moe_mixed.eval_cpu_jobs_m1_fused_fg(0, &c.cur, &c.jobs, 7.0, &mut out_m1, &pool4);
                        m1 = out_m1;
                    }
                    fg4.push(out_fg4);
                    bg4.push(out_bg4);
                }
                drop(moe_mixed);
                drop(gm);
                out.push(W5Pool4Res {
                    pw_cnt,
                    repacked,
                    arena_bytes,
                    half_cap,
                    fg4,
                    bg4,
                    m1,
                });
            }
            Ok(out)
        })?;

        let p3_res: Vec<W5Pool3Res> = with_pinned_pool(3, || -> Result<Vec<W5Pool3Res>, SimFailure> {
            let pool3 = Dsv41CpuPool::new(3);
            let mut out = Vec::with_capacity(preps.len());
            let profile_even = [100u64, 0, 90, 0, 80, 0];
            let vram_mask = [false; 6];
            for p in &preps {
                let gm = GgufModel::open(p.guard.path()).map_err(|e| {
                    SimFailure::new(SUITE, scenario, p.seed, 200, "open w5 stage1 gguf", e.to_string())
                })?;
                let mut moe_mixed = CpuMoeExperts::from_gguf(&gm, &p.cfg, 16).map_err(|e| {
                    SimFailure::new(SUITE, scenario, p.seed, 200, "from_gguf mixed", e.to_string())
                })?;
                moe_mixed.set_use_r4(true);
                let exp_bytes = moe_mixed.r4_expert_bytes(0).ok_or_else(|| {
                    SimFailure::new(SUITE, scenario, p.seed, 200, "r4_expert_bytes", "None".to_string())
                })?;
                let half_cap = exp_bytes * 3;
                moe_mixed.set_r4_evict_policy(16_000, 200);
                moe_mixed.set_r4_limits_mode_ext(half_cap, 1, 16, true, false);
                let _ = moe_mixed.prewarm_r4_from_profile(
                    &profile_even,
                    &vram_mask,
                    half_cap,
                    2_000,
                    0,
                    &pool3,
                );
                let mut fg3 = Vec::with_capacity(p.cases.len());
                let mut bg3 = Vec::with_capacity(p.cases.len());
                for c in &p.cases {
                    let mut out_fg3 = vec![0.0f32; c.nt * d];
                    let mut out_bg3 = vec![0.0f32; c.nt * d];
                    moe_mixed.eval_cpu_jobs(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_fg3, &pool3);
                    moe_mixed.eval_cpu_jobs_bg_sync(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_bg3, &pool3);
                    fg3.push(out_fg3);
                    bg3.push(out_bg3);
                }
                drop(moe_mixed);
                drop(gm);
                out.push(W5Pool3Res { fg3, bg3 });
            }
            Ok(out)
        })?;

        let verified: Vec<u64> = try_par_map_indexed(preps.len(), sim_threads(), |ci| {
            let p = &preps[ci];
            let r4 = &p4_res[ci];
            let r3 = &p3_res[ci];
            let weights = MoeRawWeights {
                d,
                ff,
                gate_ty: GgmlType::IQ2_XXS,
                gate_all: &p.g_all,
                up_ty: GgmlType::IQ2_XS,
                up_all: &p.u_all,
                down_ty: GgmlType::IQ1_M,
                down_all: &p.d_all,
                clamp: 7.0,
            };
            check_invariant(
                SUITE,
                scenario,
                p.seed,
                201,
                r4.pw_cnt == 3 && r4.repacked == 3 && r4.arena_bytes == r4.half_cap,
                "mixed raw+R4 setup prewarms exact 3 even experts (0,2,4) leaving (1,3,5) raw",
                || {
                    format!(
                        "pw_cnt={} repacked={} arena={}/{}",
                        r4.pw_cnt, r4.repacked, r4.arena_bytes, r4.half_cap
                    )
                },
            )?;
            let mut c_checks = 0u64;
            for (ni, c) in p.cases.iter().enumerate() {
                let out_fg4 = &r4.fg4[ni];
                let out_bg4 = &r4.bg4[ni];
                let out_fg3 = &r3.fg3[ni];
                let out_bg3 = &r3.bg3[ni];
                for i in 0..out_fg4.len() {
                    check_invariant(
                        SUITE,
                        scenario,
                        p.seed,
                        210 + c.nt as u64,
                        out_fg4[i].to_bits() == out_bg4[i].to_bits()
                            && out_fg3[i].to_bits() == out_bg3[i].to_bits()
                            && out_fg4[i].to_bits() == out_fg3[i].to_bits(),
                        "mixed raw+R4 raw-first stage1_order preserves bit-exact fg == bg_sync across 3/4-worker DownRowPlan and sub64 paths",
                        || {
                            format!(
                                "nt={} i={i} fg4={} bg4={} fg3={} bg3={}",
                                c.nt, out_fg4[i], out_bg4[i], out_fg3[i], out_bg3[i]
                            )
                        },
                    )?;
                }
                if c.nt == 1 {
                    for i in 0..d {
                        check_invariant(
                            SUITE,
                            scenario,
                            p.seed,
                            220,
                            r4.m1[i].to_bits() == out_fg4[i].to_bits(),
                            "eval_cpu_jobs_m1_fused_fg matches eval_cpu_jobs bit-exact under mixed raw+R4 stage1_order",
                            || format!("i={i} m1={} fg={}", r4.m1[i], out_fg4[i]),
                        )?;
                    }
                }
                check_moe_r4_vs_raw_with_tie_slack(
                    SUITE,
                    scenario,
                    p.seed,
                    230 + c.nt as u64,
                    &format!("nt={} mixed raw+R4 raw-first LPT matches independent scalar oracle", c.nt),
                    &weights,
                    &c.cur,
                    c.nt,
                    &c.jobs,
                    out_fg4,
                    &c.oracle,
                    5e-4,
                    5e-4,
                )?;
                c_checks += 2;
            }
            Ok(c_checks)
        })?;
        checks += verified.into_iter().sum::<u64>();
        for p in preps {
            if p.exhaustive {
                exhaustive_followups.push((p.seed, p.rng_after));
            }
        }
    }

    if !exhaustive_followups.is_empty() {
        checks += with_pinned_pool(12, || -> Result<u64, SimFailure> {
            let pool12 = Dsv41CpuPool::new(12);
            let mut ex_checks = 0u64;
            for (seed, mut rng) in exhaustive_followups {
                let d_prod = 5120usize;
                let ff_prod = 256usize;
                let ne_prod = 4usize;
                let nb_xp = d_prod / QK_K;
                let nb_ffp = ff_prod / QK_K;
                let g_rbp = GgmlType::IQ2_XXS.nbytes(d_prod).unwrap();
                let u_rbp = GgmlType::IQ2_XS.nbytes(d_prod).unwrap();
                let d_rbp = GgmlType::IQ1_M.nbytes(ff_prod).unwrap();

                let mut gp_all = Vec::with_capacity(ne_prod * ff_prod * g_rbp);
                let mut up_all = Vec::with_capacity(ne_prod * ff_prod * u_rbp);
                let mut dp_all = Vec::with_capacity(ne_prod * d_prod * d_rbp);
                for _ in 0..ne_prod * ff_prod {
                    gp_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_xp, &mut rng));
                    up_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_xp, &mut rng));
                }
                for _ in 0..ne_prod * d_prod {
                    dp_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_ffp, &mut rng));
                }

                let wp = MoeRawWeights {
                    d: d_prod,
                    ff: ff_prod,
                    gate_ty: GgmlType::IQ2_XXS,
                    gate_all: &gp_all,
                    up_ty: GgmlType::IQ2_XS,
                    up_all: &up_all,
                    down_ty: GgmlType::IQ1_M,
                    down_all: &dp_all,
                    clamp: 7.0,
                };
                let guard_p = TempFileGuard::new("dsv41_w5_down168", seed, "gguf");
                write_single_layer_moe_gguf(&guard_p, scenario, seed, ne_prod, &wp)?;
                let mut cfg_p = dummy_dsv41_engram_cfg(&mut rng);
                cfg_p.block_count = 1;
                cfg_p.n_embd = d_prod;
                cfg_p.n_ff_exp = ff_prod;
                cfg_p.n_expert = ne_prod;
                cfg_p.n_expert_used = 4;
                cfg_p.swiglu_clamp_exp = vec![7.0];
                cfg_p.swiglu_clamp_shexp = vec![7.0];

                let gm_p = GgufModel::open(guard_p.path()).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 300, "open 5120 gguf", e.to_string())
                })?;
                let mut moe_p = CpuMoeExperts::from_gguf(&gm_p, &cfg_p, 8).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 300, "from_gguf 5120", e.to_string())
                })?;
                moe_p.set_use_r4(true);
                let eb_p = moe_p.r4_expert_bytes(0).ok_or_else(|| {
                    SimFailure::new(SUITE, scenario, seed, 300, "r4_expert_bytes 5120", "None".to_string())
                })?;
                let cap_p = eb_p * 2;
                moe_p.set_r4_evict_policy(16_000, 200);
                moe_p.set_r4_limits_mode_ext(cap_p, 1, 8, true, false);

                let (pw_p, _) = moe_p.prewarm_r4_from_profile(
                    &[100, 0, 80, 0],
                    &[false; 4],
                    cap_p,
                    4_000,
                    0,
                    &pool12,
                );
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    301,
                    pw_p == 2 && moe_p.r4_repacked_experts() == 2,
                    "5120-wide 12-worker test prewarms exact (0,2) leaving (1,3) raw",
                    || format!("pw_p={pw_p} repacked={}", moe_p.r4_repacked_experts()),
                )?;

                for &nt in &[1usize, 4] {
                    let cur_p: Vec<f32> = (0..nt * d_prod).map(|_| rng.signed_f32(1.2)).collect();
                    let jobs_p: Vec<(usize, Vec<(usize, f32)>)> = if nt == 1 {
                        vec![
                            (0, vec![(0, 0.30)]),
                            (1, vec![(0, 0.25)]),
                            (2, vec![(0, 0.20)]),
                            (3, vec![(0, 0.25)]),
                        ]
                    } else {
                        vec![
                            (0, vec![(0, 0.30), (2, 0.22)]),
                            (1, vec![(0, 0.25), (1, 0.40), (3, 0.18)]),
                            (2, vec![(1, 0.35)]),
                            (3, vec![(2, 0.28), (3, 0.32)]),
                        ]
                    };
                    let oracle_p = oracle_eval_moe_jobs_scalar(&wp, &cur_p, nt, &jobs_p);
                    let mut out_fg = vec![0.0f32; nt * d_prod];
                    let mut out_bg = vec![0.0f32; nt * d_prod];
                    moe_p.eval_cpu_jobs(0, &cur_p, nt, &jobs_p, 7.0, &mut out_fg, &pool12);
                    moe_p.eval_cpu_jobs_bg_sync(0, &cur_p, nt, &jobs_p, 7.0, &mut out_bg, &pool12);
                    for i in 0..out_fg.len() {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            310 + nt as u64,
                            out_fg[i].to_bits() == out_bg[i].to_bits(),
                            "5120-wide 12-worker 168-chunk DownRowPlan matches fg == bg_sync bit-exact under mixed raw+R4 stage1_order",
                            || format!("nt={nt} i={i} fg={} bg={}", out_fg[i], out_bg[i]),
                        )?;
                    }
                    if nt == 1 {
                        let mut out_m1 = vec![0.0f32; d_prod];
                        moe_p.eval_cpu_jobs_m1_fused_fg(0, &cur_p, &jobs_p, 7.0, &mut out_m1, &pool12);
                        for i in 0..d_prod {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                315,
                                out_m1[i].to_bits() == out_fg[i].to_bits(),
                                "5120-wide 12-worker m1_fused_fg matches eval_cpu_jobs bit-exact",
                                || format!("i={i} m1={} fg={}", out_m1[i], out_fg[i]),
                            )?;
                        }
                    }
                    check_moe_r4_vs_raw_with_tie_slack(
                        SUITE,
                        scenario,
                        seed,
                        320 + nt as u64,
                        &format!("5120-wide 12-worker nt={nt} matches scalar oracle across all 168 chunks"),
                        &wp,
                        &cur_p,
                        nt,
                        &jobs_p,
                        &out_fg,
                        &oracle_p,
                        5e-4,
                        5e-4,
                    )?;
                    ex_checks += 2;
                }
                drop(moe_p);
                drop(gm_p);
            }
            Ok(ex_checks)
        })?;
    }

    Ok(checks)
}

fn make_extreme_iq_q8k_block(mode: usize, d: f32) -> BlockQ8K {
    let mut blk = BlockQ8K::default();
    blk.d = d;
    for i in 0..QK_K {
        let v: i8 = match mode % 4 {
            0 => 127,
            1 => -127,
            2 => if (i & 1) == 0 { 127 } else { -127 },
            _ => if (i & 3) < 2 { 127 } else { -127 },
        };
        blk.qs[i] = v;
    }
    for j in 0..(QK_K / 16) {
        let mut s = 0i16;
        for l in 0..16 {
            s += blk.qs[j * 16 + l] as i16;
        }
        blk.bsums[j] = s;
    }
    blk
}

fn make_extreme_iq_mat(
    ty: GgmlType,
    nrows: usize,
    nb: usize,
    rng: &mut SimRng,
) -> (Vec<u8>, usize) {
    let bsz = match ty {
        GgmlType::IQ2_XXS => 66,
        GgmlType::IQ2_XS => 74,
        GgmlType::IQ2_S => 82,
        GgmlType::IQ3_XXS => 98,
        GgmlType::IQ1_M => 56,
        _ => unreachable!(),
    };
    let rb = nb * bsz;
    let mut mat = vec![0u8; nrows * rb];
    let scales: [f32; 6] = [0.5, -0.5, 1.5, -1.25, 0.0625, 0.0];
    let byte_pats: [u8; 5] = [0xFF, 0x00, 0xAA, 0x55, 0xF0];
    for r in 0..nrows {
        for i in 0..nb {
            let blk = &mut mat[r * rb + i * bsz..r * rb + (i + 1) * bsz];
            let mode = (r + i) % 6;
            let d16 = f32_to_f16(scales[(r * 3 + i) % scales.len()]);
            match ty {
                GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS => {
                    blk[0..2].copy_from_slice(&d16.to_le_bytes());
                    if mode < byte_pats.len() {
                        blk[2..].fill(byte_pats[mode]);
                    } else {
                        for b in &mut blk[2..] {
                            *b = if rng.chance(1, 2) { 0xFF } else { rng.next_u8() };
                        }
                    }
                }
                GgmlType::IQ1_M => {
                    if mode < byte_pats.len() {
                        blk[0..48].fill(byte_pats[mode]);
                    } else {
                        for b in &mut blk[0..48] {
                            *b = if rng.chance(1, 2) { 0xFF } else { rng.next_u8() };
                        }
                    }
                    let lo12_base: u16 = match mode {
                        0 => 0x0FFF,
                        1 => 0x0000,
                        2 => 0x0AAA,
                        3 => 0x0555,
                        4 => 0x0777,
                        _ => (rng.next_u32() as u16) & 0x0FFF,
                    };
                    let sc0 = lo12_base | ((d16 & 0x000F) << 12);
                    let sc1 = lo12_base | ((d16 & 0x00F0) << 8);
                    let sc2 = lo12_base | ((d16 & 0x0F00) << 4);
                    let sc3 = lo12_base | (d16 & 0xF000);
                    blk[48..50].copy_from_slice(&sc0.to_le_bytes());
                    blk[50..52].copy_from_slice(&sc1.to_le_bytes());
                    blk[52..54].copy_from_slice(&sc2.to_le_bytes());
                    blk[54..56].copy_from_slice(&sc3.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
    }
    (mat, rb)
}

fn verify_w7_prefetch_bounds(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    row_start: usize,
    row_end: usize,
    nb: usize,
    blk_bytes: usize,
) -> Result<(usize, usize, usize, usize), SimFailure> {
    let row_bytes = nb * blk_bytes;
    let total_bytes = row_end * row_bytes;
    let mut raw_pf_hits = 0usize;
    let mut raw_pf_total = 0usize;

    let mut r = row_start;
    while r + 3 < row_end {
        for i in 0..nb {
            raw_pf_total += 1;
            if i + 4 < nb {
                let off = (i + 4) * blk_bytes;
                for dr in 0..4 {
                    let addr = (r + dr) * row_bytes + off;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        addr + blk_bytes <= total_bytes,
                        "4-row m1_2rows intra-row prefetch stays strictly in-bounds",
                        || format!("r={r} dr={dr} i={i} nb={nb} addr={addr} total={total_bytes}"),
                    )?;
                }
                raw_pf_hits += 1;
            } else if r + 7 < row_end {
                let ni = i + 4 - nb;
                if ni < nb {
                    let off = ni * blk_bytes;
                    for dr in 0..4 {
                        let addr = (r + 4 + dr) * row_bytes + off;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            addr + blk_bytes <= total_bytes,
                            "4-row m1_2rows cross-row prefetch stays strictly in-bounds",
                            || format!("r={r} dr={dr} i={i} ni={ni} nb={nb} addr={addr} total={total_bytes}"),
                        )?;
                    }
                    raw_pf_hits += 1;
                }
            }
        }
        r += 4;
    }

    let mut r2 = row_start;
    while r2 + 1 < row_end {
        for i in 0..nb {
            if i + 4 < nb {
                let off = (i + 4) * blk_bytes;
                for dr in 0..2 {
                    let addr = (r2 + dr) * row_bytes + off;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        addr + blk_bytes <= total_bytes,
                        "2-row raw_mt/packed_impl intra-row prefetch stays strictly in-bounds",
                        || format!("r2={r2} dr={dr} i={i} nb={nb} addr={addr} total={total_bytes}"),
                    )?;
                }
            } else if r2 + 3 < row_end {
                let ni = i + 4 - nb;
                if ni < nb {
                    let off = ni * blk_bytes;
                    for dr in 0..2 {
                        let addr = (r2 + 2 + dr) * row_bytes + off;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            addr + blk_bytes <= total_bytes,
                            "2-row raw_mt/packed_impl cross-row prefetch stays strictly in-bounds",
                            || format!("r2={r2} dr={dr} i={i} ni={ni} nb={nb} addr={addr} total={total_bytes}"),
                        )?;
                    }
                }
            }
        }
        r2 += 2;
    }

    for r1 in row_start..row_end {
        for i in 0..nb {
            if i + 4 < nb {
                let addr = r1 * row_bytes + (i + 4) * blk_bytes;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    addr + blk_bytes <= total_bytes,
                    "1-row raw_mt intra-row prefetch stays strictly in-bounds",
                    || format!("r1={r1} i={i} nb={nb} addr={addr} total={total_bytes}"),
                )?;
            } else if r1 + 1 < row_end {
                let ni = i + 4 - nb;
                if ni < nb {
                    let addr = (r1 + 1) * row_bytes + ni * blk_bytes;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        addr + blk_bytes <= total_bytes,
                        "1-row raw_mt cross-row prefetch stays strictly in-bounds",
                        || format!("r1={r1} i={i} ni={ni} nb={nb} addr={addr} total={total_bytes}"),
                    )?;
                }
            }
        }
    }

    let rg_start = row_start / 4;
    let rg_end = row_end.div_ceil(4);
    let total_blks = rg_end * nb;
    let mut r4_pf_hits = 0usize;
    let mut r4_pf_total = 0usize;
    for rg in rg_start..rg_end {
        for i in 0..nb {
            r4_pf_total += 1;
            let blk_idx = rg * nb + i;
            if blk_idx + 3 < total_blks {
                let target_blk = blk_idx + 3;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    target_blk < total_blks,
                    "R4 cross-rg prefetch blk_idx + 3 stays strictly < rg_end * nb",
                    || format!("rg={rg} i={i} nb={nb} target={target_blk} total={total_blks}"),
                )?;
                for &r4_sz in &[232usize, 280, 312] {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        target_blk * r4_sz + 128 < total_blks * r4_sz,
                        "R4 cross-rg +0/+64/+128 byte prefetch offsets stay strictly inside allocated R4 matrix",
                        || format!("target={target_blk} r4_sz={r4_sz} total={total_blks}"),
                    )?;
                }
                r4_pf_hits += 1;
            }
        }
    }

    Ok((raw_pf_hits, raw_pf_total, r4_pf_hits, r4_pf_total))
}

fn oracle_dspark_grouped_q8_soa_dispatch(
    b: usize,
    is_q8_0_soa: bool,
    ng: usize,
    out_g: usize,
) -> (Dsv41Mt2RowKernel, u32) {
    let total = ng * out_g;
    if !is_q8_0_soa || b > 8 {
        (Dsv41Mt2RowKernel::M1Only, 0)
    } else if (2..=5).contains(&b) && (out_g & 1) == 0 {
        (Dsv41Mt2RowKernel::Mt2Rows, total.div_ceil(8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, total.div_ceil(4) as u32)
    }
}

fn oracle_dspark_grouped_q5k_woa_dispatch(
    b: usize,
    ng: usize,
    out_g: usize,
) -> (Dsv41Mt2RowKernel, u32) {
    let total = ng * out_g;
    if (2..=5).contains(&b) && (out_g & 1) == 0 {
        (Dsv41Mt2RowKernel::Mt2Rows, total.div_ceil(8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, total.div_ceil(4) as u32)
    }
}

fn sim_grouped_gemv_q8_0_soa_mt_2rows(
    soa_w: &[u8],
    x_q8_qs: &[i8],
    x_q8_d: &[f32],
    m: usize,
    n_groups: usize,
    out_per_group: usize,
    in_per_group: usize,
    scenario: &'static str,
    seed: u64,
    tick: u64,
) -> Result<(Vec<f32>, Vec<f32>), SimFailure> {
    let total_out = n_groups * out_per_group;
    let nb = in_per_group >> 5;
    let n_blks_g = out_per_group * nb;
    let grp_bytes = n_blks_g * 34;
    let grid_x = total_out.div_ceil(8);
    let mut y_2row = vec![f32::from_bits(0xDEAD_BEEFu32); m * total_out];
    let mut y_1row = vec![f32::from_bits(0xDEAD_BEEFu32); m * total_out];
    let mut seen_out = vec![0u8; total_out];

    for bx in 0..grid_x {
        for warp in 0..4usize {
            let out0 = (bx * 4 + warp) * 2;
            if out0 >= total_out {
                continue;
            }
            let g = out0 / out_per_group;
            let row0 = out0 - g * out_per_group;
            let row1 = row0 + 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                row1 < out_per_group && g < n_groups,
                "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows row pair never straddles group boundary",
                || format!("out0={out0} g={g} row0={row0} row1={row1} out_g={out_per_group}"),
            )?;
            let wg_off = g * grp_bytes;
            let d_base_off = wg_off + n_blks_g * 32;

            let mut half_seen = vec![0u8; nb * 2];
            let mut lane_acc0 = vec![vec![0.0f32; 32]; m];
            let mut lane_acc1 = vec![vec![0.0f32; 32]; m];
            for lane in 0..32usize {
                let b_off = lane >> 1;
                let half_b = lane & 1;
                let mut b = b_off;
                while b < nb {
                    half_seen[b * 2 + half_b] += 1;
                    let qs0_off = wg_off + (row0 * nb + b) * 32 + half_b * 16;
                    let qs1_off = wg_off + (row1 * nb + b) * 32 + half_b * 16;
                    let d0_off = d_base_off + (row0 * nb + b) * 2;
                    let d1_off = d_base_off + (row1 * nb + b) * 2;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        qs0_off + 16 <= wg_off + n_blks_g * 32
                            && qs1_off + 16 <= wg_off + n_blks_g * 32
                            && d0_off + 2 <= wg_off + grp_bytes
                            && d1_off + 2 <= wg_off + grp_bytes
                            && wg_off + grp_bytes <= soa_w.len(),
                        "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows qs and d SoA offsets stay in-bounds",
                        || format!("g={g} row0={row0} row1={row1} b={b} half_b={half_b}"),
                    )?;
                    let dw0 = f16_to_f32(u16::from_le_bytes([soa_w[d0_off], soa_w[d0_off + 1]]));
                    let dw1 = f16_to_f32(u16::from_le_bytes([soa_w[d1_off], soa_w[d1_off + 1]]));
                    for tok in 0..m {
                        let blk_y = (tok * n_groups + g) * nb + b;
                        let dy = x_q8_d[blk_y];
                        let y_off = blk_y * 32 + half_b * 16;
                        let mut dp0 = 0i32;
                        let mut dp1 = 0i32;
                        for k in 0..16 {
                            let yv = x_q8_qs[y_off + k] as i32;
                            dp0 += (soa_w[qs0_off + k] as i8 as i32) * yv;
                            dp1 += (soa_w[qs1_off + k] as i8 as i32) * yv;
                        }
                        lane_acc0[tok][lane] = (dw0 * dy).mul_add(dp0 as f32, lane_acc0[tok][lane]);
                        lane_acc1[tok][lane] = (dw1 * dy).mul_add(dp1 as f32, lane_acc1[tok][lane]);
                    }
                    b += 16;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                half_seen.iter().all(|&c| c == 1),
                "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows warp lanes cover every (b, half_b) exact once",
                || format!("nb={nb} half_seen={half_seen:?}"),
            )?;
            for tok in 0..m {
                let mut red0 = lane_acc0[tok].clone();
                let mut red1 = lane_acc1[tok].clone();
                for off in [16usize, 8, 4, 2, 1] {
                    for l in 0..off {
                        red0[l] += red0[l + off];
                        red1[l] += red1[l + off];
                    }
                }
                y_2row[tok * total_out + out0] = red0[0];
                y_2row[tok * total_out + out0 + 1] = red1[0];
            }
            seen_out[out0] += 1;
            seen_out[out0 + 1] += 1;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        seen_out.iter().all(|&c| c == 1),
        "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows bijects 0..ng*out_g exact once",
        || format!("ng={n_groups} out_g={out_per_group} grid_x={grid_x}"),
    )?;

    for out_idx in 0..total_out {
        let g = out_idx / out_per_group;
        let row = out_idx - g * out_per_group;
        let wg_off = g * grp_bytes;
        let d_base_off = wg_off + n_blks_g * 32;
        let mut lane_acc = vec![vec![0.0f32; 32]; m];
        for lane in 0..32usize {
            let b_off = lane >> 1;
            let half_b = lane & 1;
            let mut b = b_off;
            while b < nb {
                let qs_off = wg_off + (row * nb + b) * 32 + half_b * 16;
                let d_off = d_base_off + (row * nb + b) * 2;
                let dw = f16_to_f32(u16::from_le_bytes([soa_w[d_off], soa_w[d_off + 1]]));
                for tok in 0..m {
                    let blk_y = (tok * n_groups + g) * nb + b;
                    let dy = x_q8_d[blk_y];
                    let y_off = blk_y * 32 + half_b * 16;
                    let mut dp = 0i32;
                    for k in 0..16 {
                        dp += (soa_w[qs_off + k] as i8 as i32) * (x_q8_qs[y_off + k] as i32);
                    }
                    lane_acc[tok][lane] = (dw * dy).mul_add(dp as f32, lane_acc[tok][lane]);
                }
                b += 16;
            }
        }
        for tok in 0..m {
            let mut red = lane_acc[tok].clone();
            for off in [16usize, 8, 4, 2, 1] {
                for l in 0..off {
                    red[l] += red[l + off];
                }
            }
            y_1row[tok * total_out + out_idx] = red[0];
        }
    }

    Ok((y_2row, y_1row))
}

pub(super) fn run_dsv41_w7_part1(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<(u64, SimRng), SimFailure> {
    let scenario = "dsv41_w7_c3_cpu_iq_moe_and_2row_diff";
    let mut rng = SimRng::new(seed ^ 0xD547_C301);
    let mut checks = 0u64;

    if exhaustive {
        let cpu_iq_src = concat!(
            include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq1_m_raw.rs"),
            include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq1_m_r4.rs"),
            include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq2_xxs.rs"),
            include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq2_xs.rs"),
            include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq2_s.rs"),
            include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq3_xxs.rs"),
            include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq3_s.rs"),
            include_str!("../../../ti-dsv41/src/cpu_iq/avx512/mxfp4.rs"),
        );
        let moe_src = include_str!("../../../ti-dsv41/src/moe.rs");
        let dspark_src = concat!(
            include_str!("../../../ti-dsv41/src/dspark/runner/mod.rs"),
            include_str!("../../../ti-dsv41/src/dspark/runner/ops.rs"),
        );
        let cu_src = ti_dsv41::ptx::DSV41_CUDA_SRC;

        let m2_count = cpu_iq_src.matches("if M == 2 {").count();
        let ni_guard_count = cpu_iq_src.matches("if ni < nb {").count();
        let r4_total_blks_count = cpu_iq_src.matches("let total_blks = rg_end * nb;").count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            m2_count == 5
                && ni_guard_count == 20
                && r4_total_blks_count == 22
                && cpu_iq_src.contains("fence_row_ptr!(a0_1, blk1)"),
            "cpu_iq.rs pins M==2 2-row raw_mt across all 5 IQ types and cross-row/cross-rg prefetch across all 37 AVX-512 kernels",
            || format!("m2={m2_count} ni={ni_guard_count} r4={r4_total_blks_count}"),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            moe_src.contains("const DN_CHUNK: usize = 128;")
                && moe_src.contains("const DN_CHUNK_M1: usize = 128;")
                && moe_src.contains("MaybeUninit::<[[f32; DN_CHUNK]; 8]>::uninit()")
                && moe_src.contains("MaybeUninit::<[f32; 8 * DN_CHUNK]>::uninit()")
                && moe_src.contains("MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit()")
                && moe_src.contains("MaybeUninit::<[f32; DN_CHUNK_M1]>::uninit()")
                && moe_src.contains("_MM_HINT_T1"),
            "moe.rs pins DN_CHUNK=128, MaybeUninit Stage-1/Stage-2 buffers, and next-expert _MM_HINT_T1 prefetch",
            || "missing Wave-7 C3 moe.rs markers".to_string(),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            cu_src.contains("__global__ void __launch_bounds__(128, 4) k_grouped_gemv_q8_0_soa_q8_1_mt_2rows(")
                && cu_src.contains("grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<5>")
                && dspark_src.contains("m.function(\"k_grouped_gemv_q8_0_soa_q8_1_mt_2rows\")?")
                && dspark_src.contains("m.function(\"k_grouped_gemv_q5_k_q8_1_mt_2rows\")?")
                && dspark_src.contains("if (2..=5).contains(&b) && (out_g & 1) == 0")
                && dspark_src.contains("self.kernels.grouped_gemv_q8_0_soa_q8_1_mt_2rows.launch(")
                && dspark_src.contains("self.kernels.grouped_gemv_q5_k_q8_1_mt_2rows.launch("),
            "dsv41_sm75.cu and dspark.rs pin k_grouped_gemv_q8_0_soa_q8_1_mt_2rows and Q5_K 2-row wo_a dispatch (M=2..5, even out_g)",
            || "missing Wave-7 C3 grouped 2-row wo_a kernel or dispatch markers".to_string(),
        )?;
        checks += 3;
    }

    {
        if exhaustive {
            for &nb in &[1usize, 2, 3, 4, 5, 6, 9, 20] {
                for &bsz in &[56usize, 66, 74, 82, 98] {
                    for &r0 in &[0usize, 1, 2, 3, 4] {
                        for len in 1usize..=16 {
                            let _ = verify_w7_prefetch_bounds(
                                scenario,
                                seed,
                                10 + ((nb << 8) | len) as u64,
                                r0,
                                r0 + len,
                                nb,
                                bsz,
                            )?;
                        }
                    }
                }
            }
            let (raw_h6, raw_t6, r4_h6, r4_t6) =
                verify_w7_prefetch_bounds(scenario, seed, 20, 0, 128, 6, 56)?;
            let (raw_h20, raw_t20, r4_h20, r4_t20) =
                verify_w7_prefetch_bounds(scenario, seed, 21, 0, 64, 20, 66)?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                22,
                raw_t6 == 32 * 6
                    && raw_h6 == 31 * 6 + 2
                    && r4_t6 == 32 * 6
                    && r4_h6 == 32 * 6 - 3
                    && raw_t20 == 16 * 20
                    && raw_h20 == 15 * 20 + 16
                    && r4_t20 == 16 * 20
                    && r4_h20 == 16 * 20 - 3,
                "cross-row/cross-rg prefetch eliminates blind spots on nb=6 (down) and nb=20 (gate/up) while staying strictly in-bounds",
                || format!("nb6=({raw_h6}/{raw_t6},{r4_h6}/{r4_t6}) nb20=({raw_h20}/{raw_t20},{r4_h20}/{r4_t20})"),
            )?;
        } else {
            for k in 0..12u64 {
                let nb = [1usize, 2, 3, 4, 6, 9, 20][rng.next_usize(7)];
                let bsz = [56usize, 66, 74][rng.next_usize(3)];
                let r0 = rng.range_usize(0, 8);
                let len = rng.range_usize(1, 16);
                let _ = verify_w7_prefetch_bounds(scenario, seed, 10 + k, r0, r0 + len, nb, bsz)?;
            }
        }
        checks += 2;
    }

    {
        const IQ_ALL: [GgmlType; 5] = [
            GgmlType::IQ1_M,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
        ];
        const NB_PROD: [usize; 3] = [6, 9, 20];
        let iq_types: &[GgmlType] = if is_heavy {
            &IQ_ALL
        } else {
            let idx = (seed as usize) % IQ_ALL.len();
            &IQ_ALL[idx..idx + 1]
        };
        let nb_list: &[usize] = if exhaustive {
            &[1, 3, 6, 9, 20]
        } else if is_heavy {
            &NB_PROD
        } else {
            let idx = ((seed as usize) / IQ_ALL.len()) % NB_PROD.len();
            &NB_PROD[idx..idx + 1]
        };
        let nrows_list: &[usize] = if is_heavy {
            &[1, 2, 3, 4, 5, 7, 8, 9, 13]
        } else {
            const LIGHT_ROWS: [[usize; 2]; 3] = [[3, 6], [5, 8], [7, 4]];
            &LIGHT_ROWS[((seed as usize) / (IQ_ALL.len() * NB_PROD.len())) % 3]
        };

        for &nb in nb_list {
            let k_dim = nb * QK_K;
            let mut y_vecs = Vec::with_capacity(3);
            for _ in 0..3 {
                let x: Vec<f32> = (0..k_dim).map(|_| rng.signed_f32(1.35)).collect();
                let mut q = vec![BlockQ8K::default(); nb];
                quantize_row_q8_k(&x, &mut q);
                y_vecs.push(q);
            }
            let mut packed2 = vec![BlockQ8K::default(); nb * 2];
            let mut packed3 = vec![BlockQ8K::default(); nb * 3];
            for i in 0..nb {
                packed2[i * 2] = y_vecs[0][i];
                packed2[i * 2 + 1] = y_vecs[1][i];
                packed3[i * 3] = y_vecs[0][i];
                packed3[i * 3 + 1] = y_vecs[1][i];
                packed3[i * 3 + 2] = y_vecs[2][i];
            }

            for &ty in iq_types {
                for &nrows in nrows_list {
                    let (mat, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
                    let stride = nrows + 3;
                    let sentinel = f32::from_bits(0xDEAD_BEEFu32);
                    let mut out_m2 = vec![sentinel; 2 * stride];
                    let mut out_1row = vec![sentinel; 2 * stride];
                    let mut out_m3 = vec![sentinel; 3 * stride];

                    matmul_rows_packed(ty, &mat, rb, 0, nrows, &packed2, nb, 2, &mut out_m2, stride);
                    for r in 0..nrows {
                        matmul_rows_packed(
                            ty,
                            &mat,
                            rb,
                            r,
                            r + 1,
                            &packed2,
                            nb,
                            2,
                            &mut out_1row,
                            stride,
                        );
                    }
                    matmul_rows_packed(ty, &mat, rb, 0, nrows, &packed3, nb, 3, &mut out_m3, stride);

                    for t in 0..2usize {
                        for pad in nrows..stride {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                100 + ((nb << 8) | (nrows << 4) | pad) as u64,
                                out_m2[t * stride + pad].to_bits() == sentinel.to_bits(),
                                "M==2 2-row raw_mt preserves out_stride padding sentinels with zero OOB writes",
                                || format!("{ty:?} nb={nb} nrows={nrows} t={t} pad={pad}"),
                            )?;
                        }
                    }

                    for r in 0..nrows {
                        let row = &mat[r * rb..(r + 1) * rb];
                        let w_f64 = match ty {
                            GgmlType::IQ1_M => independent_dequant_iq1_m_f64(row, nb),
                            GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(row, nb),
                            GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(row, nb),
                            GgmlType::IQ2_S => independent_dequant_iq2_s_f64(row, nb),
                            GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(row, nb),
                            _ => unreachable!(),
                        };
                        for t in 0..2usize {
                            let idx = t * stride + r;
                            let got = out_m2[idx];
                            let exp_1row = out_1row[idx];
                            let exp_m3 = out_m3[idx];
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                200 + ((nb << 8) | (nrows << 4) | (t << 3) | (r & 7)) as u64,
                                got.to_bits() == exp_1row.to_bits()
                                    && got.to_bits() == exp_m3.to_bits(),
                                "M==2 2-row unrolled raw_mt is bit-exact with 1-row tail loop and M==3 1-row loop",
                                || {
                                    format!(
                                        "{ty:?} nb={nb} nrows={nrows} r={r} t={t} m2={got} (0x{:08x}) 1row={exp_1row} (0x{:08x}) m3={exp_m3} (0x{:08x})",
                                        got.to_bits(),
                                        exp_1row.to_bits(),
                                        exp_m3.to_bits(),
                                    )
                                },
                            )?;
                            let sc = match ty {
                                GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                                GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                                GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                                GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &y_vecs[t]),
                                GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &y_vecs[t]),
                                _ => unreachable!(),
                            };
                            let f64_val = dot_f64_with_q8k(&w_f64, &y_vecs[t]);
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                300 + ((nb << 8) | (nrows << 4) | r) as u64,
                                &format!("{ty:?} M==2 2-row raw_mt vs scalar oracle"),
                                got as f64,
                                sc as f64,
                                1e-4,
                                1e-4,
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                400 + ((nb << 8) | (nrows << 4) | r) as u64,
                                &format!("{ty:?} M==2 2-row raw_mt vs independent f64 oracle"),
                                got as f64,
                                f64_val,
                                1e-3,
                                1e-4,
                            )?;
                        }
                    }

                    if nrows >= 5 {
                        for &(r0, r1) in &[(1usize, 4usize), (1, nrows), (2, nrows - 1)] {
                            if r0 >= r1 || r1 > nrows {
                                continue;
                            }
                            let mut out_sub = vec![sentinel; 2 * stride];
                            matmul_rows_packed(
                                ty,
                                &mat,
                                rb,
                                r0,
                                r1,
                                &packed2,
                                nb,
                                2,
                                &mut out_sub,
                                stride,
                            );
                            for t in 0..2usize {
                                for r in 0..stride {
                                    let expected_bits = if r >= r0 && r < r1 {
                                        out_m2[t * stride + r].to_bits()
                                    } else {
                                        sentinel.to_bits()
                                    };
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        seed,
                                        500 + ((r0 << 6) | (r1 << 3) | (r & 7)) as u64,
                                        out_sub[t * stride + r].to_bits() == expected_bits,
                                        "M==2 2-row raw_mt unaligned [r0..r1) subrange matches full bit-exact with zero OOB writes",
                                        || format!("{ty:?} nb={nb} [{r0}..{r1}) t={t} r={r}"),
                                    )?;
                                }
                            }
                        }
                    }
                }

                let ext_rows_list: &[usize] = if is_heavy { &[5, 6] } else { &[5] };
                for &ext_rows in ext_rows_list {
                    let (ext_mat, ext_rb) = make_extreme_iq_mat(ty, ext_rows, nb, &mut rng);
                    let mut y_ext = Vec::with_capacity(3);
                    for t in 0..3usize {
                        let d_sign = if (t & 1) == 0 { 0.045 } else { -0.035 };
                        let row_q: Vec<BlockQ8K> = (0..nb)
                            .map(|b| make_extreme_iq_q8k_block(t + b + (seed as usize), d_sign))
                            .collect();
                        y_ext.push(row_q);
                    }
                    let mut p2_ext = vec![BlockQ8K::default(); nb * 2];
                    let mut p3_ext = vec![BlockQ8K::default(); nb * 3];
                    for i in 0..nb {
                        p2_ext[i * 2] = y_ext[0][i];
                        p2_ext[i * 2 + 1] = y_ext[1][i];
                        p3_ext[i * 3] = y_ext[0][i];
                        p3_ext[i * 3 + 1] = y_ext[1][i];
                        p3_ext[i * 3 + 2] = y_ext[2][i];
                    }
                    let mut out_e2 = vec![0.0f32; 2 * ext_rows];
                    let mut out_e1 = vec![0.0f32; 2 * ext_rows];
                    let mut out_e3 = vec![0.0f32; 3 * ext_rows];
                    matmul_rows_packed(ty, &ext_mat, ext_rb, 0, ext_rows, &p2_ext, nb, 2, &mut out_e2, ext_rows);
                    for r in 0..ext_rows {
                        matmul_rows_packed(ty, &ext_mat, ext_rb, r, r + 1, &p2_ext, nb, 2, &mut out_e1, ext_rows);
                    }
                    matmul_rows_packed(ty, &ext_mat, ext_rb, 0, ext_rows, &p3_ext, nb, 3, &mut out_e3, ext_rows);

                    for r in 0..ext_rows {
                        let row = &ext_mat[r * ext_rb..(r + 1) * ext_rb];
                        let w_f64 = match ty {
                            GgmlType::IQ1_M => independent_dequant_iq1_m_f64(row, nb),
                            GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(row, nb),
                            GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(row, nb),
                            GgmlType::IQ2_S => independent_dequant_iq2_s_f64(row, nb),
                            GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(row, nb),
                            _ => unreachable!(),
                        };
                        for t in 0..2usize {
                            let idx = t * ext_rows + r;
                            let got = out_e2[idx];
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                600 + ((nb << 6) | idx) as u64,
                                got.is_finite()
                                    && got.to_bits() == out_e1[idx].to_bits()
                                    && got.to_bits() == out_e3[idx].to_bits(),
                                "extreme IQ + +-127 Q8K blocks preserve bit-exact M==2 2-row vs 1-row raw_mt parity with zero NaN/Inf",
                                || format!("{ty:?} nb={nb} rows={ext_rows} r={r} t={t} got={got} e1={} e3={}", out_e1[idx], out_e3[idx]),
                            )?;
                            let f64_val = dot_f64_with_q8k(&w_f64, &y_ext[t]);
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                700 + ((nb << 6) | idx) as u64,
                                &format!("{ty:?} extreme M==2 2-row raw_mt vs f64 oracle"),
                                got as f64,
                                f64_val,
                                1e-2,
                                1e-4,
                            )?;
                        }
                    }
                }
            }
            checks += 3;
        }

        if is_heavy {
            let r4_nbs: &[usize] = if exhaustive { &[1, 2, 3, 6, 9, 20] } else { &[2, 6, 20] };
            for &nb in r4_nbs {
                let k_dim = nb * QK_K;
                let max_m = 9usize;
                let mut ys = Vec::with_capacity(max_m);
                for _ in 0..max_m {
                    let x: Vec<f32> = (0..k_dim).map(|_| rng.signed_f32(1.2)).collect();
                    let mut q = vec![BlockQ8K::default(); nb];
                    quantize_row_q8_k(&x, &mut q);
                    ys.push(q);
                }
                for &(ty, nolut) in &[
                    (GgmlType::IQ1_M, false),
                    (GgmlType::IQ1_M, true),
                    (GgmlType::IQ2_XXS, false),
                    (GgmlType::IQ2_XS, false),
                    (GgmlType::IQ2_S, false),
                    (GgmlType::IQ3_XXS, false),
                ] {
                    for &nrows in &[1usize, 4, 5, 9] {
                        let (mat, _rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
                        let r4 = AlignedR4Buf::from_raw_ext(ty, &mat, nrows, nb, nolut);
                        let mut out_m1 = vec![0.0f32; nrows];
                        let mut out_m1_sc = vec![0.0f32; nrows];
                        matmul_r4_m1_ext(ty, &r4, nb, 0, nrows, &ys[0], &mut out_m1, nolut);
                        matmul_r4_scalar_ext(ty, &r4, nb, 0, nrows, &ys[0], 1, &mut out_m1_sc, nrows, nolut);
                        for r in 0..nrows {
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                800 + ((nb << 6) | r) as u64,
                                &format!("{ty:?} nolut={nolut} R4 m1 cross-rg prefetch vs R4 scalar"),
                                out_m1[r] as f64,
                                out_m1_sc[r] as f64,
                                1e-4,
                                1e-4,
                            )?;
                        }
                        for &m in &[2usize, 4, 8, 9] {
                            let mut packed = vec![BlockQ8K::default(); nb * m];
                            for i in 0..nb {
                                for t in 0..m {
                                    packed[i * m + t] = ys[t][i];
                                }
                            }
                            let mut out_p = vec![0.0f32; m * nrows];
                            let mut out_s = vec![0.0f32; m * nrows];
                            matmul_r4_packed_ext(ty, &r4, nb, 0, nrows, &packed, m, &mut out_p, nrows, nolut);
                            matmul_r4_scalar_ext(ty, &r4, nb, 0, nrows, &packed, m, &mut out_s, nrows, nolut);
                            for idx in 0..m * nrows {
                                check_close_f64(
                                    SUITE,
                                    scenario,
                                    seed,
                                    900 + ((m << 6) | (idx & 63)) as u64,
                                    &format!("{ty:?} nolut={nolut} R4 mt/general cross-rg prefetch vs R4 scalar"),
                                    out_p[idx] as f64,
                                    out_s[idx] as f64,
                                    1e-4,
                                    1e-4,
                                )?;
                            }
                        }
                    }
                }
            }
            checks += 2;
        }
    }

    {
        let plan12 = check_down_row_plan_invariants(scenario, seed, 1000, 5120, 12, 128)?;
        let mut cnt_108 = 0usize;
        let mut cnt_104 = 0usize;
        for ci in 0..plan12.n_chunks {
            let (r0, r1) = plan12.range(ci);
            match r1 - r0 {
                108 => cnt_108 += 1,
                104 => cnt_104 += 1,
                _ => {}
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1001,
            plan12.n_chunks == 48
                && plan12.fixed_chunk == 0
                && plan12.q_rg == 26
                && plan12.rem_rg == 32
                && cnt_108 == 32
                && cnt_104 == 16
                && cnt_108 * 108 + cnt_104 * 104 == 5120,
            "Wave-7 DN_CHUNK=128 DownRowPlan(5120, 12, 128) yields exact 48 chunks (32x108 + 16x104 = 5120, 4/worker)",
            || {
                format!(
                    "n_chunks={} q={} rem={} cnt108={cnt_108} cnt104={cnt_104}",
                    plan12.n_chunks, plan12.q_rg, plan12.rem_rg
                )
            },
        )?;

        let plan11 = check_down_row_plan_invariants(scenario, seed, 1002, 5120, 11, 128)?;
        let mut cnt_120 = 0usize;
        let mut cnt_116 = 0usize;
        for ci in 0..plan11.n_chunks {
            let (r0, r1) = plan11.range(ci);
            match r1 - r0 {
                120 => cnt_120 += 1,
                116 => cnt_116 += 1,
                _ => {}
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1003,
            plan11.n_chunks == 44
                && plan11.fixed_chunk == 0
                && plan11.q_rg == 29
                && plan11.rem_rg == 4
                && cnt_120 == 4
                && cnt_116 == 40
                && cnt_120 * 120 + cnt_116 * 116 == 5120,
            "Wave-7 DN_CHUNK=128 DownRowPlan(5120, 11, 128) yields exact 44 chunks (4x120 + 40x116 = 5120, 4/worker)",
            || {
                format!(
                    "n_chunks={} q={} rem={} cnt120={cnt_120} cnt116={cnt_116}",
                    plan11.n_chunks, plan11.q_rg, plan11.rem_rg
                )
            },
        )?;

        for &d in &[4usize, 12, 63, 128, 132, 256, 512, 640, 1024, 1536, 4096, 5120, 7168] {
            for &nw in &[1usize, 2, 3, 4, 6, 8, 11, 12, 16] {
                let p = check_down_row_plan_invariants(scenario, seed, 1010, d, nw, 128)?;
                let nb_ff = 6usize;
                let r4_blk = 232usize;
                let total_r4_bytes = d.div_ceil(4) * nb_ff * r4_blk;
                let rb_down = nb_ff * 56;
                for ci in 0..p.n_chunks {
                    let (r0, r1) = p.range(ci);
                    let len = r1 - r0;
                    let rg0 = r0 / 4;
                    let n_pf_r4 = (nb_ff * r4_blk).min(256);
                    let n_pf_raw = len.min(4);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        1011,
                        rg0 * nb_ff * r4_blk + n_pf_r4 <= total_r4_bytes
                            && (n_pf_raw == 0 || (r0 + n_pf_raw - 1) * rb_down + rb_down <= d * rb_down),
                        "FusedDown next-expert _MM_HINT_T1 prefetch stays strictly in-bounds for every DownRowPlan(d, nw, 128) chunk",
                        || format!("d={d} nw={nw} ci={ci} r=({r0},{r1})"),
                    )?;
                }
            }
        }
        for r in 0..32u64 {
            let d = if rng.chance(3, 4) {
                rng.range_usize(1, 2048) * 4
            } else {
                rng.range_usize(1, 4096)
            };
            let nw = rng.range_usize(1, 24);
            let _ = check_down_row_plan_invariants(scenario, seed, 1020 + r, d, nw, 128)?;
        }
        checks += 3;
    }

    Ok((checks, rng))
}

pub(super) fn run_dsv41_w7_heavy_batch(
    items: Vec<(u64, bool, SimRng)>,
) -> Result<(u64, Vec<SimRng>), SimFailure> {
    let scenario = "dsv41_w7_c3_cpu_iq_moe_and_2row_diff";
    let poison = f32::from_bits(0x7FC0_1234u32);
    const NTS: [usize; 5] = [1, 2, 4, 6, 8];
    let mut checks = 0u64;
    let mut out_rngs = Vec::with_capacity(items.len());

    struct W7NtCase {
        nt: usize,
        cur: Vec<f32>,
        jobs: Vec<(usize, Vec<(usize, f32)>)>,
        oracle: Vec<f32>,
    }

    struct W7NolutRun {
        nolut: bool,
        cases: Vec<W7NtCase>,
    }

    struct W7PassPrep {
        seed: u64,
        d_test: usize,
        ff_t: usize,
        ne_t: usize,
        g_all: Vec<u8>,
        u_all: Vec<u8>,
        d_all: Vec<u8>,
        guard: TempFileGuard,
        cfg_t: ti_dsv41::config::Dsv41Config,
        runs: Vec<W7NolutRun>,
    }

    struct W7P12Run {
        fg12: Vec<Vec<f32>>,
        bg12: Vec<Vec<f32>>,
        m1_12: Vec<f32>,
    }

    struct W7P11Run {
        fg11: Vec<Vec<f32>>,
        bg11: Vec<Vec<f32>>,
        m1_11: Vec<f32>,
    }

    let mut item_iter = items.into_iter();
    loop {
        let mut chunk = Vec::with_capacity(8);
        for _ in 0..8 {
            if let Some(it) = item_iter.next() {
                chunk.push(it);
            } else {
                break;
            }
        }
        if chunk.is_empty() {
            break;
        }
        let seed_preps: Vec<(Vec<W7PassPrep>, SimRng)> =
            try_par_map_indexed(chunk.len(), sim_threads(), |ci| {
                let (seed, exhaustive, mut rng) = (chunk[ci].0, chunk[ci].1, chunk[ci].2.clone());
                let pass_specs: &[(usize, bool)] = if exhaustive {
                    &[(768usize, false), (5120usize, true)]
                } else {
                    &[(768usize, false)]
                };
                let mut passes = Vec::with_capacity(pass_specs.len());
                for &(d_test, is_prod_pass) in pass_specs {
                    let ff_t = 256usize;
                    let ne_t = if is_prod_pass { 4usize } else { 6usize };
                    let nb_xt = d_test / QK_K;
                    let nb_fft = ff_t / QK_K;
                    let g_rb = GgmlType::IQ2_XXS.nbytes(d_test).unwrap();
                    let u_rb = GgmlType::IQ2_XS.nbytes(d_test).unwrap();
                    let d_rb = GgmlType::IQ1_M.nbytes(ff_t).unwrap();

                    let mut g_all = Vec::with_capacity(ne_t * ff_t * g_rb);
                    let mut u_all = Vec::with_capacity(ne_t * ff_t * u_rb);
                    let mut d_all = Vec::with_capacity(ne_t * d_test * d_rb);
                    for _ in 0..ne_t * ff_t {
                        g_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_xt, &mut rng));
                        u_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_xt, &mut rng));
                    }
                    for _ in 0..ne_t * d_test {
                        d_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_fft, &mut rng));
                    }
                    let wt = MoeRawWeights {
                        d: d_test,
                        ff: ff_t,
                        gate_ty: GgmlType::IQ2_XXS,
                        gate_all: &g_all,
                        up_ty: GgmlType::IQ2_XS,
                        up_all: &u_all,
                        down_ty: GgmlType::IQ1_M,
                        down_all: &d_all,
                        clamp: 7.0,
                    };
                    let guard = TempFileGuard::new("dsv41_w7_dn128", seed ^ (d_test as u64), "gguf");
                    write_single_layer_moe_gguf(&guard, scenario, seed, ne_t, &wt)?;
                    let mut cfg_t = dummy_dsv41_engram_cfg(&mut rng);
                    cfg_t.block_count = 1;
                    cfg_t.n_embd = d_test;
                    cfg_t.n_ff_exp = ff_t;
                    cfg_t.n_expert = ne_t;
                    cfg_t.n_expert_used = ne_t;
                    cfg_t.swiglu_clamp_exp = vec![7.0];
                    cfg_t.swiglu_clamp_shexp = vec![7.0];

                    let nolut_modes: &[bool] = if is_prod_pass { &[false] } else { &[false, true] };
                    let mut runs = Vec::with_capacity(nolut_modes.len());
                    for &nolut in nolut_modes {
                        let mut cases = Vec::with_capacity(NTS.len());
                        for &nt in &NTS {
                            let cur: Vec<f32> = (0..nt * d_test).map(|_| rng.signed_f32(1.2)).collect();
                            let mut jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(ne_t);
                            for eid in 0..ne_t {
                                let m = if nt == 1 { 1 } else { ((eid % 4) + 1).min(nt) };
                                let mut pairs = Vec::with_capacity(m);
                                let mut used = BTreeSet::new();
                                for j in 0..m {
                                    let mut tok = (eid * 3 + j * 2 + (seed as usize)) % nt;
                                    while !used.insert(tok) {
                                        tok = (tok + 1) % nt;
                                    }
                                    pairs.push((tok, 0.12 + 0.04 * ((eid + j) % 5) as f32));
                                }
                                jobs.push((eid, pairs));
                            }
                            let oracle = oracle_eval_moe_jobs_scalar(&wt, &cur, nt, &jobs);
                            cases.push(W7NtCase {
                                nt,
                                cur,
                                jobs,
                                oracle,
                            });
                        }
                        runs.push(W7NolutRun { nolut, cases });
                    }
                    passes.push(W7PassPrep {
                        seed,
                        d_test,
                        ff_t,
                        ne_t,
                        g_all,
                        u_all,
                        d_all,
                        guard,
                        cfg_t,
                        runs,
                    });
                }
                Ok((passes, rng))
            })?;

        let mut flat_passes: Vec<W7PassPrep> = Vec::new();
        for (ps, rng_after) in seed_preps {
            out_rngs.push(rng_after);
            flat_passes.extend(ps);
        }

        let p12_outs: Vec<Vec<W7P12Run>> =
            with_pinned_pool(12, || -> Result<Vec<Vec<W7P12Run>>, SimFailure> {
                let pool12 = Dsv41CpuPool::new(12);
                let mut all = Vec::with_capacity(flat_passes.len());
                for p in &flat_passes {
                    let gm_t = GgufModel::open(p.guard.path()).map_err(|e| {
                        SimFailure::new(SUITE, scenario, p.seed, 1100, "open w7 dn128 gguf", e.to_string())
                    })?;
                    let mut p_runs = Vec::with_capacity(p.runs.len());
                    for r in &p.runs {
                        let mut moe = CpuMoeExperts::from_gguf(&gm_t, &p.cfg_t, 16).map_err(|e| {
                            SimFailure::new(SUITE, scenario, p.seed, 1101, "from_gguf w7", e.to_string())
                        })?;
                        moe.set_use_r4(true);
                        let eb = moe.r4_expert_bytes(0).ok_or_else(|| {
                            SimFailure::new(SUITE, scenario, p.seed, 1101, "r4_expert_bytes", "None".to_string())
                        })?;
                        let cap = eb * (p.ne_t / 2);
                        moe.set_r4_evict_policy(16_000, 200);
                        moe.set_r4_limits_mode_ext(cap, 1, 16, true, r.nolut);
                        let prof: Vec<u64> = (0..p.ne_t)
                            .map(|e| if e % 2 == 0 { 100 - (e as u64) * 5 } else { 0 })
                            .collect();
                        let vram_mask = vec![false; p.ne_t];
                        let _ = moe.prewarm_r4_from_profile(&prof, &vram_mask, cap, 4_000, 0, &pool12);
                        let mut fg12 = Vec::with_capacity(r.cases.len());
                        let mut bg12 = Vec::with_capacity(r.cases.len());
                        let mut m1_12 = Vec::new();
                        for c in &r.cases {
                            let mut out_fg12 = vec![poison; c.nt * p.d_test];
                            let mut out_bg12 = vec![poison; c.nt * p.d_test];
                            moe.eval_cpu_jobs(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_fg12, &pool12);
                            moe.eval_cpu_jobs_bg_sync(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_bg12, &pool12);
                            if c.nt == 1 {
                                let mut out_m1 = vec![poison; p.d_test];
                                moe.eval_cpu_jobs_m1_fused_fg(0, &c.cur, &c.jobs, 7.0, &mut out_m1, &pool12);
                                m1_12 = out_m1;
                            }
                            fg12.push(out_fg12);
                            bg12.push(out_bg12);
                        }
                        drop(moe);
                        p_runs.push(W7P12Run { fg12, bg12, m1_12 });
                    }
                    drop(gm_t);
                    all.push(p_runs);
                }
                Ok(all)
            })?;

        let p11_outs: Vec<Vec<W7P11Run>> =
            with_pinned_pool(11, || -> Result<Vec<Vec<W7P11Run>>, SimFailure> {
                let pool11 = Dsv41CpuPool::new(11);
                let mut all = Vec::with_capacity(flat_passes.len());
                for p in &flat_passes {
                    let gm_t = GgufModel::open(p.guard.path()).map_err(|e| {
                        SimFailure::new(SUITE, scenario, p.seed, 1100, "open w7 dn128 gguf", e.to_string())
                    })?;
                    let mut p_runs = Vec::with_capacity(p.runs.len());
                    for r in &p.runs {
                        let mut moe = CpuMoeExperts::from_gguf(&gm_t, &p.cfg_t, 16).map_err(|e| {
                            SimFailure::new(SUITE, scenario, p.seed, 1101, "from_gguf w7", e.to_string())
                        })?;
                        moe.set_use_r4(true);
                        let eb = moe.r4_expert_bytes(0).ok_or_else(|| {
                            SimFailure::new(SUITE, scenario, p.seed, 1101, "r4_expert_bytes", "None".to_string())
                        })?;
                        let cap = eb * (p.ne_t / 2);
                        moe.set_r4_evict_policy(16_000, 200);
                        moe.set_r4_limits_mode_ext(cap, 1, 16, true, r.nolut);
                        let prof: Vec<u64> = (0..p.ne_t)
                            .map(|e| if e % 2 == 0 { 100 - (e as u64) * 5 } else { 0 })
                            .collect();
                        let vram_mask = vec![false; p.ne_t];
                        let _ = moe.prewarm_r4_from_profile(&prof, &vram_mask, cap, 4_000, 0, &pool11);
                        let mut fg11 = Vec::with_capacity(r.cases.len());
                        let mut bg11 = Vec::with_capacity(r.cases.len());
                        let mut m1_11 = Vec::new();
                        for c in &r.cases {
                            let mut out_fg11 = vec![poison; c.nt * p.d_test];
                            let mut out_bg11 = vec![poison; c.nt * p.d_test];
                            moe.eval_cpu_jobs(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_fg11, &pool11);
                            moe.eval_cpu_jobs_bg_sync(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_bg11, &pool11);
                            if c.nt == 1 {
                                let mut out_m1 = vec![poison; p.d_test];
                                moe.eval_cpu_jobs_m1_fused_fg(0, &c.cur, &c.jobs, 7.0, &mut out_m1, &pool11);
                                m1_11 = out_m1;
                            }
                            fg11.push(out_fg11);
                            bg11.push(out_bg11);
                        }
                        drop(moe);
                        p_runs.push(W7P11Run { fg11, bg11, m1_11 });
                    }
                    drop(gm_t);
                    all.push(p_runs);
                }
                Ok(all)
            })?;

        let p3_outs: Vec<Vec<Vec<Vec<f32>>>> =
            with_pinned_pool(3, || -> Result<Vec<Vec<Vec<Vec<f32>>>>, SimFailure> {
                let pool3 = Dsv41CpuPool::new(3);
                let mut all = Vec::with_capacity(flat_passes.len());
                for p in &flat_passes {
                    let gm_t = GgufModel::open(p.guard.path()).map_err(|e| {
                        SimFailure::new(SUITE, scenario, p.seed, 1100, "open w7 dn128 gguf", e.to_string())
                    })?;
                    let mut p_runs = Vec::with_capacity(p.runs.len());
                    for r in &p.runs {
                        let mut moe = CpuMoeExperts::from_gguf(&gm_t, &p.cfg_t, 16).map_err(|e| {
                            SimFailure::new(SUITE, scenario, p.seed, 1101, "from_gguf w7", e.to_string())
                        })?;
                        moe.set_use_r4(true);
                        let eb = moe.r4_expert_bytes(0).ok_or_else(|| {
                            SimFailure::new(SUITE, scenario, p.seed, 1101, "r4_expert_bytes", "None".to_string())
                        })?;
                        let cap = eb * (p.ne_t / 2);
                        moe.set_r4_evict_policy(16_000, 200);
                        moe.set_r4_limits_mode_ext(cap, 1, 16, true, r.nolut);
                        let prof: Vec<u64> = (0..p.ne_t)
                            .map(|e| if e % 2 == 0 { 100 - (e as u64) * 5 } else { 0 })
                            .collect();
                        let vram_mask = vec![false; p.ne_t];
                        let _ = moe.prewarm_r4_from_profile(&prof, &vram_mask, cap, 4_000, 0, &pool3);
                        let mut fg3 = Vec::with_capacity(r.cases.len());
                        for c in &r.cases {
                            let mut out_fg3 = vec![poison; c.nt * p.d_test];
                            moe.eval_cpu_jobs(0, &c.cur, c.nt, &c.jobs, 7.0, &mut out_fg3, &pool3);
                            fg3.push(out_fg3);
                        }
                        drop(moe);
                        p_runs.push(fg3);
                    }
                    drop(gm_t);
                    all.push(p_runs);
                }
                Ok(all)
            })?;

        let verified: Vec<u64> = try_par_map_indexed(flat_passes.len(), sim_threads(), |pi| {
            let p = &flat_passes[pi];
            let wt = MoeRawWeights {
                d: p.d_test,
                ff: p.ff_t,
                gate_ty: GgmlType::IQ2_XXS,
                gate_all: &p.g_all,
                up_ty: GgmlType::IQ2_XS,
                up_all: &p.u_all,
                down_ty: GgmlType::IQ1_M,
                down_all: &p.d_all,
                clamp: 7.0,
            };
            let mut p_checks = 0u64;
            for (ri, r) in p.runs.iter().enumerate() {
                let r12 = &p12_outs[pi][ri];
                let r11 = &p11_outs[pi][ri];
                let r3 = &p3_outs[pi][ri];
                for (ni, c) in r.cases.iter().enumerate() {
                    let out_fg12 = &r12.fg12[ni];
                    let out_bg12 = &r12.bg12[ni];
                    let out_fg11 = &r11.fg11[ni];
                    let out_bg11 = &r11.bg11[ni];
                    let out_fg3 = &r3[ni];
                    for i in 0..out_fg12.len() {
                        check_invariant(
                            SUITE,
                            scenario,
                            p.seed,
                            1110 + c.nt as u64,
                            out_fg12[i].is_finite()
                                && out_fg12[i].to_bits() == out_bg12[i].to_bits()
                                && out_fg12[i].to_bits() == out_fg11[i].to_bits()
                                && out_fg11[i].to_bits() == out_bg11[i].to_bits()
                                && out_fg12[i].to_bits() == out_fg3[i].to_bits(),
                            "DN_CHUNK=128 MaybeUninit tmp/acc/g_tmp/u_tmp preserves bit-exact fg == bg_sync across 12/11/3 workers and nt in {1,2,4,6,8}",
                            || {
                                format!(
                                    "d={} nolut={} nt={} i={i} fg12={} bg12={} fg11={} bg11={} fg3={}",
                                    p.d_test, r.nolut, c.nt, out_fg12[i], out_bg12[i], out_fg11[i], out_bg11[i], out_fg3[i]
                                )
                            },
                        )?;
                    }
                    if c.nt == 1 {
                        for i in 0..p.d_test {
                            check_invariant(
                                SUITE,
                                scenario,
                                p.seed,
                                1120,
                                r12.m1_12[i].is_finite()
                                    && r12.m1_12[i].to_bits() == out_fg12[i].to_bits()
                                    && r11.m1_11[i].to_bits() == out_fg12[i].to_bits(),
                                "DN_CHUNK_M1=128 MaybeUninit m1_fused_fg matches eval_cpu_jobs bit-exact across 12/11 workers",
                                || format!("d={} nolut={} i={i} m1_12={} m1_11={} fg={}", p.d_test, r.nolut, r12.m1_12[i], r11.m1_11[i], out_fg12[i]),
                            )?;
                        }
                    }
                    check_moe_r4_vs_raw_with_tie_slack(
                        SUITE,
                        scenario,
                        p.seed,
                        1130 + c.nt as u64,
                        &format!("DN_CHUNK=128 d={} nolut={} nt={} matches independent scalar oracle", p.d_test, r.nolut, c.nt),
                        &wt,
                        &c.cur,
                        c.nt,
                        &c.jobs,
                        out_fg12,
                        &c.oracle,
                        5e-4,
                        5e-4,
                    )?;
                }
                p_checks += 2;
            }
            Ok(p_checks)
        })?;
        checks += verified.into_iter().sum::<u64>();
    }

    Ok((checks, out_rngs))
}

pub(super) fn run_dsv41_w7_part3(
    seed: u64,
    is_heavy: bool,
    mut rng: SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w7_c3_cpu_iq_moe_and_2row_diff";
    let mut checks = 0u64;
    {
        for &b in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9] {
            for &is_soa in &[false, true] {
                for &(ng, out_g) in &[
                    (1usize, 1usize),
                    (1, 2),
                    (2, 3),
                    (4, 4),
                    (4, 6),
                    (8, 64),
                    (16, 128),
                    (32, 127),
                    (32, 128),
                    (64, 64),
                    (128, 128),
                ] {
                    let (qk, qg) = oracle_dspark_grouped_q8_soa_dispatch(b, is_soa, ng, out_g);
                    let (pk, pg) = oracle_dspark_grouped_q5k_woa_dispatch(b, ng, out_g);
                    let total = ng * out_g;
                    let expect_q8_2row = is_soa && (2..=5).contains(&b) && (out_g & 1) == 0;
                    let expect_q5_2row = (2..=5).contains(&b) && (out_g & 1) == 0;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        1200 + ((b << 8) | out_g) as u64,
                        (qk == Dsv41Mt2RowKernel::Mt2Rows) == expect_q8_2row
                            && (!expect_q8_2row || qg == total.div_ceil(8) as u32)
                            && (pk == Dsv41Mt2RowKernel::Mt2Rows) == expect_q5_2row
                            && (!expect_q5_2row || pg == total.div_ceil(8) as u32),
                        "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows & Q5_K wo_a dispatch exact on M=2..5 & even out_g",
                        || format!("b={b} soa={is_soa} ng={ng} out_g={out_g} q8=({qk:?},{qg}) q5=({pk:?},{pg})"),
                    )?;

                    if expect_q8_2row && total <= 4096 {
                        let mut seen = vec![0u8; total];
                        let mut same_grp = true;
                        for bx in 0..(qg as usize) {
                            for warp in 0..4usize {
                                let out0 = (bx * 4 + warp) * 2;
                                if out0 >= total {
                                    continue;
                                }
                                if out0 + 1 >= total || (out0 / out_g) != ((out0 + 1) / out_g) {
                                    same_grp = false;
                                } else {
                                    seen[out0] += 1;
                                    seen[out0 + 1] += 1;
                                }
                            }
                        }
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            1250 + ((ng << 8) | out_g) as u64,
                            same_grp && seen.iter().all(|&c| c == 1),
                            "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows never straddles group boundary and bijects 0..ng*out_g",
                            || format!("ng={ng} out_g={out_g} same_grp={same_grp}"),
                        )?;
                    }
                }
            }
        }
        checks += 2;

        let sim_shapes: &[(usize, usize, usize)] = if is_heavy {
            &[(1, 2, 32), (3, 4, 64), (4, 6, 512), (4, 8, 640)]
        } else {
            const LIGHT_SHAPES: [(usize, usize, usize); 4] = [
                (1, 2, 32),
                (2, 4, 64),
                (3, 6, 512),
                (2, 4, 576),
            ];
            let idx = (seed as usize) % LIGHT_SHAPES.len();
            &LIGHT_SHAPES[idx..idx + 1]
        };
        let sim_ms: &[usize] = if is_heavy {
            &[2, 3, 4, 5]
        } else {
            const LIGHT_MS: [usize; 4] = [2, 3, 4, 5];
            let idx = ((seed as usize) / 4) % LIGHT_MS.len();
            &LIGHT_MS[idx..idx + 1]
        };

        for &(ng, out_g, in_g) in sim_shapes {
            let nb = in_g >> 5;
            let total_out = ng * out_g;
            let row_bytes = nb * 34;
            let mut raw_w = vec![0u8; total_out * row_bytes];
            for r in 0..total_out {
                for b in 0..nb {
                    let off = r * row_bytes + b * 34;
                    let d16 = f32_to_f16(rng.signed_f32(0.15));
                    raw_w[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                    for k in 0..32 {
                        raw_w[off + 2 + k] = (rng.range_i32(-127, 127) as i8) as u8;
                    }
                }
            }
            let mut soa_w = Vec::new();
            repack_q8_0_grouped_to_soa_into(&raw_w, ng, &mut soa_w);

            for &m in sim_ms {
                let mut x_qs = vec![0i8; m * ng * nb * 32];
                let mut x_d = vec![0.0f32; m * ng * nb];
                for blk in 0..m * ng * nb {
                    x_d[blk] = rng.signed_f32(0.12);
                    for k in 0..32 {
                        x_qs[blk * 32 + k] = rng.range_i32(-127, 127) as i8;
                    }
                }
                let (y_2row, y_1row) = sim_grouped_gemv_q8_0_soa_mt_2rows(
                    &soa_w,
                    &x_qs,
                    &x_d,
                    m,
                    ng,
                    out_g,
                    in_g,
                    scenario,
                    seed,
                    1300 + ((m << 8) | in_g) as u64,
                )?;

                for tok in 0..m {
                    for g in 0..ng {
                        let mut x_f64 = vec![0.0f64; in_g];
                        for b in 0..nb {
                            let blk = (tok * ng + g) * nb + b;
                            let dy = x_d[blk] as f64;
                            for k in 0..32 {
                                x_f64[b * 32 + k] = dy * (x_qs[blk * 32 + k] as f64);
                            }
                        }
                        for row in 0..out_g {
                            let out_idx = g * out_g + row;
                            let mut w_deq = vec![0.0f32; in_g];
                            dequantize_row_q8_0(
                                &raw_w[out_idx * row_bytes..(out_idx + 1) * row_bytes],
                                &mut w_deq,
                            );
                            let mut dot_f64 = 0.0f64;
                            for j in 0..in_g {
                                dot_f64 += (w_deq[j] as f64) * x_f64[j];
                            }
                            let idx = tok * total_out + out_idx;
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                1350 + idx as u64,
                                y_2row[idx].is_finite()
                                    && y_2row[idx].to_bits() == y_1row[idx].to_bits(),
                                "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows matches 1-row grouped Q8_0 SoA bit-exact",
                                || format!("m={m} ng={ng} out_g={out_g} in_g={in_g} idx={idx} r2={} r1={}", y_2row[idx], y_1row[idx]),
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                1400 + idx as u64,
                                "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows vs independent dequantize_row_q8_0 f64 oracle",
                                y_2row[idx] as f64,
                                dot_f64,
                                1e-4,
                                1e-4,
                            )?;
                        }
                    }
                }
            }
        }
        checks += 2;
    }

    Ok(checks)
}

pub(super) fn run_dsv41_iq2s_iq3xxs_mixed_moe_diff(
    seed: u64,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_iq2s_iq3xxs_grid_bounds_and_mixed_layer_moe_f64_diff";
    let mut rng = SimRng::new(seed ^ 0xD541_2533);
    let mut checks = 0u64;

    let mut max_iq2s_4sum = 0u32;
    let mut iq2s_vals_ok = true;
    for &entry in &IQ2S_GRID {
        let bs = entry.to_le_bytes();
        for &b in &bs {
            if b != 8 && b != 25 && b != 43 {
                iq2s_vals_ok = false;
            }
        }
        let s0 = (bs[0] as u32) + (bs[1] as u32) + (bs[2] as u32) + (bs[3] as u32);
        let s1 = (bs[4] as u32) + (bs[5] as u32) + (bs[6] as u32) + (bs[7] as u32);
        max_iq2s_4sum = max_iq2s_4sum.max(s0).max(s1);
    }
    let mut max_iq3_4sum = 0u32;
    let mut iq3_vals_ok = true;
    for &entry in &IQ3XXS_GRID {
        let bs = entry.to_le_bytes();
        for &b in &bs {
            if !matches!(b, 4 | 12 | 20 | 28 | 36 | 44 | 52 | 62) {
                iq3_vals_ok = false;
            }
        }
        let s = (bs[0] as u32) + (bs[1] as u32) + (bs[2] as u32) + (bs[3] as u32);
        max_iq3_4sum = max_iq3_4sum.max(s);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        iq2s_vals_ok
            && max_iq2s_4sum <= 172
            && max_iq2s_4sum * 128 <= i16::MAX as u32
            && iq3_vals_ok
            && max_iq3_4sum <= 162
            && max_iq3_4sum * 128 <= i16::MAX as u32,
        "IQ2S_GRID and IQ3XXS_GRID entries satisfy exact ggml value sets and lossless VNNI i16 saturation bounds",
        || format!("iq2s=({iq2s_vals_ok},{max_iq2s_4sum}) iq3=({iq3_vals_ok},{max_iq3_4sum})"),
    )?;
    checks += 1;

    let d = 512usize;
    let ff = 256usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    let layer_types: [(GgmlType, GgmlType, GgmlType); 2] = [
        (GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ2_S),
        (GgmlType::IQ2_XXS, GgmlType::IQ2_S, GgmlType::IQ3_XXS),
    ];
    let mut layer_data: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::with_capacity(2);
    for &(g_ty, u_ty, dn_ty) in &layer_types {
        let (g_all, _) = make_random_iq_mat(g_ty, n_exp * ff, nb_x, &mut rng);
        let (u_all, _) = make_random_iq_mat(u_ty, n_exp * ff, nb_x, &mut rng);
        let (dn_all, _) = make_random_iq_mat(dn_ty, n_exp * d, nb_ff, &mut rng);
        layer_data.push((g_all, u_all, dn_all));
    }

    let guard = TempFileGuard::new("dsv41_iq2s_iq3xxs_mixed", seed, "gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&6u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 6] = [
        (
            "blk.0.ffn_gate_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            layer_types[0].0 as u32,
            &layer_data[0].0,
        ),
        (
            "blk.0.ffn_up_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            layer_types[0].1 as u32,
            &layer_data[0].1,
        ),
        (
            "blk.0.ffn_down_exps.weight",
            [ff as u64, d as u64, n_exp as u64],
            layer_types[0].2 as u32,
            &layer_data[0].2,
        ),
        (
            "blk.1.ffn_gate_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            layer_types[1].0 as u32,
            &layer_data[1].0,
        ),
        (
            "blk.1.ffn_up_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            layer_types[1].1 as u32,
            &layer_data[1].1,
        ),
        (
            "blk.1.ffn_down_exps.weight",
            [ff as u64, d as u64, n_exp as u64],
            layer_types[1].2 as u32,
            &layer_data[1].2,
        ),
    ];
    let mut offsets = [0usize; 6];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "write mixed IQ2_S/IQ3_XXS gguf", e.to_string())
    })?;

    let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
    cfg.block_count = 2;
    cfg.n_embd = d;
    cfg.n_ff_exp = ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = 6;
    cfg.swiglu_clamp_exp = vec![7.0, 7.0];
    cfg.swiglu_clamp_shexp = vec![7.0, 7.0];

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "open mixed IQ2_S/IQ3_XXS gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "from_gguf raw mixed", e.to_string())
    })?;
    moe_raw.set_use_r4(false);
    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "from_gguf r4 mixed", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 16);

    for (il, &(g_ty, u_ty, dn_ty)) in layer_types.iter().enumerate() {
        let weights = MoeRawWeights {
            d,
            ff,
            gate_ty: g_ty,
            gate_all: &layer_data[il].0,
            up_ty: u_ty,
            up_all: &layer_data[il].1,
            down_ty: dn_ty,
            down_all: &layer_data[il].2,
            clamp: 7.0,
        };
        let g_rb = g_ty.nbytes(d).unwrap();
        let u_rb = u_ty.nbytes(d).unwrap();
        let dn_rb = dn_ty.nbytes(ff).unwrap();

        for m_tok in [1usize, 2, 4, 6, 8, 12] {
            let cur: Vec<f32> = (0..m_tok * d).map(|_| rng.signed_f32(1.15)).collect();
            let mut jobs = Vec::new();
            jobs.push((0usize, (0..m_tok).map(|t| (t, 0.30 + 0.02 * (t as f32))).collect()));
            if m_tok >= 2 {
                jobs.push((2usize, (0..m_tok).step_by(2).map(|t| (t, 0.45)).collect()));
                jobs.push((4usize, vec![(m_tok - 1, 0.25)]));
            }
            let mut out_raw = vec![0.0f32; m_tok * d];
            let mut out_r4 = vec![0.0f32; m_tok * d];
            let mut out_r4_bg = vec![0.0f32; m_tok * d];
            moe_raw.eval_cpu_jobs(il, &cur, m_tok, &jobs, 7.0, &mut out_raw, pool);
            moe_r4.eval_cpu_jobs(il, &cur, m_tok, &jobs, 7.0, &mut out_r4, pool);
            moe_r4.eval_cpu_jobs_bg_sync(il, &cur, m_tok, &jobs, 7.0, &mut out_r4_bg, pool);

            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 6) | m_tok) as u64,
                &format!("L{il} ({g_ty:?}/{u_ty:?}/{dn_ty:?}) M={m_tok} raw vs R4"),
                &weights,
                &cur,
                m_tok,
                &jobs,
                &out_r4,
                &out_raw,
                1e-4,
                1e-4,
            )?;
            for i in 0..out_raw.len() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((il << 6) | m_tok) as u64,
                    out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
                    "mixed IQ2_S/IQ3_XXS MoE R4 bg_sync matches fg bit-exact",
                    || format!("L{il} M={m_tok} i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
                )?;
            }

            if m_tok == 1 {
                let mut x_q8 = vec![BlockQ8K::default(); nb_x];
                quantize_row_q8_k(&cur, &mut x_q8);
                let mut mid_f32 = vec![0.0f32; ff];
                for r in 0..ff {
                    let g_w = dequant_moe_row_f64(g_ty, &layer_data[il].0[r * g_rb..(r + 1) * g_rb], nb_x);
                    let u_w = dequant_moe_row_f64(u_ty, &layer_data[il].1[r * u_rb..(r + 1) * u_rb], nb_x);
                    let g = dot_f64_with_q8k(&g_w, &x_q8);
                    let u = dot_f64_with_q8k(&u_w, &x_q8).clamp(-7.0, 7.0);
                    let silu_g = (g / (1.0 + (-g).exp())).min(7.0);
                    mid_f32[r] = (silu_g * u) as f32;
                }
                let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
                quantize_row_q8_k(&mid_f32, &mut mid_q8);
                for r in 0..d {
                    let dn_w = dequant_moe_row_f64(dn_ty, &layer_data[il].2[r * dn_rb..(r + 1) * dn_rb], nb_ff);
                    let exp_v = 0.30 * dot_f64_with_q8k(&dn_w, &mid_q8);
                    let mut tie_slack = 0.0f64;
                    for k in 0..ff {
                        let bd = mid_q8[k / QK_K].d as f64;
                        if bd != 0.0 {
                            let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                            if (frac - 0.5).abs() < 1e-2 {
                                tie_slack += 0.30 * bd.abs() * dn_w[k].abs();
                            }
                        }
                    }
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((il << 10) | r) as u64,
                        &format!("L{il} mixed ({g_ty:?}/{u_ty:?}/{dn_ty:?}) M=1 R4 vs f64 oracle"),
                        out_r4[r] as f64,
                        exp_v,
                        5e-3 + tie_slack,
                        5e-3,
                    )?;
                }
            }
            checks += 1;
        }
    }

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}

pub(super) fn run_dsv41_iq3s_mxfp4_moe_r4_f64_diff(
    seed: u64,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_iq3s_mxfp4_moe_r4_f64_diff";
    let mut rng = SimRng::new(seed ^ 0xD541_35F4);
    let mut checks = 0u64;

    let d = 512usize;
    let ff = 512usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    for (ti, ty) in [GgmlType::IQ3_S, GgmlType::Q3_K, GgmlType::MXFP4].into_iter().enumerate() {
        let nrows = 32usize;
        let (mat, rb) = make_random_iq_mat(ty, nrows, nb_x, &mut rng);
        let r4_buf = AlignedR4Buf::from_raw(ty, &mat, nrows, nb_x);
        for m_tok in [1usize, 2, 4, 6, 8] {
            let mut x_q8 = vec![BlockQ8K::default(); m_tok * nb_x];
            for t in 0..m_tok {
                let x_f32: Vec<f32> = (0..d).map(|_| rng.signed_f32(1.1)).collect();
                quantize_row_q8_k(&x_f32, &mut x_q8[t * nb_x..(t + 1) * nb_x]);
            }
            let mut x_packed = vec![BlockQ8K::default(); m_tok * nb_x];
            for i in 0..nb_x {
                for t in 0..m_tok {
                    x_packed[i * m_tok + t] = x_q8[t * nb_x + i];
                }
            }
            let mut out_r4 = vec![0.0f32; m_tok * nrows];
            let mut out_scalar = vec![0.0f32; m_tok * nrows];
            if m_tok == 1 {
                matmul_r4_m1_ext(ty, &r4_buf, nb_x, 0, nrows, &x_q8, &mut out_r4, false);
            } else {
                matmul_r4_packed_ext(
                    ty,
                    &r4_buf,
                    nb_x,
                    0,
                    nrows,
                    &x_packed,
                    m_tok,
                    &mut out_r4,
                    nrows,
                    false,
                );
            }
            matmul_r4_scalar_ext(
                ty,
                &r4_buf,
                nb_x,
                0,
                nrows,
                &x_packed,
                m_tok,
                &mut out_scalar,
                nrows,
                false,
            );
            let mut sq_diff = 0.0f64;
            let mut sq_ref = 0.0f64;
            for r in 0..nrows {
                let w_f64 = dequant_moe_row_f64(ty, &mat[r * rb..(r + 1) * rb], nb_x);
                for t in 0..m_tok {
                    let ref_v = dot_f64_with_q8k(&w_f64, &x_q8[t * nb_x..(t + 1) * nb_x]);
                    let got_v = out_r4[t * nrows + r] as f64;
                    let sc_v = out_scalar[t * nrows + r] as f64;
                    let diff = got_v - ref_v;
                    sq_diff += diff * diff;
                    sq_ref += ref_v * ref_v;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 10) | (m_tok << 6) | r) as u64,
                        &format!("{ty:?} M={m_tok} R4 vs scalar"),
                        got_v,
                        sc_v,
                        1e-4,
                        1e-5,
                    )?;
                }
            }
            let rel_l2 = sq_diff.sqrt() / sq_ref.sqrt().max(1e-12);
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((ti << 8) | m_tok) as u64,
                rel_l2.is_finite() && rel_l2 <= 1e-4,
                "IQ3_S/MXFP4 R4 M=1..8 rel_l2 vs independent f64 oracle <= 1e-4",
                || format!("ty={ty:?} M={m_tok} rel_l2={rel_l2:.3e}"),
            )?;
            checks += 1;
        }
    }

    let layer_types: [(GgmlType, GgmlType, GgmlType); 3] = [
        (GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S),
        (GgmlType::MXFP4, GgmlType::MXFP4, GgmlType::MXFP4),
        (GgmlType::IQ3_S, GgmlType::MXFP4, GgmlType::IQ3_S),
    ];
    let mut layer_data: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::with_capacity(3);
    for &(g_ty, u_ty, dn_ty) in &layer_types {
        let (g_all, _) = make_random_iq_mat(g_ty, n_exp * ff, nb_x, &mut rng);
        let (u_all, _) = make_random_iq_mat(u_ty, n_exp * ff, nb_x, &mut rng);
        let (dn_all, _) = make_random_iq_mat(dn_ty, n_exp * d, nb_ff, &mut rng);
        layer_data.push((g_all, u_all, dn_all));
    }

    let guard = TempFileGuard::new("dsv41_iq3s_mxfp4_moe", seed, "gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&9u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 9] = [
        ("blk.0.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], layer_types[0].0 as u32, &layer_data[0].0),
        ("blk.0.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], layer_types[0].1 as u32, &layer_data[0].1),
        ("blk.0.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], layer_types[0].2 as u32, &layer_data[0].2),
        ("blk.1.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], layer_types[1].0 as u32, &layer_data[1].0),
        ("blk.1.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], layer_types[1].1 as u32, &layer_data[1].1),
        ("blk.1.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], layer_types[1].2 as u32, &layer_data[1].2),
        ("blk.2.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], layer_types[2].0 as u32, &layer_data[2].0),
        ("blk.2.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], layer_types[2].1 as u32, &layer_data[2].1),
        ("blk.2.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], layer_types[2].2 as u32, &layer_data[2].2),
    ];
    let mut offsets = [0usize; 9];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "write IQ3_S/MXFP4 gguf", e.to_string())
    })?;

    let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
    cfg.block_count = 3;
    cfg.n_embd = d;
    cfg.n_ff_exp = ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = 6;
    cfg.swiglu_clamp_exp = vec![7.0, 7.0, 7.0];
    cfg.swiglu_clamp_shexp = vec![7.0, 7.0, 7.0];

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "open IQ3_S/MXFP4 gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "from_gguf raw IQ3_S/MXFP4", e.to_string())
    })?;
    moe_raw.set_use_r4(false);
    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "from_gguf r4 IQ3_S/MXFP4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 16);

    for (il, &(g_ty, u_ty, dn_ty)) in layer_types.iter().enumerate() {
        let weights = MoeRawWeights {
            d,
            ff,
            gate_ty: g_ty,
            gate_all: &layer_data[il].0,
            up_ty: u_ty,
            up_all: &layer_data[il].1,
            down_ty: dn_ty,
            down_all: &layer_data[il].2,
            clamp: 7.0,
        };
        let g_rb = g_ty.nbytes(d).unwrap();
        let u_rb = u_ty.nbytes(d).unwrap();
        let dn_rb = dn_ty.nbytes(ff).unwrap();

        for m_tok in [1usize, 2, 4, 6, 8] {
            let cur: Vec<f32> = (0..m_tok * d).map(|_| rng.signed_f32(1.1)).collect();
            let mut jobs = Vec::new();
            jobs.push((0usize, (0..m_tok).map(|t| (t, 0.30 + 0.02 * (t as f32))).collect()));
            if m_tok >= 2 {
                jobs.push((2usize, (0..m_tok).step_by(2).map(|t| (t, 0.45)).collect()));
                jobs.push((4usize, vec![(m_tok - 1, 0.25)]));
            }
            let mut out_raw = vec![0.0f32; m_tok * d];
            let mut out_r4 = vec![0.0f32; m_tok * d];
            let mut out_r4_bg = vec![0.0f32; m_tok * d];
            moe_raw.eval_cpu_jobs(il, &cur, m_tok, &jobs, 7.0, &mut out_raw, pool);
            moe_r4.eval_cpu_jobs(il, &cur, m_tok, &jobs, 7.0, &mut out_r4, pool);
            moe_r4.eval_cpu_jobs_bg_sync(il, &cur, m_tok, &jobs, 7.0, &mut out_r4_bg, pool);

            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 6) | m_tok) as u64,
                &format!("L{il} ({g_ty:?}/{u_ty:?}/{dn_ty:?}) M={m_tok} raw vs R4"),
                &weights,
                &cur,
                m_tok,
                &jobs,
                &out_r4,
                &out_raw,
                1e-4,
                1e-4,
            )?;
            for i in 0..out_raw.len() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((il << 6) | m_tok) as u64,
                    out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
                    "IQ3_S/MXFP4 MoE R4 bg_sync matches fg bit-exact",
                    || format!("L{il} M={m_tok} i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
                )?;
            }

            if m_tok == 1 {
                let mut x_q8 = vec![BlockQ8K::default(); nb_x];
                quantize_row_q8_k(&cur, &mut x_q8);
                let mut mid_f32 = vec![0.0f32; ff];
                for r in 0..ff {
                    let g_w = dequant_moe_row_f64(g_ty, &layer_data[il].0[r * g_rb..(r + 1) * g_rb], nb_x);
                    let u_w = dequant_moe_row_f64(u_ty, &layer_data[il].1[r * u_rb..(r + 1) * u_rb], nb_x);
                    let g = dot_f64_with_q8k(&g_w, &x_q8);
                    let u = dot_f64_with_q8k(&u_w, &x_q8).clamp(-7.0, 7.0);
                    let silu_g = (g / (1.0 + (-g).exp())).min(7.0);
                    mid_f32[r] = (silu_g * u) as f32;
                }
                let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
                quantize_row_q8_k(&mid_f32, &mut mid_q8);
                for r in 0..d {
                    let dn_w = dequant_moe_row_f64(dn_ty, &layer_data[il].2[r * dn_rb..(r + 1) * dn_rb], nb_ff);
                    let exp_v = 0.30 * dot_f64_with_q8k(&dn_w, &mid_q8);
                    let mut tie_slack = 0.0f64;
                    for k in 0..ff {
                        let bd = mid_q8[k / QK_K].d as f64;
                        if bd != 0.0 {
                            let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                            if (frac - 0.5).abs() < 1e-2 {
                                tie_slack += 0.30 * bd.abs() * dn_w[k].abs();
                            }
                        }
                    }
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((il << 10) | r) as u64,
                        &format!("L{il} ({g_ty:?}/{u_ty:?}/{dn_ty:?}) M=1 R4 vs f64 oracle"),
                        out_r4[r] as f64,
                        exp_v,
                        5e-3 + tie_slack,
                        5e-3,
                    )?;
                }
            }
            checks += 1;
        }
    }

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}
