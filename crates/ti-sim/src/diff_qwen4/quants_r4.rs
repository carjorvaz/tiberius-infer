use ti_format::gguf::GgmlType;
use ti_qwen4::cpu_iq::{fmadd_scaled_f32, matmul_q8_1_r4_m1_slice, matmul_q8_1_r4_packed_ptr, matmul_q8_1_raw_m1_slice, matmul_q8_1_raw_packed_ptr, matmul_q8k_r4_m1_slice, matmul_q8k_r4_packed_ptr, matmul_q8k_raw_m1_slice, matmul_q8k_raw_packed_ptr, scale_copy_f32, Qwen4CpuPool};
use ti_qwen4::moe::{expert_quant_support, uses_q8_1_activation, OwnedCpuMoe};
use super::oracle::silu_f64;
use ti_qwen4::quants::{dequantize_row_f32_any, dequantize_row_f64, dot_row_f64, dot_row_q8_1_scalar, dot_row_q8_k_scalar, f32_to_bf16, f32_to_f16, quantize_row_q8_1, quantize_row_q8_1_scalar, quantize_row_q8_k, quantize_row_q8_k_scalar, BlockQ8K, BlockQ8_1, QK2_0, QK4_NL, QK8_1, QK_K};
use ti_qwen4::repack_r4::{matmul_iq1_m_r4_scalar, matmul_iq2_s_r4_scalar, matmul_iq2_xs_r4_scalar, matmul_iq2_xxs_r4_scalar, matmul_iq3_s_r4_scalar, matmul_iq3_xxs_r4_scalar, matmul_iq4_nl_r4_scalar, matmul_iq4_xs_r4_scalar, matmul_q2_0_r4_scalar, r4_block_bytes, r4_matrix_bytes, r4_supported, repack_matrix_to_r4, unrepack_matrix_from_r4, BlockIq1MR4, BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4, BlockIq3SR4, BlockIq3XxsR4, BlockIq4NlR4, BlockIq4XsR4, BlockQ20R4};
use crate::harness::{
    check_close_f64, check_invariant, par_join, phys_cores, sim_threads, try_par_map_indexed,
    with_pinned_pool, SimFailure, SimRng,
};
use crate::oracle_quants::independent_dequant_f64;
use super::SUITE;

pub(super) fn rand_f16_scale(rng: &mut SimRng) -> u16 {
    let mag = 0.05f32 + rng.next_f32() * 0.65f32;
    let s = if rng.chance(1, 2) { mag } else { -mag };
    f32_to_f16(s)
}

pub(super) fn make_quant_matrix(rng: &mut SimRng, ty: GgmlType, n_rows: usize, k_cols: usize) -> Vec<u8> {
    let rb = ty.nbytes(k_cols).expect("valid quant row size");
    let mut buf = vec![0u8; n_rows * rb];
    rng.fill_bytes(&mut buf);
    for r in 0..n_rows {
        let row = &mut buf[r * rb..(r + 1) * rb];
        match ty {
            GgmlType::F32 => {
                for c in 0..k_cols {
                    let v = rng.signed_f32(1.5);
                    row[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            GgmlType::F16 => {
                for c in 0..k_cols {
                    let h = f32_to_f16(rng.signed_f32(1.5));
                    row[c * 2..(c + 1) * 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            GgmlType::BF16 => {
                for c in 0..k_cols {
                    let h = f32_to_bf16(rng.signed_f32(1.5));
                    row[c * 2..(c + 1) * 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            GgmlType::Q8_0 => {
                for blk in row.chunks_exact_mut(34) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::Q2_0 | GgmlType::IQ4_NL => {
                for blk in row.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::Q4_K => {
                for blk in row.chunks_exact_mut(144) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                    blk[2..4].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::Q5_K => {
                for blk in row.chunks_exact_mut(176) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                    blk[2..4].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::Q6_K => {
                for blk in row.chunks_exact_mut(210) {
                    blk[208..210].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ4_XS => {
                for blk in row.chunks_exact_mut(136) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ3_S => {
                for blk in row.chunks_exact_mut(110) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ3_XXS => {
                for blk in row.chunks_exact_mut(98) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_S => {
                for blk in row.chunks_exact_mut(82) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_XS => {
                for blk in row.chunks_exact_mut(74) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_XXS => {
                for blk in row.chunks_exact_mut(66) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ1_M => {
                for blk in row.chunks_exact_mut(56) {
                    let h = rand_f16_scale(rng);
                    let mut sc = [
                        u16::from_le_bytes([blk[48], blk[49]]) & 0x0fff,
                        u16::from_le_bytes([blk[50], blk[51]]) & 0x0fff,
                        u16::from_le_bytes([blk[52], blk[53]]) & 0x0fff,
                        u16::from_le_bytes([blk[54], blk[55]]) & 0x0fff,
                    ];
                    sc[0] |= (h & 0x000f) << 12;
                    sc[1] |= (h & 0x00f0) << 8;
                    sc[2] |= (h & 0x0f00) << 4;
                    sc[3] |= h & 0xf000;
                    for k in 0..4 {
                        blk[48 + k * 2..50 + k * 2].copy_from_slice(&sc[k].to_le_bytes());
                    }
                }
            }
            other => panic!("unexpected quant type {other:?}"),
        }
    }
    buf
}

pub(super) fn dot_f64_q8k(w: &[f64], y: &[BlockQ8K]) -> (f64, f64) {
    let mut acc = 0.0f64;
    let mut l1 = 0.0f64;
    for (bi, yb) in y.iter().enumerate() {
        let base = bi * QK_K;
        let mut s = 0.0f64;
        let mut s_abs = 0.0f64;
        for j in 0..QK_K {
            let p = w[base + j] * (yb.qs[j] as f64);
            s += p;
            s_abs += p.abs();
        }
        acc += s * (yb.d as f64);
        l1 += s_abs * (yb.d as f64).abs();
    }
    (acc, l1)
}

pub(super) fn dot_f64_q8_1(w: &[f64], y: &[BlockQ8_1]) -> (f64, f64) {
    let mut acc = 0.0f64;
    let mut l1 = 0.0f64;
    for (bi, yb) in y.iter().enumerate() {
        let base = bi * QK8_1;
        let mut s = 0.0f64;
        let mut s_abs = 0.0f64;
        for j in 0..QK8_1 {
            let p = w[base + j] * (yb.qs[j] as f64);
            s += p;
            s_abs += p.abs();
        }
        acc += s * (yb.d as f64);
        l1 += s_abs * (yb.d as f64).abs();
    }
    (acc, l1)
}

pub(super) fn run_all_16_quants_and_q8_act_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "all_16_quants_f64_and_q8_act";
    let mut rng = SimRng::new(seed ^ 0x4100_0001);
    let mut checks = 0u64;

    let mut q2_edge = [0u8; 18];
    q2_edge[0..2].copy_from_slice(&f32_to_f16(0.5f32).to_le_bytes());
    for i in 0..16 {
        q2_edge[2 + i] = [0x00u8, 0x55, 0xaa, 0xff][i % 4];
    }
    let mut q2_f32 = [0.0f32; QK2_0];
    let mut q2_f64 = [0.0f64; QK2_0];
    dequantize_row_f32_any(GgmlType::Q2_0, &q2_edge, &mut q2_f32);
    dequantize_row_f64(GgmlType::Q2_0, &q2_edge, &mut q2_f64);
    let exp_vals = [-0.5f64, 0.0, 0.5, 1.0];
    for b in 0..16 {
        let expected = exp_vals[b % 4];
        for k in 0..4 {
            let idx = b * 4 + k;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                idx as u64,
                "Q2_0 [T42] exact {-1,0,+1,+2}*d f32",
                q2_f32[idx] as f64,
                expected,
                1e-6,
                1e-6,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                idx as u64,
                "Q2_0 [T42] exact {-1,0,+1,+2}*d f64",
                q2_f64[idx],
                expected,
                1e-12,
                1e-12,
            )?;
        }
    }
    checks += 1;

    let all_16 = [
        GgmlType::Q2_0,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::BF16,
        GgmlType::F16,
        GgmlType::F32,
    ];
    let k_cols = 256usize;
    let mut x_f32 = vec![0.0f32; k_cols];
    let mut x_f64 = vec![0.0f64; k_cols];
    for i in 0..k_cols {
        let v = rng.signed_f32(1.25);
        x_f32[i] = v;
        x_f64[i] = v as f64;
    }

    let mut q8k_avx = vec![BlockQ8K::default(); k_cols / QK_K];
    let mut q8k_sca = vec![BlockQ8K::default(); k_cols / QK_K];
    quantize_row_q8_k(&x_f32, &mut q8k_avx);
    quantize_row_q8_k_scalar(&x_f32, &mut q8k_sca);
    for (bi, (a, s)) in q8k_avx.iter().zip(q8k_sca.iter()).enumerate() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            bi as u64,
            "quantize_row_q8_k d avx512 vs scalar",
            a.d as f64,
            s.d as f64,
            1e-6,
            1e-5,
        )?;
        for j in 0..QK_K {
            let diff = (a.qs[j] as i32 - s.qs[j] as i32).abs();
            check_invariant(
                SUITE,
                scenario,
                seed,
                (bi * QK_K + j) as u64,
                diff <= 1,
                "quantize_row_q8_k qs avx512 matches scalar within 1 tie LSB",
                || format!("bi={bi} j={j} avx={} sca={}", a.qs[j], s.qs[j]),
            )?;
        }
        for sb in 0..(QK_K / 16) {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += a.qs[sb * 16 + ii] as i32;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                (bi * 16 + sb) as u64,
                a.bsums[sb] as i32 == sum,
                "quantize_row_q8_k bsums exact sum of qs",
                || format!("bsums={} sum={sum}", a.bsums[sb]),
            )?;
        }
    }
    checks += 1;

    let mut q8_1_avx = vec![BlockQ8_1::default(); k_cols / QK8_1];
    let mut q8_1_sca = vec![BlockQ8_1::default(); k_cols / QK8_1];
    quantize_row_q8_1(&x_f32, &mut q8_1_avx);
    quantize_row_q8_1_scalar(&x_f32, &mut q8_1_sca);
    for (bi, (a, s)) in q8_1_avx.iter().zip(q8_1_sca.iter()).enumerate() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            bi as u64,
            "quantize_row_q8_1 d avx512 vs scalar",
            a.d as f64,
            s.d as f64,
            1e-6,
            1e-5,
        )?;
        let mut sum_q = 0i32;
        for j in 0..QK8_1 {
            let diff = (a.qs[j] as i32 - s.qs[j] as i32).abs();
            check_invariant(
                SUITE,
                scenario,
                seed,
                (bi * QK8_1 + j) as u64,
                diff <= 1,
                "quantize_row_q8_1 qs avx512 matches scalar within 1 tie LSB",
                || format!("bi={bi} j={j} avx={} sca={}", a.qs[j], s.qs[j]),
            )?;
            sum_q += a.qs[j] as i32;
        }
        check_close_f64(
            SUITE,
            scenario,
            seed,
            bi as u64,
            "quantize_row_q8_1 hx == d * sum(qs)",
            a.hx as f64,
            (a.d as f64) * (sum_q as f64),
            1e-5,
            1e-5,
        )?;
    }
    checks += 1;

    let mut row_f32 = vec![0.0f32; k_cols];
    let mut row_f64 = vec![0.0f64; k_cols];
    for (ti, &ty) in all_16.iter().enumerate() {
        let sup = expert_quant_support(ty);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            sup.cpu_raw && sup.gpu_raw && (sup.stage1_q8k ^ sup.stage2_q8_1),
            "every supported Qwen4 quant partitions cleanly into stage1_q8k or stage2_q8_1",
            || format!("ty={ty:?} sup={sup:?}"),
        )?;

        let raw = make_quant_matrix(&mut rng, ty, 1, k_cols);
        let oracle = independent_dequant_f64(ty, &raw, k_cols);
        dequantize_row_f32_any(ty, &raw, &mut row_f32);
        dequantize_row_f64(ty, &raw, &mut row_f64);
        for c in 0..k_cols {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((ti << 10) | c) as u64,
                &format!("{ty:?} dequant_f32 vs independent f64 oracle"),
                row_f32[c] as f64,
                oracle[c],
                1e-5,
                1e-5,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((ti << 10) | c) as u64,
                &format!("{ty:?} dequant_f64 vs independent f64 oracle"),
                row_f64[c],
                oracle[c],
                1e-6,
                1e-6,
            )?;
        }

        let got_dot_f64 = dot_row_f64(ty, &raw, &x_f64);
        let exp_dot_f64: f64 = oracle.iter().zip(x_f64.iter()).map(|(&a, &b)| a * b).sum();
        check_close_f64(
            SUITE,
            scenario,
            seed,
            ti as u64,
            &format!("{ty:?} dot_row_f64 vs oracle"),
            got_dot_f64,
            exp_dot_f64,
            1e-5,
            1e-5,
        )?;

        if uses_q8_1_activation(ty) {
            let got_q8 = dot_row_q8_1_scalar(ty, &raw, &q8_1_avx) as f64;
            let (exp_q8, l1) = dot_f64_q8_1(&oracle, &q8_1_avx);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ti as u64,
                &format!("{ty:?} dot_row_q8_1_scalar vs f64-on-q8_1"),
                got_q8,
                exp_q8,
                1e-4 + 2e-6 * l1,
                1e-4,
            )?;
        } else {
            let got_q8 = dot_row_q8_k_scalar(ty, &raw, &q8k_avx) as f64;
            let (exp_q8, l1) = dot_f64_q8k(&oracle, &q8k_avx);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ti as u64,
                &format!("{ty:?} dot_row_q8_k_scalar vs f64-on-q8k"),
                got_q8,
                exp_q8,
                1e-4 + 2e-6 * l1,
                1e-4,
            )?;
        }
        checks += 1;
    }

    for &len in &[1usize, 15, 16, 31, 32, 64, 128] {
        let src: Vec<f32> = (0..len).map(|_| rng.signed_f32(2.0)).collect();
        let init: Vec<f32> = (0..len).map(|_| rng.signed_f32(2.0)).collect();
        let sc = rng.signed_f32(1.5);
        let mut dst_copy = vec![0.0f32; len];
        scale_copy_f32(&mut dst_copy, &src, sc);
        let mut dst_fma = init.clone();
        fmadd_scaled_f32(&mut dst_fma, &src, sc);
        for i in 0..len {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((len << 8) | i) as u64,
                "scale_copy_f32 vs f64",
                dst_copy[i] as f64,
                (src[i] as f64) * (sc as f64),
                1e-6,
                1e-6,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((len << 8) | i) as u64,
                "fmadd_scaled_f32 vs f64",
                dst_fma[i] as f64,
                (src[i] as f64) * (sc as f64) + (init[i] as f64),
                1e-5,
                1e-5,
            )?;
        }
        checks += 1;
    }

    Ok(checks)
}

pub(super) fn run_r4_vs_raw_and_avx512_vs_scalar_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "r4_vs_raw_avx512_vs_scalar_m1248";
    let mut rng = SimRng::new(seed ^ 0x4100_0002);
    let mut checks = 0u64;

    let expected_sizes = [
        (GgmlType::IQ1_M, 224usize),
        (GgmlType::IQ2_XXS, 264),
        (GgmlType::IQ2_XS, 296),
        (GgmlType::IQ2_S, 328),
        (GgmlType::IQ3_XXS, 408),
        (GgmlType::IQ3_S, 440),
        (GgmlType::IQ4_XS, 552),
        (GgmlType::IQ4_NL, 144),
        (GgmlType::Q2_0, 72),
    ];
    for (idx, &(ty, exp_sz)) in expected_sizes.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            idx as u64,
            r4_supported(ty) && r4_block_bytes(ty) == Some(exp_sz),
            "R4 block layout size matches exact packed ABI",
            || format!("ty={ty:?} got={:?} exp={exp_sz}", r4_block_bytes(ty)),
        )?;
    }
    for &ty in &[
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::F32,
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            !r4_supported(ty) && r4_block_bytes(ty).is_none(),
            "non-R4 quant returns r4_supported == false",
            || format!("ty={ty:?}"),
        )?;
    }
    checks += 1;

    let n_rows = 16usize;
    let k_512 = 512usize;
    let nb_512 = k_512 / QK_K;
    let q8k_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
    ];
    for (ti, &ty) in q8k_types.iter().enumerate() {
        let raw = make_quant_matrix(&mut rng, ty, n_rows, k_512);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_512).expect("valid r4 bytes");
        let mut r4 = vec![0u8; r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_512, &mut r4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            (r4.as_ptr() as usize) % 2 == 0,
            "R4 buffer alignment >= 2 bytes",
            || format!("ptr={:?}", r4.as_ptr()),
        )?;

        let rb = ty.nbytes(k_512).unwrap();
        let oracle_rows: Vec<Vec<f64>> = (0..n_rows)
            .map(|r| independent_dequant_f64(ty, &raw[r * rb..(r + 1) * rb], k_512))
            .collect();

        for &m in &[1usize, 2, 3, 4, 6, 8] {
            let mut y_packed = vec![BlockQ8K::default(); m * nb_512];
            for t in 0..m {
                let x: Vec<f32> = (0..k_512).map(|_| rng.signed_f32(1.0)).collect();
                quantize_row_q8_k(&x, &mut y_packed[t * nb_512..(t + 1) * nb_512]);
            }

            let mut out_r4_vnni = vec![0.0f32; m * n_rows];
            let mut out_r4_sca = vec![0.0f32; m * n_rows];
            let mut out_raw = vec![0.0f32; m * n_rows];

            matmul_q8k_r4_packed_ptr(
                ty,
                r4.as_ptr(),
                k_512,
                0,
                n_rows,
                y_packed.as_ptr(),
                m,
                out_r4_vnni.as_mut_ptr(),
                n_rows,
            );
            matmul_q8k_raw_packed_ptr(
                ty,
                &raw,
                k_512,
                0,
                n_rows,
                y_packed.as_ptr(),
                m,
                out_raw.as_mut_ptr(),
                n_rows,
            );
            match ty {
                GgmlType::IQ1_M => matmul_iq1_m_r4_scalar(
                    r4.as_ptr() as *const BlockIq1MR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ2_XXS => matmul_iq2_xxs_r4_scalar(
                    r4.as_ptr() as *const BlockIq2XxsR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ2_XS => matmul_iq2_xs_r4_scalar(
                    r4.as_ptr() as *const BlockIq2XsR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ2_S => matmul_iq2_s_r4_scalar(
                    r4.as_ptr() as *const BlockIq2SR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ3_XXS => matmul_iq3_xxs_r4_scalar(
                    r4.as_ptr() as *const BlockIq3XxsR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ3_S => matmul_iq3_s_r4_scalar(
                    r4.as_ptr() as *const BlockIq3SR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ4_XS => matmul_iq4_xs_r4_scalar(
                    r4.as_ptr() as *const BlockIq4XsR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                _ => unreachable!(),
            }

            if m == 1 {
                let mut out_m1_r4 = vec![0.0f32; n_rows];
                let mut out_m1_raw = vec![0.0f32; n_rows];
                matmul_q8k_r4_m1_slice(ty, r4.as_ptr(), k_512, 0, n_rows, &y_packed[..nb_512], &mut out_m1_r4);
                matmul_q8k_raw_m1_slice(ty, &raw, k_512, 0, n_rows, &y_packed[..nb_512], &mut out_m1_raw);
                for r in 0..n_rows {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 8) | r) as u64,
                        out_m1_r4[r].to_bits() == out_r4_vnni[r].to_bits()
                            && out_m1_raw[r].to_bits() == out_raw[r].to_bits(),
                        "M=1 slice API matches packed_ptr bit-exact",
                        || format!("{ty:?} r={r} m1_r4={} p_r4={}", out_m1_r4[r], out_r4_vnni[r]),
                    )?;
                }
            }

            for t in 0..m {
                let yb = &y_packed[t * nb_512..(t + 1) * nb_512];
                for r in 0..n_rows {
                    let idx = t * n_rows + r;
                    let (exp, l1) = dot_f64_q8k(&oracle_rows[r], yb);
                    let tol = 1e-4 + 2e-6 * l1;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=512 M={m} R4-AVX512 vs R4-scalar"),
                        out_r4_vnni[idx] as f64,
                        out_r4_sca[idx] as f64,
                        tol,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=512 M={m} R4-AVX512 vs raw"),
                        out_r4_vnni[idx] as f64,
                        out_raw[idx] as f64,
                        tol,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=512 M={m} R4-AVX512 vs f64 oracle"),
                        out_r4_vnni[idx] as f64,
                        exp,
                        tol,
                        1e-4,
                    )?;
                }
            }
            checks += 1;
        }
    }

    let q8_1_types = [GgmlType::IQ4_NL, GgmlType::Q2_0];
    for &k_cols in &[640usize, 512usize] {
        let nb_q8 = k_cols / QK8_1;
        for (ti, &ty) in q8_1_types.iter().enumerate() {
            let raw = make_quant_matrix(&mut rng, ty, n_rows, k_cols);
            let r4_bytes = r4_matrix_bytes(ty, n_rows, k_cols).expect("valid q8_1 r4 bytes");
            let mut r4 = vec![0u8; r4_bytes];
            repack_matrix_to_r4(ty, &raw, n_rows, k_cols, &mut r4);
            let rb = ty.nbytes(k_cols).unwrap();
            let oracle_rows: Vec<Vec<f64>> = (0..n_rows)
                .map(|r| independent_dequant_f64(ty, &raw[r * rb..(r + 1) * rb], k_cols))
                .collect();

            for &m in &[1usize, 2, 3, 4, 5, 8] {
                let mut y_packed = vec![BlockQ8_1::default(); m * nb_q8];
                for t in 0..m {
                    let x: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.0)).collect();
                    quantize_row_q8_1(&x, &mut y_packed[t * nb_q8..(t + 1) * nb_q8]);
                }

                let mut out_r4_vnni = vec![0.0f32; m * n_rows];
                let mut out_r4_sca = vec![0.0f32; m * n_rows];
                let mut out_raw = vec![0.0f32; m * n_rows];

                matmul_q8_1_r4_packed_ptr(
                    ty,
                    r4.as_ptr(),
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_vnni.as_mut_ptr(),
                    n_rows,
                );
                matmul_q8_1_raw_packed_ptr(
                    ty,
                    &raw,
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_raw.as_mut_ptr(),
                    n_rows,
                );
                match ty {
                    GgmlType::IQ4_NL => matmul_iq4_nl_r4_scalar(
                        r4.as_ptr() as *const BlockIq4NlR4,
                        k_cols / (QK4_NL * 2),
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_r4_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::Q2_0 => matmul_q2_0_r4_scalar(
                        r4.as_ptr() as *const BlockQ20R4,
                        k_cols / QK2_0,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_r4_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    _ => unreachable!(),
                }

                if m == 1 {
                    let mut out_m1_r4 = vec![0.0f32; n_rows];
                    let mut out_m1_raw = vec![0.0f32; n_rows];
                    matmul_q8_1_r4_m1_slice(ty, r4.as_ptr(), k_cols, 0, n_rows, &y_packed[..nb_q8], &mut out_m1_r4);
                    matmul_q8_1_raw_m1_slice(ty, &raw, k_cols, 0, n_rows, &y_packed[..nb_q8], &mut out_m1_raw);
                    for r in 0..n_rows {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 8) | r) as u64,
                            out_m1_r4[r].to_bits() == out_r4_vnni[r].to_bits()
                                && out_m1_raw[r].to_bits() == out_raw[r].to_bits(),
                            "Q8_1 M=1 slice matches packed_ptr bit-exact",
                            || format!("{ty:?} k={k_cols} r={r}"),
                        )?;
                    }
                }

                for t in 0..m {
                    let yb = &y_packed[t * nb_q8..(t + 1) * nb_q8];
                    for r in 0..n_rows {
                        let idx = t * n_rows + r;
                        let (exp, l1) = dot_f64_q8_1(&oracle_rows[r], yb);
                        let tol = 1e-4 + 2e-6 * l1;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((k_cols << 10) | (ti << 8) | idx) as u64,
                            &format!("{ty:?} ff={k_cols} M={m} R4-AVX512 vs R4-scalar"),
                            out_r4_vnni[idx] as f64,
                            out_r4_sca[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((k_cols << 10) | (ti << 8) | idx) as u64,
                            &format!("{ty:?} ff={k_cols} M={m} R4-AVX512 vs raw"),
                            out_r4_vnni[idx] as f64,
                            out_raw[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((k_cols << 10) | (ti << 8) | idx) as u64,
                            &format!("{ty:?} ff={k_cols} M={m} R4-AVX512 vs f64 oracle"),
                            out_r4_vnni[idx] as f64,
                            exp,
                            tol,
                            1e-4,
                        )?;
                    }
                }
                checks += 1;
            }
        }
    }

    Ok(checks)
}

struct MixedQuantCfgPrep {
    ci: usize,
    d: usize,
    ff: usize,
    g_ty: GgmlType,
    u_ty: GgmlType,
    d_ty: GgmlType,
    g_buf: Vec<u8>,
    u_buf: Vec<u8>,
    d_buf: Vec<u8>,
    moe_raw: OwnedCpuMoe,
    moe_r4: OwnedCpuMoe,
    batches: Vec<(usize, Vec<f32>, Vec<(usize, usize, f32)>)>,
}

struct MixedQuantSeedPrep {
    seed: u64,
    cfgs: Vec<MixedQuantCfgPrep>,
}

struct MixedQuantCfgVerify {
    ci: usize,
    d: usize,
    ff: usize,
    g_ty: GgmlType,
    u_ty: GgmlType,
    d_ty: GgmlType,
    g_buf: Vec<u8>,
    u_buf: Vec<u8>,
    d_buf: Vec<u8>,
    batches: Vec<(usize, Vec<f32>, Vec<(usize, usize, f32)>)>,
    batch_outs: Vec<(Vec<f32>, Vec<f32>, Option<Vec<f32>>)>,
}

struct MixedQuantSeedVerify {
    seed: u64,
    cfgs: Vec<MixedQuantCfgVerify>,
}

fn prepare_cpu_moe_mixed_quant_seed(seed: u64) -> Result<MixedQuantSeedPrep, SimFailure> {
    let scenario = "cpu_moe_mixed_same_gu_false_and_ff640_ff512";
    let mut rng = SimRng::new(seed ^ 0x4100_0003);

    let configs = [
        (512usize, 640usize, 4usize, 2usize, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0, false),
        (512, 640, 4, 2, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL, false),
        (512, 512, 4, 2, GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S, true),
        (256, 512, 2, 2, GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0, false),
    ];

    let mut cfgs = Vec::with_capacity(configs.len());
    for (ci, &(d, ff, n_exp, top_k, g_ty, u_ty, d_ty, exp_same_gu)) in configs.iter().enumerate() {
        let g_buf = make_quant_matrix(&mut rng, g_ty, n_exp * ff, d);
        let u_buf = make_quant_matrix(&mut rng, u_ty, n_exp * ff, d);
        let d_buf = make_quant_matrix(&mut rng, d_ty, n_exp * d, ff);

        let moe_raw = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            top_k,
            g_ty,
            g_buf.clone(),
            u_ty,
            u_buf.clone(),
            d_ty,
            d_buf.clone(),
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ci as u64, "new_synthetic_layer raw", e))?;
        let moe_r4 = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            top_k,
            g_ty,
            g_buf.clone(),
            u_ty,
            u_buf.clone(),
            d_ty,
            d_buf.clone(),
            true,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ci as u64, "new_synthetic_layer r4", e))?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            ci as u64,
            moe_r4.dispatch.layers[0].same_gu == exp_same_gu,
            "LayerMoERef::same_gu matches gate_ty == up_ty",
            || format!("ci={ci} got={} exp={exp_same_gu}", moe_r4.dispatch.layers[0].same_gu),
        )?;

        let mut batches = Vec::with_capacity(6);
        for &m in &[1usize, 2, 3, 4, 6, 8] {
            let x: Vec<f32> = (0..m * d).map(|_| rng.signed_f32(0.5)).collect();
            let mut jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(m * top_k);
            for t in 0..m {
                let e0 = (t + ci) % n_exp;
                let e1 = (e0 + 1) % n_exp;
                jobs.push((t, e0, 0.625f32));
                jobs.push((t, e1, 0.375f32));
            }
            batches.push((m, x, jobs));
        }
        cfgs.push(MixedQuantCfgPrep {
            ci,
            d,
            ff,
            g_ty,
            u_ty,
            d_ty,
            g_buf,
            u_buf,
            d_buf,
            moe_raw,
            moe_r4,
            batches,
        });
    }

    Ok(MixedQuantSeedPrep { seed, cfgs })
}

fn eval_cpu_moe_mixed_quant_pool(
    preps: Vec<MixedQuantSeedPrep>,
    pool: &Qwen4CpuPool,
) -> Vec<MixedQuantSeedVerify> {
    let mut verified = Vec::with_capacity(preps.len());
    for sp in preps {
        let mut cfgs = Vec::with_capacity(sp.cfgs.len());
        for mut cp in sp.cfgs {
            cp.moe_r4.dispatch.finish_bg(pool);
            let mut batch_outs = Vec::with_capacity(cp.batches.len());
            for &(m, ref x, ref jobs) in &cp.batches {
                let mut out_raw = vec![0.0f32; m * cp.d];
                let mut out_r4 = vec![0.0f32; m * cp.d];
                cp.moe_raw
                    .dispatch
                    .eval_layer_batch(pool, 0, x, m, jobs, &mut out_raw);
                cp.moe_r4
                    .dispatch
                    .eval_layer_batch(pool, 0, x, m, jobs, &mut out_r4);
                let out_dec = if m == 1 {
                    let dec_jobs: Vec<(usize, f32)> = jobs.iter().map(|&(_, e, w)| (e, w)).collect();
                    let mut od = vec![0.0f32; cp.d];
                    cp.moe_r4.dispatch.eval_layer_decode(pool, 0, x, &dec_jobs, &mut od);
                    Some(od)
                } else {
                    None
                };
                batch_outs.push((out_raw, out_r4, out_dec));
            }
            drop(cp.moe_raw);
            drop(cp.moe_r4);
            cfgs.push(MixedQuantCfgVerify {
                ci: cp.ci,
                d: cp.d,
                ff: cp.ff,
                g_ty: cp.g_ty,
                u_ty: cp.u_ty,
                d_ty: cp.d_ty,
                g_buf: cp.g_buf,
                u_buf: cp.u_buf,
                d_buf: cp.d_buf,
                batches: cp.batches,
                batch_outs,
            });
        }
        verified.push(MixedQuantSeedVerify { seed: sp.seed, cfgs });
    }
    verified
}

fn verify_cpu_moe_mixed_quant_seed(sp: &MixedQuantSeedVerify) -> Result<u64, SimFailure> {
    let scenario = "cpu_moe_mixed_same_gu_false_and_ff640_ff512";
    let seed = sp.seed;
    let mut checks = 0u64;

    for cp in &sp.cfgs {
        let ci = cp.ci;
        let d = cp.d;
        let ff = cp.ff;
        let g_ty = cp.g_ty;
        let u_ty = cp.u_ty;
        let d_ty = cp.d_ty;
        let g_rb = g_ty.nbytes(d).unwrap();
        let u_rb = u_ty.nbytes(d).unwrap();
        let d_rb = d_ty.nbytes(ff).unwrap();
        let g_mat = ff * g_rb;
        let u_mat = ff * u_rb;
        let d_mat = d * d_rb;
        let down_q8_1 = uses_q8_1_activation(d_ty);

        for (&(m, ref x, ref jobs), &(ref out_raw, ref out_r4, ref out_dec_opt)) in
            cp.batches.iter().zip(cp.batch_outs.iter())
        {
            let mut tok_ties: Vec<Option<Vec<(usize, Vec<(usize, f64)>)>>> = vec![None; m];
            for t in 0..m {
                for r in 0..d {
                    let i = t * d + r;
                    let got = out_r4[i] as f64;
                    let exp = out_raw[i] as f64;
                    if got.is_finite() && exp.is_finite() && (got - exp).abs() <= 5e-3 + 2e-3 * exp.abs() {
                        continue;
                    }
                    if tok_ties[t].is_none() {
                        let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
                        quantize_row_q8_k(&x[t * d..(t + 1) * d], &mut x_q8);
                        let mut per_exp = Vec::new();
                        let mut mid_f32 = vec![0.0f32; ff];
                        for &(jt, eid, wt) in jobs {
                            if jt != t {
                                continue;
                            }
                            let g_exp = &cp.g_buf[eid * g_mat..(eid + 1) * g_mat];
                            let u_exp = &cp.u_buf[eid * u_mat..(eid + 1) * u_mat];
                            for k in 0..ff {
                                let gv = dot_row_q8_k_scalar(g_ty, &g_exp[k * g_rb..(k + 1) * g_rb], &x_q8);
                                let uv = dot_row_q8_k_scalar(u_ty, &u_exp[k * u_rb..(k + 1) * u_rb], &x_q8);
                                mid_f32[k] = (gv / (1.0f32 + (-gv).exp())) * uv;
                            }
                            let mut ties = Vec::new();
                            if down_q8_1 {
                                let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                                quantize_row_q8_1(&mid_f32, &mut mid_q8);
                                for k in 0..ff {
                                    let bd = mid_q8[k / QK8_1].d as f64;
                                    if bd > 0.0 {
                                        let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                        if (frac - 0.5).abs() < 2e-2 {
                                            ties.push((k, (wt as f64).abs() * bd));
                                        }
                                    }
                                }
                            } else {
                                let mut mid_q8 = vec![BlockQ8K::default(); ff / QK_K];
                                quantize_row_q8_k(&mid_f32, &mut mid_q8);
                                for k in 0..ff {
                                    let bd = mid_q8[k / QK_K].d as f64;
                                    if bd != 0.0 {
                                        let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                        if (frac - 0.5).abs() < 2e-2 {
                                            ties.push((k, (wt as f64).abs() * bd.abs()));
                                        }
                                    }
                                }
                            }
                            if !ties.is_empty() {
                                per_exp.push((eid, ties));
                            }
                        }
                        tok_ties[t] = Some(per_exp);
                    }
                    let mut tie_slack = 0.0f64;
                    if let Some(ref per_exp) = tok_ties[t] {
                        for (eid, ties) in per_exp {
                            let d_exp = &cp.d_buf[*eid * d_mat..(*eid + 1) * d_mat];
                            let dw = independent_dequant_f64(d_ty, &d_exp[r * d_rb..(r + 1) * d_rb], ff);
                            for &(k, scale_wt) in ties {
                                tie_slack += scale_wt * dw[k].abs();
                            }
                        }
                    }
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 14) | (m << 10) | i) as u64,
                        &format!("MoE cfg{ci} ({g_ty:?}/{u_ty:?}/{d_ty:?}) M={m} R4 vs raw"),
                        got,
                        exp,
                        5e-3 + tie_slack,
                        2e-3,
                    )?;
                }
            }

            if let Some(ref out_dec) = out_dec_opt {
                for i in 0..d {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 10) | i) as u64,
                        &format!("MoE cfg{ci} eval_layer_decode vs eval_layer_batch(M=1)"),
                        out_dec[i] as f64,
                        out_r4[i] as f64,
                        1e-4,
                        1e-4,
                    )?;
                }

                let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
                quantize_row_q8_k(x, &mut x_q8);
                let mut oracle_out = vec![0.0f64; d];
                let mut tie_slack = vec![0.0f64; d];

                for &(_, eid, wt) in jobs {
                    let g_exp = &cp.g_buf[eid * g_mat..(eid + 1) * g_mat];
                    let u_exp = &cp.u_buf[eid * u_mat..(eid + 1) * u_mat];
                    let d_exp = &cp.d_buf[eid * d_mat..(eid + 1) * d_mat];
                    let mut mid_f32 = vec![0.0f32; ff];
                    for r in 0..ff {
                        let gw = independent_dequant_f64(g_ty, &g_exp[r * g_rb..(r + 1) * g_rb], d);
                        let uw = independent_dequant_f64(u_ty, &u_exp[r * u_rb..(r + 1) * u_rb], d);
                        let (gv, _) = dot_f64_q8k(&gw, &x_q8);
                        let (uv, _) = dot_f64_q8k(&uw, &x_q8);
                        mid_f32[r] = (silu_f64(gv) * uv) as f32;
                    }
                    if down_q8_1 {
                        let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                        quantize_row_q8_1(&mid_f32, &mut mid_q8);
                        let mut tie_ks = Vec::new();
                        for k in 0..ff {
                            let bd = mid_q8[k / QK8_1].d as f64;
                            if bd > 0.0 {
                                let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                if (frac - 0.5).abs() < 2e-2 {
                                    tie_ks.push((k, (wt as f64) * bd));
                                }
                            }
                        }
                        for r in 0..d {
                            let dw = independent_dequant_f64(d_ty, &d_exp[r * d_rb..(r + 1) * d_rb], ff);
                            let (dv, dl1) = dot_f64_q8_1(&dw, &mid_q8);
                            oracle_out[r] += (wt as f64) * dv;
                            tie_slack[r] += (wt as f64) * 2e-6 * dl1;
                            for &(k, scale_wt) in &tie_ks {
                                tie_slack[r] += scale_wt * dw[k].abs();
                            }
                        }
                    } else {
                        let mut mid_q8 = vec![BlockQ8K::default(); ff / QK_K];
                        quantize_row_q8_k(&mid_f32, &mut mid_q8);
                        let mut tie_ks = Vec::new();
                        for k in 0..ff {
                            let bd = mid_q8[k / QK_K].d as f64;
                            if bd != 0.0 {
                                let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                if (frac - 0.5).abs() < 2e-2 {
                                    tie_ks.push((k, (wt as f64) * bd.abs()));
                                }
                            }
                        }
                        for r in 0..d {
                            let dw = independent_dequant_f64(d_ty, &d_exp[r * d_rb..(r + 1) * d_rb], ff);
                            let (dv, dl1) = dot_f64_q8k(&dw, &mid_q8);
                            oracle_out[r] += (wt as f64) * dv;
                            tie_slack[r] += (wt as f64) * 2e-6 * dl1;
                            for &(k, scale_wt) in &tie_ks {
                                tie_slack[r] += scale_wt * dw[k].abs();
                            }
                        }
                    }
                }

                for r in 0..d {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 10) | r) as u64,
                        &format!("MoE cfg{ci} M=1 R4 vs independent f64 oracle"),
                        out_dec[r] as f64,
                        oracle_out[r],
                        5e-3 + tie_slack[r],
                        5e-3,
                    )?;
                }
            }
            checks += 1;
        }
    }

    Ok(checks)
}

pub(super) fn run_cpu_moe_mixed_quant_diff_batch(seeds: &[u64]) -> Result<u64, SimFailure> {
    if seeds.is_empty() {
        return Ok(0);
    }
    const BATCH: usize = 16;
    let pool_nt = phys_cores().min(8).max(1);
    let chunks: Vec<&[u64]> = seeds.chunks(BATCH).collect();
    let mut cur_preps: Vec<MixedQuantSeedPrep> =
        try_par_map_indexed(chunks[0].len(), sim_threads(), |i| {
            prepare_cpu_moe_mixed_quant_seed(chunks[0][i])
        })?;
    let mut prev_done: Option<Vec<MixedQuantSeedVerify>> = None;
    let mut total_checks = 0u64;

    for ci in 0..chunks.len() {
        let next_chunk = chunks.get(ci + 1).copied();
        let prev_to_verify = prev_done.take();
        let cur_batch = std::mem::take(&mut cur_preps);
        let (cur_verified, (prev_checks, next_preps_res)) = par_join(
            || {
                with_pinned_pool(pool_nt, || {
                    let pool = Qwen4CpuPool::new(pool_nt);
                    eval_cpu_moe_mixed_quant_pool(cur_batch, &pool)
                })
            },
            || {
                let prev_res = if let Some(p_ver) = prev_to_verify {
                    try_par_map_indexed(p_ver.len(), sim_threads(), |i| {
                        verify_cpu_moe_mixed_quant_seed(&p_ver[i])
                    })
                    .map(|v| v.into_iter().sum::<u64>())
                } else {
                    Ok(0u64)
                };
                let next_res = if let Some(nc) = next_chunk {
                    try_par_map_indexed(nc.len(), sim_threads(), |i| {
                        prepare_cpu_moe_mixed_quant_seed(nc[i])
                    })
                    .map(Some)
                } else {
                    Ok(None)
                };
                (prev_res, next_res)
            },
        );
        total_checks += prev_checks?;
        let next_preps = next_preps_res?;
        prev_done = Some(cur_verified);
        if let Some(np) = next_preps {
            cur_preps = np;
        }
    }

    if let Some(p_ver) = prev_done {
        let verified = try_par_map_indexed(p_ver.len(), sim_threads(), |i| {
            verify_cpu_moe_mixed_quant_seed(&p_ver[i])
        })?;
        total_checks += verified.into_iter().sum::<u64>();
    }

    Ok(total_checks)
}

pub(super) fn run_r4_unrepack_roundtrip_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "r4_unrepack_roundtrip_all_9_formats";
    let mut rng = SimRng::new(seed ^ 0x4100_0008);
    let mut checks = 0u64;

    let all_r4_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
        GgmlType::Q2_0,
    ];
    let n_rows = 8usize;

    for (ti, &ty) in all_r4_types.iter().enumerate() {
        let k_list: &[usize] = if matches!(ty, GgmlType::IQ4_NL | GgmlType::Q2_0) {
            &[512, 640]
        } else {
            &[256, 512]
        };
        for &k_cols in k_list {
            let row_bytes = ty.nbytes(k_cols).unwrap();
            let mut raw = vec![0u8; n_rows * row_bytes];
            rng.fill_bytes(&mut raw);
            let r4_bytes = r4_matrix_bytes(ty, n_rows, k_cols).unwrap();
            let mut r4 = vec![0x55u8; r4_bytes];
            repack_matrix_to_r4(ty, &raw, n_rows, k_cols, &mut r4);
            let mut back = vec![0xAAu8; raw.len()];
            unrepack_matrix_from_r4(ty, &r4, n_rows, k_cols, &mut back);
            let first_diff = raw.iter().zip(back.iter()).position(|(a, b)| a != b);
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((ti << 12) | k_cols) as u64,
                first_diff.is_none(),
                &format!("unrepack_matrix_from_r4 bit-exact roundtrip for {ty:?} n={n_rows} k={k_cols}"),
                || {
                    let pos = first_diff.unwrap_or(0);
                    format!("first mismatch at byte {pos}: got=0x{:02x} exp=0x{:02x}", back[pos], raw[pos])
                },
            )?;
            checks += 1;
        }
    }

    let store_cfgs = [
        (256usize, 640usize, 2usize, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0),
        (256, 640, 2, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL),
        (256, 256, 2, GgmlType::IQ1_M, GgmlType::IQ2_XS, GgmlType::IQ2_XXS),
    ];

    for (ci, &(d, ff, n_exp, g_ty, u_ty, d_ty)) in store_cfgs.iter().enumerate() {
        let g_mat = ff * g_ty.nbytes(d).unwrap();
        let u_mat = ff * u_ty.nbytes(d).unwrap();
        let d_mat = d * d_ty.nbytes(ff).unwrap();
        let mut g_buf = vec![0u8; n_exp * g_mat];
        let mut u_buf = vec![0u8; n_exp * u_mat];
        let mut d_buf = vec![0u8; n_exp * d_mat];
        rng.fill_bytes(&mut g_buf);
        rng.fill_bytes(&mut u_buf);
        rng.fill_bytes(&mut d_buf);

        let moe_r4 = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            2,
            g_ty,
            g_buf.clone(),
            u_ty,
            u_buf.clone(),
            d_ty,
            d_buf.clone(),
            true,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + ci) as u64, "new_synthetic_layer r4", e))?;
        let store = moe_r4.dispatch.r4_store().ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                (100 + ci) as u64,
                "r4_store must be Some when use_r4=true for R4 types",
                format!("ci={ci} {g_ty:?}/{u_ty:?}/{d_ty:?}"),
            )
        })?;

        for eid in 0..n_exp {
            let exp_g = &g_buf[eid * g_mat..(eid + 1) * g_mat];
            let exp_u = &u_buf[eid * u_mat..(eid + 1) * u_mat];
            let exp_d = &d_buf[eid * d_mat..(eid + 1) * d_mat];

            let mut dst_g = vec![0xA5u8; g_mat];
            let mut dst_u = vec![0xA5u8; u_mat];
            let mut dst_d = vec![0xA5u8; d_mat];
            let ok_dispatch = moe_r4
                .dispatch
                .unrepack_expert_to_raw(0, eid, &mut dst_g, &mut dst_u, &mut dst_d);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (200 + ci * 16 + eid) as u64,
                ok_dispatch && dst_g == exp_g && dst_u == exp_u && dst_d == exp_d,
                &format!("CpuMoeDispatch::unrepack_expert_to_raw bit-exact cfg{ci} eid={eid}"),
                || {
                    format!(
                        "ok={ok_dispatch} g_eq={} u_eq={} d_eq={}",
                        dst_g == exp_g,
                        dst_u == exp_u,
                        dst_d == exp_d
                    )
                },
            )?;
            checks += 1;

            let mut over_g = vec![0xCCu8; g_mat + 17];
            let mut over_u = vec![0xCCu8; u_mat + 17];
            let mut over_d = vec![0xCCu8; d_mat + 17];
            let ok_store = store.unrepack_expert_to_raw(0, eid, &mut over_g, &mut over_u, &mut over_d);
            let canary_ok = over_g[g_mat..].iter().all(|&b| b == 0xCC)
                && over_u[u_mat..].iter().all(|&b| b == 0xCC)
                && over_d[d_mat..].iter().all(|&b| b == 0xCC);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (300 + ci * 16 + eid) as u64,
                ok_store
                    && over_g[..g_mat] == *exp_g
                    && over_u[..u_mat] == *exp_u
                    && over_d[..d_mat] == *exp_d
                    && canary_ok,
                &format!("R4ExpertStore::unrepack_expert_to_raw bit-exact + trailing canary cfg{ci} eid={eid}"),
                || {
                    format!(
                        "ok={ok_store} g_eq={} u_eq={} d_eq={} canary={canary_ok}",
                        over_g[..g_mat] == *exp_g,
                        over_u[..u_mat] == *exp_u,
                        over_d[..d_mat] == *exp_d
                    )
                },
            )?;
            checks += 1;
        }

        if ci == 0 {
            let mut dst_g = vec![0u8; g_mat];
            let mut dst_u = vec![0u8; u_mat];
            let mut dst_d = vec![0u8; d_mat];
            let oob_il = store.unrepack_expert_to_raw(1, 0, &mut dst_g, &mut dst_u, &mut dst_d);
            let oob_eid = store.unrepack_expert_to_raw(0, n_exp, &mut dst_g, &mut dst_u, &mut dst_d);
            let short_g = store.unrepack_expert_to_raw(0, 0, &mut dst_g[..g_mat - 1], &mut dst_u, &mut dst_d);
            let short_u = store.unrepack_expert_to_raw(0, 0, &mut dst_g, &mut dst_u[..u_mat - 1], &mut dst_d);
            let short_d = store.unrepack_expert_to_raw(0, 0, &mut dst_g, &mut dst_u, &mut dst_d[..d_mat - 1]);
            check_invariant(
                SUITE,
                scenario,
                seed,
                400,
                !oob_il && !oob_eid && !short_g && !short_u && !short_d,
                "unrepack_expert_to_raw rejects OOB layer/expert and undersized buffers",
                || format!("oob_il={oob_il} oob_eid={oob_eid} short=({short_g},{short_u},{short_d})"),
            )?;
            checks += 1;

            let moe_raw = OwnedCpuMoe::new_synthetic_layer(
                d, ff, n_exp, 2, g_ty, g_buf, u_ty, u_buf, d_ty, d_buf, false,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 401, "new_synthetic_layer raw", e))?;
            let raw_no_store = moe_raw.dispatch.r4_store().is_none();
            let raw_unrepack = moe_raw
                .dispatch
                .unrepack_expert_to_raw(0, 0, &mut dst_g, &mut dst_u, &mut dst_d);
            check_invariant(
                SUITE,
                scenario,
                seed,
                402,
                raw_no_store && !raw_unrepack,
                "use_r4=false returns None r4_store and false from unrepack_expert_to_raw",
                || format!("raw_no_store={raw_no_store} raw_unrepack={raw_unrepack}"),
            )?;
            checks += 1;
        }
    }

    let non_r4_g = vec![0u8; 256 * GgmlType::Q4_K.nbytes(256).unwrap()];
    let non_r4_u = vec![0u8; 256 * GgmlType::Q6_K.nbytes(256).unwrap()];
    let non_r4_d = vec![0u8; 256 * GgmlType::Q8_0.nbytes(256).unwrap()];
    let moe_non_r4 = OwnedCpuMoe::new_synthetic_layer(
        256,
        256,
        1,
        1,
        GgmlType::Q4_K,
        non_r4_g.clone(),
        GgmlType::Q6_K,
        non_r4_u.clone(),
        GgmlType::Q8_0,
        non_r4_d.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 403, "new_synthetic_layer non-R4", e))?;
    let mut nr_g = vec![0u8; non_r4_g.len()];
    let mut nr_u = vec![0u8; non_r4_u.len()];
    let mut nr_d = vec![0u8; non_r4_d.len()];
    check_invariant(
        SUITE,
        scenario,
        seed,
        404,
        moe_non_r4.dispatch.r4_store().is_none()
            && !moe_non_r4.dispatch.unrepack_expert_to_raw(0, 0, &mut nr_g, &mut nr_u, &mut nr_d),
        "non-R4 layer types yield None r4_store and false from unrepack_expert_to_raw",
        || "non-R4 unexpectedly enabled r4_store or unrepack".to_string(),
    )?;
    checks += 1;

    Ok(checks)
}

pub(super) fn run_r4_zero_ulp_pure(
    seed: u64,
    is_heavy: bool,
) -> Result<(u64, Option<SimRng>), SimFailure> {
    let scenario = "r4_zero_ulp_raw_vs_r4_m1_to_m8_and_moe_scatter";
    let mut rng = SimRng::new(seed ^ 0x4100_0009);
    let mut checks = 0u64;
    let n_rows = 8usize;

    let q8k_r4_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
    ];
    let k_q8k = 768usize;
    let nb_q8k = k_q8k / QK_K;
    let mut y8k_all = vec![BlockQ8K::default(); 8 * nb_q8k];
    for t in 0..8 {
        let x: Vec<f32> = (0..k_q8k).map(|_| rng.signed_f32(1.0)).collect();
        quantize_row_q8_k(&x, &mut y8k_all[t * nb_q8k..(t + 1) * nb_q8k]);
    }

    for (ti, &ty) in q8k_r4_types.iter().enumerate() {
        let raw = make_quant_matrix(&mut rng, ty, n_rows, k_q8k);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_q8k).expect("valid q8k r4 bytes");
        let mut r4 = vec![0u8; r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_q8k, &mut r4);

        let mut out_raw_all = vec![0.0f32; 8 * n_rows];
        let mut out_sca_all = vec![0.0f32; 8 * n_rows];
        matmul_q8k_raw_packed_ptr(
            ty,
            &raw,
            k_q8k,
            0,
            n_rows,
            y8k_all.as_ptr(),
            8,
            out_raw_all.as_mut_ptr(),
            n_rows,
        );
        match ty {
            GgmlType::IQ1_M => matmul_iq1_m_r4_scalar(
                r4.as_ptr() as *const BlockIq1MR4,
                nb_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                8,
                out_sca_all.as_mut_ptr(),
                n_rows,
            ),
            GgmlType::IQ2_XXS => matmul_iq2_xxs_r4_scalar(
                r4.as_ptr() as *const BlockIq2XxsR4,
                nb_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                8,
                out_sca_all.as_mut_ptr(),
                n_rows,
            ),
            GgmlType::IQ2_XS => matmul_iq2_xs_r4_scalar(
                r4.as_ptr() as *const BlockIq2XsR4,
                nb_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                8,
                out_sca_all.as_mut_ptr(),
                n_rows,
            ),
            GgmlType::IQ2_S => matmul_iq2_s_r4_scalar(
                r4.as_ptr() as *const BlockIq2SR4,
                nb_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                8,
                out_sca_all.as_mut_ptr(),
                n_rows,
            ),
            GgmlType::IQ3_XXS => matmul_iq3_xxs_r4_scalar(
                r4.as_ptr() as *const BlockIq3XxsR4,
                nb_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                8,
                out_sca_all.as_mut_ptr(),
                n_rows,
            ),
            GgmlType::IQ3_S => matmul_iq3_s_r4_scalar(
                r4.as_ptr() as *const BlockIq3SR4,
                nb_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                8,
                out_sca_all.as_mut_ptr(),
                n_rows,
            ),
            GgmlType::IQ4_XS => matmul_iq4_xs_r4_scalar(
                r4.as_ptr() as *const BlockIq4XsR4,
                nb_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                8,
                out_sca_all.as_mut_ptr(),
                n_rows,
            ),
            _ => unreachable!(),
        }

        let mut out_m1_all = vec![0.0f32; 8 * n_rows];
        for t in 0..8 {
            matmul_q8k_r4_m1_slice(
                ty,
                r4.as_ptr(),
                k_q8k,
                0,
                n_rows,
                &y8k_all[t * nb_q8k..(t + 1) * nb_q8k],
                &mut out_m1_all[t * n_rows..(t + 1) * n_rows],
            );
        }

        for m in 1..=8usize {
            let mut out_m = vec![0.0f32; m * n_rows];
            matmul_q8k_r4_packed_ptr(
                ty,
                r4.as_ptr(),
                k_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                m,
                out_m.as_mut_ptr(),
                n_rows,
            );
            for t in 0..m {
                for r in 0..n_rows {
                    let idx = t * n_rows + r;
                    let b_raw = out_raw_all[idx].to_bits();
                    let b_sca = out_sca_all[idx].to_bits();
                    let b_m1 = out_m1_all[idx].to_bits();
                    let b_m = out_m[idx].to_bits();
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 14) | (m << 10) | idx) as u64,
                        b_raw == b_sca && b_raw == b_m1 && b_raw == b_m,
                        &format!("{ty:?} 0-ULP bit-exact raw == r4_scalar == r4(m=1) == r4(m={m})"),
                        || {
                            format!(
                                "{ty:?} m={m} t={t} r={r} raw=0x{b_raw:08x} ({}) sca=0x{b_sca:08x} ({}) m1=0x{b_m1:08x} ({}) m=0x{b_m:08x} ({})",
                                out_raw_all[idx], out_sca_all[idx], out_m1_all[idx], out_m[idx]
                            )
                        },
                    )?;
                }
            }
            checks += 1;
        }
    }

    let q8_1_r4_types = [GgmlType::IQ4_NL, GgmlType::Q2_0];
    for &k_q8_1 in &[640usize, 512usize] {
        let nb_q8_1 = k_q8_1 / QK8_1;
        let mut y8_1_all = vec![BlockQ8_1::default(); 8 * nb_q8_1];
        for t in 0..8 {
            let x: Vec<f32> = (0..k_q8_1).map(|_| rng.signed_f32(1.0)).collect();
            quantize_row_q8_1(&x, &mut y8_1_all[t * nb_q8_1..(t + 1) * nb_q8_1]);
        }

        for (ti, &ty) in q8_1_r4_types.iter().enumerate() {
            let raw = make_quant_matrix(&mut rng, ty, n_rows, k_q8_1);
            let r4_bytes = r4_matrix_bytes(ty, n_rows, k_q8_1).expect("valid q8_1 r4 bytes");
            let mut r4 = vec![0u8; r4_bytes];
            repack_matrix_to_r4(ty, &raw, n_rows, k_q8_1, &mut r4);

            let mut out_raw_all = vec![0.0f32; 8 * n_rows];
            let mut out_sca_all = vec![0.0f32; 8 * n_rows];
            matmul_q8_1_raw_packed_ptr(
                ty,
                &raw,
                k_q8_1,
                0,
                n_rows,
                y8_1_all.as_ptr(),
                8,
                out_raw_all.as_mut_ptr(),
                n_rows,
            );
            match ty {
                GgmlType::IQ4_NL => matmul_iq4_nl_r4_scalar(
                    r4.as_ptr() as *const BlockIq4NlR4,
                    k_q8_1 / (QK4_NL * 2),
                    0,
                    n_rows,
                    y8_1_all.as_ptr(),
                    8,
                    out_sca_all.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::Q2_0 => matmul_q2_0_r4_scalar(
                    r4.as_ptr() as *const BlockQ20R4,
                    k_q8_1 / QK2_0,
                    0,
                    n_rows,
                    y8_1_all.as_ptr(),
                    8,
                    out_sca_all.as_mut_ptr(),
                    n_rows,
                ),
                _ => unreachable!(),
            }

            let mut out_m1_all = vec![0.0f32; 8 * n_rows];
            for t in 0..8 {
                matmul_q8_1_r4_m1_slice(
                    ty,
                    r4.as_ptr(),
                    k_q8_1,
                    0,
                    n_rows,
                    &y8_1_all[t * nb_q8_1..(t + 1) * nb_q8_1],
                    &mut out_m1_all[t * n_rows..(t + 1) * n_rows],
                );
            }

            for m in 1..=8usize {
                let mut out_m = vec![0.0f32; m * n_rows];
                matmul_q8_1_r4_packed_ptr(
                    ty,
                    r4.as_ptr(),
                    k_q8_1,
                    0,
                    n_rows,
                    y8_1_all.as_ptr(),
                    m,
                    out_m.as_mut_ptr(),
                    n_rows,
                );
                for t in 0..m {
                    for r in 0..n_rows {
                        let idx = t * n_rows + r;
                        let b_raw = out_raw_all[idx].to_bits();
                        let b_sca = out_sca_all[idx].to_bits();
                        let b_m1 = out_m1_all[idx].to_bits();
                        let b_m = out_m[idx].to_bits();
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            (0x10_0000 | (k_q8_1 << 12) | (ti << 10) | (m << 6) | idx) as u64,
                            b_raw == b_sca && b_raw == b_m1 && b_raw == b_m,
                            &format!("{ty:?} k={k_q8_1} 0-ULP bit-exact raw == r4_scalar == r4(m=1) == r4(m={m})"),
                            || {
                                format!(
                                    "{ty:?} k={k_q8_1} m={m} t={t} r={r} raw=0x{b_raw:08x} ({}) sca=0x{b_sca:08x} ({}) m1=0x{b_m1:08x} ({}) m=0x{b_m:08x} ({})",
                                    out_raw_all[idx], out_sca_all[idx], out_m1_all[idx], out_m[idx]
                                )
                            },
                        )?;
                    }
                }
                checks += 1;
            }
        }
    }

    for (ti, &ty) in [GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K].iter().enumerate() {
        let raw = make_quant_matrix(&mut rng, ty, n_rows, k_q8k);
        let mut out_m1_all = vec![0.0f32; 8 * n_rows];
        for t in 0..8 {
            matmul_q8k_raw_m1_slice(
                ty,
                &raw,
                k_q8k,
                0,
                n_rows,
                &y8k_all[t * nb_q8k..(t + 1) * nb_q8k],
                &mut out_m1_all[t * n_rows..(t + 1) * n_rows],
            );
        }
        for m in 1..=8usize {
            let mut out_m = vec![0.0f32; m * n_rows];
            matmul_q8k_raw_packed_ptr(
                ty,
                &raw,
                k_q8k,
                0,
                n_rows,
                y8k_all.as_ptr(),
                m,
                out_m.as_mut_ptr(),
                n_rows,
            );
            for idx in 0..m * n_rows {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (0x20_0000 | (ti << 12) | (m << 8) | idx) as u64,
                    out_m[idx].to_bits() == out_m1_all[idx].to_bits(),
                    &format!("{ty:?} 0-ULP bit-exact raw(m=1) == raw(m={m})"),
                    || format!("{ty:?} m={m} idx={idx} m1=0x{:08x} m=0x{:08x}", out_m1_all[idx].to_bits(), out_m[idx].to_bits()),
                )?;
            }
            checks += 1;
        }
    }

    {
        let k_q80 = 512usize;
        let nb_q80 = k_q80 / QK8_1;
        let mut y_q80 = vec![BlockQ8_1::default(); 8 * nb_q80];
        for t in 0..8 {
            let x: Vec<f32> = (0..k_q80).map(|_| rng.signed_f32(1.0)).collect();
            quantize_row_q8_1(&x, &mut y_q80[t * nb_q80..(t + 1) * nb_q80]);
        }
        let raw = make_quant_matrix(&mut rng, GgmlType::Q8_0, n_rows, k_q80);
        let mut out_m1_all = vec![0.0f32; 8 * n_rows];
        for t in 0..8 {
            matmul_q8_1_raw_m1_slice(
                GgmlType::Q8_0,
                &raw,
                k_q80,
                0,
                n_rows,
                &y_q80[t * nb_q80..(t + 1) * nb_q80],
                &mut out_m1_all[t * n_rows..(t + 1) * n_rows],
            );
        }
        for m in 1..=8usize {
            let mut out_m = vec![0.0f32; m * n_rows];
            matmul_q8_1_raw_packed_ptr(
                GgmlType::Q8_0,
                &raw,
                k_q80,
                0,
                n_rows,
                y_q80.as_ptr(),
                m,
                out_m.as_mut_ptr(),
                n_rows,
            );
            for idx in 0..m * n_rows {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (0x30_0000 | (m << 8) | idx) as u64,
                    out_m[idx].to_bits() == out_m1_all[idx].to_bits(),
                    &format!("Q8_0 0-ULP bit-exact raw(m=1) == raw(m={m})"),
                    || format!("Q8_0 m={m} idx={idx} m1=0x{:08x} m=0x{:08x}", out_m1_all[idx].to_bits(), out_m[idx].to_bits()),
                )?;
            }
            checks += 1;
        }
    }

    if !is_heavy {
        return Ok((checks, None));
    }

    Ok((checks, Some(rng)))
}

struct R4ZeroUlpCfgPrep {
    ci: usize,
    d: usize,
    top_k: usize,
    g_ty: GgmlType,
    u_ty: GgmlType,
    d_ty: GgmlType,
    moe_raw: OwnedCpuMoe,
    moe_r4: OwnedCpuMoe,
    x_all: Vec<f32>,
    per_tok_jobs: Vec<Vec<(usize, f32)>>,
}

struct R4ZeroUlpSeedPrep {
    seed: u64,
    cfgs: Vec<R4ZeroUlpCfgPrep>,
}

fn prepare_r4_zero_ulp_moe_seed(
    seed: u64,
    mut rng: SimRng,
) -> Result<R4ZeroUlpSeedPrep, SimFailure> {
    let scenario = "r4_zero_ulp_raw_vs_r4_m1_to_m8_and_moe_scatter";
    let moe_cfgs = [
        (512usize, 512usize, 6usize, 4usize, GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S),
        (512, 640, 6, 4, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0),
        (512, 640, 6, 4, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL),
        (512, 512, 6, 4, GgmlType::IQ1_M, GgmlType::IQ2_XS, GgmlType::IQ2_XXS),
        (256, 512, 4, 3, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q8_0),
        (256, 512, 4, 3, GgmlType::Q6_K, GgmlType::Q4_K, GgmlType::Q8_0),
    ];

    let mut cfgs = Vec::with_capacity(moe_cfgs.len());
    for (ci, &(d, ff, n_exp, top_k, g_ty, u_ty, d_ty)) in moe_cfgs.iter().enumerate() {
        let g_buf = make_quant_matrix(&mut rng, g_ty, n_exp * ff, d);
        let u_buf = make_quant_matrix(&mut rng, u_ty, n_exp * ff, d);
        let d_buf = make_quant_matrix(&mut rng, d_ty, n_exp * d, ff);

        let moe_raw = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            top_k,
            g_ty,
            g_buf.clone(),
            u_ty,
            u_buf.clone(),
            d_ty,
            d_buf.clone(),
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (0x40_0000 + ci) as u64, "moe_raw", e))?;
        let moe_r4 = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            top_k,
            g_ty,
            g_buf,
            u_ty,
            u_buf,
            d_ty,
            d_buf,
            true,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (0x40_0000 + ci) as u64, "moe_r4", e))?;

        let x_all: Vec<f32> = (0..8 * d).map(|_| rng.signed_f32(0.5)).collect();
        let mut per_tok_jobs: Vec<Vec<(usize, f32)>> = Vec::with_capacity(8);
        for t in 0..8 {
            let mut tj = Vec::with_capacity(top_k);
            let mut used = [false; 8];
            for k in 0..top_k {
                let mut e = (n_exp - 1 + t + k * 2) % n_exp;
                while used[e] {
                    e = (e + n_exp - 1) % n_exp;
                }
                used[e] = true;
                let w = 0.15f32 + 0.11f32 * ((k + 1) as f32) + 0.03f32 * (t as f32);
                tj.push((e, w));
            }
            per_tok_jobs.push(tj);
        }
        cfgs.push(R4ZeroUlpCfgPrep {
            ci,
            d,
            top_k,
            g_ty,
            u_ty,
            d_ty,
            moe_raw,
            moe_r4,
            x_all,
            per_tok_jobs,
        });
    }

    Ok(R4ZeroUlpSeedPrep { seed, cfgs })
}

fn eval_r4_zero_ulp_moe_pool(
    preps: &mut [R4ZeroUlpSeedPrep],
    pool: &Qwen4CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "r4_zero_ulp_raw_vs_r4_m1_to_m8_and_moe_scatter";
    let mut checks = 0u64;

    for sp in preps {
        let seed = sp.seed;
        for cp in &mut sp.cfgs {
            let ci = cp.ci;
            let d = cp.d;
            let g_ty = cp.g_ty;
            let u_ty = cp.u_ty;
            let d_ty = cp.d_ty;

            let mut ref_dec_all = vec![0.0f32; 8 * d];
            for t in 0..8 {
                let xt = &cp.x_all[t * d..(t + 1) * d];
                let mut out_raw_dec = vec![0.0f32; d];
                let mut out_r4_dec = vec![0.0f32; d];
                let mut out_r4_rev = vec![0.0f32; d];
                let mut rev_jobs = cp.per_tok_jobs[t].clone();
                rev_jobs.reverse();
                cp.moe_raw
                    .dispatch
                    .eval_layer_decode(pool, 0, xt, &cp.per_tok_jobs[t], &mut out_raw_dec);
                cp.moe_r4
                    .dispatch
                    .eval_layer_decode(pool, 0, xt, &cp.per_tok_jobs[t], &mut out_r4_dec);
                cp.moe_r4
                    .dispatch
                    .eval_layer_decode(pool, 0, xt, &rev_jobs, &mut out_r4_rev);
                for r in 0..d {
                    let br = out_raw_dec[r].to_bits();
                    let b4 = out_r4_dec[r].to_bits();
                    let bv = out_r4_rev[r].to_bits();
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (0x50_0000 | (ci << 14) | (t << 10) | r) as u64,
                        br == b4 && br == bv,
                        &format!("MoE cfg{ci} ({g_ty:?}/{u_ty:?}/{d_ty:?}) decode 0-ULP raw == r4 == r4(permuted jobs)"),
                        || format!("cfg{ci} t={t} r={r} raw=0x{br:08x} r4=0x{b4:08x} rev=0x{bv:08x}"),
                    )?;
                }
                ref_dec_all[t * d..(t + 1) * d].copy_from_slice(&out_raw_dec);
            }
            checks += 1;

            for m in 1..=8usize {
                let mut jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(m * cp.top_k);
                for t in 0..m {
                    for &(e, w) in &cp.per_tok_jobs[t] {
                        jobs.push((t, e, w));
                    }
                }
                let mut out_raw_m = vec![0.0f32; m * d];
                let mut out_r4_m = vec![0.0f32; m * d];
                cp.moe_raw
                    .dispatch
                    .eval_layer_batch(pool, 0, &cp.x_all[..m * d], m, &jobs, &mut out_raw_m);
                cp.moe_r4
                    .dispatch
                    .eval_layer_batch(pool, 0, &cp.x_all[..m * d], m, &jobs, &mut out_r4_m);
                for t in 0..m {
                    for r in 0..d {
                        let idx = t * d + r;
                        let bref = ref_dec_all[idx].to_bits();
                        let braw = out_raw_m[idx].to_bits();
                        let br4 = out_r4_m[idx].to_bits();
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            (0x60_0000 | (ci << 15) | (m << 11) | idx) as u64,
                            bref == braw && bref == br4,
                            &format!("MoE cfg{ci} ({g_ty:?}/{u_ty:?}/{d_ty:?}) M={m} 0-ULP decode == raw_batch == r4_batch"),
                            || format!("cfg{ci} m={m} t={t} r={r} dec=0x{bref:08x} raw=0x{braw:08x} r4=0x{br4:08x}"),
                        )?;
                    }
                }
                checks += 1;
            }
        }
    }

    Ok(checks)
}

pub(super) fn run_r4_zero_ulp_moe_batch(jobs: Vec<(u64, SimRng)>) -> Result<u64, SimFailure> {
    if jobs.is_empty() {
        return Ok(0);
    }
    const BATCH: usize = 16;
    let pool_nt = phys_cores().min(8).max(1);
    let mut iter = jobs.into_iter();
    let mut chunks: Vec<Vec<(u64, SimRng)>> = Vec::new();
    loop {
        let mut c = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            if let Some(item) = iter.next() {
                c.push(item);
            } else {
                break;
            }
        }
        if c.is_empty() {
            break;
        }
        chunks.push(c);
    }

    let first = chunks[0].clone();
    let mut cur_preps: Vec<R4ZeroUlpSeedPrep> =
        try_par_map_indexed(first.len(), sim_threads(), |i| {
            prepare_r4_zero_ulp_moe_seed(first[i].0, first[i].1.clone())
        })?;
    let mut total_checks = 0u64;

    for ci in 0..chunks.len() {
        let next_chunk = chunks.get(ci + 1);
        let (eval_res, next_res) = par_join(
            || {
                with_pinned_pool(pool_nt, || {
                    let pool = Qwen4CpuPool::new(pool_nt);
                    eval_r4_zero_ulp_moe_pool(&mut cur_preps, &pool)
                })
            },
            || {
                if let Some(nc) = next_chunk {
                    try_par_map_indexed(nc.len(), sim_threads(), |i| {
                        prepare_r4_zero_ulp_moe_seed(nc[i].0, nc[i].1.clone())
                    })
                    .map(Some)
                } else {
                    Ok(None)
                }
            },
        );
        total_checks += eval_res?;
        if let Some(np) = next_res? {
            cur_preps = np;
        }
    }

    Ok(total_checks)
}
