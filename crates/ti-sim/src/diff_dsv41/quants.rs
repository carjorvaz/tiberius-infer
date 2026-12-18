use ti_dsv41::cpu_iq::repack_r4::{
    AlignedR4Buf, BlockIq1MR4Nolut, BlockIq2SR4, BlockIq3SR4, BlockIq3XxsR4, BlockMxfp4R4,
    BlockQ3KR4,
};
use ti_dsv41::cpu_iq::{avx512_parity_signs_u64, avx512_r4_gather_vs_scalar, avx512_raw_gather_vs_scalar, dot_row_mt, matmul_r4_m1, matmul_r4_m1_ext, matmul_r4_packed, matmul_r4_packed_ext, matmul_r4_scalar, matmul_r4_scalar_ext, matmul_rows_m1_slice, matmul_rows_mt, matmul_rows_packed, Dsv41CpuPool};
use ti_dsv41::dspark::{matmul_q2_k_r4_packed_safe, matmul_q2_k_r4_scalar_safe, repack_q2_k_r4_safe, BLOCK_Q2_K_BYTES};
use ti_dsv41::quants::{
    dequantize_row_bf16, dequantize_row_f16, dequantize_row_iq1_m, dequantize_row_iq2_s,
    dequantize_row_iq2_xs, dequantize_row_iq2_xxs, dequantize_row_iq3_s, dequantize_row_iq3_xxs,
    dequantize_row_iq4_nl, dequantize_row_mxfp4, dequantize_row_q3_k, dequantize_row_q6_k,
    dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar,
    dot_iq3_s_q8_k_scalar, dot_iq3_xxs_q8_k_scalar, dot_mxfp4_q8_k_scalar, dot_q3_k_q8_k_scalar,
    quantize_row_q8_k, quantize_row_q8_k_scalar, BlockQ8K, QK_K,
};
use ti_dsv41::tables::{KSIGNS_IQ2XS, KVALUES_IQ4NL};
use ti_format::gguf::GgmlType;
use crate::harness::{check_close_f64, check_invariant, SimFailure, SimRng};
use crate::oracle_quants::{
    independent_dequant_bf16_f64, independent_dequant_f16_f64, independent_dequant_iq1_m_f64,
    independent_dequant_iq2_s_f64, independent_dequant_iq2_xs_f64,
    independent_dequant_iq2_xxs_f64, independent_dequant_iq3_s_f64,
    independent_dequant_iq3_xxs_f64, independent_dequant_mxfp4_f64, independent_dequant_q2_k_f64,
    independent_dequant_q6_k_f64, oracle_f16_to_f64,
};
use super::dspark_soa::make_random_q2_k_bytes;
use super::SUITE;

pub(super) fn independent_dequant_q3_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 110..(i + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales = &blk[96..108];
        let d_all = oracle_f16_to_f64(u16::from_le_bytes([blk[108], blk[109]]));
        let mut sc = [0i32; 16];
        for j in 0..4 {
            sc[j] = (((scales[j] & 0x0f) | (((scales[8 + j] >> 0) & 3) << 4)) as i32) - 32;
            sc[4 + j] = (((scales[4 + j] & 0x0f) | (((scales[8 + j] >> 2) & 3) << 4)) as i32) - 32;
            sc[8 + j] = (((scales[j] >> 4) | (((scales[8 + j] >> 4) & 3) << 4)) as i32) - 32;
            sc[12 + j] = (((scales[4 + j] >> 4) | (((scales[8 + j] >> 6) & 3) << 4)) as i32) - 32;
        }
        let mut pos = i * QK_K;
        let mut bit = 0u32;
        let mut is = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let m = 1u8 << bit;
                let dl0 = d_all * (sc[is] as f64);
                is += 1;
                for l in 0..16 {
                    let q2 = ((q[l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    out[pos + l] = dl0 * (q3 as f64);
                }
                pos += 16;
                let dl1 = d_all * (sc[is] as f64);
                is += 1;
                for l in 0..16 {
                    let q2 = ((q[16 + l] >> shift) & 3) as i32;
                    let q3 = q2 - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    out[pos + l] = dl1 * (q3 as f64);
                }
                pos += 16;
                bit += 1;
            }
        }
    }
    out
}

pub(super) fn dot_f64_with_q8k(w_f64: &[f64], yq: &[BlockQ8K]) -> f64 {
    let mut acc = 0.0f64;
    for (b, blk) in yq.iter().enumerate() {
        let dy = blk.d as f64;
        for j in 0..QK_K {
            acc += w_f64[b * QK_K + j] * dy * (blk.qs[j] as f64);
        }
    }
    acc
}

pub(super) fn make_random_iq_row(ty: GgmlType, nb: usize, rng: &mut SimRng) -> Vec<u8> {
    let bsz = match ty {
        GgmlType::IQ2_XXS => 66,
        GgmlType::IQ2_XS => 74,
        GgmlType::IQ2_S => 82,
        GgmlType::IQ3_XXS => 98,
        GgmlType::IQ3_S => 110,
        GgmlType::Q3_K => 110,
        GgmlType::MXFP4 => 136,
        GgmlType::IQ1_M => 56,
        _ => unreachable!(),
    };
    let mut raw = vec![0u8; nb * bsz];
    for i in 0..nb {
        let blk = &mut raw[i * bsz..(i + 1) * bsz];
        match ty {
            GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S => {
                let d16 = 0x2200u16.wrapping_add((rng.next_u32() & 0x03FF) as u16);
                blk[0..2].copy_from_slice(&d16.to_le_bytes());
                for b in &mut blk[2..] {
                    *b = rng.next_u8();
                }
            }
            GgmlType::Q3_K => {
                for b in &mut blk[0..108] {
                    *b = rng.next_u8();
                }
                let sign = if rng.chance(1, 2) { 0x8000u16 } else { 0u16 };
                let d16 = sign | 0x2200u16.wrapping_add((rng.next_u32() & 0x03FF) as u16);
                blk[108..110].copy_from_slice(&d16.to_le_bytes());
            }
            GgmlType::MXFP4 => {
                for sb in 0..8 {
                    let off = sb * 17;
                    blk[off] = 118u8.wrapping_add(rng.next_u8() & 0x0f);
                    for j in 0..16 {
                        blk[off + 1 + j] = rng.next_u8();
                    }
                }
            }
            GgmlType::IQ1_M => {
                for b in blk.iter_mut() {
                    *b = rng.next_u8();
                }
                for s in 0..4 {
                    blk[48 + s * 2 + 1] = (blk[48 + s * 2 + 1] & 0x0f) | 0x20;
                }
            }
            _ => unreachable!(),
        }
    }
    raw
}

pub(super) fn run_iq_quants_and_dot_mt_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_iq_dequant_dot_mt_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xD541_0001);
    let mut checks = 0u64;

    let mut x_edge = vec![0.0f32; QK_K * 4];
    for i in 0..QK_K {
        x_edge[i] = rng.signed_f32(2.3);
    }
    for i in 0..QK_K {
        x_edge[2 * QK_K + i] = if i == 17 { -3.5 } else if i == 99 { 3.5 } else { rng.signed_f32(1.0) };
    }
    for i in 0..QK_K {
        x_edge[3 * QK_K + i] = ((i as i32) - 128) as f32 * 0.0125;
    }
    let mut ref_q = vec![BlockQ8K::default(); 4];
    let mut fast_q = vec![BlockQ8K::default(); 4];
    quantize_row_q8_k_scalar(&x_edge, &mut ref_q);
    quantize_row_q8_k(&x_edge, &mut fast_q);
    for b in 0..4 {
        check_invariant(
            SUITE,
            scenario,
            seed,
            b as u64,
            ref_q[b].d.to_bits() == fast_q[b].d.to_bits()
                && ref_q[b].qs == fast_q[b].qs
                && ref_q[b].bsums == fast_q[b].bsums,
            "quantize_row_q8_k matches scalar bit-exact on random/zero/tie/halfway blocks",
            || format!("block={b} d_ref={} d_fast={}", ref_q[b].d, fast_q[b].d),
        )?;
    }
    checks += 4;

    let nb = rng.range_usize(1, 4);
    let n = nb * QK_K;
    let m = rng.range_usize(1, 4);
    let mut y_vecs = Vec::with_capacity(m);
    for _ in 0..m {
        let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.5)).collect();
        let mut q = vec![BlockQ8K::default(); nb];
        quantize_row_q8_k(&x, &mut q);
        y_vecs.push(q);
    }
    let y_refs: Vec<&[BlockQ8K]> = y_vecs.iter().map(|v| v.as_slice()).collect();

    for (t_idx, ty) in [
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::Q3_K,
        GgmlType::MXFP4,
        GgmlType::IQ1_M,
    ]
    .iter()
    .copied()
    .enumerate()
    {
        let raw = make_random_iq_row(ty, nb, &mut rng);
        let mut deq_got = vec![0.0f32; n];
        let deq_oracle = match ty {
            GgmlType::IQ2_XXS => {
                dequantize_row_iq2_xxs(&raw, &mut deq_got);
                independent_dequant_iq2_xxs_f64(&raw, nb)
            }
            GgmlType::IQ2_XS => {
                dequantize_row_iq2_xs(&raw, &mut deq_got);
                independent_dequant_iq2_xs_f64(&raw, nb)
            }
            GgmlType::IQ2_S => {
                dequantize_row_iq2_s(&raw, &mut deq_got);
                independent_dequant_iq2_s_f64(&raw, nb)
            }
            GgmlType::IQ3_XXS => {
                dequantize_row_iq3_xxs(&raw, &mut deq_got);
                independent_dequant_iq3_xxs_f64(&raw, nb)
            }
            GgmlType::IQ3_S => {
                dequantize_row_iq3_s(&raw, &mut deq_got);
                independent_dequant_iq3_s_f64(&raw, nb)
            }
            GgmlType::Q3_K => {
                dequantize_row_q3_k(&raw, &mut deq_got);
                independent_dequant_q3_k_f64(&raw, nb)
            }
            GgmlType::MXFP4 => {
                dequantize_row_mxfp4(&raw, &mut deq_got);
                independent_dequant_mxfp4_f64(&raw, nb)
            }
            GgmlType::IQ1_M => {
                dequantize_row_iq1_m(&raw, &mut deq_got);
                independent_dequant_iq1_m_f64(&raw, nb)
            }
            _ => unreachable!(),
        };
        for j in 0..n {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                t_idx as u64,
                &format!("{ty:?} dequant vs independent f64 oracle"),
                deq_got[j] as f64,
                deq_oracle[j],
                1e-6,
                1e-6,
            )?;
        }

        let mut mt_out = vec![0.0f32; m];
        dot_row_mt(ty, &raw, &y_refs, &mut mt_out);
        for t in 0..m {
            let sc = match ty {
                GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ3_S => dot_iq3_s_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::Q3_K => dot_q3_k_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::MXFP4 => dot_mxfp4_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(&raw, y_refs[t]),
                _ => unreachable!(),
            };
            let oracle_dot = dot_f64_with_q8k(&deq_oracle, y_refs[t]);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (t_idx * 10 + t) as u64,
                &format!("{ty:?} dot_row_mt vs scalar"),
                mt_out[t] as f64,
                sc as f64,
                1e-3,
                1e-4,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (t_idx * 10 + t) as u64,
                &format!("{ty:?} dot_row_mt vs independent f64 oracle"),
                mt_out[t] as f64,
                oracle_dot,
                1e-3,
                1e-4,
            )?;
            checks += 2;
        }

        let nrows = [1usize, 3, 5, 13][rng.next_usize(4)];
        let rb = raw.len();
        let mut mat = Vec::with_capacity(nrows * rb);
        for _ in 0..nrows {
            mat.extend_from_slice(&raw);
        }
        let r4 = AlignedR4Buf::from_raw(ty, &mat, nrows, nb);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (t_idx + 50) as u64,
            !r4.is_empty() && (r4.as_ptr() as usize) % 64 == 0,
            "AlignedR4Buf::from_raw produces 64-byte aligned non-empty buffer",
            || format!("{ty:?} nrows={nrows} bytes={}", r4.len()),
        )?;
        checks += 1;
    }

    let mut raw_iq4nl = [0u8; 18];
    let d_bits = 0x3800u16;
    raw_iq4nl[0..2].copy_from_slice(&d_bits.to_le_bytes());
    for j in 0..16 {
        raw_iq4nl[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    let mut f_iq4nl = [0.0f32; 32];
    dequantize_row_iq4_nl(&raw_iq4nl, &mut f_iq4nl);
    for j in 0..16 {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            80,
            "IQ4_NL low nibble dequant",
            f_iq4nl[j] as f64,
            0.5 * (KVALUES_IQ4NL[j] as f64),
            1e-6,
            1e-6,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            81,
            "IQ4_NL high nibble dequant",
            f_iq4nl[16 + j] as f64,
            0.5 * (KVALUES_IQ4NL[15 - j] as f64),
            1e-6,
            1e-6,
        )?;
    }
    checks += 2;

    let mut raw_mx_edge = [0u8; 136];
    for (sb, &e_val) in [0u8, 1, 2, 126, 127, 128, 129, 130].iter().enumerate() {
        raw_mx_edge[sb * 17] = e_val;
        for j in 0..16 {
            raw_mx_edge[sb * 17 + 1 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
    }
    let mut f_mx_edge = [0.0f32; 256];
    dequantize_row_mxfp4(&raw_mx_edge, &mut f_mx_edge);
    let o_mx_edge = independent_dequant_mxfp4_f64(&raw_mx_edge, 1);
    for j in 0..256 {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            82,
            "MXFP4 E8M0 subnormal and normal edge dequant vs f64 oracle",
            f_mx_edge[j] as f64,
            o_mx_edge[j],
            1e-35,
            1e-6,
        )?;
    }
    checks += 1;

    let mut raw_q6k = vec![0u8; 2 * 210];
    for b in 0..2usize {
        let blk = &mut raw_q6k[b * 210..(b + 1) * 210];
        if b == 0 {
            for j in 0..128 {
                blk[j] = ((j & 0x0f) | (((15 - (j & 0x0f)) << 4))) as u8;
            }
            for j in 0..64 {
                blk[128 + j] = (j.wrapping_mul(85)) as u8;
            }
            for j in 0..16 {
                blk[192 + j] = [-128i8, -64, -1, 0, 1, 31, 64, 127][j % 8] as u8;
            }
            blk[208..210].copy_from_slice(&0xBC00u16.to_le_bytes());
        } else {
            for byte in &mut blk[0..208] {
                *byte = rng.next_u8();
            }
            let d16 = 0x2600u16.wrapping_add((rng.next_u32() & 0x07FF) as u16);
            blk[208..210].copy_from_slice(&d16.to_le_bytes());
        }
    }
    let mut f_q6k = vec![0.0f32; 2 * QK_K];
    dequantize_row_q6_k(&raw_q6k, &mut f_q6k);
    let o_q6k = independent_dequant_q6_k_f64(&raw_q6k, 2);
    for j in 0..f_q6k.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            83,
            "Q6_K edge and random dequant vs independent f64 oracle",
            f_q6k[j] as f64,
            o_q6k[j],
            1e-6,
            1e-6,
        )?;
    }

    let mut raw_q3k_edge = vec![0u8; 3 * 110];
    for j in 0..32 {
        raw_q3k_edge[j] = 0x00;
        raw_q3k_edge[110 + j] = 0xFF;
        raw_q3k_edge[220 + j] = 0xAA;
    }
    for j in 0..64 {
        raw_q3k_edge[32 + j] = 0x00;
        raw_q3k_edge[110 + 32 + j] = 0xFF;
        raw_q3k_edge[220 + 32 + j] = 0xE4;
    }
    for j in 0..12 {
        raw_q3k_edge[96 + j] = 0x00;
        raw_q3k_edge[110 + 96 + j] = 0xFF;
        raw_q3k_edge[220 + 96 + j] = 0x5A;
    }
    raw_q3k_edge[108..110].copy_from_slice(&0x3C00u16.to_le_bytes());
    raw_q3k_edge[218..220].copy_from_slice(&0xBC00u16.to_le_bytes());
    raw_q3k_edge[328..330].copy_from_slice(&0x0000u16.to_le_bytes());
    let mut f_q3k_edge = vec![0.0f32; 3 * QK_K];
    dequantize_row_q3_k(&raw_q3k_edge, &mut f_q3k_edge);
    let o_q3k_edge = independent_dequant_q3_k_f64(&raw_q3k_edge, 3);
    for j in 0..f_q3k_edge.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            84,
            "Q3_K extreme hmask/scale/sign edge dequant vs f64 oracle",
            f_q3k_edge[j] as f64,
            o_q3k_edge[j],
            1e-6,
            1e-6,
        )?;
    }

    let mut raw_f16 = vec![0u8; 256 * 2];
    let mut raw_bf16 = vec![0u8; 256 * 2];
    for j in 0..256usize {
        let sign = if (j & 1) != 0 { 0x8000u16 } else { 0u16 };
        let h = if j < 8 {
            sign | (j as u16)
        } else {
            sign | (((j as u16 % 28) + 1) << 10) | ((rng.next_u32() as u16) & 0x03FF)
        };
        raw_f16[j * 2..j * 2 + 2].copy_from_slice(&h.to_le_bytes());
        let b = if j < 4 {
            sign
        } else {
            sign | ((((j as u16 % 200) + 20) << 7) | ((rng.next_u32() as u16) & 0x007F))
        };
        raw_bf16[j * 2..j * 2 + 2].copy_from_slice(&b.to_le_bytes());
    }
    let mut f_f16 = vec![0.0f32; 256];
    let mut f_bf16 = vec![0.0f32; 256];
    dequantize_row_f16(&raw_f16, &mut f_f16);
    dequantize_row_bf16(&raw_bf16, &mut f_bf16);
    let o_f16 = independent_dequant_f16_f64(&raw_f16, 256);
    let o_bf16 = independent_dequant_bf16_f64(&raw_bf16, 256);
    for j in 0..256 {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            85,
            "F16 dequant vs independent f64 oracle",
            f_f16[j] as f64,
            o_f16[j],
            1e-12,
            1e-6,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            86,
            "BF16 dequant vs independent f64 oracle",
            f_bf16[j] as f64,
            o_bf16[j],
            1e-35,
            1e-6,
        )?;
    }
    checks += 4;

    Ok(checks)
}

pub(super) fn make_random_iq_mat(ty: GgmlType, nrows: usize, nb: usize, rng: &mut SimRng) -> (Vec<u8>, usize) {
    let rb = ty.nbytes(nb * QK_K).unwrap();
    let mut mat = Vec::with_capacity(nrows * rb);
    for _ in 0..nrows {
        mat.extend_from_slice(&make_random_iq_row(ty, nb, rng));
    }
    (mat, rb)
}

pub(super) fn run_cpu_iq_r4_nolut_pure(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<(u64, Option<usize>), SimFailure> {
    let scenario = "cpu_iq_packed_r4_nolut_gather_and_pool_diff";
    let mut rng = SimRng::new(seed ^ 0x4400_0005);
    let mut checks = 0u64;
    let mut iota_len: Option<usize> = None;

    for base in (0..128usize).step_by(8) {
        let mut lo7 = 0u64;
        for j in 0..8 {
            lo7 |= ((base + j) as u64) << (j * 8);
        }
        if let Some(got_u64) = avx512_parity_signs_u64(lo7) {
            let got = got_u64.to_le_bytes();
            for j in 0..8 {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (base + j) as u64,
                    got[j] == KSIGNS_IQ2XS[base + j],
                    "SWAR avx512_parity_signs_u64 matches KSIGNS_IQ2XS",
                    || format!("idx={} got={} exp={}", base + j, got[j], KSIGNS_IQ2XS[base + j]),
                )?;
            }
        }
    }
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        core::mem::size_of::<BlockIq1MR4Nolut>() == 312
            && core::mem::size_of::<BlockIq2SR4>() == 328
            && core::mem::size_of::<BlockIq3XxsR4>() == 408
            && core::mem::size_of::<BlockIq3SR4>() == 440
            && core::mem::size_of::<BlockQ3KR4>() == 440
            && core::mem::size_of::<BlockMxfp4R4>() == 544,
        "R4 block layout sizes exact (IQ1M_NOLUT=312, IQ2S=328, IQ3XXS=408, IQ3S=440, Q3K=440, MXFP4=544)",
        || {
            format!(
                "iq1m_nl={} iq2s={} iq3xxs={} iq3s={} q3k={} mxfp4={}",
                core::mem::size_of::<BlockIq1MR4Nolut>(),
                core::mem::size_of::<BlockIq2SR4>(),
                core::mem::size_of::<BlockIq3XxsR4>(),
                core::mem::size_of::<BlockIq3SR4>(),
                core::mem::size_of::<BlockQ3KR4>(),
                core::mem::size_of::<BlockMxfp4R4>(),
            )
        },
    )?;
    checks += 1;

    if is_heavy {
        let nb = 4usize;
        let n = nb * QK_K;
        let m_pack = 7usize;
        let mut y_pvecs = Vec::with_capacity(m_pack);
        for _ in 0..m_pack {
            let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.4)).collect();
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_pvecs.push(q);
        }
        let mut packed7 = vec![BlockQ8K::default(); nb * m_pack];
        for i in 0..nb {
            for t in 0..m_pack {
                packed7[i * m_pack + t] = y_pvecs[t][i];
            }
        }
        let y_prefs: Vec<&[BlockQ8K]> = y_pvecs.iter().map(|v| v.as_slice()).collect();

        for ty in [
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::Q3_K,
            GgmlType::MXFP4,
            GgmlType::IQ1_M,
        ] {
            let (mat, rb) = make_random_iq_mat(ty, 3, nb, &mut rng);
            let mut out_ref = vec![0.0f32; m_pack * 3];
            let mut out_pack = vec![0.0f32; m_pack * 3];
            matmul_rows_mt(ty, &mat, rb, 0, 3, &y_prefs, &mut out_ref, 3);
            matmul_rows_packed(ty, &mat, rb, 0, 3, &packed7, nb, m_pack, &mut out_pack, 3);
            for i in 0..out_ref.len() {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    i as u64,
                    &format!("{ty:?} matmul_rows_mt vs matmul_rows_packed"),
                    out_pack[i] as f64,
                    out_ref[i] as f64,
                    1e-4,
                    1e-5,
                )?;
            }
            if let Some((out_g1, out_s1, out_gp)) =
                avx512_raw_gather_vs_scalar(ty, &mat, rb, 3, &y_pvecs[0], &packed7, nb, m_pack)
            {
                for r in 0..3 {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        r as u64,
                        out_g1[r].to_bits() == out_s1[r].to_bits(),
                        "AVX-512 raw gather vs scalar LUT m1 bit-exact",
                        || format!("{ty:?} r={r} g={} s={}", out_g1[r], out_s1[r]),
                    )?;
                }
                for i in 0..out_ref.len() {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        i as u64,
                        &format!("{ty:?} raw gather packed vs mt"),
                        out_gp[i] as f64,
                        out_ref[i] as f64,
                        1e-4,
                        1e-5,
                    )?;
                }
            }
            checks += 2;
        }

        let len = rng.range_usize(32, 96);
        iota_len = Some(len);

        let max_m = 16usize;
        let mut y_vecs = Vec::with_capacity(max_m);
        for _ in 0..max_m {
            let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.35)).collect();
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_vecs.push(q);
        }

        let nrows_list: &[usize] = if exhaustive { &[1, 3, 5, 13, 16] } else { &[3, 13] };
        for ty in [
            GgmlType::IQ1_M,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::Q3_K,
            GgmlType::MXFP4,
        ] {
            for &nrows in nrows_list {
                let (raw, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
                let r4 = AlignedR4Buf::from_raw(ty, &raw, nrows, nb);

                let mut ref_all = vec![0.0f32; max_m * nrows];
                for t in 0..max_m {
                    for r in 0..nrows {
                        let row = &raw[r * rb..(r + 1) * rb];
                        ref_all[t * nrows + r] = match ty {
                            GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ3_S => dot_iq3_s_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::Q3_K => dot_q3_k_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::MXFP4 => dot_mxfp4_q8_k_scalar(row, &y_vecs[t]),
                            _ => unreachable!(),
                        };
                    }
                }

                let mut out_m1 = vec![99.0f32; nrows];
                let mut out_m1_sc = vec![0.0f32; nrows];
                matmul_r4_m1(ty, &r4, nb, 0, nrows, &y_vecs[0], &mut out_m1);
                matmul_r4_scalar(ty, &r4, nb, 0, nrows, &y_vecs[0], 1, &mut out_m1_sc, nrows);
                for r in 0..nrows {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        r as u64,
                        out_m1[r].to_bits() == out_m1_sc[r].to_bits(),
                        "matmul_r4_m1 matches matmul_r4_scalar bit-exact",
                        || format!("{ty:?} nrows={nrows} r={r} got={} sc={}", out_m1[r], out_m1_sc[r]),
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        r as u64,
                        &format!("{ty:?} R4 m1 vs scalar"),
                        out_m1[r] as f64,
                        ref_all[r] as f64,
                        1e-4,
                        1e-5,
                    )?;
                }

                if nrows >= 5 {
                    let r0 = 1usize;
                    let r1 = nrows - 1;
                    let mut sub = vec![-77.0f32; r1 - r0];
                    matmul_r4_m1(ty, &r4, nb, r0, r1, &y_vecs[0], &mut sub);
                    for r in r0..r1 {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            r as u64,
                            sub[r - r0].to_bits() == out_m1[r].to_bits(),
                            "matmul_r4_m1 subrange matches full slice bit-exact",
                            || format!("{ty:?} nrows={nrows} r={r}"),
                        )?;
                    }
                }

                let ms: &[usize] = if exhaustive && nrows == 13 {
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16]
                } else if exhaustive {
                    &[1, 2, 3, 4, 6, 8]
                } else {
                    &[1, 4, 9, 16]
                };
                for &m in ms {
                    let mut packed = vec![BlockQ8K::default(); nb * m];
                    for i in 0..nb {
                        for t in 0..m {
                            packed[i * m + t] = y_vecs[t][i];
                        }
                    }
                    let mut out = vec![-123.0f32; m * nrows];
                    let mut out_sc = vec![0.0f32; m * nrows];
                    matmul_r4_packed(ty, &r4, nb, 0, nrows, &packed, m, &mut out, nrows);
                    matmul_r4_scalar(ty, &r4, nb, 0, nrows, &packed, m, &mut out_sc, nrows);
                    for t in 0..m {
                        for r in 0..nrows {
                            let got = out[t * nrows + r];
                            let sc = out_sc[t * nrows + r];
                            let exp = ref_all[t * nrows + r];
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                (t * nrows + r) as u64,
                                got.to_bits() == sc.to_bits(),
                                "matmul_r4_packed matches matmul_r4_scalar bit-exact",
                                || format!("{ty:?} nrows={nrows} M={m} t={t} r={r} got={got} sc={sc}"),
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                (t * nrows + r) as u64,
                                &format!("{ty:?} R4 packed M={m} vs raw scalar"),
                                got as f64,
                                exp as f64,
                                1e-4,
                                1e-5,
                            )?;
                        }
                    }

                    if nrows == 13 && (m == 1 || m == 4 || m == 6 || m == 12) {
                        let mut out_sub = vec![-999.0f32; m * nrows];
                        matmul_r4_packed(ty, &r4, nb, 3, 11, &packed, m, &mut out_sub, nrows);
                        for t in 0..m {
                            for r in 0..nrows {
                                if (3..11).contains(&r) {
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        seed,
                                        (t * nrows + r) as u64,
                                        out_sub[t * nrows + r].to_bits()
                                            == out[t * nrows + r].to_bits(),
                                        "matmul_r4_packed subrange [3..11] bit-exact",
                                        || format!("{ty:?} M={m} t={t} r={r}"),
                                    )?;
                                } else {
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        seed,
                                        (t * nrows + r) as u64,
                                        out_sub[t * nrows + r] == -999.0,
                                        "matmul_r4_packed subrange zero out-of-range clobber",
                                        || format!("{ty:?} M={m} t={t} r={r} got={}", out_sub[t * nrows + r]),
                                    )?;
                                }
                            }
                        }
                    }

                    if nrows == 13 {
                        if let Some((out_g, out_s)) =
                            avx512_r4_gather_vs_scalar(ty, &r4, nb, nrows, &packed, m)
                        {
                            for i in 0..out_g.len() {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    i as u64,
                                    out_g[i].to_bits() == out_s[i].to_bits(),
                                    "AVX-512 R4 gather vs scalar LUT bit-exact",
                                    || format!("{ty:?} M={m} i={i} g={} s={}", out_g[i], out_s[i]),
                                )?;
                            }
                        }
                    }
                }

                if ty == GgmlType::IQ1_M {
                    let r4_cmp = AlignedR4Buf::from_raw_ext(GgmlType::IQ1_M, &raw, nrows, nb, false);
                    let r4_nl = AlignedR4Buf::from_raw_ext(GgmlType::IQ1_M, &raw, nrows, nb, true);
                    let nl_ms: &[usize] = if exhaustive {
                        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
                    } else {
                        &[1, 3, 8, 13, 16]
                    };
                    for &m in nl_ms {
                        let mut packed = vec![BlockQ8K::default(); nb * m];
                        for i in 0..nb {
                            for t in 0..m {
                                packed[i * m + t] = y_vecs[t][i];
                            }
                        }
                        let mut out_cmp = vec![0.0f32; m * nrows];
                        let mut out_nl = vec![0.0f32; m * nrows];
                        let mut out_nl_sc = vec![0.0f32; m * nrows];
                        matmul_r4_packed_ext(
                            GgmlType::IQ1_M,
                            &r4_cmp,
                            nb,
                            0,
                            nrows,
                            &packed,
                            m,
                            &mut out_cmp,
                            nrows,
                            false,
                        );
                        matmul_r4_packed_ext(
                            GgmlType::IQ1_M,
                            &r4_nl,
                            nb,
                            0,
                            nrows,
                            &packed,
                            m,
                            &mut out_nl,
                            nrows,
                            true,
                        );
                        matmul_r4_scalar_ext(
                            GgmlType::IQ1_M,
                            &r4_nl,
                            nb,
                            0,
                            nrows,
                            &packed,
                            m,
                            &mut out_nl_sc,
                            nrows,
                            true,
                        );
                        for t in 0..m {
                            for r in 0..nrows {
                                let idx = t * nrows + r;
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    idx as u64,
                                    out_nl[idx].to_bits() == out_cmp[idx].to_bits()
                                        && out_nl[idx].to_bits() == out_nl_sc[idx].to_bits(),
                                    "IQ1_M_R4_NOLUT bit-exact vs COMPACT and NOLUT scalar",
                                    || {
                                        format!(
                                            "nrows={nrows} M={m} t={t} r={r} nl={} cmp={} sc={}",
                                            out_nl[idx], out_cmp[idx], out_nl_sc[idx]
                                        )
                                    },
                                )?;
                                check_close_f64(
                                    SUITE,
                                    scenario,
                                    seed,
                                    idx as u64,
                                    "IQ1_M_R4_NOLUT vs raw scalar",
                                    out_nl[idx] as f64,
                                    ref_all[idx] as f64,
                                    1e-5,
                                    1e-5,
                                )?;
                            }
                        }
                        if m == 1 {
                            let mut out_m1 = vec![0.0f32; nrows];
                            matmul_r4_m1_ext(
                                GgmlType::IQ1_M,
                                &r4_nl,
                                nb,
                                0,
                                nrows,
                                &y_vecs[0],
                                &mut out_m1,
                                true,
                            );
                            for r in 0..nrows {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    r as u64,
                                    out_m1[r].to_bits() == out_nl[r].to_bits(),
                                    "IQ1_M_R4_NOLUT m1_ext matches packed bit-exact",
                                    || format!("nrows={nrows} r={r}"),
                                )?;
                            }
                        }
                        if nrows == 13 && (m == 1 || m == 4 || m == 13 || m == 16) {
                            let mut out_sub = vec![-999.0f32; m * nrows];
                            matmul_r4_packed_ext(
                                GgmlType::IQ1_M,
                                &r4_nl,
                                nb,
                                3,
                                11,
                                &packed,
                                m,
                                &mut out_sub,
                                nrows,
                                true,
                            );
                            for t in 0..m {
                                for r in 0..nrows {
                                    let idx = t * nrows + r;
                                    if (3..11).contains(&r) {
                                        check_invariant(
                                            SUITE,
                                            scenario,
                                            seed,
                                            idx as u64,
                                            out_sub[idx].to_bits() == out_nl[idx].to_bits(),
                                            "IQ1_M_R4_NOLUT subrange [3..11] bit-exact",
                                            || format!("M={m} t={t} r={r}"),
                                        )?;
                                    } else {
                                        check_invariant(
                                            SUITE,
                                            scenario,
                                            seed,
                                            idx as u64,
                                            out_sub[idx] == -999.0,
                                            "IQ1_M_R4_NOLUT subrange zero out-of-range clobber",
                                            || format!("M={m} t={t} r={r}"),
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                }
                checks += 3;
            }
        }
    }

    if exhaustive {
        let common_src = include_str!("../../../ti-dsv41/src/cpu_iq/avx512/common.rs");
        let iq1m_r4_src = include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq1_m_r4.rs");
        let iq2xxs_src = include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq2_xxs.rs");
        let iq2xs_src = include_str!("../../../ti-dsv41/src/cpu_iq/avx512/iq2_xs.rs");
        check_invariant(
            SUITE,
            scenario,
            seed,
            90,
            common_src.contains("fn unpack_4x_sc4_zmm(")
                && common_src.contains("fn unpack_4x_sc2_zmm(")
                && common_src.contains("fn load_sc4_perm_idx(")
                && common_src.contains("fn load_sc2_perm_idx(")
                && common_src.contains("fn sc4_perm_idx_p<const P: usize>()")
                && !iq1m_r4_src.contains("dpbusd_epi32")
                && iq1m_r4_src.contains("sc4_perm_idx_p::<0>()")
                && iq1m_r4_src.contains("load_sc4_perm_idx()")
                && iq1m_r4_src.contains("unpack_4x_sc4_zmm(sc16_b)")
                && iq1m_r4_src.contains("let mut sum8 = [_mm256_setzero_ps(); 4];")
                && iq2xxs_src.contains("load_sc2_perm_idx()")
                && iq2xxs_src.contains("unpack_4x_sc2_zmm(sc8_b)")
                && iq2xs_src.contains("sc4_perm_idx_p::<0>()")
                && iq2xs_src.contains("unpack_4x_sc4_zmm(sc16_b)"),
            "Wave D9 pins vpmaddubsw+vpdpwssd M=1..8/general target _R4 kernels and SIMD scale unpack across IQ1_M/NOLUT, IQ2_XXS, IQ2_XS",
            || "missing Wave D9 target _R4 vpdpwssd or SIMD scale-unpack contract".to_string(),
        )?;
        checks += 1;
    }

    {
        let nrows_s = 9usize;
        let nb_s = 2usize;
        let max_m_s = 12usize;
        let ms_s: &[usize] = if exhaustive {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 12]
        } else {
            &[1, 2, 4, 5, 8, 9]
        };
        let mut y_ext_iq1m: Vec<Vec<BlockQ8K>> = Vec::with_capacity(max_m_s);
        let mut y_ext_iq2: Vec<Vec<BlockQ8K>> = Vec::with_capacity(max_m_s);
        for t in 0..max_m_s {
            let mut v1 = Vec::with_capacity(nb_s);
            let mut v2 = Vec::with_capacity(nb_s);
            for bi in 0..nb_s {
                let mut b1 = BlockQ8K::default();
                let mut b2 = BlockQ8K::default();
                b1.d = 0.015625f32 * ((t as f32) * 0.25 + (bi as f32) + 1.0);
                b2.d = b1.d;
                for j in 0..QK_K {
                    let pat = (t + bi + j) & 3;
                    b1.qs[j] = match pat {
                        0 => 127i8,
                        1 => -128i8,
                        2 => -127i8,
                        _ => 127i8,
                    };
                    b2.qs[j] = match pat {
                        0 => 127i8,
                        1 => -127i8,
                        2 => 127i8,
                        _ => -127i8,
                    };
                }
                for g in 0..16 {
                    let mut s1 = 0i16;
                    let mut s2 = 0i16;
                    for k in 0..16 {
                        s1 += b1.qs[g * 16 + k] as i16;
                        s2 += b2.qs[g * 16 + k] as i16;
                    }
                    b1.bsums[g] = s1;
                    b2.bsums[g] = s2;
                }
                v1.push(b1);
                v2.push(b2);
            }
            y_ext_iq1m.push(v1);
            y_ext_iq2.push(v2);
        }

        for &(ty, nolut) in &[
            (GgmlType::IQ1_M, false),
            (GgmlType::IQ1_M, true),
            (GgmlType::IQ2_XXS, false),
            (GgmlType::IQ2_XS, false),
        ] {
            let (raw, _rb) = make_random_iq_mat(ty, nrows_s, nb_s, &mut rng);
            let r4 = AlignedR4Buf::from_raw_ext(ty, &raw, nrows_s, nb_s, nolut);
            let y_src = if ty == GgmlType::IQ1_M {
                &y_ext_iq1m
            } else {
                &y_ext_iq2
            };
            let mut out_m1 = vec![-777.0f32; nrows_s];
            let mut out_m1_sc = vec![0.0f32; nrows_s];
            matmul_r4_m1_ext(ty, &r4, nb_s, 0, nrows_s, &y_src[0], &mut out_m1, nolut);
            matmul_r4_scalar_ext(
                ty,
                &r4,
                nb_s,
                0,
                nrows_s,
                &y_src[0],
                1,
                &mut out_m1_sc,
                nrows_s,
                nolut,
            );
            for r in 0..nrows_s {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (100 + r) as u64,
                    out_m1[r].to_bits() == out_m1_sc[r].to_bits(),
                    "Wave D9 extreme Q8K matmul_r4_m1_ext matches scalar bit-exact (zero i16 saturation)",
                    || format!("{ty:?} nolut={nolut} r={r} got={} sc={}", out_m1[r], out_m1_sc[r]),
                )?;
            }
            for &m in ms_s {
                let mut packed = vec![BlockQ8K::default(); nb_s * m];
                for bi in 0..nb_s {
                    for t in 0..m {
                        packed[bi * m + t] = y_src[t][bi];
                    }
                }
                let mut out_p = vec![-555.0f32; m * nrows_s];
                let mut out_s = vec![0.0f32; m * nrows_s];
                matmul_r4_packed_ext(
                    ty,
                    &r4,
                    nb_s,
                    0,
                    nrows_s,
                    &packed,
                    m,
                    &mut out_p,
                    nrows_s,
                    nolut,
                );
                matmul_r4_scalar_ext(
                    ty,
                    &r4,
                    nb_s,
                    0,
                    nrows_s,
                    &packed,
                    m,
                    &mut out_s,
                    nrows_s,
                    nolut,
                );
                for idx in 0..(m * nrows_s) {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 10) | idx) as u64,
                        out_p[idx].to_bits() == out_s[idx].to_bits(),
                        "Wave D9 extreme Q8K matmul_r4_packed_ext matches scalar bit-exact (zero i16 saturation)",
                        || format!("{ty:?} nolut={nolut} M={m} idx={idx} got={} sc={}", out_p[idx], out_s[idx]),
                    )?;
                }
                if !nolut {
                    if let Some((out_g, out_ns)) =
                        avx512_r4_gather_vs_scalar(ty, &r4, nb_s, nrows_s, &packed, m)
                    {
                        for idx in 0..out_g.len() {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                ((m << 12) | idx) as u64,
                                out_g[idx].to_bits() == out_ns[idx].to_bits()
                                    && out_g[idx].to_bits() == out_s[idx].to_bits(),
                                "Wave D9 extreme Q8K GATHER={true,false} matches scalar bit-exact",
                                || format!("{ty:?} M={m} idx={idx} g={} ns={} sc={}", out_g[idx], out_ns[idx], out_s[idx]),
                            )?;
                        }
                    }
                }
                checks += 1;
            }
        }
    }

    Ok((checks, iota_len))
}

pub(super) fn run_cpu_iq_pool_iota_check(
    seed: u64,
    len: usize,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "cpu_iq_packed_r4_nolut_gather_and_pool_diff";
    let (after_bg, after_fg) = pool.run_bg_and_fg_iota_test(len);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        after_bg.len() == len
            && after_fg.len() == len
            && (0..len).all(|i| after_bg[i] == i * 3 + 7 && after_fg[i] == i * 3 + 8),
        "Dsv41CpuPool bg workers + fg parallel_for exact iota",
        || format!("len={len}"),
    )?;
    Ok(1)
}

pub(super) fn run_dsv41_w4_4row_raw_iq_and_q2k_r4_f64_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w4_4row_raw_iq_and_q2k_r4_f64_diff";
    let mut rng = SimRng::new(seed ^ 0xD544_000D);
    let mut checks = 0u64;

    const IQ_ALL: [GgmlType; 8] = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::Q3_K,
        GgmlType::MXFP4,
    ];
    let iq_types: &[GgmlType] = if is_heavy {
        &IQ_ALL
    } else {
        let idx = (seed as usize) % IQ_ALL.len();
        &IQ_ALL[idx..idx + 1]
    };
    let nb = if is_heavy { 3usize } else { 1usize };
    let n = nb * QK_K;
    let nrows = if is_heavy { 13usize } else { 5usize };
    let m_list: &[usize] = if is_heavy {
        &[1, 2, 3, 4, 8]
    } else {
        &[1, 2]
    };
    let max_m = *m_list.iter().max().unwrap();

    let mut y_vecs = Vec::with_capacity(max_m);
    for _ in 0..max_m {
        let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.4)).collect();
        let mut q = vec![BlockQ8K::default(); nb];
        quantize_row_q8_k(&x, &mut q);
        y_vecs.push(q);
    }

    let ranges: &[(usize, usize)] = if is_heavy {
        &[
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
            (0, 7),
            (0, 8),
            (1, 9),
            (2, 13),
            (0, 13),
        ]
    } else {
        &[(0, 4), (0, 5)]
    };

    for &ty in iq_types {
        let (mat, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
        let mut f64_oracle = vec![0.0f64; max_m * nrows];
        let mut scalar_ref = vec![0.0f32; max_m * nrows];
        for r in 0..nrows {
            let row = &mat[r * rb..(r + 1) * rb];
            let w_f64 = match ty {
                GgmlType::IQ1_M => independent_dequant_iq1_m_f64(row, nb),
                GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(row, nb),
                GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(row, nb),
                GgmlType::IQ2_S => independent_dequant_iq2_s_f64(row, nb),
                GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(row, nb),
                GgmlType::IQ3_S => independent_dequant_iq3_s_f64(row, nb),
                GgmlType::Q3_K => independent_dequant_q3_k_f64(row, nb),
                GgmlType::MXFP4 => independent_dequant_mxfp4_f64(row, nb),
                _ => unreachable!(),
            };
            for t in 0..max_m {
                f64_oracle[t * nrows + r] = dot_f64_with_q8k(&w_f64, &y_vecs[t]);
                scalar_ref[t * nrows + r] = match ty {
                    GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ3_S => dot_iq3_s_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::Q3_K => dot_q3_k_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::MXFP4 => dot_mxfp4_q8_k_scalar(row, &y_vecs[t]),
                    _ => unreachable!(),
                };
            }
        }

        for &(r0, r1) in ranges {
            let mut out_m1 = vec![-555.0f32; r1 - r0];
            matmul_rows_m1_slice(ty, &mat, rb, r0, r1, &y_vecs[0], &mut out_m1);
            for r in r0..r1 {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((r0 << 8) | (r1 << 4) | r) as u64,
                    &format!("{ty:?} 4-row matmul_rows_m1_slice vs independent f64 oracle"),
                    out_m1[r - r0] as f64,
                    f64_oracle[r],
                    1e-3,
                    1e-4,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((r0 << 8) | (r1 << 4) | r) as u64,
                    &format!("{ty:?} 4-row matmul_rows_m1_slice vs scalar Q8K"),
                    out_m1[r - r0] as f64,
                    scalar_ref[r] as f64,
                    1e-4,
                    1e-4,
                )?;
            }
        }

        for &m in m_list {
            let mut packed = vec![BlockQ8K::default(); nb * m];
            for i in 0..nb {
                for t in 0..m {
                    packed[i * m + t] = y_vecs[t][i];
                }
            }
            let y_refs: Vec<&[BlockQ8K]> = y_vecs[..m].iter().map(|v| v.as_slice()).collect();
            let mut out_mt = vec![0.0f32; m * nrows];
            let mut out_pk = vec![0.0f32; m * nrows];
            matmul_rows_mt(ty, &mat, rb, 0, nrows, &y_refs, &mut out_mt, nrows);
            matmul_rows_packed(ty, &mat, rb, 0, nrows, &packed, nb, m, &mut out_pk, nrows);
            for t in 0..m {
                for r in 0..nrows {
                    let idx = t * nrows + r;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 10) | idx) as u64,
                        &format!("{ty:?} 4-row matmul_rows_mt vs independent f64 oracle"),
                        out_mt[idx] as f64,
                        f64_oracle[idx],
                        1e-3,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 10) | idx) as u64,
                        &format!("{ty:?} 4-row matmul_rows_packed vs independent f64 oracle"),
                        out_pk[idx] as f64,
                        f64_oracle[idx],
                        1e-3,
                        1e-4,
                    )?;
                }
            }

            if let Some((out_g1, out_s1, out_gp)) =
                avx512_raw_gather_vs_scalar(ty, &mat, rb, nrows, &y_vecs[0], &packed, nb, m)
            {
                for r in 0..nrows {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 8) | r) as u64,
                        out_g1[r].to_bits() == out_s1[r].to_bits(),
                        "4-row zero-vpmulld AVX-512 raw gather vs scalar-LUT m1 bit-exact",
                        || format!("{ty:?} nrows={nrows} r={r} g={} s={}", out_g1[r], out_s1[r]),
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 8) | r) as u64,
                        &format!("{ty:?} 4-row raw gather m1 vs f64 oracle"),
                        out_g1[r] as f64,
                        f64_oracle[r],
                        1e-3,
                        1e-4,
                    )?;
                }
                for t in 0..m {
                    for r in 0..nrows {
                        let idx = t * nrows + r;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((m << 10) | idx) as u64,
                            &format!("{ty:?} raw gather packed vs f64 oracle"),
                            out_gp[idx] as f64,
                            f64_oracle[idx],
                            1e-3,
                            1e-4,
                        )?;
                    }
                }
            }
        }
        checks += 2;
    }

    let q2_nrows: &[usize] = if is_heavy && exhaustive {
        &[1, 2, 3, 4, 5, 7, 13]
    } else if is_heavy {
        &[2, 5, 13]
    } else {
        &[5]
    };
    let q2_ms: &[usize] = if is_heavy {
        &[1, 2, 3, 4, 8]
    } else {
        &[2, 3]
    };
    let q2_nb = if is_heavy { 3usize } else { 1usize };
    let q2_k = q2_nb * QK_K;
    let q2_max_m = *q2_ms.iter().max().unwrap();
    let mut q2_ys = Vec::with_capacity(q2_max_m);
    for _ in 0..q2_max_m {
        let x: Vec<f32> = (0..q2_k).map(|_| rng.signed_f32(2.0)).collect();
        let mut q = vec![BlockQ8K::default(); q2_nb];
        quantize_row_q8_k(&x, &mut q);
        q2_ys.push(q);
    }

    for &nr in q2_nrows {
        let row_bytes = q2_nb * BLOCK_Q2_K_BYTES;
        let raw = make_random_q2_k_bytes(nr, q2_nb, &mut rng);
        let r4 = repack_q2_k_r4_safe(&raw, nr, q2_nb);
        let mut f64_ref = vec![0.0f64; q2_max_m * nr];
        for r in 0..nr {
            let w_f64 =
                independent_dequant_q2_k_f64(&raw[r * row_bytes..(r + 1) * row_bytes], q2_nb);
            for t in 0..q2_max_m {
                f64_ref[t * nr + r] = dot_f64_with_q8k(&w_f64, &q2_ys[t]);
            }
        }
        for &m in q2_ms {
            let mut y_packed = vec![BlockQ8K::default(); q2_nb * m];
            for i in 0..q2_nb {
                for t in 0..m {
                    y_packed[i * m + t] = q2_ys[t][i];
                }
            }
            let mut out_r4 = vec![0.0f32; m * nr];
            let mut out_sc = vec![0.0f32; m * nr];
            matmul_q2_k_r4_packed_safe(&r4, q2_nb, 0, nr, &y_packed, m, &mut out_r4, nr);
            matmul_q2_k_r4_scalar_safe(&r4, q2_nb, 0, nr, &y_packed, m, &mut out_sc, nr);
            for t in 0..m {
                for r in 0..nr {
                    let idx = t * nr + r;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((nr << 10) | (m << 6) | idx) as u64,
                        "dspark matmul_q2_k_r4 packed vs independent f64 oracle",
                        out_r4[idx] as f64,
                        f64_ref[idx],
                        1e-3,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((nr << 10) | (m << 6) | idx) as u64,
                        "dspark matmul_q2_k_r4 packed vs r4 scalar",
                        out_r4[idx] as f64,
                        out_sc[idx] as f64,
                        1e-4,
                        1e-4,
                    )?;
                }
            }
        }
        checks += 1;
    }

    Ok(checks)
}

pub(super) fn run_dsv41_wave_d3_mxfp4_q3k_f64_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_wave_d3_mxfp4_q3k_f64_diff";
    let mut rng = SimRng::new(seed ^ 0xD54D_3001);
    let mut checks = 0u64;

    if exhaustive {
        let mxfp4_src = include_str!("../../../ti-dsv41/src/cpu_iq/avx512/mxfp4.rs");
        let q3k_src = include_str!("../../../ti-dsv41/src/cpu_iq/avx512/q3_k.rs");
        let dspark_src = concat!(
            include_str!("../../../ti-dsv41/src/dspark/runner/mod.rs"),
            include_str!("../../../ti-dsv41/src/dspark/runner/draft.rs"),
            include_str!("../../../ti-dsv41/src/dspark/runner/ops.rs"),
        );
        let cu_src = ti_dsv41::ptx::DSV41_CUDA_SRC;
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            mxfp4_src.contains("fn split_q8k(")
                && mxfp4_src.contains("_mm512_shuffle_i32x4::<0x88>")
                && mxfp4_src.contains("_mm512_shuffle_i32x4::<0xDD>")
                && mxfp4_src.contains("fn matmul_mxfp4_raw_mt<const M: usize>")
                && mxfp4_src.contains("_mm_prefetch(pf.add(512), _MM_HINT_T0)")
                && mxfp4_src.contains("_mm_prefetch(pf.add(128), _MM_HINT_T0)")
                && q3k_src.contains("fn matmul_q3_k_raw_mt<const M: usize>")
                && q3k_src.contains("fn prefetch_q3_k_raw(")
                && q3k_src.contains("fn prefetch_q3_k_r4(")
                && dspark_src.contains("m.function(\"k_gemv_bf16_f32_m1_add\")?")
                && dspark_src.contains("m.function(\"k_gemv_q6_k_q8_1_mt_2rows\")?")
                && dspark_src.contains("fn matmul_bf16_m1_add(")
                && dspark_src.contains("let can_lazy_head =")
                && dspark_src.contains("BlockMxfp4R4")
                && cu_src.contains("k_gemv_bf16_f32_m1_add(")
                && cu_src.contains("k_gemv_q6_k_q8_1_mt_2rows("),
            "Wave D3 pins ZMM MXFP4 rewrite, 9-line T0 R4 / 3-line T0 raw prefetch, Q3_K/MXFP4 raw_mt M=2..6, and DSpark BF16/Q6_K CUDA wiring",
            || "missing Wave D3 kernel or DSpark wiring markers".to_string(),
        )?;
        checks += 1;
    }

    let nb_list: &[usize] = if is_heavy && exhaustive {
        &[1, 3, 7, 9]
    } else if is_heavy {
        &[1, 7]
    } else {
        &[2]
    };
    let nrows_list: &[usize] = if is_heavy && exhaustive {
        &[1, 2, 3, 5, 8, 13]
    } else if is_heavy {
        &[3, 9]
    } else {
        &[5]
    };
    let ms: &[usize] = if is_heavy {
        &[1, 2, 3, 4, 5, 6, 7, 8, 9]
    } else {
        &[1, 2, 3, 5, 6]
    };
    let max_m = 9usize;

    for &nb in nb_list {
        let k = nb * QK_K;
        let mut y_vecs = Vec::with_capacity(max_m);
        for _ in 0..max_m {
            let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(1.5)).collect();
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_vecs.push(q);
        }

        for ty in [GgmlType::MXFP4, GgmlType::Q3_K] {
            for &nrows in nrows_list {
                let (mut raw, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
                if ty == GgmlType::MXFP4 {
                    let edge_e: [u8; 8] = [0, 1, 2, 120, 125, 127, 128, 130];
                    for sb in 0..8 {
                        raw[sb * 17] = edge_e[(sb + (seed as usize)) & 7];
                    }
                }
                let r4 = AlignedR4Buf::from_raw(ty, &raw, nrows, nb);

                let mut f64_oracle = vec![0.0f64; max_m * nrows];
                for r in 0..nrows {
                    let row = &raw[r * rb..(r + 1) * rb];
                    let w_f64 = match ty {
                        GgmlType::MXFP4 => independent_dequant_mxfp4_f64(row, nb),
                        GgmlType::Q3_K => independent_dequant_q3_k_f64(row, nb),
                        _ => unreachable!(),
                    };
                    for t in 0..max_m {
                        f64_oracle[t * nrows + r] = dot_f64_with_q8k(&w_f64, &y_vecs[t]);
                    }
                }

                for &m in ms {
                    let mut packed = vec![BlockQ8K::default(); nb * m];
                    for i in 0..nb {
                        for t in 0..m {
                            packed[i * m + t] = y_vecs[t][i];
                        }
                    }

                    let mut out_raw = vec![-321.0f32; m * nrows];
                    let mut out_r4 = vec![-654.0f32; m * nrows];
                    let mut out_sc = vec![0.0f32; m * nrows];
                    matmul_rows_packed(ty, &raw, rb, 0, nrows, &packed, nb, m, &mut out_raw, nrows);
                    matmul_r4_packed(ty, &r4, nb, 0, nrows, &packed, m, &mut out_r4, nrows);
                    matmul_r4_scalar(ty, &r4, nb, 0, nrows, &packed, m, &mut out_sc, nrows);

                    let mut raw_err_sq = 0.0f64;
                    let mut r4_err_sq = 0.0f64;
                    let mut ref_sq = 0.0f64;
                    for t in 0..m {
                        for r in 0..nrows {
                            let idx = t * nrows + r;
                            let ref_v = f64_oracle[idx];
                            let raw_v = out_raw[idx];
                            let r4_v = out_r4[idx];
                            let sc_v = out_sc[idx];

                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                ((nb << 16) | (m << 10) | idx) as u64,
                                r4_v.to_bits() == sc_v.to_bits(),
                                "Wave D3 matmul_r4_packed matches matmul_r4_scalar bit-exact",
                                || {
                                    format!(
                                        "{ty:?} nb={nb} nrows={nrows} M={m} t={t} r={r} r4={r4_v} sc={sc_v}"
                                    )
                                },
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                ((nb << 16) | (m << 10) | idx) as u64,
                                &format!("Wave D3 {ty:?} raw M={m} vs pure-f64 oracle"),
                                raw_v as f64,
                                ref_v,
                                1e-3,
                                1e-4,
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                ((nb << 16) | (m << 10) | idx) as u64,
                                &format!("Wave D3 {ty:?} R4 M={m} vs pure-f64 oracle"),
                                r4_v as f64,
                                ref_v,
                                1e-3,
                                1e-4,
                            )?;
                            let dr = (raw_v as f64) - ref_v;
                            let d4 = (r4_v as f64) - ref_v;
                            raw_err_sq += dr * dr;
                            r4_err_sq += d4 * d4;
                            ref_sq += ref_v * ref_v;
                        }
                    }
                    let denom = ref_sq.max(1e-18);
                    let raw_rel_l2 = (raw_err_sq / denom).sqrt();
                    let r4_rel_l2 = (r4_err_sq / denom).sqrt();
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((nb << 12) | (nrows << 6) | m) as u64,
                        raw_rel_l2 <= 1e-4 && r4_rel_l2 <= 1e-4,
                        "Wave D3 raw and R4 MXFP4/Q3_K outputs satisfy rel_l2 <= 1e-4 vs pure-f64 oracle",
                        || {
                            format!(
                                "{ty:?} nb={nb} nrows={nrows} M={m} raw_rel_l2={raw_rel_l2:.3e} r4_rel_l2={r4_rel_l2:.3e}"
                            )
                        },
                    )?;

                    if nrows >= 4 && (m == 1 || m == 2 || m == 5 || m == 6) {
                        let r0 = 1usize;
                        let r1 = nrows - 1;
                        let mut sub_raw = vec![-888.0f32; m * nrows];
                        matmul_rows_packed(
                            ty,
                            &raw,
                            rb,
                            r0,
                            r1,
                            &packed,
                            nb,
                            m,
                            &mut sub_raw,
                            nrows,
                        );
                        for t in 0..m {
                            for r in 0..nrows {
                                let idx = t * nrows + r;
                                if (r0..r1).contains(&r) {
                                    let got = sub_raw[idx];
                                    let full = out_raw[idx];
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        seed,
                                        ((m << 10) | idx) as u64,
                                        got.to_bits() == full.to_bits(),
                                        "Wave D3 raw matmul_rows_packed subrange matches full slice bit-exact",
                                        || {
                                            format!(
                                                "{ty:?} nb={nb} nrows={nrows} M={m} t={t} r={r} got={got} full={full}"
                                            )
                                        },
                                    )?;
                                } else {
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        seed,
                                        ((m << 10) | idx) as u64,
                                        sub_raw[idx] == -888.0,
                                        "Wave D3 raw matmul_rows_packed subrange zero out-of-range clobber",
                                        || {
                                            format!(
                                                "{ty:?} nb={nb} nrows={nrows} M={m} t={t} r={r} got={}",
                                                sub_raw[idx]
                                            )
                                        },
                                    )?;
                                }
                            }
                        }
                    }
                    checks += 1;
                }
            }
        }
    }

    Ok(checks)
}
