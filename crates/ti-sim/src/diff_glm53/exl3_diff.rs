use std::collections::BTreeMap;

use ti_format::safetensors::{
    write_safetensors_bytes, SafetensorsDtype, SafetensorsModel, SafetensorsWriteEntry,
};
use ti_glm53::exl3_cpu::{
    apply_lowrank_residual_bf16, eval_matrix_view_cpu, exl3_fused_gate_up_silu_swizzled,
    exl3_linear_forward_raw, exl3_linear_forward_raw_scalar_reference,
    exl3_linear_forward_swizzled, exl3_trellis_matmul_raw, exl3_trellis_matmul_raw_scalar,
    exl3_trellis_matmul_swizzled, exl3_trellis_matmul_swizzled_scalar, fp8_e4m3_block128_matvec,
    fp8_e4m3_block128_matvec_scalar, fwht128_inplace, int8_g64_matvec, int8_g64_matvec_scalar,
    mxfp8_matvec, mxfp8_matvec_scalar,
};
use ti_glm53::exl3_loader::{Exl3ModelMap, Exlr8Manifest, Glm53MatrixSpec, TRELLIS_MUL1_MAGIC};
use ti_glm53::exl3_math::{
    decode_codebook_f16_bits, decode_codebook_f32, decode_exlr8_in_major_unit_f32,
    decode_exlr8_out_major_unit_f32, decode_mcg_e4m3_u8, decode_mcg_f16_bits,
    decode_mul1_e4m3_u8, decode_mul1_f16_bits, decode_mxfp8_row_scalar,
    decode_pair_codebook_f16_bits, decode_pair_codebook_f32, decode_pmul1x_e4m3_u8,
    decode_trellis_tile_f32, fwht128_inplace_scalar, mul1_byte_sum, mul1_f16_signed_int,
    pack_trellis_tile_from_states, pack_trellis_tile_from_steps, pmul1x_byte_sums,
    read_trellis_pair_state_u20, read_trellis_state_u16, swizzle_trellis_tiles_8band,
    unpack_trellis_tile_states, unswizzle_trellis_tiles_8band, TrellisCodebook, E4M3_TO_F16_BITS,
    E4M3_TO_F32, E8M0_TO_F32, MUL1_E4M3_F16_BITS, MUL1_E4M3_F32, MUL1_E4M3_U8, MUL1_F16_BITS,
    MUL1_F16_EXACT_F32, MUL1_F32, TENSOR_CORE_PERM, TENSOR_CORE_PERM_INV,
};

use crate::harness::{check_invariant, SimFailure, SimRng, TempFileGuard};

use super::exl3_oracle::{
    oracle_decode_trellis_tile_kn_f64, oracle_e4m3_to_f64, oracle_e8m0_to_f64,
    oracle_exlr8_reorder_unit_in_major_to_kn, oracle_exlr8_reorder_unit_out_major_to_kn,
    oracle_f16_bits_to_f64, oracle_f64_to_e4m3_rne_sat, oracle_f64_to_f16_bits_rne,
    oracle_format_md_synthetic_tile_bytes, oracle_format_md_tile_sha256_prefix,
    oracle_fp8_e4m3_block128_matvec_f64, oracle_fused_gate_up_silu_f64, oracle_fwht128_f64,
    oracle_int8_g64_matvec_f64, oracle_lowrank_residual_f64, oracle_mcg_f64,
    oracle_mul1_e4m3_from_t, oracle_mul1_f16_bits_from_t, oracle_mul1_f16_exact_from_t,
    oracle_mul1_t, oracle_mxfp8_matvec_f64, oracle_pmul1x_sums, oracle_sha256_hex,
    oracle_swizzle_8band_bytes, oracle_tile_local_kn, oracle_trellis_dense_w_nk_f64,
    oracle_trellis_matvec_f64, oracle_trellis_read_q16_bytes, oracle_trellis_read_w20_bytes,
    oracle_trellis_reconstruct_t_nk_f64, oracle_trellis_tt_x_f64, OracleCodebook,
    OracleTrellisCode, FORMAT_MD_SHA256_MCG_E4M3, FORMAT_MD_SHA256_MCG_F16,
    FORMAT_MD_SHA256_MUL1_E4M3, FORMAT_MD_SHA256_MUL1_F16, FORMAT_MD_SHA256_MUL1_F16_I16,
    FORMAT_MD_TILE_MCG_F16_K6, FORMAT_MD_TILE_MCG_K2, FORMAT_MD_TILE_MCG_K3, FORMAT_MD_TILE_MCG_K4,
    FORMAT_MD_TILE_MUL1_F16_K6, FORMAT_MD_TILE_MUL1_K2, FORMAT_MD_TILE_MUL1_K3,
    FORMAT_MD_TILE_MUL1_K4, FORMAT_MD_TILE_PMUL1X_F16_K6, FORMAT_MD_TILE_PMUL1X_K4,
    ORACLE_MUL1_MAX_T,
};
use super::{rel_l2_f64, SUITE};

const BITS_ALL: [u8; 5] = [2, 3, 4, 6, 8];
const SINGLE_CODEBOOKS: [(TrellisCodebook, OracleTrellisCode); 6] = [
    (TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
    (TrellisCodebook::Mul1F16Exact, OracleTrellisCode::Mul1F16Exact),
    (TrellisCodebook::Mul1F16, OracleTrellisCode::Mul1F16Hfma),
    (TrellisCodebook::Mcg, OracleTrellisCode::Mcg),
    (TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3),
    (TrellisCodebook::ThreeInst, OracleTrellisCode::ThreeInst),
];
const ALL_CODEBOOKS: [(TrellisCodebook, OracleTrellisCode); 8] = [
    (TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
    (TrellisCodebook::Mul1F16Exact, OracleTrellisCode::Mul1F16Exact),
    (TrellisCodebook::Mul1F16, OracleTrellisCode::Mul1F16Hfma),
    (TrellisCodebook::Mcg, OracleTrellisCode::Mcg),
    (TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3),
    (TrellisCodebook::ThreeInst, OracleTrellisCode::ThreeInst),
    (TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
    (TrellisCodebook::Pmul1xF16, OracleTrellisCode::Pmul1xF16Exact),
];
const F32_TOL: f64 = 1e-4;

fn f16_is_nan(bits: u16) -> bool {
    (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0
}

fn f32_matches_f64_exact(got: f32, expected: f64) -> bool {
    if expected.is_nan() {
        return got.is_nan();
    }
    (expected as f32).to_bits() == got.to_bits() && (got as f64) == expected
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

fn random_trellis_bytes(rng: &mut SimRng, k: usize, n: usize, bits: u8) -> Vec<u8> {
    let mut raw = vec![0u8; (k / 16) * (n / 16) * 32 * (bits as usize)];
    rng.fill_bytes(&mut raw);
    raw
}

fn random_sign_scale_f16(rng: &mut SimRng, len: usize) -> (Vec<u16>, Vec<f32>, Vec<f64>) {
    let mut bits = Vec::with_capacity(len);
    for _ in 0..len {
        let mag = 0.5 + rng.next_f64();
        let v = if rng.chance(1, 2) { -mag } else { mag };
        bits.push(oracle_f64_to_f16_bits_rne(v));
    }
    let f64s: Vec<f64> = bits.iter().map(|&b| oracle_f16_bits_to_f64(b)).collect();
    let f32s: Vec<f32> = f64s.iter().map(|&v| v as f32).collect();
    (bits, f32s, f64s)
}

fn random_x(rng: &mut SimRng, len: usize) -> Vec<f32> {
    (0..len).map(|_| rng.signed_f32(1.0)).collect()
}

fn u16_le_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn f32_slice_sha256_prefix16(vals: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    oracle_sha256_hex(&bytes)[..16].to_string()
}

pub fn run_exl3_static_tables_diff() -> Result<u64, SimFailure> {
    let scenario = "exl3_static_tables";
    let seed = 0u64;
    let mut checks = 0u64;

    let mut e4m3_bad = Vec::new();
    for code in 0..=255u8 {
        let v = oracle_e4m3_to_f64(code);
        let ok = if v.is_nan() {
            E4M3_TO_F32[code as usize].is_nan() && f16_is_nan(E4M3_TO_F16_BITS[code as usize])
        } else {
            f32_matches_f64_exact(E4M3_TO_F32[code as usize], v)
                && E4M3_TO_F16_BITS[code as usize] == oracle_f64_to_f16_bits_rne(v)
        };
        if !ok {
            e4m3_bad.push(code);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        e4m3_bad.is_empty(),
        "E4M3_TO_F32 / E4M3_TO_F16_BITS bit-exact vs independent E4M3FN lattice over all 256 codes",
        || format!("bad_codes={e4m3_bad:?}"),
    )?;
    checks += 1;

    let mut e8m0_bad = Vec::new();
    for code in 0..=255u8 {
        let v = oracle_e8m0_to_f64(code);
        let got = E8M0_TO_F32[code as usize];
        let ok = if v.is_nan() {
            got.is_nan()
        } else {
            f32_matches_f64_exact(got, v)
        };
        if !ok {
            e8m0_bad.push(code);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        e8m0_bad.is_empty(),
        "E8M0_TO_F32 bit-exact vs independent OCP MXFP8 E8M0 scale table over all 256 codes",
        || format!("bad_codes={e8m0_bad:?}"),
    )?;
    checks += 1;

    let mut mul1_bad = Vec::new();
    for t in 0..=ORACLE_MUL1_MAX_T {
        let f16_bits = oracle_mul1_f16_bits_from_t(t);
        let exact_v = oracle_mul1_f16_exact_from_t(t);
        let (e4m3, e4m3_f16_bits, e4m3_v) = oracle_mul1_e4m3_from_t(t);
        let ok = MUL1_F16_BITS[t] == f16_bits
            && f32_matches_f64_exact(MUL1_F32[t], oracle_f16_bits_to_f64(f16_bits))
            && f32_matches_f64_exact(MUL1_F16_EXACT_F32[t], exact_v)
            && MUL1_E4M3_U8[t] == e4m3
            && MUL1_E4M3_F16_BITS[t] == e4m3_f16_bits
            && f32_matches_f64_exact(MUL1_E4M3_F32[t], e4m3_v);
        if !ok {
            mul1_bad.push(t);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        mul1_bad.is_empty(),
        "MUL1 F16/Exact/F32/E4M3 LUTs bit-exact vs independent oracle for every t in 0..=1020",
        || format!("n_bad={} first={:?}", mul1_bad.len(), mul1_bad.iter().take(8).collect::<Vec<_>>()),
    )?;
    checks += 1;

    let mut perm_ok = true;
    let mut seen = [false; 256];
    for idx in 0..256usize {
        let (lk, ln) = oracle_tile_local_kn(idx);
        let pos = lk * 16 + ln;
        perm_ok &= TENSOR_CORE_PERM[idx] as usize == pos
            && TENSOR_CORE_PERM_INV[pos] as usize == idx
            && !seen[pos];
        seen[pos] = true;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        perm_ok && seen.iter().all(|&s| s),
        "TENSOR_CORE_PERM / _INV match independent mma.m16n8k16 lane->(k,n) bijection",
        || "TENSOR_CORE_PERM mismatch".to_string(),
    )?;
    checks += 1;

    for (ci, &(cb, ocode)) in SINGLE_CODEBOOKS.iter().enumerate() {
        let ocb = OracleCodebook::new(ocode);
        let mut n_bad = 0usize;
        let mut first_bad: Option<u16> = None;
        for q in 0..=u16::MAX {
            let v = ocb.value(q);
            let ok = f32_matches_f64_exact(decode_codebook_f32(cb, q), v)
                && decode_codebook_f16_bits(cb, q) == oracle_f64_to_f16_bits_rne(v)
                && mul1_byte_sum(q) as usize == oracle_mul1_t(q)
                && mul1_f16_signed_int(q) as isize == (oracle_mul1_t(q) as isize - 510);
            if !ok {
                n_bad += 1;
                if first_bad.is_none() {
                    first_bad = Some(q);
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            n_bad == 0,
            "exhaustive 65,536-state single-element codebook decode bit-exact vs independent oracle",
            || format!("codebook={cb:?} n_bad={n_bad} first_bad={first_bad:?}"),
        )?;
        checks += 1;
    }

    let mut prod_mcg_f16 = Vec::with_capacity(65536 * 2);
    let mut prod_mcg_e4m3 = Vec::with_capacity(65536);
    let mut prod_mul1_f16 = Vec::with_capacity(65536 * 2);
    let mut prod_mul1_e4m3 = Vec::with_capacity(65536);
    let mut prod_mul1_i16 = Vec::with_capacity(65536 * 2);
    let mut ora_mcg_f16 = Vec::with_capacity(65536 * 2);
    let mut ora_mcg_e4m3 = Vec::with_capacity(65536);
    let mut ora_mul1_f16 = Vec::with_capacity(65536 * 2);
    let mut ora_mul1_e4m3 = Vec::with_capacity(65536);
    let mut ora_mul1_i16 = Vec::with_capacity(65536 * 2);
    for q in 0..=u16::MAX {
        prod_mcg_f16.extend_from_slice(&decode_mcg_f16_bits(q).to_le_bytes());
        prod_mcg_e4m3.push(decode_mcg_e4m3_u8(q));
        prod_mul1_f16.extend_from_slice(&decode_mul1_f16_bits(q).to_le_bytes());
        prod_mul1_e4m3.push(decode_mul1_e4m3_u8(q));
        prod_mul1_i16.extend_from_slice(&mul1_f16_signed_int(q).to_le_bytes());

        let mv = oracle_mcg_f64(q);
        ora_mcg_f16.extend_from_slice(&oracle_f64_to_f16_bits_rne(mv).to_le_bytes());
        ora_mcg_e4m3.push(oracle_f64_to_e4m3_rne_sat(mv));
        let t = oracle_mul1_t(q);
        ora_mul1_f16.extend_from_slice(&oracle_mul1_f16_bits_from_t(t).to_le_bytes());
        ora_mul1_e4m3.push(oracle_mul1_e4m3_from_t(t).0);
        ora_mul1_i16.extend_from_slice(&((t as i32 - 510) as i16).to_le_bytes());
    }
    let table_digests = [
        ("mcg_f16", oracle_sha256_hex(&prod_mcg_f16), oracle_sha256_hex(&ora_mcg_f16), FORMAT_MD_SHA256_MCG_F16),
        ("mcg_e4m3", oracle_sha256_hex(&prod_mcg_e4m3), oracle_sha256_hex(&ora_mcg_e4m3), FORMAT_MD_SHA256_MCG_E4M3),
        ("mul1_f16", oracle_sha256_hex(&prod_mul1_f16), oracle_sha256_hex(&ora_mul1_f16), FORMAT_MD_SHA256_MUL1_F16),
        ("mul1_e4m3", oracle_sha256_hex(&prod_mul1_e4m3), oracle_sha256_hex(&ora_mul1_e4m3), FORMAT_MD_SHA256_MUL1_E4M3),
        ("mul1_f16_i16", oracle_sha256_hex(&prod_mul1_i16), oracle_sha256_hex(&ora_mul1_i16), FORMAT_MD_SHA256_MUL1_F16_I16),
    ];
    for (ti, (name, prod_hex, ora_hex, expected_hex)) in table_digests.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            16 + ti as u64,
            prod_hex == expected_hex && ora_hex == expected_hex,
            "official exlr8/FORMAT.md 65,536-entry codebook SHA-256 matches both production and oracle",
            || format!("table={name} prod={prod_hex} ora={ora_hex} exp={expected_hex}"),
        )?;
        checks += 1;
    }

    let tile_vectors = [
        (2u8, TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3, FORMAT_MD_TILE_MCG_K2),
        (3u8, TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3, FORMAT_MD_TILE_MCG_K3),
        (4u8, TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3, FORMAT_MD_TILE_MCG_K4),
        (6u8, TrellisCodebook::Mcg, OracleTrellisCode::Mcg, FORMAT_MD_TILE_MCG_F16_K6),
        (2u8, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3, FORMAT_MD_TILE_MUL1_K2),
        (3u8, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3, FORMAT_MD_TILE_MUL1_K3),
        (4u8, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3, FORMAT_MD_TILE_MUL1_K4),
        (6u8, TrellisCodebook::Mul1F16Exact, OracleTrellisCode::Mul1F16Exact, FORMAT_MD_TILE_MUL1_F16_K6),
        (4u8, TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x, FORMAT_MD_TILE_PMUL1X_K4),
        (6u8, TrellisCodebook::Pmul1xF16, OracleTrellisCode::Pmul1xF16Exact, FORMAT_MD_TILE_PMUL1X_F16_K6),
    ];
    for (vi, &(bits, cb, ocode, expected_prefix)) in tile_vectors.iter().enumerate() {
        let raw = oracle_format_md_synthetic_tile_bytes(bits);
        let mut prod_vals = [0.0f32; 256];
        decode_trellis_tile_f32(&raw, bits, cb, &mut prod_vals).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 25 + vi as u64, "decode_trellis_tile_f32 FORMAT.md", e)
        })?;
        let prod_prefix = f32_slice_sha256_prefix16(&prod_vals);
        let ora_prefix = oracle_format_md_tile_sha256_prefix(bits, ocode);
        check_invariant(
            SUITE,
            scenario,
            seed,
            25 + vi as u64,
            prod_prefix == expected_prefix && ora_prefix == expected_prefix,
            "official exlr8/FORMAT.md synthetic tile SHA-256 prefix matches both production and oracle",
            || format!("bits={bits} cb={cb:?} prod={prod_prefix} ora={ora_prefix} exp={expected_prefix}"),
        )?;
        checks += 1;
    }

    let ocb_pm = OracleCodebook::new(OracleTrellisCode::Pmul1x);
    let ocb_pm16 = OracleCodebook::new(OracleTrellisCode::Pmul1xF16Exact);
    let mut pm_bad = 0usize;
    let mut first_pm_bad: Option<u32> = None;
    let special_w: [u32; 7] = [0x00000, 0x00001, 0x12345, 0x7FFFF, 0x80000, 0xBEEF5, 0xFFFFF];
    for w in special_w.into_iter().chain((0..4096u32).map(|i| (i * 257) & 0xF_FFFF)) {
        let (ps0, ps1) = pmul1x_byte_sums(w);
        let (os0, os1) = oracle_pmul1x_sums(w);
        let [pe0, pe1] = decode_pair_codebook_f32(TrellisCodebook::Pmul1x, w);
        let [pf0, pf1] = decode_pair_codebook_f32(TrellisCodebook::Pmul1xF16, w);
        let [ph0, ph1] = decode_pair_codebook_f16_bits(TrellisCodebook::Pmul1x, w);
        let [px0, px1] = decode_pair_codebook_f16_bits(TrellisCodebook::Pmul1xF16, w);
        let [pu0, pu1] = decode_pmul1x_e4m3_u8(w);
        let (oe0, oe1) = ocb_pm.value_pair(w);
        let (of0, of1) = ocb_pm16.value_pair(w);
        let ok = ps0 as usize == os0
            && ps1 as usize == os1
            && pu0 == oracle_mul1_e4m3_from_t(os0).0
            && pu1 == oracle_mul1_e4m3_from_t(os1).0
            && f32_matches_f64_exact(pe0, oe0)
            && f32_matches_f64_exact(pe1, oe1)
            && f32_matches_f64_exact(pf0, of0)
            && f32_matches_f64_exact(pf1, of1)
            && ph0 == oracle_f64_to_f16_bits_rne(oe0)
            && ph1 == oracle_f64_to_f16_bits_rne(oe1)
            && px0 == oracle_f64_to_f16_bits_rne(of0)
            && px1 == oracle_f64_to_f16_bits_rne(of1);
        if !ok {
            pm_bad += 1;
            if first_pm_bad.is_none() {
                first_pm_bad = Some(w);
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        pm_bad == 0,
        "20-bit pair codebooks pmul1x / pmul1x-f16 match independent oracle bit-exact",
        || format!("pm_bad={pm_bad} first={first_pm_bad:?}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_tile_bitstream_diff(seed: u64, rng: &mut SimRng) -> Result<u64, SimFailure> {
    let scenario = "exl3_tile_bitstream";
    let mut checks = 0u64;
    for (bi, &bits) in BITS_ALL.iter().enumerate() {
        let tile_bytes = 32 * (bits as usize);
        let mut tile = vec![0u8; tile_bytes];
        rng.fill_bytes(&mut tile);

        let mut read_ok = true;
        for idx in 0..256usize {
            read_ok &= read_trellis_state_u16(&tile, bits, idx).ok()
                == Some(oracle_trellis_read_q16_bytes(&tile, bits, idx));
        }
        let mut pair_ok = true;
        for p in 0..128usize {
            pair_ok &= read_trellis_pair_state_u20(&tile, bits * 2, p).ok()
                == Some(oracle_trellis_read_w20_bytes(&tile, bits, p));
        }
        let mut states = [0u16; 256];
        unpack_trellis_tile_states(&tile, bits, &mut states)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, bi as u64, "unpack_trellis_tile_states", e))?;
        let mut repacked = vec![0u8; tile_bytes];
        let pack_ok = pack_trellis_tile_from_states(&states, bits, &mut repacked).is_ok();
        let mask = ((1u16 << bits) - 1) as u8;
        let mut steps = [0u8; 256];
        for (dst, &s) in steps.iter_mut().zip(states.iter()) {
            *dst = (s as u8) & mask;
        }
        let mut repacked_steps = vec![0u8; tile_bytes];
        let steps_ok = pack_trellis_tile_from_steps(&steps, bits, &mut repacked_steps).is_ok();
        let mut bad_states = states;
        let flip_idx = rng.next_usize(256);
        bad_states[flip_idx] ^= 0x8000;
        let mut bad_out = vec![0u8; tile_bytes];
        let corrupt_rejected = pack_trellis_tile_from_states(&bad_states, bits, &mut bad_out).is_err();
        check_invariant(
            SUITE,
            scenario,
            seed,
            bi as u64,
            read_ok
                && pair_ok
                && pack_ok
                && repacked == tile
                && steps_ok
                && repacked_steps == tile
                && corrupt_rejected
                && read_trellis_state_u16(&tile[..tile_bytes - 2], bits, 0).is_err()
                && read_trellis_state_u16(&tile, bits, 256).is_err()
                && read_trellis_pair_state_u20(&tile, bits * 2, 128).is_err(),
            "LE u32 MSB-first ring bitstream (16-bit single + 20-bit pair) round-trips bit-exact vs oracle",
            || {
                format!(
                    "bits={bits} read_ok={read_ok} pair_ok={pair_ok} pack_ok={pack_ok} corrupt_rejected={corrupt_rejected}"
                )
            },
        )?;
        checks += 1;

        for (ci, &(cb, ocode)) in ALL_CODEBOOKS.iter().enumerate() {
            let mut got = [0.0f32; 256];
            decode_trellis_tile_f32(&tile, bits, cb, &mut got)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + bi as u64, "decode_trellis_tile_f32", e))?;
            let exp = oracle_decode_trellis_tile_kn_f64(&tile, bits, &OracleCodebook::new(ocode));
            let n_bad = got
                .iter()
                .zip(exp.iter())
                .filter(|(g, e)| !f32_matches_f64_exact(**g, **e))
                .count();
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + (bi * ALL_CODEBOOKS.len() + ci) as u64,
                n_bad == 0,
                "decode_trellis_tile_f32 places every (k,n) element bit-exact vs oracle lane mapping",
                || format!("bits={bits} codebook={cb:?} n_bad={n_bad}"),
            )?;
            checks += 1;
        }
    }

    let u_bits = BITS_ALL[seed as usize % BITS_ALL.len()];
    let (u_cb, u_ocode) = ALL_CODEBOOKS[(seed as usize / 5) % ALL_CODEBOOKS.len()];
    let k_out = 256usize;
    let out_unit = random_trellis_bytes(rng, k_out, 128, u_bits);
    let mut got_out = vec![0.0f32; k_out * 128];
    decode_exlr8_out_major_unit_f32(&out_unit, k_out, u_bits, u_cb, &mut got_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 80, "decode_exlr8_out_major_unit_f32", e))?;
    let kn_out = oracle_exlr8_reorder_unit_out_major_to_kn(&out_unit, k_out, 128, u_bits);
    let exp_out_nk = oracle_trellis_reconstruct_t_nk_f64(&kn_out, k_out, 128, u_bits, u_ocode);
    let mut out_bad = 0usize;
    for kk in 0..k_out {
        for nn in 0..128usize {
            if !f32_matches_f64_exact(got_out[kk * 128 + nn], exp_out_nk[nn * k_out + kk]) {
                out_bad += 1;
            }
        }
    }

    let n_in = 256usize;
    let in_unit = random_trellis_bytes(rng, 128, n_in, u_bits);
    let mut got_in = vec![0.0f32; 128 * n_in];
    decode_exlr8_in_major_unit_f32(&in_unit, n_in, u_bits, u_cb, &mut got_in)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 81, "decode_exlr8_in_major_unit_f32", e))?;
    let kn_in = oracle_exlr8_reorder_unit_in_major_to_kn(&in_unit, 128, n_in, u_bits);
    let exp_in_nk = oracle_trellis_reconstruct_t_nk_f64(&kn_in, 128, n_in, u_bits, u_ocode);
    let mut in_bad = 0usize;
    for kk in 0..128usize {
        for nn in 0..n_in {
            if !f32_matches_f64_exact(got_in[kk * n_in + nn], exp_in_nk[nn * 128 + kk]) {
                in_bad += 1;
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        82,
        out_bad == 0 && in_bad == 0,
        "EXLR8 out_major and in_major 128-unit tile decoders match independent oracle bit-exact",
        || format!("bits={u_bits} cb={u_cb:?} out_bad={out_bad} in_bad={in_bad}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_trellis_matvec_diff(seed: u64, rng: &mut SimRng) -> Result<u64, SimFailure> {
    let scenario = "exl3_trellis_matvec";
    let mut checks = 0u64;
    let k = 128usize;
    let n = 128usize;

    for (bi, &bits) in BITS_ALL.iter().enumerate() {
        let raw = random_trellis_bytes(rng, k, n, bits);
        let (_, suh32, suh64) = random_sign_scale_f16(rng, k);
        let (_, svh32, svh64) = random_sign_scale_f16(rng, n);
        let x = random_x(rng, k);
        let x64 = to_f64(&x);

        let sw = swizzle_trellis_tiles_8band(&raw, k, n, bits)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, bi as u64, "swizzle_trellis_tiles_8band", e))?;
        let sw_exp = oracle_swizzle_8band_bytes(&raw, k / 16, n / 16, bits);
        let unsw = unswizzle_trellis_tiles_8band(&sw, k, n, bits)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, bi as u64, "unswizzle_trellis_tiles_8band", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            bi as u64,
            sw == sw_exp && unsw == raw,
            "8-band swizzle [K/16,N/16,16b] -> [N/64,K/16,4,16b] bit-exact vs oracle and unswizzle inverts",
            || format!("bits={bits}"),
        )?;
        checks += 1;

        for (ci, &(cb, ocode)) in ALL_CODEBOOKS.iter().enumerate() {
            let exp = oracle_trellis_matvec_f64(&raw, k, n, bits, ocode, &suh64, &svh64, &x64);
            let mut y_raw = vec![0.0f32; n];
            let mut y_ref = vec![0.0f32; n];
            let mut y_sw = vec![0.0f32; n];
            exl3_linear_forward_raw(&raw, &suh32, &svh32, k, n, bits, cb, &x, &mut y_raw)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, bi as u64, "exl3_linear_forward_raw", e))?;
            exl3_linear_forward_raw_scalar_reference(&raw, &suh32, &svh32, k, n, bits, cb, &x, &mut y_ref)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, bi as u64, "forward_raw_scalar_reference", e))?;
            exl3_linear_forward_swizzled(&sw, &suh32, &svh32, k, n, bits, cb, &x, &mut y_sw)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, bi as u64, "exl3_linear_forward_swizzled", e))?;
            let e_raw = rel_l2_f64(&to_f64(&y_raw), &exp);
            let e_ref = rel_l2_f64(&to_f64(&y_ref), &exp);
            let e_sw = rel_l2_f64(&to_f64(&y_sw), &exp);
            check_invariant(
                SUITE,
                scenario,
                seed,
                10 + (bi * ALL_CODEBOOKS.len() + ci) as u64,
                e_raw <= F32_TOL && e_ref <= F32_TOL && e_sw <= F32_TOL,
                "EXL3 raw-DAX / scalar / 8-band swizzled svh*FWHT(T^T FWHT(suh*x)) matches pure-f64 oracle",
                || format!("bits={bits} cb={cb:?} raw={e_raw:.3e} ref={e_ref:.3e} sw={e_sw:.3e}"),
            )?;
            checks += 1;
        }

        let (cb, ocode) = ALL_CODEBOOKS[(seed as usize + bi) % ALL_CODEBOOKS.len()];
        let m_batch = 1 + ((seed as usize + bi) % 4);
        let xs: Vec<Vec<f32>> = (0..m_batch).map(|_| random_x(rng, k)).collect();
        let x_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut worst = 0.0f64;
        let exps: Vec<Vec<f64>> = xs
            .iter()
            .map(|xv| oracle_trellis_tt_x_f64(&raw, k, n, bits, ocode, &to_f64(xv)))
            .collect();
        for vi in 0..4u64 {
            let mut outs: Vec<Vec<f32>> = vec![vec![0.0f32; n]; m_batch];
            {
                let mut out_refs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
                let res = match vi {
                    0 => exl3_trellis_matmul_raw(&raw, k, n, bits, cb, &x_refs, &mut out_refs),
                    1 => exl3_trellis_matmul_raw_scalar(&raw, k, n, bits, cb, &x_refs, &mut out_refs),
                    2 => exl3_trellis_matmul_swizzled(&sw, k, n, bits, cb, &x_refs, &mut out_refs),
                    _ => exl3_trellis_matmul_swizzled_scalar(&sw, k, n, bits, cb, &x_refs, &mut out_refs),
                };
                res.map_err(|e| SimFailure::new(SUITE, scenario, seed, 80 + vi, "EXL3 batch matmul", e))?;
            }
            for (o, e) in outs.iter().zip(exps.iter()) {
                worst = worst.max(rel_l2_f64(&to_f64(o), e));
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            80 + bi as u64,
            worst <= F32_TOL,
            "EXL3 batched T^T x_rot (raw/swizzled x AVX-512/scalar, M=1..4) matches pure-f64 oracle",
            || format!("bits={bits} cb={cb:?} m={m_batch} worst={worst:.3e}"),
        )?;
        checks += 1;
    }

    let bits = BITS_ALL[seed as usize % BITS_ALL.len()];
    let (cb, ocode) = ALL_CODEBOOKS[(seed as usize / 5) % ALL_CODEBOOKS.len()];
    let k_p = 32usize;
    let n_p = 48usize;
    let raw_p = random_trellis_bytes(rng, k_p, n_p, bits);
    let sw_p = swizzle_trellis_tiles_8band(&raw_p, k_p, n_p, bits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 90, "partial-band swizzle", e))?;
    let sw_p_exp = oracle_swizzle_8band_bytes(&raw_p, k_p / 16, n_p / 16, bits);
    let xp = random_x(rng, k_p);
    let xp_refs = [xp.as_slice()];
    let mut zp_raw = vec![0.0f32; n_p];
    let mut zp_sw = vec![0.0f32; n_p];
    {
        let mut o = [zp_raw.as_mut_slice()];
        exl3_trellis_matmul_raw(&raw_p, k_p, n_p, bits, cb, &xp_refs, &mut o)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 91, "partial raw matmul", e))?;
    }
    {
        let mut o = [zp_sw.as_mut_slice()];
        exl3_trellis_matmul_swizzled(&sw_p, k_p, n_p, bits, cb, &xp_refs, &mut o)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 92, "partial swizzled matmul", e))?;
    }
    let zp_exp = oracle_trellis_tt_x_f64(&raw_p, k_p, n_p, bits, ocode, &to_f64(&xp));
    let ep_raw = rel_l2_f64(&to_f64(&zp_raw), &zp_exp);
    let ep_sw = rel_l2_f64(&to_f64(&zp_sw), &zp_exp);
    check_invariant(
        SUITE,
        scenario,
        seed,
        93,
        sw_p == sw_p_exp && ep_raw <= F32_TOL && ep_sw <= F32_TOL,
        "partial last swizzle band (N/16=3) layout and matmul match oracle",
        || format!("bits={bits} cb={cb:?} raw={ep_raw:.3e} sw={ep_sw:.3e}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_fused_dense_fwht_diff(seed: u64, rng: &mut SimRng) -> Result<u64, SimFailure> {
    let scenario = "exl3_fused_dense_fwht";
    let mut checks = 0u64;

    let k = 128usize;
    let n = 256usize;
    let gate_bits = BITS_ALL[rng.next_usize(BITS_ALL.len())];
    let up_bits = BITS_ALL[rng.next_usize(BITS_ALL.len())];
    let (cb, ocode) = ALL_CODEBOOKS[rng.next_usize(ALL_CODEBOOKS.len())];
    let g_raw = random_trellis_bytes(rng, k, n, gate_bits);
    let u_raw = random_trellis_bytes(rng, k, n, up_bits);
    let g_sw = swizzle_trellis_tiles_8band(&g_raw, k, n, gate_bits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "swizzle gate", e))?;
    let u_sw = swizzle_trellis_tiles_8band(&u_raw, k, n, up_bits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "swizzle up", e))?;
    let (_, suh32, suh64) = random_sign_scale_f16(rng, k);
    let (_, svg32, svg64) = random_sign_scale_f16(rng, n);
    let (_, svu32, svu64) = random_sign_scale_f16(rng, n);
    let x = random_x(rng, k);
    let mut fused = vec![0.0f32; n];
    exl3_fused_gate_up_silu_swizzled(
        &g_sw, &u_sw, &suh32, &svg32, &svu32, k, n, gate_bits, up_bits, cb, &x, &mut fused,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "exl3_fused_gate_up_silu_swizzled", e))?;
    let fused_exp = oracle_fused_gate_up_silu_f64(
        &g_raw,
        &u_raw,
        k,
        n,
        gate_bits,
        up_bits,
        ocode,
        &suh64,
        &svg64,
        &svu64,
        &to_f64(&x),
    );
    let e_fused = rel_l2_f64(&to_f64(&fused), &fused_exp);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        e_fused <= F32_TOL,
        "fused swizzled gate+up+SiLU sharing one x_rot matches pure-f64 oracle (mixed widths & pair codebooks)",
        || format!("gate_bits={gate_bits} up_bits={up_bits} cb={cb:?} err={e_fused:.3e}"),
    )?;
    checks += 1;

    let kd = 128usize;
    let nd = 128usize;
    let bits = BITS_ALL[rng.next_usize(BITS_ALL.len())];
    let (cb_d, ocode_d) = ALL_CODEBOOKS[rng.next_usize(ALL_CODEBOOKS.len())];
    let d_raw = random_trellis_bytes(rng, kd, nd, bits);
    let (_, dsuh32, dsuh64) = random_sign_scale_f16(rng, kd);
    let (_, dsvh32, dsvh64) = random_sign_scale_f16(rng, nd);
    let xd = random_x(rng, kd);
    let xd64 = to_f64(&xd);
    let w = oracle_trellis_dense_w_nk_f64(&d_raw, kd, nd, bits, ocode_d, &dsuh64, &dsvh64);
    let y_dense: Vec<f64> = (0..nd)
        .map(|r| (0..kd).map(|c| w[r * kd + c] * xd64[c]).sum())
        .collect();
    let y_online = oracle_trellis_matvec_f64(&d_raw, kd, nd, bits, ocode_d, &dsuh64, &dsvh64, &xd64);
    let mut y_prod = vec![0.0f32; nd];
    exl3_linear_forward_raw(&d_raw, &dsuh32, &dsvh32, kd, nd, bits, cb_d, &xd, &mut y_prod)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "exl3_linear_forward_raw dense", e))?;
    let e_online = rel_l2_f64(&y_online, &y_dense);
    let e_prod = rel_l2_f64(&to_f64(&y_prod), &y_dense);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        e_online < 1e-12 && e_prod <= F32_TOL,
        "online FWHT trellis matvec equals reconstructed dense W @ x (f64 < 1e-12) and production matches",
        || format!("bits={bits} cb={cb_d:?} online={e_online:.3e} prod={e_prod:.3e}"),
    )?;
    checks += 1;

    let xf = random_x(rng, 256);
    let xf64 = to_f64(&xf);
    let exp = oracle_fwht128_f64(&xf64);
    let mut a = xf.clone();
    let mut b = xf.clone();
    fwht128_inplace(&mut a).map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "fwht128_inplace", e))?;
    fwht128_inplace_scalar(&mut b)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "fwht128_inplace_scalar", e))?;
    let e_a = rel_l2_f64(&to_f64(&a), &exp);
    let e_b = rel_l2_f64(&to_f64(&b), &exp);
    let mut twice = a.clone();
    fwht128_inplace(&mut twice).map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "fwht128 twice", e))?;
    let e_inv = rel_l2_f64(&to_f64(&twice), &xf64);
    let e_oinv = rel_l2_f64(&oracle_fwht128_f64(&exp), &xf64);
    let mut bad_len = vec![0.0f32; 100];
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        e_a <= 1e-5
            && e_b <= 1e-5
            && e_inv <= 1e-5
            && e_oinv < 1e-12
            && fwht128_inplace(&mut bad_len).is_err(),
        "FWHT-128 (AVX-512 + scalar) matches (-1)^popcount(i&j)/sqrt(128) oracle and is an involution",
        || format!("avx={e_a:.3e} scalar={e_b:.3e} inv={e_inv:.3e} oinv={e_oinv:.3e}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn random_fp8_weights(rng: &mut SimRng, len: usize) -> Vec<u8> {
    let mut w = vec![0u8; len];
    rng.fill_bytes(&mut w);
    for b in &mut w {
        if (*b & 0x7F) == 0x7F {
            *b &= 0xF0;
        }
    }
    w
}

fn random_e8m0_scales(rng: &mut SimRng, len: usize) -> Vec<u8> {
    (0..len).map(|_| (120 + rng.next_usize(15)) as u8).collect()
}

fn random_int8_parts(rng: &mut SimRng, rows: usize, cols: usize) -> (Vec<i8>, Vec<u16>) {
    let mut wq = vec![0u8; rows * cols];
    rng.fill_bytes(&mut wq);
    let w_i8: Vec<i8> = wq.iter().map(|&b| b as i8).collect();
    let scales: Vec<u16> = (0..rows * (cols / 64))
        .map(|_| oracle_f64_to_f16_bits_rne(0.001 + 0.05 * rng.next_f64()))
        .collect();
    (w_i8, scales)
}

fn random_bf16_matrix(rng: &mut SimRng, len: usize) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(len * 2);
    let mut vals = Vec::with_capacity(len);
    for _ in 0..len {
        let bf = (rng.signed_f32(0.25).to_bits() >> 16) as u16;
        bytes.extend_from_slice(&bf.to_le_bytes());
        vals.push(f32::from_bits((bf as u32) << 16) as f64);
    }
    (bytes, vals)
}

fn run_aux_quant_diff(seed: u64, rng: &mut SimRng) -> Result<u64, SimFailure> {
    let scenario = "exl3_aux_quant";
    let mut checks = 0u64;

    let rows = 200usize;
    let cols = 300usize;
    let w = random_fp8_weights(rng, rows * cols);
    let s_inv: Vec<f32> = (0..rows.div_ceil(128) * cols.div_ceil(128))
        .map(|_| 0.01 + 0.2 * rng.next_f32())
        .collect();
    let x = random_x(rng, cols);
    let exp = oracle_fp8_e4m3_block128_matvec_f64(&w, &to_f64(&s_inv), rows, cols, &to_f64(&x));
    let mut y = vec![0.0f32; rows];
    let mut ys = vec![0.0f32; rows];
    fp8_e4m3_block128_matvec(&w, &s_inv, rows, cols, &x, &mut y)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "fp8_e4m3_block128_matvec", e))?;
    fp8_e4m3_block128_matvec_scalar(&w, &s_inv, rows, cols, &x, &mut ys)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "fp8_e4m3_block128_matvec_scalar", e))?;
    let e = rel_l2_f64(&to_f64(&y), &exp);
    let es = rel_l2_f64(&to_f64(&ys), &exp);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        e <= F32_TOL && es <= F32_TOL,
        "FP8 E4M3 block-128 matvec (partial blocks 200x300) matches pure-f64 oracle",
        || format!("avx={e:.3e} scalar={es:.3e}"),
    )?;
    checks += 1;

    let rows_i = 24usize;
    let cols_i = 256usize;
    let (w_i8, scales) = random_int8_parts(rng, rows_i, cols_i);
    let xi = random_x(rng, cols_i);
    let exp_i = oracle_int8_g64_matvec_f64(&w_i8, &scales, rows_i, cols_i, &to_f64(&xi));
    let mut yi = vec![0.0f32; rows_i];
    let mut yis = vec![0.0f32; rows_i];
    int8_g64_matvec(&w_i8, &scales, rows_i, cols_i, &xi, &mut yi)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "int8_g64_matvec", e))?;
    int8_g64_matvec_scalar(&w_i8, &scales, rows_i, cols_i, &xi, &mut yis)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "int8_g64_matvec_scalar", e))?;
    let ei = rel_l2_f64(&to_f64(&yi), &exp_i);
    let eis = rel_l2_f64(&to_f64(&yis), &exp_i);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        ei <= F32_TOL && eis <= F32_TOL,
        "Int8G64 (f16 per-64 scales) matvec matches pure-f64 oracle",
        || format!("avx={ei:.3e} scalar={eis:.3e}"),
    )?;
    checks += 1;

    let rows_m = 24usize;
    let cols_m = 256usize;
    let w_mx = random_fp8_weights(rng, rows_m * cols_m);
    let e8m0 = random_e8m0_scales(rng, rows_m * (cols_m / 32));
    let xm = random_x(rng, cols_m);
    let exp_m = oracle_mxfp8_matvec_f64(&w_mx, &e8m0, rows_m, cols_m, &to_f64(&xm));
    let mut ym = vec![0.0f32; rows_m];
    let mut yms = vec![0.0f32; rows_m];
    mxfp8_matvec(&w_mx, &e8m0, rows_m, cols_m, &xm, &mut ym)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "mxfp8_matvec", e))?;
    mxfp8_matvec_scalar(&w_mx, &e8m0, rows_m, cols_m, &xm, &mut yms)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "mxfp8_matvec_scalar", e))?;
    let mut row0_dec = vec![0.0f32; cols_m];
    decode_mxfp8_row_scalar(&w_mx[..cols_m], &e8m0[..cols_m / 32], &mut row0_dec)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "decode_mxfp8_row_scalar", e))?;
    let row0_dot: f64 = row0_dec
        .iter()
        .zip(xm.iter())
        .map(|(&wv, &xv)| (wv as f64) * (xv as f64))
        .sum();
    let em = rel_l2_f64(&to_f64(&ym), &exp_m);
    let ems = rel_l2_f64(&to_f64(&yms), &exp_m);
    let row0_ok = (row0_dot - exp_m[0]).abs() <= F32_TOL * (1.0 + exp_m[0].abs());
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        em <= F32_TOL && ems <= F32_TOL && row0_ok,
        "MXFP8 (FP8 E4M3 + E8M0 group=32) matvec and row decode match pure-f64 oracle",
        || format!("avx={em:.3e} scalar={ems:.3e} row0_ok={row0_ok}"),
    )?;
    checks += 1;

    let dim_lr = 64usize;
    let rank_lr = 16usize;
    let (a_bf16, a_f64) = random_bf16_matrix(rng, dim_lr * rank_lr);
    let (b_bf16, b_f64) = random_bf16_matrix(rng, rank_lr * dim_lr);
    let x_lr = random_x(rng, dim_lr);
    let base_out = random_x(rng, dim_lr);
    let mut got_lr = base_out.clone();
    apply_lowrank_residual_bf16(&x_lr, &a_bf16, &b_bf16, dim_lr, rank_lr, &mut got_lr)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "apply_lowrank_residual_bf16", e))?;
    let delta_exp = oracle_lowrank_residual_f64(&a_f64, &b_f64, dim_lr, rank_lr, &to_f64(&x_lr));
    let exp_lr: Vec<f64> = base_out
        .iter()
        .zip(delta_exp.iter())
        .map(|(&b, &d)| b as f64 + d)
        .collect();
    let e_lr = rel_l2_f64(&to_f64(&got_lr), &exp_lr);
    let mut bad_lr = vec![0.0f32; dim_lr - 1];
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        e_lr <= F32_TOL
            && apply_lowrank_residual_bf16(&x_lr, &a_bf16, &b_bf16, dim_lr, rank_lr, &mut bad_lr)
                .is_err(),
        "Krishando BF16 lowrank_a/b residual matches pure-f64 oracle and rejects shape mismatch",
        || format!("err={e_lr:.3e}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_exlr8_safetensors_e2e_diff(seed: u64, rng: &mut SimRng) -> Result<u64, SimFailure> {
    let scenario = "exl3_safetensors_e2e";
    let mut checks = 0u64;
    let k = 128usize;
    let n = 128usize;
    let bits = BITS_ALL[seed as usize % BITS_ALL.len()];

    let raw = random_trellis_bytes(rng, k, n, bits);
    let (suh_bits, _, suh64) = random_sign_scale_f16(rng, k);
    let (svh_bits, _, svh64) = random_sign_scale_f16(rng, n);
    let suh_bytes = u16_le_bytes(&suh_bits);
    let svh_bytes = u16_le_bytes(&svh_bits);
    let marker = TRELLIS_MUL1_MAGIC.to_le_bytes();

    let pm_bits = 4u8;
    let pm_raw = random_trellis_bytes(rng, k, n, pm_bits);
    let (pm_suh_bits, _, pm_suh64) = random_sign_scale_f16(rng, k);
    let (pm_svh_bits, _, pm_svh64) = random_sign_scale_f16(rng, n);
    let pm_suh_bytes = u16_le_bytes(&pm_suh_bits);
    let pm_svh_bytes = u16_le_bytes(&pm_svh_bits);

    let rows_i = 24usize;
    let cols_i = 256usize;
    let (w_i8, scales_i) = random_int8_parts(rng, rows_i, cols_i);
    let w_i8_bytes: Vec<u8> = w_i8.iter().map(|&v| v as u8).collect();
    let scales_i_bytes = u16_le_bytes(&scales_i);

    let rows_m = 24usize;
    let cols_m = 256usize;
    let w_mx = random_fp8_weights(rng, rows_m * cols_m);
    let e8m0_m = random_e8m0_scales(rng, rows_m * (cols_m / 32));

    let rows_f = 200usize;
    let cols_f = 300usize;
    let w_f = random_fp8_weights(rng, rows_f * cols_f);
    let s_f: Vec<f32> = (0..rows_f.div_ceil(128) * cols_f.div_ceil(128))
        .map(|_| 0.01 + 0.2 * rng.next_f32())
        .collect();
    let s_f_bytes: Vec<u8> = s_f.iter().flat_map(|v| v.to_le_bytes()).collect();

    let trellis_name = format!("w.k{bits}.trellis");
    let marker_name = format!("w.k{bits}.mul1");
    let trellis_shape = [(k / 16) as u64, (n / 16) as u64, 16 * bits as u64];
    let pm_shape = [(k / 16) as u64, (n / 16) as u64, 16 * pm_bits as u64];
    let st_bytes = write_safetensors_bytes(
        None,
        &[
            SafetensorsWriteEntry {
                name: &trellis_name,
                dtype: SafetensorsDtype::I16,
                shape: &trellis_shape,
                data: &raw,
            },
            SafetensorsWriteEntry {
                name: "w.suh",
                dtype: SafetensorsDtype::F16,
                shape: &[k as u64],
                data: &suh_bytes,
            },
            SafetensorsWriteEntry {
                name: "w.svh",
                dtype: SafetensorsDtype::F16,
                shape: &[n as u64],
                data: &svh_bytes,
            },
            SafetensorsWriteEntry {
                name: &marker_name,
                dtype: SafetensorsDtype::U32,
                shape: &[1],
                data: &marker,
            },
            SafetensorsWriteEntry {
                name: "p.trellis.pmul1x",
                dtype: SafetensorsDtype::I16,
                shape: &pm_shape,
                data: &pm_raw,
            },
            SafetensorsWriteEntry {
                name: "p.suh",
                dtype: SafetensorsDtype::F16,
                shape: &[k as u64],
                data: &pm_suh_bytes,
            },
            SafetensorsWriteEntry {
                name: "p.svh",
                dtype: SafetensorsDtype::F16,
                shape: &[n as u64],
                data: &pm_svh_bytes,
            },
            SafetensorsWriteEntry {
                name: "q.q8",
                dtype: SafetensorsDtype::I8,
                shape: &[rows_i as u64, cols_i as u64],
                data: &w_i8_bytes,
            },
            SafetensorsWriteEntry {
                name: "q.s8",
                dtype: SafetensorsDtype::F16,
                shape: &[rows_i as u64, (cols_i / 64) as u64],
                data: &scales_i_bytes,
            },
            SafetensorsWriteEntry {
                name: "m.fp8",
                dtype: SafetensorsDtype::F8E4M3,
                shape: &[rows_m as u64, cols_m as u64],
                data: &w_mx,
            },
            SafetensorsWriteEntry {
                name: "m.e8m0",
                dtype: SafetensorsDtype::U8,
                shape: &[rows_m as u64, (cols_m / 32) as u64],
                data: &e8m0_m,
            },
            SafetensorsWriteEntry {
                name: "f.weight",
                dtype: SafetensorsDtype::F8E4M3,
                shape: &[rows_f as u64, cols_f as u64],
                data: &w_f,
            },
            SafetensorsWriteEntry {
                name: "f.weight_scale_inv",
                dtype: SafetensorsDtype::F32,
                shape: &[rows_f.div_ceil(128) as u64, cols_f.div_ceil(128) as u64],
                data: &s_f_bytes,
            },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write_safetensors_bytes", e))?;
    let guard = TempFileGuard::new("glm53_exlr8_e2e", seed, "safetensors");
    std::fs::write(guard.path(), &st_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write temp safetensors", e.to_string()))?;
    let st = SafetensorsModel::open(guard.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "SafetensorsModel::open", e.to_string()))?;
    let manifest = Exlr8Manifest::parse_json(br#"{"format":"exlr8-e4m3-v4","default_bits":3}"#)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "Exlr8Manifest::parse_json", e))?;

    let x = random_x(rng, k);
    let x64 = to_f64(&x);
    for (tick, mf, exp_cb, ocode) in [
        (1u64, Some(&manifest), TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (2u64, None, TrellisCodebook::Mul1F16, OracleTrellisCode::Mul1F16Hfma),
    ] {
        let spec = Exl3ModelMap::inspect_matrix(&st, "w", mf, None, Some(bits))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "inspect_matrix trellis", e))?;
        let spec_ok = match &spec {
            Glm53MatrixSpec::Trellis16x16(t) => {
                t.bits == bits
                    && t.codebook == exp_cb
                    && t.in_features == k
                    && t.out_features == n
                    && t.had_k == 128
                    && t.had_n == 128
            }
            _ => false,
        };
        let view = Exl3ModelMap::resolve_matrix(&st, &spec)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "resolve_matrix trellis", e))?;
        let mut y = vec![0.0f32; n];
        eval_matrix_view_cpu(&view, &x, &mut y)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "eval_matrix_view_cpu trellis", e))?;
        let exp = oracle_trellis_matvec_f64(&raw, k, n, bits, ocode, &suh64, &svh64, &x64);
        let err = rel_l2_f64(&to_f64(&y), &exp);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            spec_ok && err <= F32_TOL,
            "synthetic EXLR8 safetensors -> Exl3ModelMap::inspect/resolve -> eval_matrix_view_cpu matches oracle",
            || format!("bits={bits} spec_ok={spec_ok} exp_cb={exp_cb:?} err={err:.3e}"),
        )?;
        checks += 1;
    }

    let spec_pm = Exl3ModelMap::inspect_matrix(&st, "p", Some(&manifest), None, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "inspect_matrix pmul1x", e))?;
    let view_pm = Exl3ModelMap::resolve_matrix(&st, &spec_pm)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "resolve_matrix pmul1x", e))?;
    let mut y_pm = vec![0.0f32; n];
    eval_matrix_view_cpu(&view_pm, &x, &mut y_pm)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "eval_matrix_view_cpu pmul1x", e))?;
    let e_pm = rel_l2_f64(
        &to_f64(&y_pm),
        &oracle_trellis_matvec_f64(
            &pm_raw,
            k,
            n,
            pm_bits,
            OracleTrellisCode::Pmul1x,
            &pm_suh64,
            &pm_svh64,
            &x64,
        ),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        matches!(spec_pm, Glm53MatrixSpec::Trellis16x16(ref t) if t.codebook == TrellisCodebook::Pmul1x && t.bits == pm_bits)
            && e_pm <= F32_TOL,
        "synthetic .trellis.pmul1x suffix resolves Pmul1x codebook and matches pure-f64 oracle",
        || format!("err={e_pm:.3e}"),
    )?;
    checks += 1;

    let spec_i = Exl3ModelMap::inspect_matrix(&st, "q", None, None, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "inspect_matrix q8/s8", e))?;
    let view_i = Exl3ModelMap::resolve_matrix(&st, &spec_i)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "resolve_matrix q8/s8", e))?;
    let xi = random_x(rng, cols_i);
    let mut yi = vec![0.0f32; rows_i];
    eval_matrix_view_cpu(&view_i, &xi, &mut yi)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "eval_matrix_view_cpu q8/s8", e))?;
    let ei = rel_l2_f64(
        &to_f64(&yi),
        &oracle_int8_g64_matvec_f64(&w_i8, &scales_i, rows_i, cols_i, &to_f64(&xi)),
    );

    let spec_m = Exl3ModelMap::inspect_matrix(&st, "m", None, None, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "inspect_matrix mxfp8", e))?;
    let view_m = Exl3ModelMap::resolve_matrix(&st, &spec_m)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "resolve_matrix mxfp8", e))?;
    let xm = random_x(rng, cols_m);
    let mut ym = vec![0.0f32; rows_m];
    eval_matrix_view_cpu(&view_m, &xm, &mut ym)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "eval_matrix_view_cpu mxfp8", e))?;
    let em = rel_l2_f64(
        &to_f64(&ym),
        &oracle_mxfp8_matvec_f64(&w_mx, &e8m0_m, rows_m, cols_m, &to_f64(&xm)),
    );

    let spec_f = Exl3ModelMap::inspect_matrix(&st, "f", None, None, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "inspect_matrix fp8", e))?;
    let view_f = Exl3ModelMap::resolve_matrix(&st, &spec_f)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "resolve_matrix fp8", e))?;
    let xf = random_x(rng, cols_f);
    let mut yf = vec![0.0f32; rows_f];
    eval_matrix_view_cpu(&view_f, &xf, &mut yf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "eval_matrix_view_cpu fp8", e))?;
    let ef = rel_l2_f64(
        &to_f64(&yf),
        &oracle_fp8_e4m3_block128_matvec_f64(&w_f, &to_f64(&s_f), rows_f, cols_f, &to_f64(&xf)),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        matches!(spec_i, Glm53MatrixSpec::Int8G64(_))
            && matches!(spec_m, Glm53MatrixSpec::MxFp8(_))
            && matches!(spec_f, Glm53MatrixSpec::Fp8E4m3Block128(_))
            && ei <= F32_TOL
            && em <= F32_TOL
            && ef <= F32_TOL
            && Exl3ModelMap::inspect_matrix(&st, "missing", None, None, None).is_err(),
        "synthetic safetensors Int8G64 (.q8/.s8) + MXFP8 (.fp8/.e8m0) + FP8 block-128 views evaluate vs oracle",
        || format!("int8={ei:.3e} mxfp8={em:.3e} fp8={ef:.3e}"),
    )?;
    checks += 1;

    let mut qh_meta = BTreeMap::new();
    qh_meta.insert("format".to_string(), "exlr8-v4-manifest".to_string());
    qh_meta.insert(
        "manifest".to_string(),
        r#"{"format":"exlr8-v4","profile":"qh-bit322","codebook":"mul1","default_bits":3,"requires":{"trellis":["k3"],"stores":["dense"],"mixing":"per_unit"}}"#.to_string(),
    );
    let qh_scale = [0x00u8, 0x3cu8, 0x00u8, 0x3cu8];
    let qh_ok_bytes = write_safetensors_bytes(
        Some(&qh_meta),
        &[
            SafetensorsWriteEntry {
                name: "dense.norm.scale",
                dtype: SafetensorsDtype::F16,
                shape: &[2],
                data: &qh_scale,
            },
            SafetensorsWriteEntry {
                name: "experts.l3.scales.out",
                dtype: SafetensorsDtype::F16,
                shape: &[2],
                data: &qh_scale,
            },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "write qheal manifest", e))?;
    let qh_guard = TempFileGuard::new("glm53_qheal_ok", seed, "safetensors");
    std::fs::write(qh_guard.path(), &qh_ok_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "write qheal file", e.to_string()))?;
    let (qh_mf, qh_ov) = Exlr8Manifest::from_safetensors_manifest(qh_guard.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "from_safetensors_manifest", e))?;

    let qh_bad_bytes = write_safetensors_bytes(
        Some(&qh_meta),
        &[SafetensorsWriteEntry {
            name: "experts.l3.e0.trellis",
            dtype: SafetensorsDtype::U8,
            shape: &[4],
            data: &qh_scale,
        }],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "write bad qheal manifest", e))?;
    let qh_bad_guard = TempFileGuard::new("glm53_qheal_bad", seed, "safetensors");
    std::fs::write(qh_bad_guard.path(), &qh_bad_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "write bad qheal file", e.to_string()))?;
    let bad_rejected = Exlr8Manifest::from_safetensors_manifest(qh_bad_guard.path()).is_err();
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        qh_mf.profile_name == "qh-bit322"
            && qh_mf
                .requires
                .as_ref()
                .is_some_and(|r| r.trellis == ["k3"] && r.stores == ["dense"] && r.mixing == "per_unit")
            && qh_ov.format == "exlr8-v4-manifest"
            && qh_ov.dense_overrides.contains_key("norm.scale")
            && qh_ov.expert_overrides.contains_key("l3.scales.out")
            && bad_rejected,
        "Exlr8Manifest::from_safetensors_manifest parses QAT continuous overlay and rejects discrete .trellis overrides",
        || format!("profile={} keys={:?} bad_rejected={bad_rejected}", qh_mf.profile_name, qh_ov.overlay_keys),
    )?;
    checks += 1;

    Ok(checks)
}

pub fn run_exl3_seed_diff(seed: u64) -> Result<u64, SimFailure> {
    let mut rng = SimRng::new(seed ^ 0xE813_0F1C_0007);
    let mut checks = 0u64;
    checks += run_tile_bitstream_diff(seed, &mut rng)?;
    checks += run_trellis_matvec_diff(seed, &mut rng)?;
    checks += run_fused_dense_fwht_diff(seed, &mut rng)?;
    checks += run_aux_quant_diff(seed, &mut rng)?;
    checks += run_exlr8_safetensors_e2e_diff(seed, &mut rng)?;
    Ok(checks)
}
