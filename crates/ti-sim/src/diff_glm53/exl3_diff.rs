use std::collections::BTreeMap;

use ti_format::safetensors::{
    write_safetensors_bytes, SafetensorsDtype, SafetensorsModel, SafetensorsWriteEntry,
};
use ti_glm53::config::Glm53Config;
use ti_glm53::exl3_cpu::{
    apply_expert_down_epilogue_inplace, apply_lowrank_residual_bf16,
    apply_lowrank_residual_bf16_into, apply_signs_bytes_fwht128_into, apply_signs_fwht128_into,
    bench_unit128_cpu_gbps, bench_unit128_cpu_gbps_full, bench_unit128_cpu_gbps_with_hint,
    bench_unit128_prefill_gbps, eval_matrix_view_cpu, eval_matrix_view_cpu_into,
    exl3_fused_gate_up_silu_from_xrot_raw_into, exl3_fused_gate_up_silu_swizzled,
    exl3_fused_gate_up_silu_swizzled_into, exl3_linear_forward_raw,
    exl3_linear_forward_raw_scalar_reference, exl3_linear_forward_swizzled,
    exl3_trellis_matmul_raw, exl3_trellis_matmul_raw_scalar, exl3_trellis_matmul_swizzled,
    exl3_trellis_matmul_swizzled_scalar, exl3_trellis_matvec_raw_into,
    exl3_trellis_matvec_swizzled_bands_from_xrot, exl3_trellis_matvec_swizzled_into,
    exl3_unit128_apply_down_epilogue_weighted_into, exl3_unit128_down_proj_bytes_into,
    exl3_unit128_down_proj_into, exl3_unit128_expert_batch_into,
    exl3_unit128_expert_batch_unit_range_into, exl3_unit128_expert_batch_unit_range_raw_z_into,
    exl3_unit128_expert_batch_unit_range_with_hint_into, exl3_unit128_expert_prefill_into,
    exl3_unit128_fused_gate_up_silu_into, exl3_unit128_fused_gate_up_silu_mixed_into,
    exl3_unit128_in_major_batch_unit_add_into, exl3_unit128_in_major_batch_unit_add_prefill_into,
    exl3_unit128_in_major_matvec_unit_add_into, exl3_unit128_in_major_matvec_units_add_into,
    exl3_unit128_in_major_units_range_into, exl3_unit128_out_major_batch_unit_into,
    exl3_unit128_out_major_batch_unit_prefill_into, exl3_unit128_out_major_matvec_unit_into,
    exl3_unit128_out_major_units_range_into, fp8_e4m3_block128_matvec,
    fp8_e4m3_block128_matvec_scalar, fwht128_inplace, int8_g64_matvec, int8_g64_matvec_bytes,
    int8_g64_matvec_bytes_scalar, int8_g64_matvec_scalar, mxfp8_matvec, mxfp8_matvec_scalar,
    prefetch_dax_bytes, prefetch_dax_range, repack_unit128_to_row_major_tiles, Exlr8PrefetchHint,
    Exlr8UnitLayout, Exlr8UnitSlice, Unit128BatchScratch, Unit128PrefillScratch,
    EXL3_PREFILL_DEFAULT_PANEL, EXL3_UNIT128_MAX_BATCH,
};
use ti_glm53::exl3_loader::{
    classify_mount_path_str, Exl3ModelMap, Exl3QuantizationConfig, Exlr8Manifest,
    Exlr8PlacementTier, Exlr8V4OpenedRelease, Glm53MatrixSpec, EXLR8_PROJ_DOWN, EXLR8_PROJ_GATE,
    EXLR8_PROJ_UP, TRELLIS_MCG_MAGIC, TRELLIS_MUL1_MAGIC,
};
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
use ti_glm53::gpu_runtime::arena::{ExpertWorkerScratch, ZoneASwizzledArena};

use crate::harness::{check_invariant, SimFailure, SimRng, TempDirGuard, TempFileGuard};

use super::exl3_oracle::{
    oracle_decode_trellis_tile_kn_f64, oracle_e4m3_to_f64, oracle_e8m0_to_f64,
    oracle_exlr8_reorder_unit_in_major_to_kn, oracle_exlr8_reorder_unit_out_major_to_kn,
    oracle_exlr8_unit128_expert_mlp_f64, oracle_exlr8_unit128_in_major_down_f64,
    oracle_exlr8_unit128_out_major_matvec_f64,
    oracle_f16_bits_to_f64, oracle_f64_to_e4m3_rne_sat, oracle_f64_to_f16_bits_rne, oracle_format_md_synthetic_tile_bytes,
    oracle_format_md_tile_sha256_prefix, oracle_fp8_e4m3_block128_matvec_f64,
    oracle_fused_gate_up_silu_f64, oracle_fwht128_f64, oracle_int8_g64_matvec_f64,
    oracle_lowrank_residual_f64, oracle_mcg_f64, oracle_mul1_e4m3_from_t,
    oracle_mul1_f16_bits_from_t, oracle_mul1_f16_exact_from_t, oracle_mul1_t,
    oracle_mxfp8_matvec_f64, oracle_pmul1x_sums, oracle_sha256_hex, oracle_swizzle_8band_bytes,
    oracle_tile_local_kn, oracle_trellis_dense_w_nk_f64, oracle_trellis_matvec_f64,
    oracle_trellis_read_q16_bytes, oracle_trellis_read_w20_bytes,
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

fn random_signs_i8(rng: &mut SimRng, len: usize) -> (Vec<i8>, Vec<u8>) {
    let mut s_i8 = Vec::with_capacity(len);
    let mut s_u8 = Vec::with_capacity(len);
    for _ in 0..len {
        let v: i8 = if rng.chance(1, 2) { -1 } else { 1 };
        s_i8.push(v);
        s_u8.push(v as u8);
    }
    (s_i8, s_u8)
}

fn random_pos_scales_f16(rng: &mut SimRng, len: usize) -> (Vec<u16>, Vec<f32>, Vec<f64>) {
    let mut bits = Vec::with_capacity(len);
    for _ in 0..len {
        let v = 0.25 + 1.25 * rng.next_f64();
        bits.push(oracle_f64_to_f16_bits_rne(v));
    }
    let f64s: Vec<f64> = bits.iter().map(|&b| oracle_f16_bits_to_f64(b)).collect();
    let f32s: Vec<f32> = f64s.iter().map(|&v| v as f32).collect();
    (bits, f32s, f64s)
}

fn run_zero_alloc_into_and_unit128_diff(seed: u64, rng: &mut SimRng) -> Result<u64, SimFailure> {
    let scenario = "exl3_zero_alloc_unit128";
    let mut checks = 0u64;

    let k = 256usize;
    let n = 256usize;
    let bits = BITS_ALL[seed as usize % BITS_ALL.len()];
    let (cb, ocode) = ALL_CODEBOOKS[(seed as usize / 5) % ALL_CODEBOOKS.len()];
    let raw = random_trellis_bytes(rng, k, n, bits);
    let sw = swizzle_trellis_tiles_8band(&raw, k, n, bits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "swizzle 256x256", e))?;
    prefetch_dax_bytes(&raw);
    prefetch_dax_range(&sw, 256);

    let (_, suh32, suh64) = random_sign_scale_f16(rng, k);
    let (_, svh32, svh64) = random_sign_scale_f16(rng, n);
    let x = random_x(rng, k);
    let x64 = to_f64(&x);
    let mut xr_buf = vec![0.0f32; k + 16];
    let mut z_buf = vec![0.0f32; n + 16];
    let mut y_raw_into = vec![0.0f32; n];
    let mut y_sw_into = vec![0.0f32; n];
    exl3_trellis_matvec_raw_into(&raw, &suh32, &svh32, k, n, bits, cb, &x, &mut xr_buf, &mut z_buf, &mut y_raw_into)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "exl3_trellis_matvec_raw_into", e))?;
    exl3_trellis_matvec_swizzled_into(&sw, &suh32, &svh32, k, n, bits, cb, &x, &mut xr_buf, &mut z_buf, &mut y_sw_into)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "exl3_trellis_matvec_swizzled_into", e))?;
    let mut z_bands = vec![0.0f32; n];
    exl3_trellis_matvec_swizzled_bands_from_xrot(&sw, k, n, bits, cb, &xr_buf[..k], 0, 2, &mut z_bands[..128])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "bands 0..2", e))?;
    exl3_trellis_matvec_swizzled_bands_from_xrot(&sw, k, n, bits, cb, &xr_buf[..k], 2, 4, &mut z_bands[128..])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "bands 2..4", e))?;
    let exp_y = oracle_trellis_matvec_f64(&raw, k, n, bits, ocode, &suh64, &svh64, &x64);
    let exp_z = oracle_trellis_tt_x_f64(&raw, k, n, bits, ocode, &to_f64(&xr_buf[..k]));
    let e_ri = rel_l2_f64(&to_f64(&y_raw_into), &exp_y);
    let e_si = rel_l2_f64(&to_f64(&y_sw_into), &exp_y);
    let e_bd = rel_l2_f64(&to_f64(&z_bands), &exp_z);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        e_ri <= F32_TOL && e_si <= F32_TOL && e_bd <= F32_TOL,
        "zero-alloc raw_into / swizzled_into / worker band split match pure-f64 oracle",
        || format!("raw_into={e_ri:.3e} sw_into={e_si:.3e} bands={e_bd:.3e}"),
    )?;
    checks += 1;

    let up_bits = BITS_ALL[(seed as usize + 2) % BITS_ALL.len()];
    let up_raw = random_trellis_bytes(rng, k, n, up_bits);
    let up_sw = swizzle_trellis_tiles_8band(&up_raw, k, n, up_bits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "swizzle up", e))?;
    let (_, svu32, svu64) = random_sign_scale_f16(rng, n);
    let mut fused_sw = vec![0.0f32; n];
    let mut fused_raw = vec![0.0f32; n];
    let mut gz_buf = vec![0.0f32; n];
    let mut uz_buf = vec![0.0f32; n];
    exl3_fused_gate_up_silu_swizzled_into(
        &sw, &up_sw, &suh32, &svh32, &svu32, k, n, bits, up_bits, cb, &x, &mut xr_buf, &mut fused_sw,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "fused_swizzled_into", e))?;
    exl3_fused_gate_up_silu_from_xrot_raw_into(
        &raw, &up_raw, &svh32, &svu32, k, n, bits, up_bits, cb, &xr_buf[..k], &mut gz_buf, &mut uz_buf, &mut fused_raw,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "fused_from_xrot_raw_into", e))?;
    let exp_fused = oracle_fused_gate_up_silu_f64(
        &raw, &up_raw, k, n, bits, up_bits, ocode, &suh64, &svh64, &svu64, &x64,
    );
    let ef_sw = rel_l2_f64(&to_f64(&fused_sw), &exp_fused);
    let ef_raw = rel_l2_f64(&to_f64(&fused_raw), &exp_fused);

    let (w_i8, sc_i) = random_int8_parts(rng, 24, 256);
    let w_i8_b: Vec<u8> = w_i8.iter().map(|&v| v as u8).collect();
    let sc_i_b = u16_le_bytes(&sc_i);
    let mut yi_b = vec![0.0f32; 24];
    let mut yi_bs = vec![0.0f32; 24];
    int8_g64_matvec_bytes(&w_i8_b, &sc_i_b, SafetensorsDtype::F16, 24, 256, &x, &mut yi_b)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "int8_g64_matvec_bytes", e))?;
    int8_g64_matvec_bytes_scalar(&w_i8_b, &sc_i_b, SafetensorsDtype::F16, 24, 256, &x, &mut yi_bs)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "int8_g64_matvec_bytes_scalar", e))?;
    let exp_i = oracle_int8_g64_matvec_f64(&w_i8, &sc_i, 24, 256, &x64);
    let e_ib = rel_l2_f64(&to_f64(&yi_b), &exp_i);
    let e_ibs = rel_l2_f64(&to_f64(&yi_bs), &exp_i);

    let (a_bf, a_f64) = random_bf16_matrix(rng, 64 * 16);
    let (b_bf, b_f64) = random_bf16_matrix(rng, 16 * 64);
    let x_lr = random_x(rng, 64);
    let mut out_lr = random_x(rng, 64);
    let base_lr = out_lr.clone();
    let mut mid_lr = vec![0.0f32; 16];
    apply_lowrank_residual_bf16_into(&x_lr, &a_bf, &b_bf, 64, 16, &mut mid_lr, &mut out_lr)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "apply_lowrank_residual_bf16_into", e))?;
    let dl_lr = oracle_lowrank_residual_f64(&a_f64, &b_f64, 64, 16, &to_f64(&x_lr));
    let exp_lr: Vec<f64> = base_lr.iter().zip(dl_lr.iter()).map(|(&b, &d)| b as f64 + d).collect();
    let e_lri = rel_l2_f64(&to_f64(&out_lr), &exp_lr);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        ef_sw <= F32_TOL && ef_raw <= F32_TOL && e_ib <= F32_TOL && e_ibs <= F32_TOL && e_lri <= F32_TOL,
        "zero-alloc fused gate+up+SiLU, int8_g64_matvec_bytes, and lowrank_into match pure-f64 oracle",
        || format!("fsw={ef_sw:.3e} fraw={ef_raw:.3e} ib={e_ib:.3e} ibs={e_ibs:.3e} lr={e_lri:.3e}"),
    )?;
    checks += 1;

    let rp_out = repack_unit128_to_row_major_tiles(&raw, k, n, bits, Exlr8UnitLayout::OutMajor)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "repack OutMajor", e))?;
    let rp_in = repack_unit128_to_row_major_tiles(&raw, k, n, bits, Exlr8UnitLayout::InMajor)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "repack InMajor", e))?;
    let exp_rp_out = oracle_exlr8_reorder_unit_out_major_to_kn(&raw, k, n, bits);
    let exp_rp_in = oracle_exlr8_reorder_unit_in_major_to_kn(&raw, k, n, bits);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        rp_out == exp_rp_out && rp_in == exp_rp_in,
        "repack_unit128_to_row_major_tiles (OutMajor & InMajor) matches oracle bit-exact",
        || format!("bits={bits}"),
    )?;
    checks += 1;

    let g_u0 = random_trellis_bytes(rng, k, 128, 3);
    let g_u1 = random_trellis_bytes(rng, k, 128, 4);
    let u_u0 = random_trellis_bytes(rng, k, 128, 3);
    let u_u1 = random_trellis_bytes(rng, k, 128, 4);
    let d_u0 = random_trellis_bytes(rng, 128, k, 3);
    let d_u1 = random_trellis_bytes(rng, 128, k, 4);

    let (signs_in_i8, signs_in_u8) = random_signs_i8(rng, k);
    let (signs_out_i8, signs_out_u8) = random_signs_i8(rng, k);
    let (_, su_g0_32, su_g0_64) = random_pos_scales_f16(rng, k / 128);
    let (_, su_g1_32, su_g1_64) = random_pos_scales_f16(rng, k / 128);
    let (_, su_u0_32, su_u0_64) = random_pos_scales_f16(rng, k / 128);
    let (_, su_u1_32, su_u1_64) = random_pos_scales_f16(rng, k / 128);
    let (_, svh_g32, svh_g64) = random_sign_scale_f16(rng, n);
    let (_, svh_u32, svh_u64) = random_sign_scale_f16(rng, n);
    let (_, suh_d32, suh_d64) = random_sign_scale_f16(rng, n);
    let (_, sv_d32, sv_d64) = random_pos_scales_f16(rng, k / 128);

    let gate_slices_uni = [
        Exlr8UnitSlice { bytes: &g_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
        Exlr8UnitSlice { bytes: &g_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
    ];
    let up_slices_uni = [
        Exlr8UnitSlice { bytes: &u_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
        Exlr8UnitSlice { bytes: &u_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
    ];
    let down_slices_uni = [
        Exlr8UnitSlice { bytes: &d_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
        Exlr8UnitSlice { bytes: &d_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
    ];

    let mut scratch = ExpertWorkerScratch::new(k, n);
    let mut x_sf = vec![0.0f32; k];
    apply_signs_fwht128_into(&x, &signs_in_i8, &mut x_sf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "apply_signs_fwht128_into", e))?;
    exl3_unit128_fused_gate_up_silu_into(
        &gate_slices_uni,
        &up_slices_uni,
        &x_sf,
        &su_g0_32,
        &su_u0_32,
        &svh_g32,
        &svh_u32,
        k,
        n,
        &mut scratch.x_rot,
        &mut scratch.x_rot_aux,
        &mut scratch.act,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "unit128_fused_gate_up_silu_into", e))?;
    let mut out_uni_i8 = vec![0.0f32; k];
    let mut out_uni_u8 = vec![0.0f32; k];
    exl3_unit128_down_proj_into(
        &down_slices_uni,
        &suh_d32,
        &sv_d32,
        &signs_out_i8,
        n,
        k,
        &scratch.act,
        &mut scratch.down_rot,
        &mut scratch.down_z,
        &mut out_uni_i8,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "unit128_down_proj_into", e))?;
    exl3_unit128_down_proj_bytes_into(
        &down_slices_uni,
        &suh_d32,
        &sv_d32,
        &signs_out_u8,
        n,
        k,
        &scratch.act,
        &mut scratch.down_rot,
        &mut scratch.down_z,
        &mut out_uni_u8,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "unit128_down_proj_bytes_into", e))?;
    let exp_uni = oracle_exlr8_unit128_expert_mlp_f64(
        &[
            (&g_u0, 3, OracleTrellisCode::Mul1E4m3, &su_g0_64),
            (&g_u0, 3, OracleTrellisCode::Mul1E4m3, &su_g0_64),
        ],
        &[
            (&u_u0, 3, OracleTrellisCode::Mul1E4m3, &su_u0_64),
            (&u_u0, 3, OracleTrellisCode::Mul1E4m3, &su_u0_64),
        ],
        &[
            (&d_u0, 3, OracleTrellisCode::Mul1E4m3),
            (&d_u0, 3, OracleTrellisCode::Mul1E4m3),
        ],
        &signs_in_i8,
        &signs_out_i8,
        &svh_g64,
        &svh_u64,
        &suh_d64,
        &sv_d64,
        k,
        &x64,
    );
    let e_uni_i8 = rel_l2_f64(&to_f64(&out_uni_i8), &exp_uni);
    let e_uni_u8 = rel_l2_f64(&to_f64(&out_uni_u8), &exp_uni);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        e_uni_i8 <= F32_TOL && e_uni_u8 <= F32_TOL,
        "EXLR8 uniform unit-128 expert MLP matches independent pure-f64 oracle",
        || format!("i8={e_uni_i8:.3e} u8={e_uni_u8:.3e}"),
    )?;
    checks += 1;

    let gate_slices_mix = [
        Exlr8UnitSlice { bytes: &g_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
        Exlr8UnitSlice { bytes: &g_u1, bits: 4, codebook: TrellisCodebook::Pmul1x },
    ];
    let up_slices_mix = [
        Exlr8UnitSlice { bytes: &u_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
        Exlr8UnitSlice { bytes: &u_u1, bits: 4, codebook: TrellisCodebook::Pmul1x },
    ];
    let down_slices_mix = [
        Exlr8UnitSlice { bytes: &d_u0, bits: 3, codebook: TrellisCodebook::Mul1E4m3 },
        Exlr8UnitSlice { bytes: &d_u1, bits: 4, codebook: TrellisCodebook::Pmul1x },
    ];
    let mut su_g_all = su_g0_32.clone();
    su_g_all.extend_from_slice(&su_g1_32);
    let mut su_u_all = su_u0_32.clone();
    su_u_all.extend_from_slice(&su_u1_32);
    let mut arena = ZoneASwizzledArena::new(2 * 1024 * 1024)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "ZoneASwizzledArena::new", e))?;
    arena
        .insert_unit128_expert_mixed(
            43,
            7,
            k,
            n,
            &gate_slices_mix,
            &up_slices_mix,
            &down_slices_mix,
            su_g_all,
            vec![0, 1],
            su_u_all,
            vec![0, 1],
            svh_g32,
            svh_u32,
            suh_d32,
            sv_d32,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "insert_unit128_expert_mixed", e))?;
    let view = arena
        .get_unit128_expert(43, 7)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 4, "get_unit128_expert", "missing".to_string()))?;
    apply_signs_bytes_fwht128_into(&x, &signs_in_u8, &mut x_sf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "apply_signs_bytes_fwht128_into", e))?;
    exl3_unit128_fused_gate_up_silu_mixed_into(
        &view.gate_units,
        &view.up_units,
        &x_sf,
        view.su_block_gate,
        view.gate_unit_su_idx,
        view.su_block_up,
        view.up_unit_su_idx,
        view.svh_gate,
        view.svh_up,
        k,
        n,
        &mut scratch.x_rot,
        &mut scratch.x_rot_aux,
        &mut scratch.act,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "fused_mixed_into", e))?;
    exl3_unit128_down_proj_bytes_into(
        &view.down_units,
        view.suh_down,
        view.sv_block_down,
        &signs_out_u8,
        n,
        k,
        &scratch.act,
        &mut scratch.down_rot,
        &mut scratch.down_z,
        &mut scratch.out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "down_proj_bytes_into mixed", e))?;
    let exp_mix = oracle_exlr8_unit128_expert_mlp_f64(
        &[
            (&g_u0, 3, OracleTrellisCode::Mul1E4m3, &su_g0_64),
            (&g_u1, 4, OracleTrellisCode::Pmul1x, &su_g1_64),
        ],
        &[
            (&u_u0, 3, OracleTrellisCode::Mul1E4m3, &su_u0_64),
            (&u_u1, 4, OracleTrellisCode::Pmul1x, &su_u1_64),
        ],
        &[
            (&d_u0, 3, OracleTrellisCode::Mul1E4m3),
            (&d_u1, 4, OracleTrellisCode::Pmul1x),
        ],
        &signs_in_i8,
        &signs_out_i8,
        &svh_g64,
        &svh_u64,
        &suh_d64,
        &sv_d64,
        k,
        &x64,
    );
    let e_mix = rel_l2_f64(&to_f64(&scratch.out), &exp_mix);

    let empty_slice = Exlr8UnitSlice {
        bytes: &[],
        bits: 3,
        codebook: TrellisCodebook::Mul1E4m3,
    };
    let mut g_stack = [empty_slice; 8];
    let mut u_stack = [empty_slice; 8];
    let mut d_stack = [empty_slice; 8];
    let eref = arena
        .fill_unit128_expert_slices(43, 7, &mut g_stack, &mut u_stack, &mut d_stack)
        .ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 4, "fill_unit128_expert_slices", "missing".to_string())
        })?;
    let mut stack_out = vec![0.0f32; k];
    exl3_unit128_fused_gate_up_silu_mixed_into(
        &g_stack[..eref.n_units],
        &u_stack[..eref.n_units],
        &x_sf,
        eref.su_block_gate,
        eref.gate_unit_su_idx,
        eref.su_block_up,
        eref.up_unit_su_idx,
        eref.svh_gate,
        eref.svh_up,
        eref.hidden_dim,
        eref.inter_dim,
        &mut scratch.x_rot,
        &mut scratch.x_rot_aux,
        &mut scratch.act,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "fused_mixed stack fill", e))?;
    exl3_unit128_down_proj_bytes_into(
        &d_stack[..eref.n_units],
        eref.suh_down,
        eref.sv_block_down,
        &signs_out_u8,
        eref.inter_dim,
        eref.hidden_dim,
        &scratch.act,
        &mut scratch.down_rot,
        &mut scratch.down_z,
        &mut stack_out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "down_proj stack fill", e))?;
    let stack_exact = stack_out
        .iter()
        .zip(scratch.out.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        arena.unit128_expert_count() == 1
            && arena.contains_expert(43, 7)
            && eref.n_units == 2
            && stack_exact
            && e_mix <= F32_TOL,
        "mixed K3-mul1 + K4-pmul1x unit-128 expert through ZoneASwizzledArena (alloc + zero-alloc stack fill) matches pure-f64 oracle",
        || format!("e_mix={e_mix:.3e} stack_exact={stack_exact}"),
    )?;
    checks += 1;

    let d_k = 384usize;
    let d_n = 384usize;
    let d_units_n = d_k / 128;
    let d_blocks = d_n / 128;
    let u_cfgs = [
        (
            BITS_ALL[seed as usize % BITS_ALL.len()],
            ALL_CODEBOOKS[seed as usize % ALL_CODEBOOKS.len()],
        ),
        (
            BITS_ALL[(seed as usize + 1) % BITS_ALL.len()],
            ALL_CODEBOOKS[(seed as usize + 6) % ALL_CODEBOOKS.len()],
        ),
        (
            BITS_ALL[(seed as usize + 2) % BITS_ALL.len()],
            ALL_CODEBOOKS[(seed as usize + 7) % ALL_CODEBOOKS.len()],
        ),
    ];
    let raw_units: Vec<Vec<u8>> = u_cfgs
        .iter()
        .map(|&(b, _)| random_trellis_bytes(rng, 128, d_n, b))
        .collect();
    let unit_slices: Vec<Exlr8UnitSlice<'_>> = raw_units
        .iter()
        .zip(u_cfgs.iter())
        .map(|(buf, &(b, (cb, _)))| Exlr8UnitSlice {
            bytes: buf.as_slice(),
            bits: b,
            codebook: cb,
        })
        .collect();
    let oracle_units: Vec<(&[u8], u8, OracleTrellisCode)> = raw_units
        .iter()
        .zip(u_cfgs.iter())
        .map(|(buf, &(b, (_, oc)))| (buf.as_slice(), b, oc))
        .collect();
    let (_, d_suh32, d_suh64) = random_sign_scale_f16(rng, d_k);
    let (_, d_svb32, d_svb64) = random_pos_scales_f16(rng, d_blocks);
    let (d_sout_i8, d_sout_u8) = random_signs_i8(rng, d_n);
    let act_d = random_x(rng, d_k);
    let mut act_rot_s = vec![0.0f32; d_k];
    let mut dz_s = vec![0.0f32; d_n];
    let mut out_di8 = vec![0.0f32; d_n];
    let mut out_du8 = vec![0.0f32; d_n];
    exl3_unit128_down_proj_into(
        &unit_slices,
        &d_suh32,
        &d_svb32,
        &d_sout_i8,
        d_k,
        d_n,
        &act_d,
        &mut act_rot_s,
        &mut dz_s,
        &mut out_di8,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "fused in_major down_proj_into", e))?;
    exl3_unit128_down_proj_bytes_into(
        &unit_slices,
        &d_suh32,
        &d_svb32,
        &d_sout_u8,
        d_k,
        d_n,
        &act_d,
        &mut act_rot_s,
        &mut dz_s,
        &mut out_du8,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "fused in_major down_proj_bytes_into", e))?;
    let exp_d = oracle_exlr8_unit128_in_major_down_f64(
        &oracle_units,
        &d_suh64,
        &d_sout_i8,
        &d_svb64,
        d_n,
        &to_f64(&act_d),
    );
    let e_di8 = rel_l2_f64(&to_f64(&out_di8), &exp_d);
    let e_du8 = rel_l2_f64(&to_f64(&out_du8), &exp_d);
    let d_exact_i8_u8 = out_di8
        .iter()
        .zip(out_du8.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        d_units_n == 3 && d_exact_i8_u8 && e_di8 <= F32_TOL && e_du8 <= F32_TOL,
        "fused AVX-512 in_major down_proj (multi-block 384x384 mixed width/codebook incl. pair) matches pure-f64 oracle",
        || format!("e_di8={e_di8:.3e} e_du8={e_du8:.3e} exact={d_exact_i8_u8} cfgs={u_cfgs:?}"),
    )?;
    checks += 1;

    if seed % 32 == 0 {
        let u17_n = 17usize;
        let k17 = u17_n * 128;
        let n17 = 256usize;
        let raw17: Vec<Vec<u8>> = (0..u17_n)
            .map(|u| {
                let b = BITS_ALL[(seed as usize + u) % BITS_ALL.len()];
                random_trellis_bytes(rng, 128, n17, b)
            })
            .collect();
        let slices17: Vec<Exlr8UnitSlice<'_>> = (0..u17_n)
            .map(|u| {
                let b = BITS_ALL[(seed as usize + u) % BITS_ALL.len()];
                let (cb, _) = ALL_CODEBOOKS[(seed as usize + u) % ALL_CODEBOOKS.len()];
                Exlr8UnitSlice {
                    bytes: raw17[u].as_slice(),
                    bits: b,
                    codebook: cb,
                }
            })
            .collect();
        let oracle17: Vec<(&[u8], u8, OracleTrellisCode)> = (0..u17_n)
            .map(|u| {
                let b = BITS_ALL[(seed as usize + u) % BITS_ALL.len()];
                let (_, oc) = ALL_CODEBOOKS[(seed as usize + u) % ALL_CODEBOOKS.len()];
                (raw17[u].as_slice(), b, oc)
            })
            .collect();
        let (_, suh17_32, suh17_64) = random_sign_scale_f16(rng, k17);
        let (_, svb17_32, svb17_64) = random_pos_scales_f16(rng, n17 / 128);
        let (sout17_i8, sout17_u8) = random_signs_i8(rng, n17);
        let act17 = random_x(rng, k17);
        let mut ar17 = vec![0.0f32; k17];
        let mut z17 = vec![0.0f32; n17];
        let mut out17 = vec![0.0f32; n17];
        exl3_unit128_down_proj_bytes_into(
            &slices17,
            &suh17_32,
            &svb17_32,
            &sout17_u8,
            k17,
            n17,
            &act17,
            &mut ar17,
            &mut z17,
            &mut out17,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "17-unit U_BLK=16 down_proj", e))?;
        let exp17 = oracle_exlr8_unit128_in_major_down_f64(
            &oracle17,
            &suh17_64,
            &sout17_i8,
            &svb17_64,
            n17,
            &to_f64(&act17),
        );
        let e17 = rel_l2_f64(&to_f64(&out17), &exp17);
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            e17 <= F32_TOL,
            "fused AVX-512 in_major down_proj across U_BLK=16 chunk + tail (17 units, 2176x256 mixed) matches pure-f64 oracle",
            || format!("e17={e17:.3e}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn run_exlr8_v4_release_e2e_diff(seed: u64, rng: &mut SimRng) -> Result<u64, SimFailure> {
    let scenario = "exlr8_v4_release_e2e";
    let mut checks = 0u64;

    let hidden = 256usize;
    let inter = 256usize;
    let n_units = 2usize;
    let n_blocks = hidden / 128;

    let dir = TempDirGuard::new("exlr8_v4_rel", seed)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "TempDirGuard::new", e))?;
    let dense_dir = dir.path().join("dense");
    let exp_dir = dir.path().join("experts");
    let mf_dir = dir.path().join("manifests");
    std::fs::create_dir_all(&dense_dir)
        .and_then(|()| std::fs::create_dir_all(&exp_dir))
        .and_then(|()| std::fs::create_dir_all(&mf_dir))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "mkdir release dirs", e.to_string()))?;

    let pad_bytes = [0u8; 64];
    let vocab_w = random_bf16_matrix(rng, 4 * hidden).0;
    let base_norm_bf16 = random_bf16_matrix(rng, hidden).0;
    let (qh_norm_bf16, qh_norm_f64) = random_bf16_matrix(rng, hidden);
    let vocab_bytes = write_safetensors_bytes(
        None,
        &[
            SafetensorsWriteEntry { name: "__pad.0", dtype: SafetensorsDtype::U8, shape: &[64], data: &pad_bytes },
            SafetensorsWriteEntry { name: "embed_tokens.bf16", dtype: SafetensorsDtype::BF16, shape: &[4, hidden as u64], data: &vocab_w },
            SafetensorsWriteEntry { name: "lm_head.bf16", dtype: SafetensorsDtype::BF16, shape: &[4, hidden as u64], data: &vocab_w },
            SafetensorsWriteEntry { name: "norm.weight", dtype: SafetensorsDtype::BF16, shape: &[hidden as u64], data: &base_norm_bf16 },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write vocab", e))?;
    std::fs::write(dense_dir.join("exlr8-vocab.safetensors"), &vocab_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "save vocab", e.to_string()))?;

    let k3_g = random_trellis_bytes(rng, hidden, inter, 3);
    let k3_u = random_trellis_bytes(rng, hidden, inter, 3);
    let k3_d = random_trellis_bytes(rng, inter, hidden, 3);
    let k4_g = random_trellis_bytes(rng, hidden, inter, 4);
    let k4_u = random_trellis_bytes(rng, hidden, inter, 4);
    let k4_d = random_trellis_bytes(rng, inter, hidden, 4);

    let k3_path = exp_dir.join("exlr8-layer-003.k3.safetensors");
    let k3_bytes = write_safetensors_bytes(
        None,
        &[
            SafetensorsWriteEntry { name: "trellis.gate.mul1", dtype: SafetensorsDtype::U8, shape: &[k3_g.len() as u64], data: &k3_g },
            SafetensorsWriteEntry { name: "trellis.up.mul1", dtype: SafetensorsDtype::U8, shape: &[k3_u.len() as u64], data: &k3_u },
            SafetensorsWriteEntry { name: "trellis.down.mul1", dtype: SafetensorsDtype::U8, shape: &[k3_d.len() as u64], data: &k3_d },
            SafetensorsWriteEntry { name: "shared.trellis.gate.mul1", dtype: SafetensorsDtype::U8, shape: &[k3_g.len() as u64], data: &k3_g },
            SafetensorsWriteEntry { name: "shared.trellis.up.mul1", dtype: SafetensorsDtype::U8, shape: &[k3_u.len() as u64], data: &k3_u },
            SafetensorsWriteEntry { name: "shared.trellis.down.mul1", dtype: SafetensorsDtype::U8, shape: &[k3_d.len() as u64], data: &k3_d },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "write k3 store", e))?;
    std::fs::write(&k3_path, &k3_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "save k3 store", e.to_string()))?;

    let k4_path = exp_dir.join("exlr8-layer-003.k4.safetensors");
    let k4_bytes = write_safetensors_bytes(
        None,
        &[
            SafetensorsWriteEntry { name: "trellis.gate.pmul1x", dtype: SafetensorsDtype::U8, shape: &[k4_g.len() as u64], data: &k4_g },
            SafetensorsWriteEntry { name: "trellis.up.pmul1x", dtype: SafetensorsDtype::U8, shape: &[k4_u.len() as u64], data: &k4_u },
            SafetensorsWriteEntry { name: "trellis.down.pmul1x", dtype: SafetensorsDtype::U8, shape: &[k4_d.len() as u64], data: &k4_d },
            SafetensorsWriteEntry { name: "shared.trellis.gate.pmul1x", dtype: SafetensorsDtype::U8, shape: &[k4_g.len() as u64], data: &k4_g },
            SafetensorsWriteEntry { name: "shared.trellis.up.pmul1x", dtype: SafetensorsDtype::U8, shape: &[k4_u.len() as u64], data: &k4_u },
            SafetensorsWriteEntry { name: "shared.trellis.down.pmul1x", dtype: SafetensorsDtype::U8, shape: &[k4_d.len() as u64], data: &k4_d },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "write k4 store", e))?;
    std::fs::write(&k4_path, &k4_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "save k4 store", e.to_string()))?;

    let st_k3 = SafetensorsModel::open(&k3_path)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "open k3 store", e.to_string()))?;
    let st_k4 = SafetensorsModel::open(&k4_path)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "open k4 store", e.to_string()))?;
    let make_idx_bytes = |st_w: &SafetensorsModel, suffix: &str, shared: bool, u_len: usize| -> Result<Vec<u8>, String> {
        let pfx = if shared { "shared.trellis" } else { "trellis" };
        let g_off = st_w.tensor_info(&format!("{pfx}.gate.{suffix}")).ok_or("missing gate")?.file_offset;
        let u_off = st_w.tensor_info(&format!("{pfx}.up.{suffix}")).ok_or("missing up")?.file_offset;
        let d_off = st_w.tensor_info(&format!("{pfx}.down.{suffix}")).ok_or("missing down")?.file_offset;
        let mut out = Vec::with_capacity(3 * n_units * 2 * 8);
        for base in [g_off, u_off, d_off] {
            for u in 0..n_units {
                out.extend_from_slice(&((base + u * u_len) as i64).to_le_bytes());
                out.extend_from_slice(&(u_len as i64).to_le_bytes());
            }
        }
        Ok(out)
    };
    let u3_len = k3_g.len() / n_units;
    let u4_len = k4_g.len() / n_units;
    let k3_idx = make_idx_bytes(&st_k3, "mul1", false, u3_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "make k3 idx", e))?;
    let k3_sidx = make_idx_bytes(&st_k3, "mul1", true, u3_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "make shared k3 idx", e))?;
    let k4_idx = make_idx_bytes(&st_k4, "pmul1x", false, u4_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "make k4 idx", e))?;
    let k4_sidx = make_idx_bytes(&st_k4, "pmul1x", true, u4_len)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "make shared k4 idx", e))?;

    let (signs_in_i8, signs_in_u8) = random_signs_i8(rng, hidden);
    let (signs_out_i8, _) = random_signs_i8(rng, hidden);
    let signs_out_u8: Vec<u8> = signs_out_i8.iter().map(|&v| v as u8).collect();
    let (k3_su_g_b, _, k3_su_g_64) = random_pos_scales_f16(rng, n_blocks);
    let (k3_su_u_b, _, k3_su_u_64) = random_pos_scales_f16(rng, n_blocks);
    let (k3_sv_g_b, _, k3_sv_g_64) = random_sign_scale_f16(rng, inter);
    let (k3_sv_u_b, _, k3_sv_u_64) = random_sign_scale_f16(rng, inter);
    let (k3_su_d_b, _, k3_su_d_64) = random_sign_scale_f16(rng, inter);
    let (k3_sv_d_b, _, k3_sv_d_64) = random_pos_scales_f16(rng, n_blocks);
    let (k4_su_g_base_b, _, k4_su_g_base_64) = random_pos_scales_f16(rng, n_blocks);
    let k4_su_g_qh_b: Vec<u16> = k4_su_g_base_64
        .iter()
        .map(|&v| oracle_f64_to_f16_bits_rne(v * 2.5))
        .collect();
    let k4_su_g_qh_64: Vec<f64> = k4_su_g_qh_b.iter().map(|&b| oracle_f16_bits_to_f64(b)).collect();
    let (k4_su_u_b, _, k4_su_u_64) = random_pos_scales_f16(rng, n_blocks);
    let (k4_sv_g_base_b, _, _) = random_sign_scale_f16(rng, inter);
    let (k4_sv_g_qh_b, _, k4_sv_g_qh_64) = random_sign_scale_f16(rng, inter);
    let (k4_sv_u_b, _, k4_sv_u_64) = random_sign_scale_f16(rng, inter);

    let k3_su_g_raw = u16_le_bytes(&k3_su_g_b);
    let k3_su_u_raw = u16_le_bytes(&k3_su_u_b);
    let k3_sv_g_raw = u16_le_bytes(&k3_sv_g_b);
    let k3_sv_u_raw = u16_le_bytes(&k3_sv_u_b);
    let k3_su_d_raw = u16_le_bytes(&k3_su_d_b);
    let k3_sv_d_raw = u16_le_bytes(&k3_sv_d_b);
    let k4_su_g_base_raw = u16_le_bytes(&k4_su_g_base_b);
    let k4_su_g_qh_raw = u16_le_bytes(&k4_su_g_qh_b);
    let k4_su_u_raw = u16_le_bytes(&k4_su_u_b);
    let k4_sv_g_base_raw = u16_le_bytes(&k4_sv_g_base_b);
    let k4_sv_g_qh_raw = u16_le_bytes(&k4_sv_g_qh_b);
    let k4_sv_u_raw = u16_le_bytes(&k4_sv_u_b);

    let idx_bytes = write_safetensors_bytes(
        None,
        &[
            SafetensorsWriteEntry { name: "__pad.0", dtype: SafetensorsDtype::U8, shape: &[64], data: &pad_bytes },
            SafetensorsWriteEntry { name: "signs.in", dtype: SafetensorsDtype::I8, shape: &[hidden as u64], data: &signs_in_u8 },
            SafetensorsWriteEntry { name: "signs.out", dtype: SafetensorsDtype::I8, shape: &[hidden as u64], data: &signs_out_u8 },
            SafetensorsWriteEntry { name: "k3.index", dtype: SafetensorsDtype::I64, shape: &[1, 3, n_units as u64, 2], data: &k3_idx },
            SafetensorsWriteEntry { name: "k3.gate.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k3_su_g_raw },
            SafetensorsWriteEntry { name: "k3.gate.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k3_sv_g_raw },
            SafetensorsWriteEntry { name: "k3.up.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k3_su_u_raw },
            SafetensorsWriteEntry { name: "k3.up.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k3_sv_u_raw },
            SafetensorsWriteEntry { name: "k3.down.suh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k3_su_d_raw },
            SafetensorsWriteEntry { name: "k3.down.sv_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k3_sv_d_raw },
            SafetensorsWriteEntry { name: "k4.index", dtype: SafetensorsDtype::I64, shape: &[1, 3, n_units as u64, 2], data: &k4_idx },
            SafetensorsWriteEntry { name: "k4.gate.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k4_su_g_base_raw },
            SafetensorsWriteEntry { name: "k4.gate.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k4_sv_g_base_raw },
            SafetensorsWriteEntry { name: "k4.up.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k4_su_u_raw },
            SafetensorsWriteEntry { name: "k4.up.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k4_sv_u_raw },
            SafetensorsWriteEntry { name: "k4.down.suh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k3_su_d_raw },
            SafetensorsWriteEntry { name: "k4.down.sv_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k3_sv_d_raw },
            SafetensorsWriteEntry { name: "shared.k3.index", dtype: SafetensorsDtype::I64, shape: &[1, 3, n_units as u64, 2], data: &k3_sidx },
            SafetensorsWriteEntry { name: "shared.k3.gate.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k3_su_g_raw },
            SafetensorsWriteEntry { name: "shared.k3.gate.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k3_sv_g_raw },
            SafetensorsWriteEntry { name: "shared.k3.up.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k3_su_u_raw },
            SafetensorsWriteEntry { name: "shared.k3.up.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k3_sv_u_raw },
            SafetensorsWriteEntry { name: "shared.k3.down.suh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k3_su_d_raw },
            SafetensorsWriteEntry { name: "shared.k3.down.sv_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k3_sv_d_raw },
            SafetensorsWriteEntry { name: "shared.k4.index", dtype: SafetensorsDtype::I64, shape: &[1, 3, n_units as u64, 2], data: &k4_sidx },
            SafetensorsWriteEntry { name: "shared.k4.gate.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k4_su_g_base_raw },
            SafetensorsWriteEntry { name: "shared.k4.gate.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k4_sv_g_base_raw },
            SafetensorsWriteEntry { name: "shared.k4.up.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k4_su_u_raw },
            SafetensorsWriteEntry { name: "shared.k4.up.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k4_sv_u_raw },
            SafetensorsWriteEntry { name: "shared.k4.down.suh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k3_su_d_raw },
            SafetensorsWriteEntry { name: "shared.k4.down.sv_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k3_sv_d_raw },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "write index.safetensors", e))?;
    std::fs::write(exp_dir.join("exlr8-layer-003.index.safetensors"), &idx_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "save index.safetensors", e.to_string()))?;

    let mut qh_meta = BTreeMap::new();
    qh_meta.insert("format".to_string(), "exlr8-v4-manifest".to_string());
    qh_meta.insert(
        "manifest".to_string(),
        r#"{"format":"exlr8-v4-manifest","name":"qh-synth","layers":{"3":{"gate":[[3,4]],"up":[[3,4]],"down":[3],"shared":{"gate":[4,4],"up":[4,4],"down":4}}},"requires":{"trellis":["k3 mul1","k4 pmul1x"],"stores":[],"mixing":"none"}}"#.to_string(),
    );
    let mf_path = mf_dir.join("exlr8-manifest-qh.safetensors");
    let mf_bytes = write_safetensors_bytes(
        Some(&qh_meta),
        &[
            SafetensorsWriteEntry { name: "__pad.0", dtype: SafetensorsDtype::U8, shape: &[64], data: &pad_bytes },
            SafetensorsWriteEntry { name: "vocab.norm.weight", dtype: SafetensorsDtype::BF16, shape: &[hidden as u64], data: &qh_norm_bf16 },
            SafetensorsWriteEntry { name: "experts.L003.k4.gate.su_block", dtype: SafetensorsDtype::F16, shape: &[1, n_blocks as u64], data: &k4_su_g_qh_raw },
            SafetensorsWriteEntry { name: "experts.L003.k4.gate.svh", dtype: SafetensorsDtype::F16, shape: &[1, inter as u64], data: &k4_sv_g_qh_raw },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "write qh manifest", e))?;
    std::fs::write(&mf_path, &mf_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "save qh manifest", e.to_string()))?;

    let rel = Exlr8V4OpenedRelease::open(dir.path(), &[], &mf_path, Some(Glm53Config::official_744b()))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "Exlr8V4OpenedRelease::open", e))?;
    let mut norm_got = vec![0.0f32; hidden];
    rel.decode_vocab_norm_f32(&mut norm_got)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "decode_vocab_norm_f32", e))?;
    let norm_matches = norm_got
        .iter()
        .zip(qh_norm_f64.iter())
        .all(|(&g, &e)| f32_matches_f64_exact(g, e));

    let eidx = rel
        .expert_index(3)
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 3, "expert_index(3)", "missing".to_string()))?;
    let qheal = rel.qheal.as_ref();
    let mut g_binds = Vec::new();
    let mut u_binds = Vec::new();
    let mut d_binds = Vec::new();
    rel.fill_expert_units(3, false, 0, EXLR8_PROJ_GATE, &mut g_binds)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "fill gate units", e))?;
    rel.fill_expert_units(3, false, 0, EXLR8_PROJ_UP, &mut u_binds)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "fill up units", e))?;
    rel.fill_expert_units(3, false, 0, EXLR8_PROJ_DOWN, &mut d_binds)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "fill down units", e))?;
    let g_slices: Vec<Exlr8UnitSlice<'_>> = g_binds.iter().copied().map(Exlr8UnitSlice::from).collect();
    let u_slices: Vec<Exlr8UnitSlice<'_>> = u_binds.iter().copied().map(Exlr8UnitSlice::from).collect();
    let d_slices: Vec<Exlr8UnitSlice<'_>> = d_binds.iter().copied().map(Exlr8UnitSlice::from).collect();

    let mut scratch = ExpertWorkerScratch::new(hidden, inter);
    eidx.decode_gate_up_su_block_f32(false, 3, false, 0, qheal, &mut scratch.su_block_gate[..n_blocks])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "su_block gate k3", e))?;
    eidx.decode_gate_up_su_block_f32(false, 4, false, 0, qheal, &mut scratch.su_block_gate[n_blocks..2 * n_blocks])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "su_block gate k4", e))?;
    eidx.decode_gate_up_su_block_f32(false, 3, true, 0, qheal, &mut scratch.su_block_up[..n_blocks])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "su_block up k3", e))?;
    eidx.decode_gate_up_su_block_f32(false, 4, true, 0, qheal, &mut scratch.su_block_up[n_blocks..2 * n_blocks])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "su_block up k4", e))?;
    eidx.decode_gate_up_svh_unit_f32(false, 3, false, 0, 0, qheal, &mut scratch.svh_tmp[..128])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "svh gate u0", e))?;
    eidx.decode_gate_up_svh_unit_f32(false, 4, false, 0, 1, qheal, &mut scratch.svh_tmp[128..256])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "svh gate u1", e))?;
    eidx.decode_gate_up_svh_unit_f32(false, 3, true, 0, 0, qheal, &mut scratch.svh_up_tmp[..128])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "svh up u0", e))?;
    eidx.decode_gate_up_svh_unit_f32(false, 4, true, 0, 1, qheal, &mut scratch.svh_up_tmp[128..256])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "svh up u1", e))?;
    eidx.decode_down_suh_f32(false, 3, 0, qheal, &mut scratch.suh_tmp[..inter])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "down suh", e))?;
    eidx.decode_down_sv_block_f32(false, 3, 0, qheal, &mut scratch.sv_block_down[..n_blocks])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "down sv_block", e))?;

    let x = random_x(rng, hidden);
    let x64 = to_f64(&x);
    let mut x_sf = vec![0.0f32; hidden];
    apply_signs_bytes_fwht128_into(
        &x,
        eidx.signs_in_raw().map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "signs_in_raw", e))?,
        &mut x_sf,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "apply_signs_bytes", e))?;
    exl3_unit128_fused_gate_up_silu_mixed_into(
        &g_slices,
        &u_slices,
        &x_sf,
        &scratch.su_block_gate[..2 * n_blocks],
        &[0, 1],
        &scratch.su_block_up[..2 * n_blocks],
        &[0, 1],
        &scratch.svh_tmp[..inter],
        &scratch.svh_up_tmp[..inter],
        hidden,
        inter,
        &mut scratch.x_rot,
        &mut scratch.x_rot_aux,
        &mut scratch.act,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "rel fused mixed", e))?;
    exl3_unit128_down_proj_bytes_into(
        &d_slices,
        &scratch.suh_tmp[..inter],
        &scratch.sv_block_down[..n_blocks],
        eidx.signs_out_raw().map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "signs_out_raw", e))?,
        inter,
        hidden,
        &scratch.act,
        &mut scratch.down_rot,
        &mut scratch.down_z,
        &mut scratch.out,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "rel down proj", e))?;

    let mut svh_g_qh_comb = k3_sv_g_64[..128].to_vec();
    svh_g_qh_comb.extend_from_slice(&k4_sv_g_qh_64[128..256]);
    let mut svh_u_comb = k3_sv_u_64[..128].to_vec();
    svh_u_comb.extend_from_slice(&k4_sv_u_64[128..256]);
    let exp_qh = oracle_exlr8_unit128_expert_mlp_f64(
        &[
            (&k3_g[..u3_len], 3, OracleTrellisCode::Mul1E4m3, &k3_su_g_64),
            (&k4_g[u4_len..], 4, OracleTrellisCode::Pmul1x, &k4_su_g_qh_64),
        ],
        &[
            (&k3_u[..u3_len], 3, OracleTrellisCode::Mul1E4m3, &k3_su_u_64),
            (&k4_u[u4_len..], 4, OracleTrellisCode::Pmul1x, &k4_su_u_64),
        ],
        &[
            (&k3_d[..u3_len], 3, OracleTrellisCode::Mul1E4m3),
            (&k3_d[u3_len..], 3, OracleTrellisCode::Mul1E4m3),
        ],
        &signs_in_i8,
        &signs_out_i8,
        &svh_g_qh_comb,
        &svh_u_comb,
        &k3_su_d_64,
        &k3_sv_d_64,
        hidden,
        &x64,
    );
    let exp_base = oracle_exlr8_unit128_expert_mlp_f64(
        &[
            (&k3_g[..u3_len], 3, OracleTrellisCode::Mul1E4m3, &k3_su_g_64),
            (&k4_g[u4_len..], 4, OracleTrellisCode::Pmul1x, &k4_su_g_base_64),
        ],
        &[
            (&k3_u[..u3_len], 3, OracleTrellisCode::Mul1E4m3, &k3_su_u_64),
            (&k4_u[u4_len..], 4, OracleTrellisCode::Pmul1x, &k4_su_u_64),
        ],
        &[
            (&k3_d[..u3_len], 3, OracleTrellisCode::Mul1E4m3),
            (&k3_d[u3_len..], 3, OracleTrellisCode::Mul1E4m3),
        ],
        &signs_in_i8,
        &signs_out_i8,
        &svh_g_qh_comb,
        &svh_u_comb,
        &k3_su_d_64,
        &k3_sv_d_64,
        hidden,
        &x64,
    );
    let e_qh = rel_l2_f64(&to_f64(&scratch.out), &exp_qh);
    let diff_base = rel_l2_f64(&to_f64(&scratch.out), &exp_base);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        norm_matches
            && g_slices[0].codebook == TrellisCodebook::Mul1E4m3
            && g_slices[1].codebook == TrellisCodebook::Pmul1x
            && e_qh <= F32_TOL
            && diff_base > 1e-4
            && classify_mount_path_str("/optane-pool/models/glm53/a") == Exlr8PlacementTier::OptanePool
            && classify_mount_path_str("/optane/models/glm53/b") == Exlr8PlacementTier::OptanePmem0,
        "multi-shard EXLR8 v1.0 release (index + K3 mul1 + K4 pmul1x + QAT qh overlay + __pad) matches pure-f64 oracle",
        || format!("norm={norm_matches} e_qh={e_qh:.3e} diff_base={diff_base:.3e}"),
    )?;
    checks += 1;

    let kr_raw = random_trellis_bytes(rng, 128, 128, 3);
    let (kr_suh_b, _, kr_suh64) = random_sign_scale_f16(rng, 128);
    let (kr_svh_b, _, kr_svh64) = random_sign_scale_f16(rng, 128);
    let kr_suh_raw = u16_le_bytes(&kr_suh_b);
    let kr_svh_raw = u16_le_bytes(&kr_svh_b);
    let mcg_i32 = (TRELLIS_MCG_MAGIC as i32).to_le_bytes();

    let u_out_raw = random_trellis_bytes(rng, 256, 256, 6);
    let (uo_suh_b, _, uo_suh64) = random_sign_scale_f16(rng, 256);
    let (uo_svh_b, _, uo_svh64) = random_sign_scale_f16(rng, 256);
    let uo_suh_raw = u16_le_bytes(&uo_suh_b);
    let uo_svh_raw = u16_le_bytes(&uo_svh_b);
    let mut dense_meta = BTreeMap::new();
    dense_meta.insert("format".to_string(), "exlr8-v4".to_string());
    dense_meta.insert(
        "matrices".to_string(),
        r#"{"qa":{"format":"trellis k6","side":"out","unit":128},"op":{"format":"trellis k6","side":"in","unit":128}}"#.to_string(),
    );
    let u_unit_bytes = (u_out_raw.len() / 2) as u64;
    let kr_st_bytes = write_safetensors_bytes(
        Some(&dense_meta),
        &[
            SafetensorsWriteEntry { name: "__pad.0", dtype: SafetensorsDtype::U8, shape: &[64], data: &pad_bytes },
            SafetensorsWriteEntry { name: "kr.trellis", dtype: SafetensorsDtype::I16, shape: &[8, 8, 48], data: &kr_raw },
            SafetensorsWriteEntry { name: "kr.suh", dtype: SafetensorsDtype::F16, shape: &[128], data: &kr_suh_raw },
            SafetensorsWriteEntry { name: "kr.svh", dtype: SafetensorsDtype::F16, shape: &[128], data: &kr_svh_raw },
            SafetensorsWriteEntry { name: "kr.mcg", dtype: SafetensorsDtype::I32, shape: &[], data: &mcg_i32 },
            SafetensorsWriteEntry { name: "qa.trellis.mul1-f16", dtype: SafetensorsDtype::U8, shape: &[2, u_unit_bytes], data: &u_out_raw },
            SafetensorsWriteEntry { name: "qa.suh", dtype: SafetensorsDtype::F16, shape: &[256], data: &uo_suh_raw },
            SafetensorsWriteEntry { name: "qa.svh", dtype: SafetensorsDtype::F16, shape: &[256], data: &uo_svh_raw },
            SafetensorsWriteEntry { name: "op.trellis.mul1-f16", dtype: SafetensorsDtype::U8, shape: &[2, u_unit_bytes], data: &u_out_raw },
            SafetensorsWriteEntry { name: "op.suh", dtype: SafetensorsDtype::F16, shape: &[256], data: &uo_suh_raw },
            SafetensorsWriteEntry { name: "op.svh", dtype: SafetensorsDtype::F16, shape: &[256], data: &uo_svh_raw },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "write krishando+unit128 st", e))?;
    let kr_guard = TempFileGuard::new("glm53_kr_u128", seed, "safetensors");
    std::fs::write(kr_guard.path(), &kr_st_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "save kr_u128", e.to_string()))?;
    let st_kr = SafetensorsModel::open(kr_guard.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "open kr_u128", e.to_string()))?;
    let qcfg = Exl3QuantizationConfig::from_hf_config_json(
        br#"{"quantization_config":{"quant_method":"exl3","routed_codebook":"mcg_e4m3","backbone_format":"fp8"}}"#,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "Exl3QuantizationConfig", e))?;
    let kr_spec = Exl3ModelMap::inspect_matrix_with_quant_cfg(&st_kr, "kr", None, None, None, qcfg.as_ref(), true)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "inspect kr mcg", e))?;
    let kr_view = Exl3ModelMap::resolve_matrix(&st_kr, &kr_spec)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "resolve kr mcg", e))?;
    let qa_spec = Exl3ModelMap::inspect_matrix(&st_kr, "qa", None, None, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "inspect qa unit128", e))?;
    let op_spec = Exl3ModelMap::inspect_matrix(&st_kr, "op", None, None, None)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "inspect op unit128", e))?;
    let qa_view = Exl3ModelMap::resolve_matrix(&st_kr, &qa_spec)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "resolve qa unit128", e))?;
    let op_view = Exl3ModelMap::resolve_matrix(&st_kr, &op_spec)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "resolve op unit128", e))?;

    let mut xr_s = vec![0.0f32; 256];
    let mut z_s = vec![0.0f32; 256];
    let mut suh_s = vec![0.0f32; 256];
    let mut svh_s = vec![0.0f32; 256];
    let mut y_kr = vec![0.0f32; 128];
    let mut y_qa = vec![0.0f32; 256];
    let mut y_op = vec![0.0f32; 256];
    let x128 = &x[..128];
    eval_matrix_view_cpu_into(&kr_view, x128, &mut xr_s, &mut z_s, &mut suh_s, &mut svh_s, &mut y_kr)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "eval kr_view into", e))?;
    eval_matrix_view_cpu_into(&qa_view, &x, &mut xr_s, &mut z_s, &mut suh_s, &mut svh_s, &mut y_qa)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "eval qa_view into", e))?;
    eval_matrix_view_cpu_into(&op_view, &x, &mut xr_s, &mut z_s, &mut suh_s, &mut svh_s, &mut y_op)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "eval op_view into", e))?;

    let e_kr = rel_l2_f64(
        &to_f64(&y_kr),
        &oracle_trellis_matvec_f64(&kr_raw, 128, 128, 3, OracleTrellisCode::McgE4m3, &kr_suh64, &kr_svh64, &to_f64(x128)),
    );
    let qa_kn = oracle_exlr8_reorder_unit_out_major_to_kn(&u_out_raw, 256, 256, 6);
    let op_kn = oracle_exlr8_reorder_unit_in_major_to_kn(&u_out_raw, 256, 256, 6);
    let e_qa = rel_l2_f64(
        &to_f64(&y_qa),
        &oracle_trellis_matvec_f64(&qa_kn, 256, 256, 6, OracleTrellisCode::Mul1F16Exact, &uo_suh64, &uo_svh64, &x64),
    );
    let e_op = rel_l2_f64(
        &to_f64(&y_op),
        &oracle_trellis_matvec_f64(&op_kn, 256, 256, 6, OracleTrellisCode::Mul1F16Exact, &uo_suh64, &uo_svh64, &x64),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        matches!(kr_spec, Glm53MatrixSpec::Trellis16x16(ref t) if t.codebook == TrellisCodebook::McgE4m3)
            && matches!(qa_spec, Glm53MatrixSpec::Unit128Trellis(ref u) if u.layout == Exlr8UnitLayout::OutMajor && u.codebook == TrellisCodebook::Mul1F16Exact && u.bits == 6)
            && matches!(op_spec, Glm53MatrixSpec::Unit128Trellis(ref u) if u.layout == Exlr8UnitLayout::InMajor && u.codebook == TrellisCodebook::Mul1F16Exact && u.bits == 6)
            && e_kr <= F32_TOL
            && e_qa <= F32_TOL
            && e_op <= F32_TOL,
        "Krishando 0-D I32 .mcg -> McgE4m3 and 2D U8 Unit128Trellis OutMajor/InMajor views match pure-f64 oracle",
        || format!("kr={e_kr:.3e} qa={e_qa:.3e} op={e_op:.3e}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_wave5_zero_div_and_batch_unit128_diff(
    seed: u64,
    rng: &mut SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "exl3_wave5_zero_div_batch_unit128";
    let mut checks = 0u64;

    let k = 256usize;
    let n = 256usize;
    let n_blocks = k / 128;
    let x_vec = random_x(rng, k);
    let x_f64 = to_f64(&x_vec);
    let (signs_in_i8, signs_in_u8) = random_signs_i8(rng, k);
    let (signs_out_i8, signs_out_u8) = random_signs_i8(rng, k);
    let ones_su64 = vec![1.0f64; n_blocks];
    let ones_svh128 = vec![1.0f64; 128];
    let ones_suh_n = vec![1.0f64; n];
    let ones_signs_k = vec![1i8; k];
    let mut x_sf = vec![0.0f32; k];
    apply_signs_bytes_fwht128_into(&x_vec, &signs_in_u8, &mut x_sf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "apply_signs_bytes_fwht128_into", e))?;

    let act_vec = random_x(rng, n);
    let act_f64 = to_f64(&act_vec);
    let mut act_rot = act_vec.clone();
    fwht128_inplace(&mut act_rot)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "fwht128_inplace act", e))?;

    let extra_cbs: [(TrellisCodebook, OracleTrellisCode); 3] = [
        (TrellisCodebook::Mul1F16Exact, OracleTrellisCode::Mul1F16Exact),
        (TrellisCodebook::Mcg, OracleTrellisCode::Mcg),
        (TrellisCodebook::Pmul1xF16, OracleTrellisCode::Pmul1xF16Exact),
    ];
    let extra_pair = extra_cbs[seed as usize % extra_cbs.len()];
    let cbs: [(TrellisCodebook, OracleTrellisCode); 4] = [
        (TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
        (TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3),
        extra_pair,
    ];

    let mut max_out_err = 0.0f64;
    let mut max_in_single_err = 0.0f64;
    let mut max_in_multi_err = 0.0f64;
    let mut worst_case = String::new();

    for &bits in &BITS_ALL {
        let out_u_bytes = random_trellis_bytes(rng, k, 128, bits);
        let in_u0_bytes = random_trellis_bytes(rng, 128, k, bits);
        let in_u1_bytes = random_trellis_bytes(rng, 128, k, bits);

        for &(cb, ocode) in &cbs {
            let out_unit = Exlr8UnitSlice {
                bytes: &out_u_bytes,
                bits,
                codebook: cb,
            };
            let mut got_z128 = [0.0f32; 128];
            exl3_unit128_out_major_matvec_unit_into(out_unit, k, &x_sf, &mut got_z128)
                .map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        0,
                        "exl3_unit128_out_major_matvec_unit_into",
                        format!("bits={bits} cb={cb:?}: {e}"),
                    )
                })?;
            let mut got_out128 = got_z128;
            fwht128_inplace(&mut got_out128)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "fwht128 out128", e))?;
            let exp_out128 = oracle_exlr8_unit128_out_major_matvec_f64(
                &[(&out_u_bytes, bits, ocode, &ones_su64)],
                &signs_in_i8,
                &ones_svh128,
                k,
                &x_f64,
            );
            let e_out = rel_l2_f64(&to_f64(&got_out128), &exp_out128);
            if e_out > max_out_err {
                max_out_err = e_out;
                worst_case = format!("out_major bits={bits} cb={cb:?} err={e_out:.3e}");
            }

            let in_u0 = Exlr8UnitSlice {
                bytes: &in_u0_bytes,
                bits,
                codebook: cb,
            };
            let in_u1 = Exlr8UnitSlice {
                bytes: &in_u1_bytes,
                bits,
                codebook: cb,
            };
            let mut z_single = vec![0.0f32; k];
            exl3_unit128_in_major_matvec_unit_add_into(in_u0, k, &act_rot[..128], &mut z_single)
                .map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        0,
                        "exl3_unit128_in_major_matvec_unit_add_into",
                        format!("bits={bits} cb={cb:?}: {e}"),
                    )
                })?;
            fwht128_inplace(&mut z_single)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "fwht128 in single", e))?;
            let exp_in_single = oracle_exlr8_unit128_in_major_down_f64(
                &[(&in_u0_bytes, bits, ocode)],
                &ones_suh_n[..128],
                &ones_signs_k,
                &ones_su64,
                k,
                &act_f64[..128],
            );
            let e_in_s = rel_l2_f64(&to_f64(&z_single), &exp_in_single);
            if e_in_s > max_in_single_err {
                max_in_single_err = e_in_s;
                if e_in_s > F32_TOL {
                    worst_case = format!("in_single bits={bits} cb={cb:?} err={e_in_s:.3e}");
                }
            }

            let mut z_multi = vec![0.0f32; k];
            exl3_unit128_in_major_matvec_units_add_into(
                &[in_u0, in_u1],
                k,
                &act_rot,
                &mut z_multi,
            )
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    0,
                    "exl3_unit128_in_major_matvec_units_add_into",
                    format!("bits={bits} cb={cb:?}: {e}"),
                )
            })?;
            fwht128_inplace(&mut z_multi)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "fwht128 in multi", e))?;
            let exp_in_multi = oracle_exlr8_unit128_in_major_down_f64(
                &[(&in_u0_bytes, bits, ocode), (&in_u1_bytes, bits, ocode)],
                &ones_suh_n,
                &ones_signs_k,
                &ones_su64,
                k,
                &act_f64,
            );
            let e_in_m = rel_l2_f64(&to_f64(&z_multi), &exp_in_multi);
            if e_in_m > max_in_multi_err {
                max_in_multi_err = e_in_m;
                if e_in_m > F32_TOL {
                    worst_case = format!("in_multi bits={bits} cb={cb:?} err={e_in_m:.3e}");
                }
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        max_out_err <= F32_TOL && max_in_single_err <= F32_TOL && max_in_multi_err <= F32_TOL,
        "zero-div sequential unit-128 out_major & in_major match pure-f64 oracle across BITS=[2,3,4,6,8] and Mul1E4m3/Pmul1x/McgE4m3",
        || format!("out={max_out_err:.3e} in_single={max_in_single_err:.3e} in_multi={max_in_multi_err:.3e} worst={worst_case}"),
    )?;
    checks += 1;

    let (_, su_g0_32, su_g0_64) = random_pos_scales_f16(rng, n_blocks);
    let (_, su_g1_32, su_g1_64) = random_pos_scales_f16(rng, n_blocks);
    let (_, su_u0_32, su_u0_64) = random_pos_scales_f16(rng, n_blocks);
    let (_, su_u1_32, su_u1_64) = random_pos_scales_f16(rng, n_blocks);
    let (_, svh_g32, svh_g64) = random_sign_scale_f16(rng, n);
    let (_, svh_u32, svh_u64) = random_sign_scale_f16(rng, n);
    let (_, suh_d32, suh_d64) = random_sign_scale_f16(rng, n);
    let (_, sv_d32, sv_d64) = random_pos_scales_f16(rng, n_blocks);

    let mut su_g_two = su_g0_32.clone();
    su_g_two.extend_from_slice(&su_g1_32);
    let mut su_u_two = su_u0_32.clone();
    su_u_two.extend_from_slice(&su_u1_32);

    let max_m_w5 = 8usize.min(EXL3_UNIT128_MAX_BATCH);
    let mut xs_f64_all: Vec<Vec<f64>> = Vec::with_capacity(max_m_w5);
    let mut xsf_all: Vec<Vec<f32>> = Vec::with_capacity(max_m_w5);
    for _ in 0..max_m_w5 {
        let xi = random_x(rng, k);
        let mut xri = vec![0.0f32; k];
        apply_signs_bytes_fwht128_into(&xi, &signs_in_u8, &mut xri).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 1, "apply_signs_bytes_fwht128_into batch", e)
        })?;
        xs_f64_all.push(to_f64(&xi));
        xsf_all.push(xri);
    }

    let alt_bits = BITS_ALL[seed as usize % BITS_ALL.len()];
    let (alt_cb, alt_oc) = cbs[(seed as usize / 3) % cbs.len()];
    let regimes: [(u8, TrellisCodebook, OracleTrellisCode, u8, TrellisCodebook, OracleTrellisCode); 3] = [
        (
            4,
            TrellisCodebook::Mul1E4m3,
            OracleTrellisCode::Mul1E4m3,
            4,
            TrellisCodebook::Mul1E4m3,
            OracleTrellisCode::Mul1E4m3,
        ),
        (
            4,
            TrellisCodebook::Pmul1x,
            OracleTrellisCode::Pmul1x,
            4,
            TrellisCodebook::Pmul1x,
            OracleTrellisCode::Pmul1x,
        ),
        (
            3,
            TrellisCodebook::Mul1E4m3,
            OracleTrellisCode::Mul1E4m3,
            alt_bits,
            alt_cb,
            alt_oc,
        ),
    ];

    let mut bscratch = Unit128BatchScratch::new(k, n, EXL3_UNIT128_MAX_BATCH);
    let bscratch_bytes = bscratch.allocated_bytes();
    let mut single_ws = ExpertWorkerScratch::new(k, n);
    let mut max_batch_err = 0.0f64;
    let mut max_m1_vs_single_err = 0.0f64;
    let mut reject_ok = true;

    for (ri, &(b0, cb0, oc0, b1, cb1, oc1)) in regimes.iter().enumerate() {
        let g0 = random_trellis_bytes(rng, k, 128, b0);
        let g1 = random_trellis_bytes(rng, k, 128, b1);
        let u0 = random_trellis_bytes(rng, k, 128, b0);
        let u1 = random_trellis_bytes(rng, k, 128, b1);
        let d0 = random_trellis_bytes(rng, 128, k, b0);
        let d1 = random_trellis_bytes(rng, 128, k, b1);

        let g_slices = [
            Exlr8UnitSlice { bytes: &g0, bits: b0, codebook: cb0 },
            Exlr8UnitSlice { bytes: &g1, bits: b1, codebook: cb1 },
        ];
        let u_slices = [
            Exlr8UnitSlice { bytes: &u0, bits: b0, codebook: cb0 },
            Exlr8UnitSlice { bytes: &u1, bits: b1, codebook: cb1 },
        ];
        let d_slices = [
            Exlr8UnitSlice { bytes: &d0, bits: b0, codebook: cb0 },
            Exlr8UnitSlice { bytes: &d1, bits: b1, codebook: cb1 },
        ];
        let su_idx: [u8; 2] = if ri == 2 { [0, 1] } else { [0, 0] };
        let su_g_ref = if ri == 2 { &su_g_two[..] } else { &su_g0_32[..] };
        let su_u_ref = if ri == 2 { &su_u_two[..] } else { &su_u0_32[..] };
        let su_g1_ref64 = if ri == 2 { &su_g1_64[..] } else { &su_g0_64[..] };
        let su_u1_ref64 = if ri == 2 { &su_u1_64[..] } else { &su_u0_64[..] };

        let mut exp_rows: Vec<Vec<f64>> = Vec::with_capacity(max_m_w5);
        for t in 0..max_m_w5 {
            exp_rows.push(oracle_exlr8_unit128_expert_mlp_f64(
                &[(&g0, b0, oc0, &su_g0_64), (&g1, b1, oc1, su_g1_ref64)],
                &[(&u0, b0, oc0, &su_u0_64), (&u1, b1, oc1, su_u1_ref64)],
                &[(&d0, b0, oc0), (&d1, b1, oc1)],
                &signs_in_i8,
                &signs_out_i8,
                &svh_g64,
                &svh_u64,
                &suh_d64,
                &sv_d64,
                k,
                &xs_f64_all[t],
            ));
        }

        exl3_unit128_fused_gate_up_silu_mixed_into(
            &g_slices,
            &u_slices,
            &xsf_all[0],
            su_g_ref,
            &su_idx,
            su_u_ref,
            &su_idx,
            &svh_g32,
            &svh_u32,
            k,
            n,
            &mut single_ws.x_rot,
            &mut single_ws.x_rot_aux,
            &mut single_ws.act,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1 + ri as u64, "single fused", e))?;
        exl3_unit128_down_proj_bytes_into(
            &d_slices,
            &suh_d32,
            &sv_d32,
            &signs_out_u8,
            n,
            k,
            &single_ws.act,
            &mut single_ws.down_rot,
            &mut single_ws.down_z,
            &mut single_ws.out,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1 + ri as u64, "single down", e))?;

        let m_range: &[usize] = if ri == 2 {
            &[1, 2, 3, 4, 5, 6, 7, 8]
        } else {
            &[1, 2, 4, 5, 8]
        };
        for &m_batch in m_range {
            let x_refs: Vec<&[f32]> = (0..m_batch).map(|t| xsf_all[t].as_slice()).collect();
            let mut out_vecs = vec![vec![0.0f32; k]; m_batch];
            let mut out_refs: Vec<&mut [f32]> =
                out_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
            exl3_unit128_expert_batch_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &x_refs,
                su_g_ref,
                &su_idx,
                su_u_ref,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k,
                n,
                &mut bscratch,
                &mut out_refs,
            )
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    1 + ri as u64,
                    "exl3_unit128_expert_batch_into",
                    format!("regime={ri} m={m_batch}: {e}"),
                )
            })?;
            for t in 0..m_batch {
                let err = rel_l2_f64(&to_f64(&out_vecs[t]), &exp_rows[t]);
                max_batch_err = max_batch_err.max(err);
            }
            if m_batch == 1 {
                let e_m1 = rel_l2_f64(&to_f64(&out_vecs[0]), &to_f64(&single_ws.out));
                max_m1_vs_single_err = max_m1_vs_single_err.max(e_m1);
            }
        }

        if ri == 0 {
            let empty_x: [&[f32]; 0] = [];
            let mut empty_o: [&mut [f32]; 0] = [];
            let err_zero = exl3_unit128_expert_batch_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &empty_x,
                su_g_ref,
                &su_idx,
                su_u_ref,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k,
                n,
                &mut bscratch,
                &mut empty_o,
            )
            .is_err();
            let over_x: Vec<&[f32]> = (0..EXL3_UNIT128_MAX_BATCH + 1)
                .map(|t| xsf_all[t % max_m_w5].as_slice())
                .collect();
            let mut over_vecs = vec![vec![0.0f32; k]; EXL3_UNIT128_MAX_BATCH + 1];
            let mut over_o: Vec<&mut [f32]> =
                over_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
            let err_over = exl3_unit128_expert_batch_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &over_x,
                su_g_ref,
                &su_idx,
                su_u_ref,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k,
                n,
                &mut bscratch,
                &mut over_o,
            )
            .is_err();
            reject_ok = err_zero && err_over;
        }
    }

    let zero_growth = bscratch_bytes > 0 && bscratch.allocated_bytes() == bscratch_bytes;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        EXL3_UNIT128_MAX_BATCH == 32
            && zero_growth
            && reject_ok
            && max_batch_err <= F32_TOL
            && max_m1_vs_single_err <= 1e-5,
        "weight-stationary exl3_unit128_expert_batch_into M=1..=8 matches pure-f64 oracle across K4 Mul1E4m3, K4 Pmul1x, and mixed widths with zero scratch growth",
        || format!("max_batch_err={max_batch_err:.3e} m1_vs_single={max_m1_vs_single_err:.3e} zero_growth={zero_growth} reject_ok={reject_ok}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn f32_exact_zero_ulp(got: f32, expected: f64) -> bool {
    let exp_f32 = expected as f32;
    if got == 0.0 && exp_f32 == 0.0 {
        return true;
    }
    got.to_bits() == exp_f32.to_bits()
}

fn run_wave6_zero_gather_exact_ulp_diff(seed: u64, rng: &mut SimRng) -> Result<u64, SimFailure> {
    let scenario = "exl3_wave6_zero_gather_exact_ulp";
    let mut checks = 0u64;

    let mut lut_e4m3_ok = true;
    let mut lut_f16ex_ok = true;
    let mut subnormal_lut_cnt = 0usize;
    let mut bad_t_msg = String::new();
    for t in 0..=ORACLE_MUL1_MAX_T {
        let (_, _, exp_e4m3) = oracle_mul1_e4m3_from_t(t);
        let exp_f16ex = oracle_mul1_f16_exact_from_t(t);
        if exp_e4m3.abs() > 0.0 && exp_e4m3.abs() < 0.015625 {
            subnormal_lut_cnt += 1;
        }
        if !f32_exact_zero_ulp(MUL1_E4M3_F32[t], exp_e4m3) {
            lut_e4m3_ok = false;
            if bad_t_msg.is_empty() {
                bad_t_msg = format!(
                    "e4m3 t={t} got=0x{:08x} ({}) exp=0x{:08x} ({exp_e4m3})",
                    MUL1_E4M3_F32[t].to_bits(),
                    MUL1_E4M3_F32[t],
                    (exp_e4m3 as f32).to_bits()
                );
            }
        }
        if !f32_exact_zero_ulp(MUL1_F16_EXACT_F32[t], exp_f16ex) {
            lut_f16ex_ok = false;
            if bad_t_msg.is_empty() {
                bad_t_msg = format!(
                    "f16ex t={t} got=0x{:08x} ({}) exp=0x{:08x} ({exp_f16ex})",
                    MUL1_F16_EXACT_F32[t].to_bits(),
                    MUL1_F16_EXACT_F32[t],
                    (exp_f16ex as f32).to_bits()
                );
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        lut_e4m3_ok && lut_f16ex_ok && subnormal_lut_cnt == 4,
        "all 1,021 Mul1E4m3 and Mul1F16Exact entries (incl. subnormals) match pure-f64 oracle at 0.0 ULP",
        || format!("e4m3={lut_e4m3_ok} f16ex={lut_f16ex_ok} subnormals={subnormal_lut_cnt} first={bad_t_msg}"),
    )?;
    checks += 1;

    let k = 128usize;
    let n = 128usize;
    let alt_bits = [2u8, 3u8, 6u8][seed as usize % 3];
    let probe_bits: &[u8] = if seed == 0 { &[4, 3, 2, 6] } else { &[4, alt_bits] };
    let probe_cbs: [(TrellisCodebook, OracleTrellisCode); 4] = [
        (TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
        (TrellisCodebook::Mul1F16Exact, OracleTrellisCode::Mul1F16Exact),
        (TrellisCodebook::Pmul1xF16, OracleTrellisCode::Pmul1xF16Exact),
    ];

    let mut x_hot = [0.0f32; 128];
    let mut out_128 = [0.0f32; 128];
    let mut in_z = [0.0f32; 128];
    let mut exact_ok = true;
    let mut subnormal_hits = 0usize;
    let mut normal_hits = 0usize;
    let mut zero_hits = 0usize;
    let mut first_diff = String::new();

    for &bits in probe_bits {
        let tb = (bits as usize) * 32;
        let out_bytes = random_trellis_bytes(rng, k, n, bits);
        let in_bytes = random_trellis_bytes(rng, k, n, bits);
        let rows_to_probe: usize = if seed == 0 && bits == 4 { 128 } else { 16 };

        for &(cb, ocode) in &probe_cbs {
            let out_unit = Exlr8UnitSlice {
                bytes: &out_bytes,
                bits,
                codebook: cb,
            };
            let in_unit = Exlr8UnitSlice {
                bytes: &in_bytes,
                bits,
                codebook: cb,
            };
            let ocb = OracleCodebook::new(ocode);

            let mut out_ref = vec![0.0f64; rows_to_probe * n];
            let mut in_ref = vec![0.0f64; rows_to_probe * n];
            let n_kt = rows_to_probe / 16;
            for kt in 0..n_kt {
                for ct in 0..8 {
                    let off = (kt * 8 + ct) * tb;
                    let w_out = oracle_decode_trellis_tile_kn_f64(&out_bytes[off..off + tb], bits, &ocb);
                    let w_in = oracle_decode_trellis_tile_kn_f64(&in_bytes[off..off + tb], bits, &ocb);
                    for lr in 0..16 {
                        let r = kt * 16 + lr;
                        for lc in 0..16 {
                            let c = ct * 16 + lc;
                            out_ref[r * n + c] = w_out[lr * 16 + lc];
                            in_ref[r * n + c] = w_in[lr * 16 + lc];
                        }
                    }
                }
            }

            for r in 0..rows_to_probe {
                x_hot[r] = 1.0;
                exl3_unit128_out_major_matvec_unit_into(out_unit, k, &x_hot, &mut out_128)
                    .map_err(|e| {
                        SimFailure::new(
                            SUITE,
                            scenario,
                            seed,
                            1,
                            "0-gather out_major one-hot",
                            format!("bits={bits} cb={cb:?}: {e}"),
                        )
                    })?;
                in_z.fill(0.0);
                exl3_unit128_in_major_matvec_unit_add_into(in_unit, n, &x_hot, &mut in_z)
                    .map_err(|e| {
                        SimFailure::new(
                            SUITE,
                            scenario,
                            seed,
                            1,
                            "0-gather in_major one-hot",
                            format!("bits={bits} cb={cb:?}: {e}"),
                        )
                    })?;
                x_hot[r] = 0.0;

                for c in 0..n {
                    let exp_o = out_ref[r * n + c];
                    let got_o = out_128[c];
                    if exp_o == 0.0 {
                        zero_hits += 1;
                    } else if exp_o.abs() < 0.015625 {
                        subnormal_hits += 1;
                    } else {
                        normal_hits += 1;
                    }
                    if !f32_exact_zero_ulp(got_o, exp_o) {
                        exact_ok = false;
                        if first_diff.is_empty() {
                            first_diff = format!(
                                "out_major bits={bits} cb={cb:?} ({r},{c}) got=0x{:08x} ({got_o}) exp=0x{:08x} ({exp_o})",
                                got_o.to_bits(),
                                (exp_o as f32).to_bits()
                            );
                        }
                    }
                    let exp_i = in_ref[r * n + c];
                    let got_i = in_z[c];
                    if !f32_exact_zero_ulp(got_i, exp_i) {
                        exact_ok = false;
                        if first_diff.is_empty() {
                            first_diff = format!(
                                "in_major bits={bits} cb={cb:?} ({r},{c}) got=0x{:08x} ({got_i}) exp=0x{:08x} ({exp_i})",
                                got_i.to_bits(),
                                (exp_i as f32).to_bits()
                            );
                        }
                    }
                }
            }
        }
    }

    let min_subnormals = if seed == 0 { 100 } else { 8 };
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        exact_ok && subnormal_hits >= min_subnormals && normal_hits > 0 && zero_hits > 0,
        "0-gather AVX-512 Mul1E4m3/Pmul1x/Mul1F16Exact/Pmul1xF16 out_major & in_major match pure-f64 oracle at exact 0.0 ULP incl. subnormals",
        || format!("exact={exact_ok} sub={subnormal_hits} norm={normal_hits} zero={zero_hits} diff={first_diff}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn build_targeted_rare_branch_tile(bits: u8, mode: u8, rng: &mut SimRng) -> (Vec<u8>, usize) {
    let n_steps = 1usize << bits;
    let mask = (1u32 << bits) - 1;
    let mut state = (rng.next_u32() & 0xFFFF) as u16;
    let mut steps = [0u8; 256];
    let mut hit_single = false;
    for pos in 0..256usize {
        let fallback = (rng.next_u32() & mask) as u8;
        let mut found_sub = None;
        let mut found_norm = None;
        let base_off = rng.next_usize(n_steps);
        for d in 0..n_steps {
            let cand = ((base_off + d) % n_steps) as u8;
            let next_st = ((state as u32) << bits | (cand as u32)) as u16;
            let t = oracle_mul1_t(next_st);
            let (_, _, v_e4m3) = oracle_mul1_e4m3_from_t(t);
            let is_sub = v_e4m3.abs() > 0.0 && v_e4m3.abs() < 0.015625;
            if is_sub && found_sub.is_none() {
                found_sub = Some(cand);
            }
            if !is_sub && v_e4m3.abs() >= 0.02 && found_norm.is_none() {
                found_norm = Some(cand);
            }
        }
        let chosen = match mode {
            0 => found_norm.unwrap_or(fallback),
            1 => found_sub.unwrap_or_else(|| found_norm.unwrap_or(fallback)),
            _ => {
                if !hit_single {
                    if let Some(s) = found_sub {
                        hit_single = true;
                        s
                    } else {
                        found_norm.unwrap_or(fallback)
                    }
                } else {
                    found_norm.unwrap_or(fallback)
                }
            }
        };
        state = ((state as u32) << bits | (chosen as u32)) as u16;
        steps[pos] = chosen;
    }
    let mut tile = vec![0u8; (bits as usize) * 32];
    let _ = pack_trellis_tile_from_steps(&steps, bits, &mut tile);
    let mut sub_count = 0usize;
    for idx in 0..256usize {
        let q = oracle_trellis_read_q16_bytes(&tile, bits, idx);
        let (_, _, v_e4m3) = oracle_mul1_e4m3_from_t(oracle_mul1_t(q));
        if v_e4m3.abs() > 0.0 && v_e4m3.abs() < 0.015625 {
            sub_count += 1;
        }
    }
    (tile, sub_count)
}

fn run_wave7_unit_range_and_rare_branch_diff(
    seed: u64,
    rng: &mut SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "exl3_wave7_unit_range_and_rare_branch";
    let mut checks = 0u64;

    let k_rb = 128usize;
    let n_rb = 128usize;
    let rb_bits: &[u8] = if seed == 0 { &[4, 6, 3, 2] } else { &[4, [3u8, 6u8][seed as usize % 2]] };
    let rb_cbs: [(TrellisCodebook, OracleTrellisCode); 4] = [
        (TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
        (TrellisCodebook::Mul1F16Exact, OracleTrellisCode::Mul1F16Exact),
        (TrellisCodebook::Pmul1xF16, OracleTrellisCode::Pmul1xF16Exact),
    ];
    let mut rb_exact_ok = true;
    let mut rb_zero_sub_tiles = 0usize;
    let mut rb_pos_sub_tiles = 0usize;
    let mut rb_first_diff = String::new();
    let mut x_hot = [0.0f32; 128];
    let mut out_128 = [0.0f32; 128];
    let mut in_z = [0.0f32; 128];

    for &bits in rb_bits {
        let tb = (bits as usize) * 32;
        let mut unit_bytes = Vec::with_capacity(64 * tb);
        for ti in 0..64usize {
            let mode = (ti % 3) as u8;
            let (tile, sc) = build_targeted_rare_branch_tile(bits, mode, rng);
            if sc == 0 {
                rb_zero_sub_tiles += 1;
            } else {
                rb_pos_sub_tiles += 1;
            }
            unit_bytes.extend_from_slice(&tile);
        }
        for &(cb, ocode) in &rb_cbs {
            let ocb = OracleCodebook::new(ocode);
            let unit = Exlr8UnitSlice {
                bytes: &unit_bytes,
                bits,
                codebook: cb,
            };
            let rows_to_probe = if seed == 0 && bits == 4 { 32usize } else { 16usize };
            let n_kt = rows_to_probe / 16;
            let mut ref_kn = vec![0.0f64; rows_to_probe * n_rb];
            for kt in 0..n_kt {
                for ct in 0..8 {
                    let off = (kt * 8 + ct) * tb;
                    let w = oracle_decode_trellis_tile_kn_f64(&unit_bytes[off..off + tb], bits, &ocb);
                    for lr in 0..16 {
                        for lc in 0..16 {
                            ref_kn[(kt * 16 + lr) * n_rb + ct * 16 + lc] = w[lr * 16 + lc];
                        }
                    }
                }
            }
            for r in 0..rows_to_probe {
                x_hot[r] = 1.0;
                exl3_unit128_out_major_matvec_unit_into(unit, k_rb, &x_hot, &mut out_128)
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 0, "rare_branch out_major", e)
                    })?;
                in_z.fill(0.0);
                exl3_unit128_in_major_matvec_unit_add_into(unit, n_rb, &x_hot, &mut in_z)
                    .map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 0, "rare_branch in_major", e)
                    })?;
                x_hot[r] = 0.0;
                for c in 0..n_rb {
                    let exp = ref_kn[r * n_rb + c];
                    if !f32_exact_zero_ulp(out_128[c], exp) || !f32_exact_zero_ulp(in_z[c], exp) {
                        rb_exact_ok = false;
                        if rb_first_diff.is_empty() {
                            rb_first_diff = format!(
                                "bits={bits} cb={cb:?} ({r},{c}) out=0x{:08x} in=0x{:08x} exp=0x{:08x}",
                                out_128[c].to_bits(),
                                in_z[c].to_bits(),
                                (exp as f32).to_bits()
                            );
                        }
                    }
                }
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        rb_exact_ok && rb_zero_sub_tiles > 0 && rb_pos_sub_tiles > 0,
        "rare-branch 0-spill AVX-512 out_major & in_major match pure-f64 at 0.0 ULP on pure-normal (sub_mask==0) and subnormal-injected tiles",
        || format!("exact={rb_exact_ok} zero_sub_tiles={rb_zero_sub_tiles} pos_sub_tiles={rb_pos_sub_tiles} diff={rb_first_diff}"),
    )?;
    checks += 1;

    let k = 256usize;
    let n_units = 4usize;
    let n = n_units * 128;
    let n_blocks = k / 128;
    let alt_bits = [2u8, 6u8][seed as usize % 2];
    let (alt_cb, alt_oc) = if alt_bits == 2 {
        (TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3)
    } else {
        (TrellisCodebook::Pmul1xF16, OracleTrellisCode::Pmul1xF16Exact)
    };
    let unit_cfgs: [(u8, TrellisCodebook, OracleTrellisCode); 4] = [
        (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (4, TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
        (3, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (alt_bits, alt_cb, alt_oc),
    ];

    let g_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k, 128, b))
        .collect();
    let u_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k, 128, b))
        .collect();
    let d_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, 128, k, b))
        .collect();

    let g_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &g_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();
    let u_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &u_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();
    let d_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &d_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();

    let x_rot_k = random_x(rng, k);
    let mut out_full_per_unit = vec![0.0f32; n];
    for u in 0..n_units {
        exl3_unit128_out_major_matvec_unit_into(
            g_slices[u],
            k,
            &x_rot_k,
            &mut out_full_per_unit[u * 128..(u + 1) * 128],
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "per_unit out_major", e))?;
    }
    let cut1 = 1 + rng.next_usize(2);
    let cut2 = cut1 + 1;
    let ranges = [(0usize, cut1), (cut1, cut2), (cut2, n_units)];
    let mut out_from_ranges = vec![0.0f32; n];
    for &(us, ue) in &ranges {
        exl3_unit128_out_major_units_range_into(
            &g_slices,
            us,
            ue,
            k,
            &x_rot_k,
            &mut out_from_ranges[us * 128..ue * 128],
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "out_major_units_range", e))?;
    }
    let out_range_exact = out_from_ranges
        .iter()
        .zip(out_full_per_unit.iter())
        .all(|(&a, &b)| a.to_bits() == b.to_bits());
    let mut empty_buf: [f32; 0] = [];
    let out_empty_ok = exl3_unit128_out_major_units_range_into(&g_slices, 2, 2, k, &x_rot_k, &mut empty_buf).is_ok();
    let out_bad_range = exl3_unit128_out_major_units_range_into(&g_slices, 3, 2, k, &x_rot_k, &mut empty_buf).is_err()
        && exl3_unit128_out_major_units_range_into(&g_slices, 0, n_units + 1, k, &x_rot_k, &mut out_from_ranges).is_err();

    let x_rot_n = random_x(rng, n);
    let mut in_full = vec![0.0f32; k];
    exl3_unit128_in_major_matvec_units_add_into(&d_slices, k, &x_rot_n, &mut in_full)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "in_major_units_add", e))?;
    let mut in_from_ranges = vec![77.0f32; k];
    for (ri, &(us, ue)) in ranges.iter().enumerate() {
        exl3_unit128_in_major_units_range_into(
            &d_slices,
            us,
            ue,
            k,
            &x_rot_n[us * 128..ue * 128],
            &mut in_from_ranges,
            ri > 0,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "in_major_units_range", e))?;
    }
    let in_range_err = rel_l2_f64(&to_f64(&in_from_ranges), &to_f64(&in_full));
    let mut in_zero_check = vec![12.5f32; k];
    let in_empty_zero_ok = exl3_unit128_in_major_units_range_into(&d_slices, 1, 1, k, &[], &mut in_zero_check, false).is_ok()
        && in_zero_check.iter().all(|&v| v == 0.0);
    let mut in_keep_check = vec![3.25f32; k];
    let in_empty_keep_ok = exl3_unit128_in_major_units_range_into(&d_slices, 1, 1, k, &[], &mut in_keep_check, true).is_ok()
        && in_keep_check.iter().all(|&v| v == 3.25);
    let in_bad_range = exl3_unit128_in_major_units_range_into(&d_slices, 3, 2, k, &[], &mut in_zero_check, false).is_err()
        && exl3_unit128_in_major_units_range_into(&d_slices, 0, n_units + 1, k, &x_rot_n, &mut in_zero_check, false).is_err();

    let mut oracle_out = vec![0.0f64; n];
    let x_rot_k_f64 = to_f64(&x_rot_k);
    let k_tiles_r = k / 16;
    for u in 0..n_units {
        let bits = unit_cfgs[u].0;
        let tb = (bits as usize) * 32;
        let ocb = OracleCodebook::new(unit_cfgs[u].2);
        for kt in 0..k_tiles_r {
            for ct in 0..8usize {
                let off = (kt * 8 + ct) * tb;
                let w = oracle_decode_trellis_tile_kn_f64(&g_raw[u][off..off + tb], bits, &ocb);
                for lr in 0..16usize {
                    let xv = x_rot_k_f64[kt * 16 + lr];
                    for lc in 0..16usize {
                        oracle_out[u * 128 + ct * 16 + lc] += w[lr * 16 + lc] * xv;
                    }
                }
            }
        }
    }
    let out_oracle_err = rel_l2_f64(&to_f64(&out_from_ranges), &oracle_out);

    let mut oracle_in = vec![0.0f64; k];
    let x_rot_n_f64 = to_f64(&x_rot_n);
    let n_out_blocks = k / 128;
    for u in 0..n_units {
        let bits = unit_cfgs[u].0;
        let tb = (bits as usize) * 32;
        let ocb = OracleCodebook::new(unit_cfgs[u].2);
        for ob in 0..n_out_blocks {
            for rt in 0..8usize {
                for ct in 0..8usize {
                    let off = ((ob * 8 + rt) * 8 + ct) * tb;
                    let w = oracle_decode_trellis_tile_kn_f64(&d_raw[u][off..off + tb], bits, &ocb);
                    for lr in 0..16usize {
                        let xv = x_rot_n_f64[u * 128 + rt * 16 + lr];
                        for lc in 0..16usize {
                            oracle_in[ob * 128 + ct * 16 + lc] += w[lr * 16 + lc] * xv;
                        }
                    }
                }
            }
        }
    }
    let in_oracle_err = rel_l2_f64(&to_f64(&in_from_ranges), &oracle_in);

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        out_range_exact
            && out_oracle_err <= F32_TOL
            && out_empty_ok
            && out_bad_range
            && in_range_err <= 1e-5
            && in_oracle_err <= F32_TOL
            && in_empty_zero_ok
            && in_empty_keep_ok
            && in_bad_range,
        "exl3_unit128_{out,in}_major_units_range_into match per-unit calls & pure-f64 oracle across mixed widths and validate bounds",
        || format!("out_exact={out_range_exact} out_oracle={out_oracle_err:.3e} in_err={in_range_err:.3e} in_oracle={in_oracle_err:.3e} empty=({out_empty_ok},{in_empty_zero_ok},{in_empty_keep_ok}) bad=({out_bad_range},{in_bad_range})"),
    )?;
    checks += 1;

    let signs_in_i8: Vec<i8> = (0..k).map(|_| if rng.chance(1, 2) { 1i8 } else { -1i8 }).collect();
    let signs_out_i8: Vec<i8> = (0..k).map(|_| if rng.chance(1, 2) { 1i8 } else { -1i8 }).collect();
    let signs_in_u8: Vec<u8> = signs_in_i8.iter().map(|&s| s as u8).collect();
    let signs_out_u8: Vec<u8> = signs_out_i8.iter().map(|&s| s as u8).collect();
    let su_g_all32 = random_x(rng, 4 * n_blocks);
    let su_u_all32 = random_x(rng, 4 * n_blocks);
    let su_g_all64 = to_f64(&su_g_all32);
    let su_u_all64 = to_f64(&su_u_all32);
    let su_idx: [u8; 4] = [0, 1, 2, 3];
    let svh_g32 = random_x(rng, n);
    let svh_u32 = random_x(rng, n);
    let suh_d32 = random_x(rng, n);
    let sv_d32 = random_x(rng, n_blocks);
    let svh_g64 = to_f64(&svh_g32);
    let svh_u64 = to_f64(&svh_u32);
    let suh_d64 = to_f64(&suh_d32);
    let sv_d64 = to_f64(&sv_d32);

    let max_m_w7 = 8usize.min(EXL3_UNIT128_MAX_BATCH);
    let mut xsf_all = Vec::with_capacity(max_m_w7);
    let mut oracle_mlp_all = Vec::with_capacity(max_m_w7);
    let g_oracle_specs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| (&g_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2, &su_g_all64[u * n_blocks..(u + 1) * n_blocks]))
        .collect();
    let u_oracle_specs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| (&u_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2, &su_u_all64[u * n_blocks..(u + 1) * n_blocks]))
        .collect();
    let d_oracle_specs: Vec<(&[u8], u8, OracleTrellisCode)> = (0..n_units)
        .map(|u| (&d_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2))
        .collect();
    for _ in 0..max_m_w7 {
        let x32 = random_x(rng, k);
        let x64 = to_f64(&x32);
        let mut xsf = vec![0.0f32; k];
        apply_signs_bytes_fwht128_into(&x32, &signs_in_u8, &mut xsf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "apply_signs_bytes_fwht128", e))?;
        oracle_mlp_all.push(oracle_exlr8_unit128_expert_mlp_f64(
            &g_oracle_specs,
            &u_oracle_specs,
            &d_oracle_specs,
            &signs_in_i8,
            &signs_out_i8,
            &svh_g64,
            &svh_u64,
            &suh_d64,
            &sv_d64,
            k,
            &x64,
        ));
        xsf_all.push(xsf);
    }

    let mut bscratch = Unit128BatchScratch::new(k, n, EXL3_UNIT128_MAX_BATCH);
    let cap_before = bscratch.allocated_bytes();
    let mut max_vs_oracle = 0.0f64;
    let mut max_vs_full = 0.0f64;
    let mut empty_range_zero_ok = true;
    let mut bad_range_err_ok = true;
    let m_list: &[usize] = if seed == 0 { &[1, 2, 3, 4, 5, 8] } else { &[1, 2, 5, 8] };

    for &m_batch in m_list {
        let x_refs: Vec<&[f32]> = (0..m_batch).map(|t| xsf_all[t].as_slice()).collect();
        let mut full_vecs = vec![vec![0.0f32; k]; m_batch];
        {
            let mut full_refs: Vec<&mut [f32]> =
                full_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
            exl3_unit128_expert_batch_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &x_refs,
                &su_g_all32,
                &su_idx,
                &su_u_all32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k,
                n,
                &mut bscratch,
                &mut full_refs,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "expert_batch_full", e))?;
        }
        let mut sum_vecs = vec![vec![0.0f64; k]; m_batch];
        for &(us, ue) in &ranges {
            let mut part_vecs = vec![vec![99.0f32; k]; m_batch];
            {
                let mut part_refs: Vec<&mut [f32]> =
                    part_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
                exl3_unit128_expert_batch_unit_range_into(
                    &g_slices,
                    &u_slices,
                    &d_slices,
                    us,
                    ue,
                    &x_refs,
                    &su_g_all32,
                    &su_idx,
                    &su_u_all32,
                    &su_idx,
                    &svh_g32,
                    &svh_u32,
                    &suh_d32,
                    &sv_d32,
                    &signs_out_u8,
                    k,
                    n,
                    &mut bscratch,
                    &mut part_refs,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "expert_batch_unit_range", e))?;
            }
            for t in 0..m_batch {
                for j in 0..k {
                    sum_vecs[t][j] += part_vecs[t][j] as f64;
                }
            }
        }
        for t in 0..m_batch {
            max_vs_oracle = max_vs_oracle.max(rel_l2_f64(&sum_vecs[t], &oracle_mlp_all[t]));
            max_vs_full = max_vs_full.max(rel_l2_f64(&sum_vecs[t], &to_f64(&full_vecs[t])));
        }
        if m_batch == 1 || m_batch == 2 {
            let mut z_vecs = vec![vec![42.0f32; k]; m_batch];
            {
                let mut z_refs: Vec<&mut [f32]> =
                    z_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
                let ok = exl3_unit128_expert_batch_unit_range_into(
                    &g_slices,
                    &u_slices,
                    &d_slices,
                    2,
                    2,
                    &x_refs,
                    &su_g_all32,
                    &su_idx,
                    &su_u_all32,
                    &su_idx,
                    &svh_g32,
                    &svh_u32,
                    &suh_d32,
                    &sv_d32,
                    &signs_out_u8,
                    k,
                    n,
                    &mut bscratch,
                    &mut z_refs,
                )
                .is_ok();
                empty_range_zero_ok &= ok && z_refs.iter().all(|v| v.iter().all(|&x| x == 0.0));
                let err_inv = exl3_unit128_expert_batch_unit_range_into(
                    &g_slices,
                    &u_slices,
                    &d_slices,
                    3,
                    2,
                    &x_refs,
                    &su_g_all32,
                    &su_idx,
                    &su_u_all32,
                    &su_idx,
                    &svh_g32,
                    &svh_u32,
                    &suh_d32,
                    &sv_d32,
                    &signs_out_u8,
                    k,
                    n,
                    &mut bscratch,
                    &mut z_refs,
                )
                .is_err();
                let err_oob = exl3_unit128_expert_batch_unit_range_into(
                    &g_slices,
                    &u_slices,
                    &d_slices,
                    0,
                    n_units + 1,
                    &x_refs,
                    &su_g_all32,
                    &su_idx,
                    &su_u_all32,
                    &su_idx,
                    &svh_g32,
                    &svh_u32,
                    &suh_d32,
                    &sv_d32,
                    &signs_out_u8,
                    k,
                    n,
                    &mut bscratch,
                    &mut z_refs,
                )
                .is_err();
                bad_range_err_ok &= err_inv && err_oob;
            }
        }
    }
    let zero_growth = cap_before > 0 && bscratch.allocated_bytes() == cap_before;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        zero_growth
            && empty_range_zero_ok
            && bad_range_err_ok
            && max_vs_oracle <= F32_TOL
            && max_vs_full <= 1e-5,
        "exl3_unit128_expert_batch_unit_range_into disjoint partition sum matches full batch & pure-f64 oracle for M=1..=8 with zero scratch growth",
        || format!("vs_oracle={max_vs_oracle:.3e} vs_full={max_vs_full:.3e} zero_growth={zero_growth} empty={empty_range_zero_ok} bad={bad_range_err_ok}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_wave8_l1d_blocked_m1_and_batch_diff(
    seed: u64,
    rng: &mut SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "exl3_wave8_l1d_blocked_m1_and_batch";
    let mut checks = 0u64;

    let k_dims: &[usize] = if seed == 0 { &[128, 384, 640] } else { &[384] };
    let mut max_out_err = 0.0f64;
    let mut max_in_err = 0.0f64;
    let mut one_hot_ok = true;
    let mut one_hot_diff = String::new();

    for &k in k_dims {
        let n_units = 2usize;
        let n = n_units * 128;
        let k_tiles = k / 16;
        let n_out_blocks = k / 128;
        let alt_bits = [2u8, 3u8, 6u8][(seed as usize + k / 128) % 3];
        let alt_pair = match alt_bits {
            2 => (TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
            3 => (TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
            _ => (TrellisCodebook::Pmul1xF16, OracleTrellisCode::Pmul1xF16Exact),
        };
        let cfgs: [(u8, TrellisCodebook, OracleTrellisCode); 2] = [
            (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
            (alt_bits, alt_pair.0, alt_pair.1),
        ];

        let g_raw: Vec<Vec<u8>> = cfgs
            .iter()
            .map(|&(b, _, _)| random_trellis_bytes(rng, k, 128, b))
            .collect();
        let d_raw: Vec<Vec<u8>> = cfgs
            .iter()
            .map(|&(b, _, _)| random_trellis_bytes(rng, 128, k, b))
            .collect();
        let g_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
            .map(|u| Exlr8UnitSlice {
                bytes: &g_raw[u],
                bits: cfgs[u].0,
                codebook: cfgs[u].1,
            })
            .collect();
        let d_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
            .map(|u| Exlr8UnitSlice {
                bytes: &d_raw[u],
                bits: cfgs[u].0,
                codebook: cfgs[u].1,
            })
            .collect();

        let x_k = random_x(rng, k);
        let x_k_f64 = to_f64(&x_k);
        let mut out_z = vec![0.0f32; n];
        exl3_unit128_out_major_units_range_into(&g_slices, 0, n_units, k, &x_k, &mut out_z)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "l1d out_major", e))?;
        let mut ref_out = vec![0.0f64; n];
        for u in 0..n_units {
            let bits = cfgs[u].0;
            let tb = (bits as usize) * 32;
            let ocb = OracleCodebook::new(cfgs[u].2);
            for kt in 0..k_tiles {
                for ct in 0..8usize {
                    let off = (kt * 8 + ct) * tb;
                    let w = oracle_decode_trellis_tile_kn_f64(&g_raw[u][off..off + tb], bits, &ocb);
                    for lr in 0..16usize {
                        let xv = x_k_f64[kt * 16 + lr];
                        for lc in 0..16usize {
                            ref_out[u * 128 + ct * 16 + lc] += w[lr * 16 + lc] * xv;
                        }
                    }
                }
            }
        }
        max_out_err = max_out_err.max(rel_l2_f64(&to_f64(&out_z), &ref_out));

        let x_n = random_x(rng, n);
        let x_n_f64 = to_f64(&x_n);
        let mut in_z = vec![0.0f32; k];
        exl3_unit128_in_major_units_range_into(&d_slices, 0, n_units, k, &x_n, &mut in_z, false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "l1d in_major", e))?;
        let mut ref_in = vec![0.0f64; k];
        for u in 0..n_units {
            let bits = cfgs[u].0;
            let tb = (bits as usize) * 32;
            let ocb = OracleCodebook::new(cfgs[u].2);
            for ob in 0..n_out_blocks {
                for rt in 0..8usize {
                    for ct in 0..8usize {
                        let off = ((ob * 8 + rt) * 8 + ct) * tb;
                        let w = oracle_decode_trellis_tile_kn_f64(&d_raw[u][off..off + tb], bits, &ocb);
                        for lr in 0..16usize {
                            let xv = x_n_f64[u * 128 + rt * 16 + lr];
                            for lc in 0..16usize {
                                ref_in[ob * 128 + ct * 16 + lc] += w[lr * 16 + lc] * xv;
                            }
                        }
                    }
                }
            }
        }
        max_in_err = max_in_err.max(rel_l2_f64(&to_f64(&in_z), &ref_in));

        if k == 384 {
            let mut x_hot = vec![0.0f32; k];
            let mut o_hot = [0.0f32; 128];
            let probe_rows = [0usize, 15, 127, 128, 255, 256, 368, 383];
            let bits0 = cfgs[0].0;
            let tb0 = (bits0 as usize) * 32;
            let ocb0 = OracleCodebook::new(cfgs[0].2);
            for &r in &probe_rows {
                x_hot[r] = 1.0;
                exl3_unit128_out_major_matvec_unit_into(g_slices[0], k, &x_hot, &mut o_hot)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "l1d one_hot", e))?;
                x_hot[r] = 0.0;
                let kt = r / 16;
                let lr = r % 16;
                for ct in 0..8usize {
                    let off = (kt * 8 + ct) * tb0;
                    let w = oracle_decode_trellis_tile_kn_f64(&g_raw[0][off..off + tb0], bits0, &ocb0);
                    for lc in 0..16usize {
                        let exp = w[lr * 16 + lc];
                        let got = o_hot[ct * 16 + lc];
                        if !f32_exact_zero_ulp(got, exp) {
                            one_hot_ok = false;
                            if one_hot_diff.is_empty() {
                                one_hot_diff = format!(
                                    "k={k} r={r} c={} got=0x{:08x} exp=0x{:08x}",
                                    ct * 16 + lc,
                                    got.to_bits(),
                                    (exp as f32).to_bits()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        one_hot_ok && max_out_err <= F32_TOL && max_in_err <= F32_TOL,
        "8 KiB L1D-blocked M=1 out_major & in_major match pure-f64 across k=128/384/640 and achieve 0.0 ULP one-hot accuracy",
        || format!("out_err={max_out_err:.3e} in_err={max_in_err:.3e} one_hot={one_hot_ok} diff={one_hot_diff}"),
    )?;
    checks += 1;

    let k = 384usize;
    let n_units = 4usize;
    let n = n_units * 128;
    let n_blocks = k / 128;
    let unit_cfgs: [(u8, TrellisCodebook, OracleTrellisCode); 4] = [
        (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (4, TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
        (3, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (
            [2u8, 6u8][seed as usize % 2],
            if seed % 2 == 0 {
                TrellisCodebook::Mul1E4m3
            } else {
                TrellisCodebook::Pmul1xF16
            },
            if seed % 2 == 0 {
                OracleTrellisCode::Mul1E4m3
            } else {
                OracleTrellisCode::Pmul1xF16Exact
            },
        ),
    ];
    let g_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k, 128, b))
        .collect();
    let u_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k, 128, b))
        .collect();
    let d_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, 128, k, b))
        .collect();
    let g_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &g_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();
    let u_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &u_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();
    let d_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &d_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();

    let (signs_in_i8, signs_in_u8) = random_signs_i8(rng, k);
    let (signs_out_i8, signs_out_u8) = random_signs_i8(rng, k);
    let su_g32 = random_x(rng, n_units * n_blocks);
    let su_u32 = random_x(rng, n_units * n_blocks);
    let su_g64 = to_f64(&su_g32);
    let su_u64 = to_f64(&su_u32);
    let su_idx: [u8; 4] = [0, 1, 2, 3];
    let svh_g32 = random_x(rng, n);
    let svh_u32 = random_x(rng, n);
    let suh_d32 = random_x(rng, n);
    let sv_d32 = random_x(rng, n_blocks);
    let svh_g64 = to_f64(&svh_g32);
    let svh_u64 = to_f64(&svh_u32);
    let suh_d64 = to_f64(&suh_d32);
    let sv_d64 = to_f64(&sv_d32);

    let g_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| (&g_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2, &su_g64[u * n_blocks..(u + 1) * n_blocks]))
        .collect();
    let u_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| (&u_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2, &su_u64[u * n_blocks..(u + 1) * n_blocks]))
        .collect();
    let d_ospecs: Vec<(&[u8], u8, OracleTrellisCode)> = (0..n_units)
        .map(|u| (&d_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2))
        .collect();

    let max_m_w8 = 8usize.min(EXL3_UNIT128_MAX_BATCH);
    let mut xsf_all = Vec::with_capacity(max_m_w8);
    let mut exp_all = Vec::with_capacity(max_m_w8);
    for _ in 0..max_m_w8 {
        let x32 = random_x(rng, k);
        let x64 = to_f64(&x32);
        let mut xsf = vec![0.0f32; k];
        apply_signs_bytes_fwht128_into(&x32, &signs_in_u8, &mut xsf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "fwht128 xsf", e))?;
        exp_all.push(oracle_exlr8_unit128_expert_mlp_f64(
            &g_ospecs,
            &u_ospecs,
            &d_ospecs,
            &signs_in_i8,
            &signs_out_i8,
            &svh_g64,
            &svh_u64,
            &suh_d64,
            &sv_d64,
            k,
            &x64,
        ));
        xsf_all.push(xsf);
    }

    let mut bscratch = Unit128BatchScratch::new(k, n, EXL3_UNIT128_MAX_BATCH);
    let cap0 = bscratch.allocated_bytes();
    let mut max_strip_err = 0.0f64;
    let mut max_m1_vs_m3_tok0 = 0.0f64;
    let mut m1_tok0 = vec![0.0f32; k];
    let m_cases: &[usize] = &[1, 2, 3, 4, 5, 7, 8];
    for &m_batch in m_cases {
        let x_refs: Vec<&[f32]> = (0..m_batch).map(|t| xsf_all[t].as_slice()).collect();
        let mut outs = vec![vec![0.0f32; k]; m_batch];
        {
            let mut o_refs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
            exl3_unit128_expert_batch_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k,
                n,
                &mut bscratch,
                &mut o_refs,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "4-strip batch", format!("m={m_batch}: {e}")))?;
        }
        if m_batch == 1 {
            m1_tok0.copy_from_slice(&outs[0]);
        } else if m_batch == 3 {
            max_m1_vs_m3_tok0 = rel_l2_f64(&to_f64(&outs[0]), &to_f64(&m1_tok0));
        }
        for t in 0..m_batch {
            max_strip_err = max_strip_err.max(rel_l2_f64(&to_f64(&outs[t]), &exp_all[t]));
        }
    }
    let zero_growth = cap0 > 0 && bscratch.allocated_bytes() == cap0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        zero_growth && max_strip_err <= F32_TOL && max_m1_vs_m3_tok0 <= 1e-5,
        "4-token M-strip 8 KiB L1D-blocked batch (M=1,2,3,4,5,7,8; k=384) matches pure-f64 oracle and M=1 vs M=3 MTP consistency with zero scratch growth",
        || format!("strip_err={max_strip_err:.3e} m1_vs_m3={max_m1_vs_m3_tok0:.3e} zero_growth={zero_growth}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_wave9_1x_load_m32_and_bench_diff(
    seed: u64,
    rng: &mut SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "exl3_wave9_1x_load_m32_and_bench";
    let mut checks = 0u64;

    let k = 256usize;
    let n_units = 4usize;
    let n = n_units * 128;
    let n_blocks = k / 128;
    let k_tiles = k / 16;
    let unit_cfgs: [(u8, TrellisCodebook, OracleTrellisCode); 4] = [
        (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (4, TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
        (3, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (
            [2u8, 6u8][seed as usize % 2],
            if seed % 2 == 0 {
                TrellisCodebook::Mul1E4m3
            } else {
                TrellisCodebook::Pmul1xF16
            },
            if seed % 2 == 0 {
                OracleTrellisCode::Mul1E4m3
            } else {
                OracleTrellisCode::Pmul1xF16Exact
            },
        ),
    ];

    let g_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k, 128, b))
        .collect();
    let u_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k, 128, b))
        .collect();
    let d_raw: Vec<Vec<u8>> = unit_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, 128, k, b))
        .collect();
    let g_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &g_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();
    let u_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &u_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();
    let d_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &d_raw[u],
            bits: unit_cfgs[u].0,
            codebook: unit_cfgs[u].1,
        })
        .collect();

    let max_m = EXL3_UNIT128_MAX_BATCH;
    let mut x_raw_all: Vec<Vec<f32>> = Vec::with_capacity(max_m);
    let mut x_unit_all: Vec<Vec<f32>> = Vec::with_capacity(max_m);
    for _ in 0..max_m {
        x_raw_all.push(random_x(rng, k));
        x_unit_all.push(random_x(rng, 128));
    }
    let u_probe = (seed as usize) % n_units;
    let bits_p = unit_cfgs[u_probe].0;
    let tb_p = (bits_p as usize) * 32;
    let ocb_p = OracleCodebook::new(unit_cfgs[u_probe].2);
    let mut ref_out_all = vec![vec![0.0f64; 128]; max_m];
    for kt in 0..k_tiles {
        for ct in 0..8usize {
            let off = (kt * 8 + ct) * tb_p;
            let w = oracle_decode_trellis_tile_kn_f64(&g_raw[u_probe][off..off + tb_p], bits_p, &ocb_p);
            for t in 0..max_m {
                for lr in 0..16usize {
                    let xv = x_raw_all[t][kt * 16 + lr] as f64;
                    for lc in 0..16usize {
                        ref_out_all[t][ct * 16 + lc] += w[lr * 16 + lc] * xv;
                    }
                }
            }
        }
    }
    let mut ref_in_all = vec![vec![0.0f64; k]; max_m];
    for ob in 0..n_blocks {
        for rt in 0..8usize {
            for ct in 0..8usize {
                let off = ((ob * 8 + rt) * 8 + ct) * tb_p;
                let w = oracle_decode_trellis_tile_kn_f64(&d_raw[u_probe][off..off + tb_p], bits_p, &ocb_p);
                for t in 0..max_m {
                    for lr in 0..16usize {
                        let xv = x_unit_all[t][rt * 16 + lr] as f64;
                        for lc in 0..16usize {
                            ref_in_all[t][ob * 128 + ct * 16 + lc] += w[lr * 16 + lc] * xv;
                        }
                    }
                }
            }
        }
    }

    let m_cases: &[usize] = &[1, 2, 3, 7, 16, 32];
    let mut max_unit_out_err = 0.0f64;
    let mut max_unit_in_err = 0.0f64;
    for &m_batch in m_cases {
        let xr: Vec<&[f32]> = (0..m_batch).map(|t| x_raw_all[t].as_slice()).collect();
        let mut out_b = vec![vec![0.0f32; 128]; m_batch];
        {
            let mut or: Vec<&mut [f32]> = out_b.iter_mut().map(|v| v.as_mut_slice()).collect();
            exl3_unit128_out_major_batch_unit_into(g_slices[u_probe], k, &xr, &mut or).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 0, "out_major_batch_unit", format!("m={m_batch}: {e}"))
            })?;
        }
        let xu: Vec<&[f32]> = (0..m_batch).map(|t| x_unit_all[t].as_slice()).collect();
        let mut in_b = vec![vec![0.0f32; k]; m_batch];
        {
            let mut ir: Vec<&mut [f32]> = in_b.iter_mut().map(|v| v.as_mut_slice()).collect();
            exl3_unit128_in_major_batch_unit_add_into(d_slices[u_probe], k, &xu, &mut ir).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 0, "in_major_batch_unit", format!("m={m_batch}: {e}"))
            })?;
        }
        for t in 0..m_batch {
            max_unit_out_err = max_unit_out_err.max(rel_l2_f64(&to_f64(&out_b[t]), &ref_out_all[t]));
            max_unit_in_err = max_unit_in_err.max(rel_l2_f64(&to_f64(&in_b[t]), &ref_in_all[t]));
        }
    }

    let mut one_hot_m32_ok = true;
    let mut x_hot_32 = vec![vec![0.0f32; k]; 32];
    x_hot_32[0][17] = 1.0;
    x_hot_32[31][241] = 1.0;
    let xr_hot: Vec<&[f32]> = x_hot_32.iter().map(|v| v.as_slice()).collect();
    let mut o_hot_32 = vec![vec![0.0f32; 128]; 32];
    {
        let mut or_hot: Vec<&mut [f32]> = o_hot_32.iter_mut().map(|v| v.as_mut_slice()).collect();
        exl3_unit128_out_major_batch_unit_into(g_slices[0], k, &xr_hot, &mut or_hot)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "m32 one_hot", e))?;
    }
    let tb0 = (unit_cfgs[0].0 as usize) * 32;
    let ocb0 = OracleCodebook::new(unit_cfgs[0].2);
    for &(tok_idx, row_idx) in &[(0usize, 17usize), (31usize, 241usize)] {
        let kt = row_idx / 16;
        let lr = row_idx % 16;
        for ct in 0..8usize {
            let off = (kt * 8 + ct) * tb0;
            let w = oracle_decode_trellis_tile_kn_f64(&g_raw[0][off..off + tb0], unit_cfgs[0].0, &ocb0);
            for lc in 0..16usize {
                if !f32_exact_zero_ulp(o_hot_32[tok_idx][ct * 16 + lc], w[lr * 16 + lc]) {
                    one_hot_m32_ok = false;
                }
            }
        }
    }
    let over_xr: Vec<&[f32]> = (0..max_m + 1).map(|t| x_raw_all[t % max_m].as_slice()).collect();
    let mut over_out = vec![vec![0.0f32; 128]; max_m + 1];
    let mut over_or: Vec<&mut [f32]> = over_out.iter_mut().map(|v| v.as_mut_slice()).collect();
    let unit_over_rejected =
        exl3_unit128_out_major_batch_unit_into(g_slices[0], k, &over_xr, &mut over_or).is_err();

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        max_m == 32
            && one_hot_m32_ok
            && unit_over_rejected
            && max_unit_out_err <= F32_TOL
            && max_unit_in_err <= F32_TOL,
        "Wave 9 1x-load unit128 out_major & in_major batch kernels match pure-f64 across M=1,2,3,7,16,32 with 0.0 ULP M=32 one-hot accuracy and M=33 rejection",
        || {
            format!(
                "max_m={max_m} out_err={max_unit_out_err:.3e} in_err={max_unit_in_err:.3e} one_hot={one_hot_m32_ok} over_rej={unit_over_rejected}"
            )
        },
    )?;
    checks += 1;

    let (signs_in_i8, signs_in_u8) = random_signs_i8(rng, k);
    let (signs_out_i8, signs_out_u8) = random_signs_i8(rng, k);
    let su_g32 = random_x(rng, n_units * n_blocks);
    let su_u32 = random_x(rng, n_units * n_blocks);
    let su_g64 = to_f64(&su_g32);
    let su_u64 = to_f64(&su_u32);
    let su_idx: [u8; 4] = [0, 1, 2, 3];
    let svh_g32 = random_x(rng, n);
    let svh_u32 = random_x(rng, n);
    let suh_d32 = random_x(rng, n);
    let sv_d32 = random_x(rng, n_blocks);
    let svh_g64 = to_f64(&svh_g32);
    let svh_u64 = to_f64(&svh_u32);
    let suh_d64 = to_f64(&suh_d32);
    let sv_d64 = to_f64(&sv_d32);

    let g_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| (&g_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2, &su_g64[u * n_blocks..(u + 1) * n_blocks]))
        .collect();
    let u_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| (&u_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2, &su_u64[u * n_blocks..(u + 1) * n_blocks]))
        .collect();
    let d_ospecs: Vec<(&[u8], u8, OracleTrellisCode)> = (0..n_units)
        .map(|u| (&d_raw[u][..], unit_cfgs[u].0, unit_cfgs[u].2))
        .collect();

    let mut xsf_all = Vec::with_capacity(max_m);
    let mut exp_all = Vec::with_capacity(max_m);
    for t in 0..max_m {
        let x64 = to_f64(&x_raw_all[t]);
        let mut xsf = vec![0.0f32; k];
        apply_signs_bytes_fwht128_into(&x_raw_all[t], &signs_in_u8, &mut xsf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "fwht128 w9", e))?;
        exp_all.push(oracle_exlr8_unit128_expert_mlp_f64(
            &g_ospecs,
            &u_ospecs,
            &d_ospecs,
            &signs_in_i8,
            &signs_out_i8,
            &svh_g64,
            &svh_u64,
            &suh_d64,
            &sv_d64,
            k,
            &x64,
        ));
        xsf_all.push(xsf);
    }

    let mut bscratch = Unit128BatchScratch::new(k, n, max_m);
    let cap0 = bscratch.allocated_bytes();
    let mut max_full_err = 0.0f64;
    let mut max_split_err = 0.0f64;
    let mut m1_tok0 = vec![0.0f32; k];
    let mut m1_vs_m3 = 0.0f64;
    let mut m1_vs_m32 = 0.0f64;
    for &m_batch in m_cases {
        let x_refs: Vec<&[f32]> = (0..m_batch).map(|t| xsf_all[t].as_slice()).collect();
        let mut outs = vec![vec![0.0f32; k]; m_batch];
        {
            let mut o_refs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
            exl3_unit128_expert_batch_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k,
                n,
                &mut bscratch,
                &mut o_refs,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w9 expert_batch", format!("m={m_batch}: {e}")))?;
        }
        if m_batch == 1 {
            m1_tok0.copy_from_slice(&outs[0]);
        } else if m_batch == 3 {
            m1_vs_m3 = rel_l2_f64(&to_f64(&outs[0]), &to_f64(&m1_tok0));
        } else if m_batch == 32 {
            m1_vs_m32 = rel_l2_f64(&to_f64(&outs[0]), &to_f64(&m1_tok0));
        }
        for t in 0..m_batch {
            max_full_err = max_full_err.max(rel_l2_f64(&to_f64(&outs[t]), &exp_all[t]));
        }

        if m_batch == 3 || m_batch == 32 {
            let mut p0 = vec![vec![0.0f32; k]; m_batch];
            let mut p1 = vec![vec![0.0f32; k]; m_batch];
            {
                let mut r0: Vec<&mut [f32]> = p0.iter_mut().map(|v| v.as_mut_slice()).collect();
                exl3_unit128_expert_batch_unit_range_into(
                    &g_slices,
                    &u_slices,
                    &d_slices,
                    0,
                    2,
                    &x_refs,
                    &su_g32,
                    &su_idx,
                    &su_u32,
                    &su_idx,
                    &svh_g32,
                    &svh_u32,
                    &suh_d32,
                    &sv_d32,
                    &signs_out_u8,
                    k,
                    n,
                    &mut bscratch,
                    &mut r0,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w9 split[0..2]", e))?;
            }
            {
                let mut r1: Vec<&mut [f32]> = p1.iter_mut().map(|v| v.as_mut_slice()).collect();
                exl3_unit128_expert_batch_unit_range_into(
                    &g_slices,
                    &u_slices,
                    &d_slices,
                    2,
                    4,
                    &x_refs,
                    &su_g32,
                    &su_idx,
                    &su_u32,
                    &su_idx,
                    &svh_g32,
                    &svh_u32,
                    &suh_d32,
                    &sv_d32,
                    &signs_out_u8,
                    k,
                    n,
                    &mut bscratch,
                    &mut r1,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w9 split[2..4]", e))?;
            }
            for t in 0..m_batch {
                let sum_t: Vec<f64> = (0..k).map(|i| p0[t][i] as f64 + p1[t][i] as f64).collect();
                max_split_err = max_split_err.max(rel_l2_f64(&sum_t, &exp_all[t]));
            }
        }
    }

    let over_xsf: Vec<&[f32]> = (0..max_m + 1).map(|t| xsf_all[t % max_m].as_slice()).collect();
    let mut over_mlp = vec![vec![0.0f32; k]; max_m + 1];
    let mut over_mr: Vec<&mut [f32]> = over_mlp.iter_mut().map(|v| v.as_mut_slice()).collect();
    let mlp_over_rejected = exl3_unit128_expert_batch_into(
        &g_slices,
        &u_slices,
        &d_slices,
        &over_xsf,
        &su_g32,
        &su_idx,
        &su_u32,
        &su_idx,
        &svh_g32,
        &svh_u32,
        &suh_d32,
        &sv_d32,
        &signs_out_u8,
        k,
        n,
        &mut bscratch,
        &mut over_mr,
    )
    .is_err();

    let zero_growth = cap0 > 0 && bscratch.allocated_bytes() == cap0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        zero_growth
            && mlp_over_rejected
            && max_full_err <= F32_TOL
            && max_split_err <= F32_TOL
            && m1_vs_m3 <= 1e-5
            && m1_vs_m32 <= 1e-5,
        "Wave 9 M=1..=32 full & unit-range-split expert MLP matches pure-f64 oracle with M=1/3/32 token-0 consistency, zero scratch growth, and M=33 rejection",
        || {
            format!(
                "full={max_full_err:.3e} split={max_split_err:.3e} m1_m3={m1_vs_m3:.3e} m1_m32={m1_vs_m32:.3e} growth={zero_growth} over_rej={mlp_over_rejected}"
            )
        },
    )?;
    checks += 1;

    if seed == 0 {
        let (g1, g3, g16) = bench_unit128_cpu_gbps(1);
        let finite_ok = g1.is_finite()
            && g3.is_finite()
            && g16.is_finite()
            && g1 >= 0.0
            && g3 >= 0.0
            && g16 >= 0.0
            && (cfg!(miri) || (g1 > 0.0 && g3 > 0.0 && g16 > 0.0));
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            finite_ok,
            "bench_unit128_cpu_gbps(1) reports finite positive M=1/M=3/M=16 GB/s (or 0.0 under Miri)",
            || format!("g1={g1:.3} g3={g3:.3} g16={g16:.3}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn oracle_decode_pmcgx_tile_kn_f64(tile_bytes: &[u8], bits: u8, e4m3: bool) -> [f64; 256] {
    let mut out = [0.0f64; 256];
    for p in 0..128usize {
        let w = oracle_trellis_read_w20_bytes(tile_bytes, bits, p);
        let x1 = (w.wrapping_mul(0xCBAC_1FED) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
        let x2 = (w.wrapping_mul(0xBCA1_4C51) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
        let s0 = oracle_f16_bits_to_f64((x1 & 0xFFFF) as u16)
            + oracle_f16_bits_to_f64((x2 >> 16) as u16);
        let s1 = oracle_f16_bits_to_f64((x1 >> 16) as u16)
            + oracle_f16_bits_to_f64((x2 & 0xFFFF) as u16);
        let h0 = oracle_f16_bits_to_f64(oracle_f64_to_f16_bits_rne(s0));
        let h1 = oracle_f16_bits_to_f64(oracle_f64_to_f16_bits_rne(s1));
        let (v0, v1) = if e4m3 {
            (
                oracle_e4m3_to_f64(oracle_f64_to_e4m3_rne_sat(h0)),
                oracle_e4m3_to_f64(oracle_f64_to_e4m3_rne_sat(h1)),
            )
        } else {
            (h0, h1)
        };
        let (lk0, ln0) = oracle_tile_local_kn(2 * p);
        let (lk1, ln1) = oracle_tile_local_kn(2 * p + 1);
        out[lk0 * 16 + ln0] = v0;
        out[lk1 * 16 + ln1] = v1;
    }
    out
}

fn oracle_decode_wave10_tile_kn_f64(
    tile_bytes: &[u8],
    bits: u8,
    cb: TrellisCodebook,
) -> [f64; 256] {
    match cb {
        TrellisCodebook::PmcgX => oracle_decode_pmcgx_tile_kn_f64(tile_bytes, bits, true),
        TrellisCodebook::PmcgXF16 => oracle_decode_pmcgx_tile_kn_f64(tile_bytes, bits, false),
        TrellisCodebook::Mul1E4m3 => {
            oracle_decode_trellis_tile_kn_f64(tile_bytes, bits, &OracleCodebook::new(OracleTrellisCode::Mul1E4m3))
        }
        TrellisCodebook::Mul1F16 => {
            oracle_decode_trellis_tile_kn_f64(tile_bytes, bits, &OracleCodebook::new(OracleTrellisCode::Mul1F16Hfma))
        }
        TrellisCodebook::Mul1F16Exact => {
            oracle_decode_trellis_tile_kn_f64(tile_bytes, bits, &OracleCodebook::new(OracleTrellisCode::Mul1F16Exact))
        }
        TrellisCodebook::Mcg => {
            oracle_decode_trellis_tile_kn_f64(tile_bytes, bits, &OracleCodebook::new(OracleTrellisCode::Mcg))
        }
        TrellisCodebook::McgE4m3 => {
            oracle_decode_trellis_tile_kn_f64(tile_bytes, bits, &OracleCodebook::new(OracleTrellisCode::McgE4m3))
        }
        TrellisCodebook::ThreeInst => {
            oracle_decode_trellis_tile_kn_f64(tile_bytes, bits, &OracleCodebook::new(OracleTrellisCode::ThreeInst))
        }
        TrellisCodebook::Pmul1x => {
            oracle_decode_trellis_tile_kn_f64(tile_bytes, bits, &OracleCodebook::new(OracleTrellisCode::Pmul1x))
        }
        TrellisCodebook::Pmul1xF16 => {
            oracle_decode_trellis_tile_kn_f64(tile_bytes, bits, &OracleCodebook::new(OracleTrellisCode::Pmul1xF16Exact))
        }
    }
}

fn find_mul1_q_for_t(target_t: usize) -> Option<u16> {
    for q in 0..=u16::MAX {
        if oracle_mul1_t(q) == target_t {
            return Some(q);
        }
    }
    None
}

fn find_pmul1x_w_for_t(target_t: usize) -> Option<u32> {
    for w in 0u32..(1u32 << 16) {
        let (s0, s1) = oracle_pmul1x_sums(w);
        if s0 == target_t || s1 == target_t {
            return Some(w);
        }
    }
    None
}

fn run_wave10_valignd_f32_e4m3_and_all_cb_diff(
    seed: u64,
    rng: &mut SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "wave10_valignd_f32_e4m3_all_cb";
    let mut checks = 0u64;

    const W10_CBS: [TrellisCodebook; 9] = [
        TrellisCodebook::Mul1E4m3,
        TrellisCodebook::Mul1F16,
        TrellisCodebook::Mul1F16Exact,
        TrellisCodebook::Mcg,
        TrellisCodebook::McgE4m3,
        TrellisCodebook::Pmul1x,
        TrellisCodebook::Pmul1xF16,
        TrellisCodebook::PmcgX,
        TrellisCodebook::PmcgXF16,
    ];
    const W10_BITS: [u8; 3] = [2, 3, 4];
    const M_CASES: [usize; 9] = [1, 2, 3, 4, 5, 7, 8, 16, 32];

    let k = 128usize;
    let k_tiles = k / 16;
    let max_m = EXL3_UNIT128_MAX_BATCH;
    let x_out_all: Vec<Vec<f32>> = (0..max_m).map(|_| random_x(rng, k)).collect();
    let x_in_all: Vec<Vec<f32>> = (0..max_m).map(|_| random_x(rng, 128)).collect();

    let mut combos: Vec<(u8, TrellisCodebook)> = Vec::new();
    if seed == 0 {
        for &b in &W10_BITS {
            for &cb in &W10_CBS {
                combos.push((b, cb));
            }
        }
    } else {
        for (bi, &b) in W10_BITS.iter().enumerate() {
            let cb = W10_CBS[((seed as usize) + bi * 3) % W10_CBS.len()];
            combos.push((b, cb));
        }
    }

    let mut max_out_m1_err = 0.0f64;
    let mut max_in_m1_err = 0.0f64;
    let mut max_out_batch_err = 0.0f64;
    let mut max_in_batch_err = 0.0f64;
    let mut worst_tag = String::new();

    for &(bits, cb) in &combos {
        let tb = (bits as usize) * 32;
        let out_bytes = random_trellis_bytes(rng, k, 128, bits);
        let in_bytes = random_trellis_bytes(rng, 128, k, bits);
        let u_out = Exlr8UnitSlice {
            bytes: &out_bytes,
            bits,
            codebook: cb,
        };
        let u_in = Exlr8UnitSlice {
            bytes: &in_bytes,
            bits,
            codebook: cb,
        };

        let mut ref_out_all = vec![vec![0.0f64; 128]; max_m];
        for kt in 0..k_tiles {
            for ct in 0..8usize {
                let off = (kt * 8 + ct) * tb;
                let w = oracle_decode_wave10_tile_kn_f64(&out_bytes[off..off + tb], bits, cb);
                for t in 0..max_m {
                    for lr in 0..16usize {
                        let xv = x_out_all[t][kt * 16 + lr] as f64;
                        for lc in 0..16usize {
                            ref_out_all[t][ct * 16 + lc] += w[lr * 16 + lc] * xv;
                        }
                    }
                }
            }
        }

        let mut ref_in_all = vec![vec![0.0f64; k]; max_m];
        for ob in 0..(k / 128) {
            for rt in 0..8usize {
                for ct in 0..8usize {
                    let off = ((ob * 8 + rt) * 8 + ct) * tb;
                    let w = oracle_decode_wave10_tile_kn_f64(&in_bytes[off..off + tb], bits, cb);
                    for t in 0..max_m {
                        for lr in 0..16usize {
                            let xv = x_in_all[t][rt * 16 + lr] as f64;
                            for lc in 0..16usize {
                                ref_in_all[t][ob * 128 + ct * 16 + lc] += w[lr * 16 + lc] * xv;
                            }
                        }
                    }
                }
            }
        }

        let mut out_m1 = vec![0.0f32; 128];
        exl3_unit128_out_major_matvec_unit_into(u_out, k, &x_out_all[0], &mut out_m1).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, 0, "w10 out_m1", format!("K{bits} {cb:?}: {e}")),
        )?;
        let e_om1 = rel_l2_f64(&to_f64(&out_m1), &ref_out_all[0]);
        if e_om1 > max_out_m1_err {
            max_out_m1_err = e_om1;
            if e_om1 > F32_TOL {
                worst_tag = format!("out_m1 K{bits} {cb:?} err={e_om1:.3e}");
            }
        }

        let mut in_m1 = vec![0.0f32; k];
        exl3_unit128_in_major_matvec_unit_add_into(u_in, k, &x_in_all[0], &mut in_m1).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, 0, "w10 in_m1", format!("K{bits} {cb:?}: {e}")),
        )?;
        let e_im1 = rel_l2_f64(&to_f64(&in_m1), &ref_in_all[0]);
        if e_im1 > max_in_m1_err {
            max_in_m1_err = e_im1;
            if e_im1 > F32_TOL {
                worst_tag = format!("in_m1 K{bits} {cb:?} err={e_im1:.3e}");
            }
        }

        for &m_batch in &M_CASES {
            let xr: Vec<&[f32]> = (0..m_batch).map(|t| x_out_all[t].as_slice()).collect();
            let mut obuf = vec![vec![0.0f32; 128]; m_batch];
            {
                let mut orefs: Vec<&mut [f32]> = obuf.iter_mut().map(Vec::as_mut_slice).collect();
                exl3_unit128_out_major_batch_unit_into(u_out, k, &xr, &mut orefs).map_err(|e| {
                    SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        0,
                        "w10 out_batch",
                        format!("K{bits} {cb:?} m={m_batch}: {e}"),
                    )
                })?;
            }
            let xu: Vec<&[f32]> = (0..m_batch).map(|t| x_in_all[t].as_slice()).collect();
            let mut ibuf = vec![vec![0.0f32; k]; m_batch];
            {
                let mut irefs: Vec<&mut [f32]> = ibuf.iter_mut().map(Vec::as_mut_slice).collect();
                exl3_unit128_in_major_batch_unit_add_into(u_in, k, &xu, &mut irefs).map_err(
                    |e| {
                        SimFailure::new(
                            SUITE,
                            scenario,
                            seed,
                            0,
                            "w10 in_batch",
                            format!("K{bits} {cb:?} m={m_batch}: {e}"),
                        )
                    },
                )?;
            }
            for t in 0..m_batch {
                let eo = rel_l2_f64(&to_f64(&obuf[t]), &ref_out_all[t]);
                if eo > max_out_batch_err {
                    max_out_batch_err = eo;
                    if eo > F32_TOL {
                        worst_tag = format!("out_batch K{bits} {cb:?} m={m_batch} t={t} err={eo:.3e}");
                    }
                }
                let ei = rel_l2_f64(&to_f64(&ibuf[t]), &ref_in_all[t]);
                if ei > max_in_batch_err {
                    max_in_batch_err = ei;
                    if ei > F32_TOL {
                        worst_tag = format!("in_batch K{bits} {cb:?} m={m_batch} t={t} err={ei:.3e}");
                    }
                }
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        max_out_m1_err <= F32_TOL
            && max_in_m1_err <= F32_TOL
            && max_out_batch_err <= F32_TOL
            && max_in_batch_err <= F32_TOL,
        "Wave 10 valignd/3-perm K2/K3/K4 x 9 single+pair codebooks match pure-f64 across M=1,2,3,4,5,7,8,16,32 (out_major & in_major)",
        || {
            format!(
                "out_m1={max_out_m1_err:.3e} in_m1={max_in_m1_err:.3e} out_b={max_out_batch_err:.3e} in_b={max_in_batch_err:.3e} worst={worst_tag}"
            )
        },
    )?;
    checks += 1;

    if seed == 0 {
        let target_ts: [usize; 10] = [224, 471, 508, 509, 510, 511, 512, 568, 598, 935];
        let mut mul1_qs: Vec<u16> = Vec::with_capacity(target_ts.len());
        let mut pmul_ws: Vec<u32> = Vec::with_capacity(target_ts.len());
        for &tt in &target_ts {
            if let Some(q) = find_mul1_q_for_t(tt) {
                mul1_qs.push(q);
            }
            if let Some(w) = find_pmul1x_w_for_t(tt) {
                pmul_ws.push(w);
            }
        }
        let mut mcg_qs: Vec<u16> = Vec::new();
        for q in 0..=u16::MAX {
            let x = (q as u32).wrapping_mul(0xCBAC_1FED);
            let b = (x & 0x8FFF_8FFF) ^ 0x3B60_3B60;
            let s = oracle_f16_bits_to_f64((b & 0xFFFF) as u16)
                + oracle_f16_bits_to_f64((b >> 16) as u16);
            if s.abs() < 0.015_625 || (q == 16 || q == 158 || q == 292 || q == 387 || q == 429) {
                mcg_qs.push(q);
                if mcg_qs.len() >= 32 {
                    break;
                }
            }
        }

        let mut planted_mul1 = vec![0u8; k_tiles * 8 * 128];
        for (i, ch) in planted_mul1.chunks_exact_mut(4).enumerate() {
            let q_hi = mul1_qs[i % mul1_qs.len()];
            let q_lo = mul1_qs[(i + 3) % mul1_qs.len()];
            let word = ((q_hi as u32) << 16) | (q_lo as u32);
            ch.copy_from_slice(&word.to_le_bytes());
        }
        let mut planted_pmul = vec![0u8; k_tiles * 8 * 128];
        for (i, ch) in planted_pmul.chunks_exact_mut(4).enumerate() {
            let w20 = pmul_ws[i % pmul_ws.len()] & 0x000F_FFFF;
            let word = w20 | (((i as u32) & 0xFFF) << 20);
            ch.copy_from_slice(&word.to_le_bytes());
        }
        let mut planted_mcg = vec![0u8; k_tiles * 8 * 128];
        for (i, ch) in planted_mcg.chunks_exact_mut(4).enumerate() {
            let q_hi = mcg_qs[i % mcg_qs.len()];
            let q_lo = mcg_qs[(i + 5) % mcg_qs.len()];
            let word = ((q_hi as u32) << 16) | (q_lo as u32);
            ch.copy_from_slice(&word.to_le_bytes());
        }

        let boundary_cases: [(&str, &[u8], TrellisCodebook); 3] = [
            ("K4_Mul1E4m3", &planted_mul1, TrellisCodebook::Mul1E4m3),
            ("K4_Pmul1x", &planted_pmul, TrellisCodebook::Pmul1x),
            ("K4_McgE4m3", &planted_mcg, TrellisCodebook::McgE4m3),
        ];
        let mut exact_ulp_ok = mul1_qs.len() == target_ts.len()
            && pmul_ws.len() == target_ts.len()
            && mcg_qs.len() >= 16;
        let mut diff_msg = String::new();
        for &(label, bytes, cb) in &boundary_cases {
            let unit = Exlr8UnitSlice {
                bytes,
                bits: 4,
                codebook: cb,
            };
            for row in 0..16usize {
                let mut x1 = vec![0.0f32; k];
                x1[row] = 1.0;
                let mut y_m1 = vec![0.0f32; 128];
                exl3_unit128_out_major_matvec_unit_into(unit, k, &x1, &mut y_m1)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "planted m1", e))?;

                let mut x_b3 = vec![vec![0.0f32; k]; 3];
                x_b3[0][row] = 1.0;
                x_b3[1][16 + row] = 1.0;
                x_b3[2][32 + row] = 1.0;
                let xr3: Vec<&[f32]> = x_b3.iter().map(Vec::as_slice).collect();
                let mut y_b3 = vec![vec![0.0f32; 128]; 3];
                {
                    let mut or3: Vec<&mut [f32]> = y_b3.iter_mut().map(Vec::as_mut_slice).collect();
                    exl3_unit128_out_major_batch_unit_into(unit, k, &xr3, &mut or3)
                        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "planted m3", e))?;
                }

                for ct in 0..8usize {
                    let w0 = oracle_decode_wave10_tile_kn_f64(&bytes[ct * 128..(ct + 1) * 128], 4, cb);
                    for lc in 0..16usize {
                        let exp = w0[row * 16 + lc];
                        let g1 = y_m1[ct * 16 + lc];
                        let g3 = y_b3[0][ct * 16 + lc];
                        if !f32_exact_zero_ulp(g1, exp) || !f32_exact_zero_ulp(g3, exp) {
                            exact_ulp_ok = false;
                            if diff_msg.is_empty() {
                                diff_msg = format!(
                                    "{label} row={row} c={} m1=0x{:08x} m3=0x{:08x} exp=0x{:08x}",
                                    ct * 16 + lc,
                                    g1.to_bits(),
                                    g3.to_bits(),
                                    (exp as f32).to_bits()
                                );
                            }
                        }
                    }
                }
            }
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            exact_ulp_ok,
            "Wave 10 branchless fused f32 E4M3 matches pure-f64 at 0.0 ULP on planted subnormals t={509,510,511} and FP16->E4M3 ties t={224,471,568,598,935} across Mul1E4m3, Pmul1x, and McgE4m3 (M=1 & M=3)",
            || {
                format!(
                    "mul1_qs={} pmul_ws={} mcg_qs={} diff={diff_msg}",
                    mul1_qs.len(),
                    pmul_ws.len(),
                    mcg_qs.len()
                )
            },
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn oracle_out_major_unit_batch_f64(
    unit_bytes: &[u8],
    k: usize,
    bits: u8,
    cb: TrellisCodebook,
    xs: &[Vec<f32>],
) -> Vec<Vec<f64>> {
    let k_tiles = k / 16;
    let tb = (bits as usize) * 32;
    let mut refs = vec![vec![0.0f64; 128]; xs.len()];
    for kt in 0..k_tiles {
        for ct in 0..8usize {
            let off = (kt * 8 + ct) * tb;
            let w = oracle_decode_wave10_tile_kn_f64(&unit_bytes[off..off + tb], bits, cb);
            for (t, x) in xs.iter().enumerate() {
                for lr in 0..16usize {
                    let xv = x[kt * 16 + lr] as f64;
                    for lc in 0..16usize {
                        refs[t][ct * 16 + lc] += w[lr * 16 + lc] * xv;
                    }
                }
            }
        }
    }
    refs
}

fn oracle_in_major_unit_batch_f64(
    unit_bytes: &[u8],
    n_out: usize,
    bits: u8,
    cb: TrellisCodebook,
    xs: &[Vec<f32>],
) -> Vec<Vec<f64>> {
    let n_blocks = n_out / 128;
    let tb = (bits as usize) * 32;
    let mut refs = vec![vec![0.0f64; n_out]; xs.len()];
    for ob in 0..n_blocks {
        for rt in 0..8usize {
            for ct in 0..8usize {
                let off = ((ob * 8 + rt) * 8 + ct) * tb;
                let w = oracle_decode_wave10_tile_kn_f64(&unit_bytes[off..off + tb], bits, cb);
                for (t, x) in xs.iter().enumerate() {
                    for lr in 0..16usize {
                        let xv = x[rt * 16 + lr] as f64;
                        for lc in 0..16usize {
                            refs[t][ob * 128 + ct * 16 + lc] += w[lr * 16 + lc] * xv;
                        }
                    }
                }
            }
        }
    }
    refs
}

fn make_wave11_stress_batch(rng: &mut SimRng, dim: usize) -> Vec<Vec<f32>> {
    let mut xs = Vec::with_capacity(EXL3_UNIT128_MAX_BATCH);
    for t in 0..EXL3_UNIT128_MAX_BATCH {
        if t < 24 {
            xs.push(random_x(rng, dim));
        } else if t < 28 {
            let mut v = random_x(rng, dim);
            for (idx, slot) in v.iter_mut().enumerate() {
                if (idx + t * 7) % 47 == 0 {
                    *slot *= 20.0;
                }
            }
            xs.push(v);
        } else if t == 28 {
            xs.push(vec![0.0f32; dim]);
        } else if t == 29 {
            xs.push(vec![1.0e-38f32; dim]);
        } else if t == 30 {
            let mut v = Vec::with_capacity(dim);
            for i in 0..dim {
                let mag = 0.5 + 39.5 * (rng.next_f64() as f32);
                v.push(if i % 5 == 0 { -mag } else { -0.25 * mag });
            }
            xs.push(v);
        } else {
            let mut v = vec![0.0f32; dim];
            v[17 % dim] = 13.75;
            xs.push(v);
        }
    }
    xs
}

fn run_wave11_m23_i16_and_hint_diff(
    seed: u64,
    rng: &mut SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "wave11_m23_i16_hint_accumulate";
    let mut checks = 0u64;

    const W11_BITS: [u8; 3] = [4, 3, 2];
    const W11_EXACT_CBS: [TrellisCodebook; 4] = [
        TrellisCodebook::Mul1E4m3,
        TrellisCodebook::Pmul1x,
        TrellisCodebook::McgE4m3,
        TrellisCodebook::Mul1F16Exact,
    ];
    const W11_I16_CBS: [TrellisCodebook; 3] = [
        TrellisCodebook::Mul1E4m3,
        TrellisCodebook::Pmul1x,
        TrellisCodebook::McgE4m3,
    ];
    const HINTS: [Exlr8PrefetchHint; 4] = [
        Exlr8PrefetchHint::T0Burst,
        Exlr8PrefetchHint::T0Paced,
        Exlr8PrefetchHint::TwoLevel,
        Exlr8PrefetchHint::Off,
    ];
    const M_EXACT_CASES: [usize; 8] = [1, 2, 3, 4, 5, 7, 8, 11];
    const M_I16_CASES: [usize; 3] = [12, 16, 32];

    let k_non8 = 96usize;
    let n_out_in = 256usize;
    let x_out_11: Vec<Vec<f32>> = (0..11).map(|_| random_x(rng, k_non8)).collect();
    let x_in_11: Vec<Vec<f32>> = (0..11).map(|_| random_x(rng, 128)).collect();

    let mut exact_combos: Vec<(u8, TrellisCodebook)> = Vec::new();
    if seed == 0 {
        for &b in &W11_BITS {
            for &cb in &W11_EXACT_CBS {
                exact_combos.push((b, cb));
            }
        }
    } else {
        for (bi, &b) in W11_BITS.iter().enumerate() {
            let cb = W11_EXACT_CBS[((seed as usize) + bi) % W11_EXACT_CBS.len()];
            exact_combos.push((b, cb));
        }
    }

    let mut exact_bit_ok = true;
    let mut exact_one_hot_ok = true;
    let mut max_exact_out_err = 0.0f64;
    let mut max_exact_in_err = 0.0f64;
    let mut exact_diff_msg = String::new();

    for &(bits, cb) in &exact_combos {
        let out_bytes = random_trellis_bytes(rng, k_non8, 128, bits);
        let in_bytes = random_trellis_bytes(rng, 128, n_out_in, bits);
        let u_out = Exlr8UnitSlice {
            bytes: &out_bytes,
            bits,
            codebook: cb,
        };
        let u_in = Exlr8UnitSlice {
            bytes: &in_bytes,
            bits,
            codebook: cb,
        };
        let ref_out = oracle_out_major_unit_batch_f64(&out_bytes, k_non8, bits, cb, &x_out_11);
        let ref_in = oracle_in_major_unit_batch_f64(&in_bytes, n_out_in, bits, cb, &x_in_11);

        let mut m1_out = vec![vec![0.0f32; 128]; 11];
        let mut m1_in = vec![vec![0.0f32; n_out_in]; 11];
        for t in 0..11 {
            exl3_unit128_out_major_matvec_unit_into(u_out, k_non8, &x_out_11[t], &mut m1_out[t])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w11 m1_out", e))?;
            exl3_unit128_in_major_matvec_unit_add_into(u_in, n_out_in, &x_in_11[t], &mut m1_in[t])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w11 m1_in", e))?;
        }

        for &hint in &HINTS {
            for &m_batch in &M_EXACT_CASES {
                let xr: Vec<&[f32]> = (0..m_batch).map(|t| x_out_11[t].as_slice()).collect();
                let mut obuf = vec![vec![0.0f32; 128]; m_batch];
                {
                    let mut orefs: Vec<&mut [f32]> = obuf.iter_mut().map(Vec::as_mut_slice).collect();
                    exl3_unit128_out_major_batch_unit_prefill_into(u_out, k_non8, &xr, &mut orefs, hint)
                        .map_err(|e| {
                            SimFailure::new(
                                SUITE,
                                scenario,
                                seed,
                                0,
                                "w11 exact out_prefill",
                                format!("K{bits} {cb:?} m={m_batch} {hint:?}: {e}"),
                            )
                        })?;
                }
                let xu: Vec<&[f32]> = (0..m_batch).map(|t| x_in_11[t].as_slice()).collect();
                let mut ibuf = vec![vec![0.0f32; n_out_in]; m_batch];
                {
                    let mut irefs: Vec<&mut [f32]> = ibuf.iter_mut().map(Vec::as_mut_slice).collect();
                    exl3_unit128_in_major_batch_unit_add_prefill_into(
                        u_in, n_out_in, &xu, &mut irefs, hint,
                    )
                    .map_err(|e| {
                        SimFailure::new(
                            SUITE,
                            scenario,
                            seed,
                            0,
                            "w11 exact in_prefill",
                            format!("K{bits} {cb:?} m={m_batch} {hint:?}: {e}"),
                        )
                    })?;
                }
                for t in 0..m_batch {
                    for c in 0..128 {
                        if obuf[t][c].to_bits() != m1_out[t][c].to_bits() {
                            exact_bit_ok = false;
                            if exact_diff_msg.is_empty() {
                                exact_diff_msg = format!(
                                    "out K{bits} {cb:?} m={m_batch} {hint:?} t={t} c={c} got=0x{:08x} m1=0x{:08x}",
                                    obuf[t][c].to_bits(),
                                    m1_out[t][c].to_bits()
                                );
                            }
                        }
                    }
                    for c in 0..n_out_in {
                        if ibuf[t][c].to_bits() != m1_in[t][c].to_bits() {
                            exact_bit_ok = false;
                            if exact_diff_msg.is_empty() {
                                exact_diff_msg = format!(
                                    "in K{bits} {cb:?} m={m_batch} {hint:?} t={t} c={c} got=0x{:08x} m1=0x{:08x}",
                                    ibuf[t][c].to_bits(),
                                    m1_in[t][c].to_bits()
                                );
                            }
                        }
                    }
                    max_exact_out_err = max_exact_out_err.max(rel_l2_f64(&to_f64(&obuf[t]), &ref_out[t]));
                    max_exact_in_err = max_exact_in_err.max(rel_l2_f64(&to_f64(&ibuf[t]), &ref_in[t]));
                }
            }
        }

        if seed == 0 {
            let tb = (bits as usize) * 32;
            for &m_hot in &[2usize, 3usize, 11usize] {
                let mut x_hot = vec![vec![0.0f32; k_non8]; m_hot];
                for t in 0..m_hot {
                    x_hot[t][(t * 7 + 5) % k_non8] = 1.0;
                }
                let xr: Vec<&[f32]> = x_hot.iter().map(Vec::as_slice).collect();
                let mut o_hot = vec![vec![0.0f32; 128]; m_hot];
                {
                    let mut or: Vec<&mut [f32]> = o_hot.iter_mut().map(Vec::as_mut_slice).collect();
                    exl3_unit128_out_major_batch_unit_prefill_into(
                        u_out,
                        k_non8,
                        &xr,
                        &mut or,
                        Exlr8PrefetchHint::T0Burst,
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w11 one_hot", e))?;
                }
                for t in 0..m_hot {
                    let row = (t * 7 + 5) % k_non8;
                    let kt = row / 16;
                    let lr = row % 16;
                    for ct in 0..8usize {
                        let off = (kt * 8 + ct) * tb;
                        let w = oracle_decode_wave10_tile_kn_f64(&out_bytes[off..off + tb], bits, cb);
                        for lc in 0..16usize {
                            if !f32_exact_zero_ulp(o_hot[t][ct * 16 + lc], w[lr * 16 + lc]) {
                                exact_one_hot_ok = false;
                            }
                        }
                    }
                }
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        exact_bit_ok
            && exact_one_hot_ok
            && max_exact_out_err <= F32_TOL
            && max_exact_in_err <= F32_TOL,
        "Wave 11 M=1..=11 inline M=2/3 & w_blk M=4..=11 kernels match M=1 at 0.0 ULP bit-for-bit across all 4 prefetch hints, non-multiple-of-8 k=96, and n_out=256",
        || {
            format!(
                "bit_ok={exact_bit_ok} one_hot={exact_one_hot_ok} out_err={max_exact_out_err:.3e} in_err={max_exact_in_err:.3e} diff={exact_diff_msg}"
            )
        },
    )?;
    checks += 1;

    let mut i16_combos: Vec<(u8, TrellisCodebook)> = Vec::new();
    if seed == 0 {
        for &b in &W11_BITS {
            for &cb in &W11_I16_CBS {
                i16_combos.push((b, cb));
            }
        }
    } else {
        for (bi, &b) in W11_BITS.iter().enumerate() {
            let cb = W11_I16_CBS[((seed as usize) + bi) % W11_I16_CBS.len()];
            i16_combos.push((b, cb));
        }
    }

    let k_list: &[usize] = if seed == 0 {
        &[96, 256]
    } else if seed % 2 == 0 {
        &[256]
    } else {
        &[96]
    };

    let x_out_96_32 = make_wave11_stress_batch(rng, 96);
    let x_out_256_32 = make_wave11_stress_batch(rng, 256);
    let x_in_32 = make_wave11_stress_batch(rng, 128);

    let mut i16_all_finite = true;
    let mut i16_zero_exact = true;
    let mut i16_max_out_err = 0.0f64;
    let mut i16_max_in_err = 0.0f64;
    let mut i16_worst = String::new();

    for &(bits, cb) in &i16_combos {
        for &k_cur in k_list {
            let x_cur = if k_cur == 96 { &x_out_96_32 } else { &x_out_256_32 };
            let out_bytes = random_trellis_bytes(rng, k_cur, 128, bits);
            let u_out = Exlr8UnitSlice {
                bytes: &out_bytes,
                bits,
                codebook: cb,
            };
            let ref_out = oracle_out_major_unit_batch_f64(&out_bytes, k_cur, bits, cb, x_cur);
            for &m_batch in &M_I16_CASES {
                let hint = HINTS[(m_batch + bits as usize) % HINTS.len()];
                let xr: Vec<&[f32]> = (0..m_batch).map(|t| x_cur[t].as_slice()).collect();
                let mut obuf = vec![vec![0.0f32; 128]; m_batch];
                {
                    let mut orefs: Vec<&mut [f32]> = obuf.iter_mut().map(Vec::as_mut_slice).collect();
                    exl3_unit128_out_major_batch_unit_prefill_into(u_out, k_cur, &xr, &mut orefs, hint)
                        .map_err(|e| {
                            SimFailure::new(
                                SUITE,
                                scenario,
                                seed,
                                1,
                                "w11 i16 out_prefill",
                                format!("K{bits} {cb:?} k={k_cur} m={m_batch}: {e}"),
                            )
                        })?;
                }
                for t in 0..m_batch {
                    if !obuf[t].iter().all(|v| v.is_finite()) {
                        i16_all_finite = false;
                    }
                    if t == 28 {
                        if !obuf[t].iter().all(|&v| v == 0.0f32) {
                            i16_zero_exact = false;
                        }
                    } else if t != 29 {
                        let e = rel_l2_f64(&to_f64(&obuf[t]), &ref_out[t]);
                        if e > i16_max_out_err {
                            i16_max_out_err = e;
                            if e > F32_TOL {
                                i16_worst = format!("out K{bits} {cb:?} k={k_cur} m={m_batch} t={t} err={e:.3e}");
                            }
                        }
                    }
                }
            }
        }

        let in_bytes = random_trellis_bytes(rng, 128, n_out_in, bits);
        let u_in = Exlr8UnitSlice {
            bytes: &in_bytes,
            bits,
            codebook: cb,
        };
        let ref_in = oracle_in_major_unit_batch_f64(&in_bytes, n_out_in, bits, cb, &x_in_32);
        for &m_batch in &M_I16_CASES {
            let hint = HINTS[(m_batch + bits as usize + 1) % HINTS.len()];
            let xu: Vec<&[f32]> = (0..m_batch).map(|t| x_in_32[t].as_slice()).collect();
            let mut ibuf = vec![vec![0.0f32; n_out_in]; m_batch];
            {
                let mut irefs: Vec<&mut [f32]> = ibuf.iter_mut().map(Vec::as_mut_slice).collect();
                exl3_unit128_in_major_batch_unit_add_prefill_into(u_in, n_out_in, &xu, &mut irefs, hint)
                    .map_err(|e| {
                        SimFailure::new(
                            SUITE,
                            scenario,
                            seed,
                            1,
                            "w11 i16 in_prefill",
                            format!("K{bits} {cb:?} m={m_batch}: {e}"),
                        )
                    })?;
            }
            for t in 0..m_batch {
                if !ibuf[t].iter().all(|v| v.is_finite()) {
                    i16_all_finite = false;
                }
                if t == 28 {
                    if !ibuf[t].iter().all(|&v| v == 0.0f32) {
                        i16_zero_exact = false;
                    }
                } else if t != 29 {
                    let e = rel_l2_f64(&to_f64(&ibuf[t]), &ref_in[t]);
                    if e > i16_max_in_err {
                        i16_max_in_err = e;
                        if e > F32_TOL {
                            i16_worst = format!("in K{bits} {cb:?} m={m_batch} t={t} err={e:.3e}");
                        }
                    }
                }
            }
        }
    }

    let f16_bytes = random_trellis_bytes(rng, 128, 128, 4);
    let u_f16 = Exlr8UnitSlice {
        bytes: &f16_bytes,
        bits: 4,
        codebook: TrellisCodebook::Mul1F16Exact,
    };
    let xr16: Vec<&[f32]> = (0..16).map(|t| x_in_32[t].as_slice()).collect();
    let mut f16_m16 = vec![vec![0.0f32; 128]; 16];
    {
        let mut orefs: Vec<&mut [f32]> = f16_m16.iter_mut().map(Vec::as_mut_slice).collect();
        exl3_unit128_out_major_batch_unit_prefill_into(u_f16, 128, &xr16, &mut orefs, Exlr8PrefetchHint::T0Burst)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w11 f16 fallback m16", e))?;
    }
    let mut f16_m16_exact_ok = true;
    let mut f16_m1 = vec![0.0f32; 128];
    for t in 0..16 {
        exl3_unit128_out_major_matvec_unit_into(u_f16, 128, &x_in_32[t], &mut f16_m1)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w11 f16 m1", e))?;
        for c in 0..128 {
            if f16_m16[t][c].to_bits() != f16_m1[c].to_bits() {
                f16_m16_exact_ok = false;
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        i16_all_finite
            && i16_zero_exact
            && f16_m16_exact_ok
            && i16_max_out_err <= F32_TOL
            && i16_max_in_err <= F32_TOL,
        "Wave 11 exact-weight i16 vpdpwssd M=12,16,32 across K4/K3/K2 E4M3 codebooks matches pure-f64 (<= 1e-4) on normal/heavy-tail/spike inputs, preserves exact zero & finite denormal 1e-38, and keeps Mul1F16Exact at 0.0 ULP",
        || {
            format!(
                "finite={i16_all_finite} zero={i16_zero_exact} f16_exact={f16_m16_exact_ok} out_err={i16_max_out_err:.3e} in_err={i16_max_in_err:.3e} worst={i16_worst}"
            )
        },
    )?;
    checks += 1;

    if seed == 0 {
        let k_ovf = 256usize;
        let x_ovf_out: Vec<Vec<f32>> = (0..16)
            .map(|t| vec![if t % 2 == 0 { 1.0f32 } else { -1.0f32 }; k_ovf])
            .collect();
        let x_ovf_in: Vec<Vec<f32>> = (0..16)
            .map(|t| vec![if t % 2 == 0 { 1.0f32 } else { -1.0f32 }; 128])
            .collect();
        let xr_ovf: Vec<&[f32]> = x_ovf_out.iter().map(Vec::as_slice).collect();
        let xu_ovf: Vec<&[f32]> = x_ovf_in.iter().map(Vec::as_slice).collect();

        let ovf_cases: [(u8, TrellisCodebook, u16); 7] = [
            (4, TrellisCodebook::Mul1E4m3, 0x0000),
            (3, TrellisCodebook::Mul1E4m3, 0x0000),
            (2, TrellisCodebook::Mul1E4m3, 0x0000),
            (4, TrellisCodebook::Pmul1x, 0x0000),
            (3, TrellisCodebook::Pmul1x, 0x0000),
            (2, TrellisCodebook::Pmul1x, 0x0000),
            (4, TrellisCodebook::McgE4m3, 0x0909),
        ];
        let mut ovf_max_err = 0.0f64;
        let mut ovf_sign_ok = true;
        for &(bits, cb, pat16) in &ovf_cases {
            let n_bytes = (k_ovf / 16) * 8 * 32 * (bits as usize);
            let mut bytes = vec![0u8; n_bytes];
            let pat = pat16.to_le_bytes();
            for chunk in bytes.chunks_exact_mut(2) {
                chunk[0] = pat[0];
                chunk[1] = pat[1];
            }
            let unit = Exlr8UnitSlice {
                bytes: &bytes,
                bits,
                codebook: cb,
            };
            let ref_o = oracle_out_major_unit_batch_f64(&bytes, k_ovf, bits, cb, &x_ovf_out);
            let mut out_o = vec![vec![0.0f32; 128]; 16];
            {
                let mut orefs: Vec<&mut [f32]> = out_o.iter_mut().map(Vec::as_mut_slice).collect();
                exl3_unit128_out_major_batch_unit_prefill_into(
                    unit,
                    k_ovf,
                    &xr_ovf,
                    &mut orefs,
                    Exlr8PrefetchHint::T0Burst,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "w11 ovf out", e))?;
            }
            let ref_i = oracle_in_major_unit_batch_f64(&bytes, k_ovf, bits, cb, &x_ovf_in);
            let mut out_i = vec![vec![0.0f32; k_ovf]; 16];
            {
                let mut irefs: Vec<&mut [f32]> = out_i.iter_mut().map(Vec::as_mut_slice).collect();
                exl3_unit128_in_major_batch_unit_add_prefill_into(
                    unit,
                    k_ovf,
                    &xu_ovf,
                    &mut irefs,
                    Exlr8PrefetchHint::TwoLevel,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "w11 ovf in", e))?;
            }
            for t in 0..16 {
                ovf_max_err = ovf_max_err.max(rel_l2_f64(&to_f64(&out_o[t]), &ref_o[t]));
                ovf_max_err = ovf_max_err.max(rel_l2_f64(&to_f64(&out_i[t]), &ref_i[t]));
                for c in 0..128 {
                    if (out_o[t][c] as f64) * ref_o[t][c] < 0.0 {
                        ovf_sign_ok = false;
                    }
                }
                for c in 0..k_ovf {
                    if (out_i[t][c] as f64) * ref_i[t][c] < 0.0 {
                        ovf_sign_ok = false;
                    }
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            ovf_sign_ok && ovf_max_err <= F32_TOL,
            "Wave 11 adversarial i16 vpdpwssd saturation stress (all w=-3.5 on Mul1E4m3/Pmul1x & +3.125/+2.25 on McgE4m3, x=+-1.0) has zero i32 overflow wraparound",
            || format!("sign_ok={ovf_sign_ok} max_err={ovf_max_err:.3e}"),
        )?;
        checks += 1;
    }

    let k_exp = 256usize;
    let n_units = 4usize;
    let n_exp = n_units * 128;
    let n_blocks = k_exp / 128;
    let exp_cfgs: [(u8, TrellisCodebook, OracleTrellisCode); 4] = [
        (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (3, TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
        (2, TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3),
    ];
    let g_raw: Vec<Vec<u8>> = exp_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k_exp, 128, b))
        .collect();
    let u_raw: Vec<Vec<u8>> = exp_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k_exp, 128, b))
        .collect();
    let d_raw: Vec<Vec<u8>> = exp_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, 128, k_exp, b))
        .collect();
    let g_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &g_raw[u],
            bits: exp_cfgs[u].0,
            codebook: exp_cfgs[u].1,
        })
        .collect();
    let u_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &u_raw[u],
            bits: exp_cfgs[u].0,
            codebook: exp_cfgs[u].1,
        })
        .collect();
    let d_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &d_raw[u],
            bits: exp_cfgs[u].0,
            codebook: exp_cfgs[u].1,
        })
        .collect();

    let (signs_in_i8, signs_in_u8) = random_signs_i8(rng, k_exp);
    let (signs_out_i8, signs_out_u8) = random_signs_i8(rng, k_exp);
    let su_g32 = random_x(rng, 3 * n_blocks);
    let su_u32 = random_x(rng, 3 * n_blocks);
    let su_idx: [u8; 4] = [0, 0, 1, 2];
    let su_g64 = to_f64(&su_g32);
    let su_u64 = to_f64(&su_u32);
    let svh_g32 = random_x(rng, n_exp);
    let svh_u32 = random_x(rng, n_exp);
    let suh_d32 = random_x(rng, n_exp);
    let sv_d32 = random_x(rng, n_blocks);
    let svh_g64 = to_f64(&svh_g32);
    let svh_u64 = to_f64(&svh_u32);
    let suh_d64 = to_f64(&suh_d32);
    let sv_d64 = to_f64(&sv_d32);

    let g_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| {
            let si = su_idx[u] as usize;
            (
                &g_raw[u][..],
                exp_cfgs[u].0,
                exp_cfgs[u].2,
                &su_g64[si * n_blocks..(si + 1) * n_blocks],
            )
        })
        .collect();
    let u_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| {
            let si = su_idx[u] as usize;
            (
                &u_raw[u][..],
                exp_cfgs[u].0,
                exp_cfgs[u].2,
                &su_u64[si * n_blocks..(si + 1) * n_blocks],
            )
        })
        .collect();
    let d_ospecs: Vec<(&[u8], u8, OracleTrellisCode)> = (0..n_units)
        .map(|u| (&d_raw[u][..], exp_cfgs[u].0, exp_cfgs[u].2))
        .collect();

    let m_exp_max = 16usize;
    let mut xsf_exp = Vec::with_capacity(m_exp_max);
    let mut exp_oracle = Vec::with_capacity(m_exp_max);
    for _ in 0..m_exp_max {
        let xr = random_x(rng, k_exp);
        let mut xsf = vec![0.0f32; k_exp];
        apply_signs_bytes_fwht128_into(&xr, &signs_in_u8, &mut xsf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "w11 exp fwht128", e))?;
        exp_oracle.push(oracle_exlr8_unit128_expert_mlp_f64(
            &g_ospecs,
            &u_ospecs,
            &d_ospecs,
            &signs_in_i8,
            &signs_out_i8,
            &svh_g64,
            &svh_u64,
            &suh_d64,
            &sv_d64,
            k_exp,
            &to_f64(&xr),
        ));
        xsf_exp.push(xsf);
    }

    let mut bscratch = Unit128BatchScratch::new(k_exp, n_exp, m_exp_max);
    let cap0 = bscratch.allocated_bytes();
    let mut max_hint_full_err = 0.0f64;
    let mut max_unit_outer_err = 0.0f64;
    let mut max_acc_bias_err = 0.0f64;
    let mut hint_bit_eq_ok = true;

    for &m_batch in &[1usize, 2, 3, 4, 12, 16] {
        let x_refs: Vec<&[f32]> = (0..m_batch).map(|t| xsf_exp[t].as_slice()).collect();
        let mut out_l2 = vec![vec![0.0f32; k_exp]; m_batch];
        let mut out_nta = vec![vec![0.0f32; k_exp]; m_batch];
        {
            let mut rl2: Vec<&mut [f32]> = out_l2.iter_mut().map(Vec::as_mut_slice).collect();
            exl3_unit128_expert_batch_unit_range_with_hint_into(
                &g_slices,
                &u_slices,
                &d_slices,
                0,
                n_units,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut rl2,
                false,
                Exlr8PrefetchHint::T0Burst,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "w11 exp full t0b", e))?;
        }
        {
            let mut rnta: Vec<&mut [f32]> = out_nta.iter_mut().map(Vec::as_mut_slice).collect();
            exl3_unit128_expert_batch_unit_range_with_hint_into(
                &g_slices,
                &u_slices,
                &d_slices,
                0,
                n_units,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut rnta,
                false,
                Exlr8PrefetchHint::TwoLevel,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "w11 exp full twolevel", e))?;
        }
        let mut out_outer = vec![vec![0.0f32; k_exp]; m_batch];
        for u in 0..n_units {
            let mut ro: Vec<&mut [f32]> = out_outer.iter_mut().map(Vec::as_mut_slice).collect();
            exl3_unit128_expert_batch_unit_range_with_hint_into(
                &g_slices,
                &u_slices,
                &d_slices,
                u,
                u + 1,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut ro,
                u > 0,
                HINTS[u % HINTS.len()],
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "w11 exp unit_outer", e))?;
        }
        for t in 0..m_batch {
            if m_batch <= 3 {
                for c in 0..k_exp {
                    if out_l2[t][c].to_bits() != out_nta[t][c].to_bits() {
                        hint_bit_eq_ok = false;
                    }
                }
            }
            max_hint_full_err = max_hint_full_err.max(rel_l2_f64(&to_f64(&out_l2[t]), &exp_oracle[t]));
            max_hint_full_err = max_hint_full_err.max(rel_l2_f64(&to_f64(&out_nta[t]), &exp_oracle[t]));
            max_unit_outer_err = max_unit_outer_err.max(rel_l2_f64(&to_f64(&out_outer[t]), &exp_oracle[t]));
        }

        if m_batch == 1 || m_batch == 3 {
            let bias_init: Vec<Vec<f32>> = (0..m_batch).map(|_| random_x(rng, k_exp)).collect();
            let mut out_acc = bias_init.clone();
            {
                let mut ra: Vec<&mut [f32]> = out_acc.iter_mut().map(Vec::as_mut_slice).collect();
                exl3_unit128_expert_batch_unit_range_with_hint_into(
                    &g_slices,
                    &u_slices,
                    &d_slices,
                    0,
                    n_units,
                    &x_refs,
                    &su_g32,
                    &su_idx,
                    &su_u32,
                    &su_idx,
                    &svh_g32,
                    &svh_u32,
                    &suh_d32,
                    &sv_d32,
                    &signs_out_u8,
                    k_exp,
                    n_exp,
                    &mut bscratch,
                    &mut ra,
                    true,
                    Exlr8PrefetchHint::T0Paced,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "w11 exp acc_bias", e))?;
            }
            for t in 0..m_batch {
                let ref_plus: Vec<f64> = (0..k_exp)
                    .map(|i| bias_init[t][i] as f64 + exp_oracle[t][i])
                    .collect();
                max_acc_bias_err = max_acc_bias_err.max(rel_l2_f64(&to_f64(&out_acc[t]), &ref_plus));
            }
        }
    }

    let zero_growth = cap0 > 0 && bscratch.allocated_bytes() == cap0;
    let mut bench_full_ok = true;
    let mut bench_msg = String::new();
    if seed == 0 {
        let r = bench_unit128_cpu_gbps_full(1);
        let vals = [r.m1_gb_s, r.m2_gb_s, r.m3_gb_s, r.m16_gb_s, r.m32_gb_s];
        bench_full_ok = vals
            .iter()
            .all(|&v| v.is_finite() && v >= 0.0 && (cfg!(miri) || v > 0.0));
        bench_msg = format!(
            "m1={:.2} m2={:.2} m3={:.2} m16={:.2} m32={:.2}",
            r.m1_gb_s, r.m2_gb_s, r.m3_gb_s, r.m16_gb_s, r.m32_gb_s
        );
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        zero_growth
            && hint_bit_eq_ok
            && bench_full_ok
            && max_hint_full_err <= F32_TOL
            && max_unit_outer_err <= F32_TOL
            && max_acc_bias_err <= F32_TOL,
        "Wave 11 exl3_unit128_expert_batch_unit_range_with_hint_into unit-outer accumulate=u>0, all-hint parity, shared su_idx pre-perm reuse, zero scratch growth, and bench_unit128_cpu_gbps_full(1) pass",
        || {
            format!(
                "full={max_hint_full_err:.3e} outer={max_unit_outer_err:.3e} acc_bias={max_acc_bias_err:.3e} hint_eq={hint_bit_eq_ok} growth={zero_growth} bench_ok={bench_full_ok} ({bench_msg})"
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

fn run_wave12_prefetch_raw_z_and_m3_diff(
    seed: u64,
    rng: &mut SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "wave12_prefetch_raw_z_and_6zmm_m3";
    let mut checks = 0u64;

    const HINTS: [Exlr8PrefetchHint; 4] = [
        Exlr8PrefetchHint::T0Burst,
        Exlr8PrefetchHint::T0Paced,
        Exlr8PrefetchHint::TwoLevel,
        Exlr8PrefetchHint::Off,
    ];
    const CBS: [TrellisCodebook; 4] = [
        TrellisCodebook::Mul1E4m3,
        TrellisCodebook::Pmul1x,
        TrellisCodebook::McgE4m3,
        TrellisCodebook::Mul1F16Exact,
    ];

    let k_multi = 256usize;
    let x_out_4: Vec<Vec<f32>> = (0..4).map(|_| random_x(rng, k_multi)).collect();
    let x_in_4: Vec<Vec<f32>> = (0..4).map(|_| random_x(rng, 128)).collect();

    let mut combos: Vec<(u8, TrellisCodebook)> = Vec::new();
    if seed == 0 {
        for &b in &[4u8, 3u8, 2u8] {
            for &cb in &CBS {
                combos.push((b, cb));
            }
        }
    } else {
        for (bi, &b) in [4u8, 3u8, 2u8].iter().enumerate() {
            combos.push((b, CBS[((seed as usize) + bi) % CBS.len()]));
        }
    }

    let mut all_hint_bit_ok = true;
    let mut max_out_err = 0.0f64;
    let mut max_in_err = 0.0f64;
    let mut diff_msg = String::new();

    for &(bits, cb) in &combos {
        let out_bytes = random_trellis_bytes(rng, k_multi, 128, bits);
        let in_bytes = random_trellis_bytes(rng, 128, k_multi, bits);
        let u_out = Exlr8UnitSlice {
            bytes: &out_bytes,
            bits,
            codebook: cb,
        };
        let u_in = Exlr8UnitSlice {
            bytes: &in_bytes,
            bits,
            codebook: cb,
        };
        let ref_out = oracle_out_major_unit_batch_f64(&out_bytes, k_multi, bits, cb, &x_out_4);
        let ref_in = oracle_in_major_unit_batch_f64(&in_bytes, k_multi, bits, cb, &x_in_4);

        let mut m1_out = vec![vec![0.0f32; 128]; 4];
        let mut m1_in = vec![vec![0.0f32; k_multi]; 4];
        for t in 0..4 {
            exl3_unit128_out_major_matvec_unit_into(u_out, k_multi, &x_out_4[t], &mut m1_out[t])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w12 m1_out", e))?;
            exl3_unit128_in_major_matvec_unit_add_into(u_in, k_multi, &x_in_4[t], &mut m1_in[t])
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w12 m1_in", e))?;
        }

        for &hint in &HINTS {
            for &m_batch in &[1usize, 2, 3, 4] {
                let xr: Vec<&[f32]> = (0..m_batch).map(|t| x_out_4[t].as_slice()).collect();
                let mut obuf = vec![vec![0.0f32; 128]; m_batch];
                {
                    let mut orefs: Vec<&mut [f32]> = obuf.iter_mut().map(Vec::as_mut_slice).collect();
                    exl3_unit128_out_major_batch_unit_prefill_into(u_out, k_multi, &xr, &mut orefs, hint)
                        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w12 out_multi", e))?;
                }
                let xu: Vec<&[f32]> = (0..m_batch).map(|t| x_in_4[t].as_slice()).collect();
                let mut ibuf = vec![vec![0.0f32; k_multi]; m_batch];
                {
                    let mut irefs: Vec<&mut [f32]> = ibuf.iter_mut().map(Vec::as_mut_slice).collect();
                    exl3_unit128_in_major_batch_unit_add_prefill_into(u_in, k_multi, &xu, &mut irefs, hint)
                        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w12 in_multi", e))?;
                }
                for t in 0..m_batch {
                    for c in 0..128 {
                        if obuf[t][c].to_bits() != m1_out[t][c].to_bits() {
                            all_hint_bit_ok = false;
                            if diff_msg.is_empty() {
                                diff_msg = format!(
                                    "out K{bits} {cb:?} {hint:?} m={m_batch} t={t} c={c} got=0x{:08x} exp=0x{:08x}",
                                    obuf[t][c].to_bits(),
                                    m1_out[t][c].to_bits()
                                );
                            }
                        }
                    }
                    for c in 0..k_multi {
                        if ibuf[t][c].to_bits() != m1_in[t][c].to_bits() {
                            all_hint_bit_ok = false;
                            if diff_msg.is_empty() {
                                diff_msg = format!(
                                    "in K{bits} {cb:?} {hint:?} m={m_batch} t={t} c={c} got=0x{:08x} exp=0x{:08x}",
                                    ibuf[t][c].to_bits(),
                                    m1_in[t][c].to_bits()
                                );
                            }
                        }
                    }
                    max_out_err = max_out_err.max(rel_l2_f64(&to_f64(&obuf[t]), &ref_out[t]));
                    max_in_err = max_in_err.max(rel_l2_f64(&to_f64(&ibuf[t]), &ref_in[t]));
                }
            }
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        all_hint_bit_ok && max_out_err <= F32_TOL && max_in_err <= F32_TOL,
        "Wave 12 6-ZMM half-split K4 M=3, 4-ZMM half-split K4 Pmul1x/McgE4m3 M=2, and all 4 prefetch modes (T0Burst/T0Paced/TwoLevel/Off) match M=1 at 0.0 ULP bit-for-bit on multi-block k=256 & n_out=256",
        || format!("bit_ok={all_hint_bit_ok} out_err={max_out_err:.3e} in_err={max_in_err:.3e} diff={diff_msg}"),
    )?;
    checks += 1;

    let k_exp = 256usize;
    let n_units = 4usize;
    let n_exp = n_units * 128;
    let n_blocks = k_exp / 128;
    let exp_cfgs: [(u8, TrellisCodebook, OracleTrellisCode); 4] = [
        (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
        (3, TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
        (2, TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3),
    ];
    let g_raw: Vec<Vec<u8>> = exp_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k_exp, 128, b))
        .collect();
    let u_raw: Vec<Vec<u8>> = exp_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, k_exp, 128, b))
        .collect();
    let d_raw: Vec<Vec<u8>> = exp_cfgs
        .iter()
        .map(|&(b, _, _)| random_trellis_bytes(rng, 128, k_exp, b))
        .collect();
    let g_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &g_raw[u],
            bits: exp_cfgs[u].0,
            codebook: exp_cfgs[u].1,
        })
        .collect();
    let u_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &u_raw[u],
            bits: exp_cfgs[u].0,
            codebook: exp_cfgs[u].1,
        })
        .collect();
    let d_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
        .map(|u| Exlr8UnitSlice {
            bytes: &d_raw[u],
            bits: exp_cfgs[u].0,
            codebook: exp_cfgs[u].1,
        })
        .collect();

    let (signs_in_i8, signs_in_u8) = random_signs_i8(rng, k_exp);
    let (signs_out_i8, signs_out_u8) = random_signs_i8(rng, k_exp);
    let su_g32 = random_x(rng, 3 * n_blocks);
    let su_u32 = random_x(rng, 3 * n_blocks);
    let su_idx: [u8; 4] = [0, 0, 1, 2];
    let su_g64 = to_f64(&su_g32);
    let su_u64 = to_f64(&su_u32);
    let svh_g32 = random_x(rng, n_exp);
    let svh_u32 = random_x(rng, n_exp);
    let suh_d32 = random_x(rng, n_exp);
    let sv_d32 = random_x(rng, n_blocks);
    let svh_g64 = to_f64(&svh_g32);
    let svh_u64 = to_f64(&svh_u32);
    let suh_d64 = to_f64(&suh_d32);
    let sv_d64 = to_f64(&sv_d32);

    let g_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| {
            let si = su_idx[u] as usize;
            (
                &g_raw[u][..],
                exp_cfgs[u].0,
                exp_cfgs[u].2,
                &su_g64[si * n_blocks..(si + 1) * n_blocks],
            )
        })
        .collect();
    let u_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
        .map(|u| {
            let si = su_idx[u] as usize;
            (
                &u_raw[u][..],
                exp_cfgs[u].0,
                exp_cfgs[u].2,
                &su_u64[si * n_blocks..(si + 1) * n_blocks],
            )
        })
        .collect();
    let d_ospecs: Vec<(&[u8], u8, OracleTrellisCode)> = (0..n_units)
        .map(|u| (&d_raw[u][..], exp_cfgs[u].0, exp_cfgs[u].2))
        .collect();

    let m_max = 16usize;
    let mut xsf = Vec::with_capacity(m_max);
    let mut oracle_out = Vec::with_capacity(m_max);
    for _ in 0..m_max {
        let xr = random_x(rng, k_exp);
        let mut xf = vec![0.0f32; k_exp];
        apply_signs_bytes_fwht128_into(&xr, &signs_in_u8, &mut xf)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 exp fwht", e))?;
        oracle_out.push(oracle_exlr8_unit128_expert_mlp_f64(
            &g_ospecs,
            &u_ospecs,
            &d_ospecs,
            &signs_in_i8,
            &signs_out_i8,
            &svh_g64,
            &svh_u64,
            &suh_d64,
            &sv_d64,
            k_exp,
            &to_f64(&xr),
        ));
        xsf.push(xf);
    }

    let mut bscratch = Unit128BatchScratch::new(k_exp, n_exp, m_max);
    let cap0 = bscratch.allocated_bytes();
    let mut raw_z_exact_ok = true;
    let mut chunk_w1_exact_ok = true;
    let mut max_raw_full_err = 0.0f64;
    let mut max_raw_slice_chunk_err = 0.0f64;
    let mut max_raw_unit_outer_err = 0.0f64;
    let weight = 0.375f32;

    for &m_batch in &[1usize, 2, 3, 16] {
        let x_refs: Vec<&[f32]> = (0..m_batch).map(|t| xsf[t].as_slice()).collect();
        let mut fused = vec![vec![0.0f32; k_exp]; m_batch];
        {
            let mut rf: Vec<&mut [f32]> = fused.iter_mut().map(Vec::as_mut_slice).collect();
            exl3_unit128_expert_batch_unit_range_with_hint_into(
                &g_slices,
                &u_slices,
                &d_slices,
                0,
                n_units,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut rf,
                false,
                Exlr8PrefetchHint::T0Burst,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 fused", e))?;
        }

        let mut raw_full = vec![vec![99.0f32; k_exp]; m_batch];
        {
            let mut rr: Vec<&mut [f32]> = raw_full.iter_mut().map(Vec::as_mut_slice).collect();
            exl3_unit128_expert_batch_unit_range_raw_z_into(
                &g_slices,
                &u_slices,
                &d_slices,
                0,
                n_units,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut rr,
                false,
                Exlr8PrefetchHint::TwoLevel,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 raw_full", e))?;
        }
        let raw_full_copy = raw_full.clone();
        for t in 0..m_batch {
            apply_expert_down_epilogue_inplace(&mut raw_full[t], &sv_d32, &signs_out_u8)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 epilogue_inplace", e))?;
            if m_batch <= 3 {
                for c in 0..k_exp {
                    if raw_full[t][c].to_bits() != fused[t][c].to_bits() {
                        raw_z_exact_ok = false;
                    }
                }
            }
            max_raw_full_err = max_raw_full_err.max(rel_l2_f64(&to_f64(&raw_full[t]), &oracle_out[t]));

            let mut z_chunked = raw_full_copy[t].clone();
            let mut out_w1 = vec![0.0f32; k_exp];
            for b in 0..n_blocks {
                let lo = b * 128;
                let hi = lo + 128;
                exl3_unit128_apply_down_epilogue_weighted_into(
                    &mut z_chunked[lo..hi],
                    &sv_d32[b..b + 1],
                    &signs_out_u8[lo..hi],
                    1.0f32,
                    &mut out_w1[lo..hi],
                    false,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 chunk_w1", e))?;
            }
            for c in 0..k_exp {
                if out_w1[c].to_bits() != raw_full[t][c].to_bits() {
                    chunk_w1_exact_ok = false;
                }
            }
        }

        let mut z_s0 = vec![vec![0.0f32; k_exp]; m_batch];
        let mut z_s1 = vec![vec![0.0f32; k_exp]; m_batch];
        {
            let mut r0: Vec<&mut [f32]> = z_s0.iter_mut().map(Vec::as_mut_slice).collect();
            exl3_unit128_expert_batch_unit_range_raw_z_into(
                &g_slices,
                &u_slices,
                &d_slices,
                0,
                2,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut r0,
                false,
                Exlr8PrefetchHint::T0Paced,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 raw_s0", e))?;
        }
        {
            let mut r1: Vec<&mut [f32]> = z_s1.iter_mut().map(Vec::as_mut_slice).collect();
            exl3_unit128_expert_batch_unit_range_raw_z_into(
                &g_slices,
                &u_slices,
                &d_slices,
                2,
                4,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut r1,
                false,
                Exlr8PrefetchHint::Off,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 raw_s1", e))?;
        }
        for t in 0..m_batch {
            let init_bias = random_x(rng, k_exp);
            let mut out_w = init_bias.clone();
            for b in 0..n_blocks {
                let lo = b * 128;
                let hi = lo + 128;
                let mut z_blk = [0.0f32; 128];
                for i in 0..128 {
                    z_blk[i] = z_s0[t][lo + i] + z_s1[t][lo + i];
                }
                exl3_unit128_apply_down_epilogue_weighted_into(
                    &mut z_blk,
                    &sv_d32[b..b + 1],
                    &signs_out_u8[lo..hi],
                    weight,
                    &mut out_w[lo..hi],
                    true,
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 slice_chunk_w", e))?;
            }
            let ref_w: Vec<f64> = (0..k_exp)
                .map(|i| init_bias[i] as f64 + (weight as f64) * oracle_out[t][i])
                .collect();
            max_raw_slice_chunk_err = max_raw_slice_chunk_err.max(rel_l2_f64(&to_f64(&out_w), &ref_w));
        }

        let mut z_outer = vec![vec![0.0f32; k_exp]; m_batch];
        for u in 0..n_units {
            let mut ro: Vec<&mut [f32]> = z_outer.iter_mut().map(Vec::as_mut_slice).collect();
            exl3_unit128_expert_batch_unit_range_raw_z_into(
                &g_slices,
                &u_slices,
                &d_slices,
                u,
                u + 1,
                &x_refs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut ro,
                u > 0,
                HINTS[u % HINTS.len()],
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 raw_outer", e))?;
        }
        for t in 0..m_batch {
            apply_expert_down_epilogue_inplace(&mut z_outer[t], &sv_d32, &signs_out_u8)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w12 outer_epilogue", e))?;
            max_raw_unit_outer_err = max_raw_unit_outer_err.max(rel_l2_f64(&to_f64(&z_outer[t]), &oracle_out[t]));
        }
    }

    let zero_growth = cap0 > 0 && bscratch.allocated_bytes() == cap0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        raw_z_exact_ok
            && chunk_w1_exact_ok
            && zero_growth
            && max_raw_full_err <= F32_TOL
            && max_raw_slice_chunk_err <= F32_TOL
            && max_raw_unit_outer_err <= F32_TOL,
        "Wave 12 raw-down_z linearity (full, sliced 128-aligned weighted epilogue, unit-outer accumulate=u>0, and inplace epilogue) matches fused at 0.0 ULP and pure-f64 <= 1e-4 with zero scratch growth",
        || {
            format!(
                "raw_eq={raw_z_exact_ok} w1_eq={chunk_w1_exact_ok} full={max_raw_full_err:.3e} slice_w={max_raw_slice_chunk_err:.3e} outer={max_raw_unit_outer_err:.3e} growth={zero_growth}"
            )
        },
    )?;
    checks += 1;

    if seed == 0 {
        let mut all_bench_ok = true;
        for &hint in &HINTS {
            let r = bench_unit128_cpu_gbps_with_hint(1, hint);
            let vals = [r.m1_gb_s, r.m2_gb_s, r.m3_gb_s, r.m16_gb_s, r.m32_gb_s];
            if !vals
                .iter()
                .all(|&v| v.is_finite() && v >= 0.0 && (cfg!(miri) || v > 0.0))
            {
                all_bench_ok = false;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            all_bench_ok,
            "Wave 12 bench_unit128_cpu_gbps_with_hint(1, hint) reports finite positive GB/s across all 4 hints (T0Burst, T0Paced, TwoLevel, Off)",
            || format!("all_bench_ok={all_bench_ok}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn run_wave13_expert_prefill_panel_diff(
    seed: u64,
    rng: &mut SimRng,
) -> Result<u64, SimFailure> {
    let scenario = "wave13_expert_prefill_panel_i16";
    let mut checks = 0u64;

    const HINTS: [Exlr8PrefetchHint; 4] = [
        Exlr8PrefetchHint::T0Burst,
        Exlr8PrefetchHint::T0Paced,
        Exlr8PrefetchHint::TwoLevel,
        Exlr8PrefetchHint::Off,
    ];

    let k_exp = 256usize;
    let n_units = 4usize;
    let n_exp = n_units * 128;
    let n_blocks = k_exp / 128;
    let m_pool = if seed == 0 { 80usize } else { 45usize };

    let (signs_in_i8, signs_in_u8) = random_signs_i8(rng, k_exp);
    let (signs_out_i8, signs_out_u8) = random_signs_i8(rng, k_exp);
    let su_g32 = random_x(rng, 3 * n_blocks);
    let su_u32 = random_x(rng, 3 * n_blocks);
    let su_g64 = to_f64(&su_g32);
    let su_u64 = to_f64(&su_u32);
    let svh_g32 = random_x(rng, n_exp);
    let svh_u32 = random_x(rng, n_exp);
    let suh_d32 = random_x(rng, n_exp);
    let sv_d32 = random_x(rng, n_blocks);
    let svh_g64 = to_f64(&svh_g32);
    let svh_u64 = to_f64(&svh_u32);
    let suh_d64 = to_f64(&suh_d32);
    let sv_d64 = to_f64(&sv_d32);

    let mut x_raw_pool: Vec<Vec<f32>> = Vec::with_capacity(m_pool);
    let mut host_x_sf = vec![0.0f32; m_pool * k_exp];
    for t in 0..m_pool {
        let mut xr = if t == 0 {
            vec![0.0f32; k_exp]
        } else if t == 1 {
            (0..k_exp)
                .map(|i| if i & 1 == 0 { 1e-38f32 } else { -1e-38f32 })
                .collect()
        } else {
            random_x(rng, k_exp)
        };
        if t == 2 {
            xr[0] = 25.0f32;
            xr[127] = -18.5f32;
        }
        apply_signs_bytes_fwht128_into(
            &xr,
            &signs_in_u8,
            &mut host_x_sf[t * k_exp..(t + 1) * k_exp],
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w13 fwht pool", e))?;
        x_raw_pool.push(xr);
    }

    let regimes: [([(u8, TrellisCodebook, OracleTrellisCode); 4], [u8; 4]); 3] = [
        (
            [
                (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
                (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
                (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
                (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
            ],
            [0, 0, 0, 0],
        ),
        (
            [
                (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
                (3, TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
                (2, TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3),
                (4, TrellisCodebook::Pmul1x, OracleTrellisCode::Pmul1x),
            ],
            [0, 1, 1, 2],
        ),
        (
            [
                (4, TrellisCodebook::Mul1E4m3, OracleTrellisCode::Mul1E4m3),
                (
                    4,
                    TrellisCodebook::Mul1F16Exact,
                    OracleTrellisCode::Mul1F16Exact,
                ),
                (3, TrellisCodebook::McgE4m3, OracleTrellisCode::McgE4m3),
                (
                    2,
                    TrellisCodebook::Mul1F16Exact,
                    OracleTrellisCode::Mul1F16Exact,
                ),
            ],
            [0, 1, 2, 0],
        ),
    ];

    let mut bscratch = Unit128BatchScratch::new(k_exp, n_exp, EXL3_UNIT128_MAX_BATCH);
    let mut pscratch_big = Unit128PrefillScratch::new(k_exp, EXL3_PREFILL_DEFAULT_PANEL);
    let mut pscratch_small = Unit128PrefillScratch::new(k_exp, EXL3_UNIT128_MAX_BATCH);
    let bcap0 = bscratch.allocated_bytes();
    let pcap_big0 = pscratch_big.allocated_bytes();
    let pcap_small0 = pscratch_small.allocated_bytes();

    let regime_indices: &[usize] = if seed == 0 {
        &[0, 1, 2]
    } else {
        match seed % 3 {
            0 => &[0],
            1 => &[1],
            _ => &[2],
        }
    };

    let mut small_exact_ok = true;
    let mut hint_bit_ok = true;
    let mut zero_row_ok = true;
    let mut denorm_ok = true;
    let mut reject_ok = true;
    let mut max_rel_l2 = 0.0f64;
    let mut worst_msg = String::new();

    for &ri in regime_indices {
        let (cfgs, su_idx) = regimes[ri];
        let g_raw: Vec<Vec<u8>> = cfgs
            .iter()
            .map(|&(b, _, _)| random_trellis_bytes(rng, k_exp, 128, b))
            .collect();
        let u_raw: Vec<Vec<u8>> = cfgs
            .iter()
            .map(|&(b, _, _)| random_trellis_bytes(rng, k_exp, 128, b))
            .collect();
        let d_raw: Vec<Vec<u8>> = cfgs
            .iter()
            .map(|&(b, _, _)| random_trellis_bytes(rng, 128, k_exp, b))
            .collect();
        let g_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
            .map(|u| Exlr8UnitSlice {
                bytes: &g_raw[u],
                bits: cfgs[u].0,
                codebook: cfgs[u].1,
            })
            .collect();
        let u_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
            .map(|u| Exlr8UnitSlice {
                bytes: &u_raw[u],
                bits: cfgs[u].0,
                codebook: cfgs[u].1,
            })
            .collect();
        let d_slices: Vec<Exlr8UnitSlice<'_>> = (0..n_units)
            .map(|u| Exlr8UnitSlice {
                bytes: &d_raw[u],
                bits: cfgs[u].0,
                codebook: cfgs[u].1,
            })
            .collect();

        let g_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
            .map(|u| {
                let si = su_idx[u] as usize;
                (
                    &g_raw[u][..],
                    cfgs[u].0,
                    cfgs[u].2,
                    &su_g64[si * n_blocks..(si + 1) * n_blocks],
                )
            })
            .collect();
        let u_ospecs: Vec<(&[u8], u8, OracleTrellisCode, &[f64])> = (0..n_units)
            .map(|u| {
                let si = su_idx[u] as usize;
                (
                    &u_raw[u][..],
                    cfgs[u].0,
                    cfgs[u].2,
                    &su_u64[si * n_blocks..(si + 1) * n_blocks],
                )
            })
            .collect();
        let d_ospecs: Vec<(&[u8], u8, OracleTrellisCode)> = (0..n_units)
            .map(|u| (&d_raw[u][..], cfgs[u].0, cfgs[u].2))
            .collect();

        let mut oracle_rows: Vec<Vec<f64>> = Vec::with_capacity(m_pool);
        for t in 0..m_pool {
            oracle_rows.push(oracle_exlr8_unit128_expert_mlp_f64(
                &g_ospecs,
                &u_ospecs,
                &d_ospecs,
                &signs_in_i8,
                &signs_out_i8,
                &svh_g64,
                &svh_u64,
                &suh_d64,
                &sv_d64,
                k_exp,
                &to_f64(&x_raw_pool[t]),
            ));
        }

        let mut empty_dst = Vec::new();
        exl3_unit128_expert_prefill_into(
            &g_slices,
            &u_slices,
            &d_slices,
            &host_x_sf,
            &[],
            &su_g32,
            &su_idx,
            &su_u32,
            &su_idx,
            &svh_g32,
            &svh_u32,
            &suh_d32,
            &sv_d32,
            &signs_out_u8,
            k_exp,
            n_exp,
            &mut bscratch,
            &mut pscratch_big,
            &mut empty_dst,
            Exlr8PrefetchHint::T0Burst,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w13 empty", e))?;

        let small_ms: &[usize] = if seed == 0 {
            &[1, 2, 3, 7, 11]
        } else {
            &[1, 3, 11]
        };
        for &m_small in small_ms {
            let idxs: Vec<usize> = (0..m_small)
                .map(|j| ((j * 7 + (seed as usize)) % (m_pool - 3)) + 3)
                .collect();
            let mut got = vec![99.0f32; m_small * k_exp];
            exl3_unit128_expert_prefill_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &host_x_sf,
                &idxs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut pscratch_big,
                &mut got,
                HINTS[m_small % HINTS.len()],
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w13 small", e))?;

            let x_refs: Vec<&[f32]> = idxs
                .iter()
                .map(|&ti| &host_x_sf[ti * k_exp..(ti + 1) * k_exp])
                .collect();
            let mut ref_batch = vec![vec![0.0f32; k_exp]; m_small];
            {
                let mut orefs: Vec<&mut [f32]> =
                    ref_batch.iter_mut().map(Vec::as_mut_slice).collect();
                exl3_unit128_expert_batch_unit_range_with_hint_into(
                    &g_slices,
                    &u_slices,
                    &d_slices,
                    0,
                    n_units,
                    &x_refs,
                    &su_g32,
                    &su_idx,
                    &su_u32,
                    &su_idx,
                    &svh_g32,
                    &svh_u32,
                    &suh_d32,
                    &sv_d32,
                    &signs_out_u8,
                    k_exp,
                    n_exp,
                    &mut bscratch,
                    &mut orefs,
                    false,
                    HINTS[m_small % HINTS.len()],
                )
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "w13 small ref", e))?;
            }
            for (r, &ti) in idxs.iter().enumerate() {
                let row = &got[r * k_exp..(r + 1) * k_exp];
                for c in 0..k_exp {
                    if row[c].to_bits() != ref_batch[r][c].to_bits() {
                        small_exact_ok = false;
                        if worst_msg.is_empty() {
                            worst_msg = format!(
                                "small_ulp ri={ri} m={m_small} r={r} c={c} got=0x{:08x} exp=0x{:08x}",
                                row[c].to_bits(),
                                ref_batch[r][c].to_bits()
                            );
                        }
                    }
                }
                let err = rel_l2_f64(&to_f64(row), &oracle_rows[ti]);
                if err > max_rel_l2 {
                    max_rel_l2 = err;
                    if err > F32_TOL {
                        worst_msg = format!("small ri={ri} m={m_small} r={r} err={err:.3e}");
                    }
                }
            }
        }

        let large_ms: &[usize] = if seed == 0 {
            &[12, 16, 26, 31, 35, 45, 80]
        } else {
            &[12, 26, 35, 45]
        };
        for &m_large in large_ms {
            let mut idxs: Vec<usize> = Vec::with_capacity(m_large);
            idxs.push(0);
            idxs.push(1);
            idxs.push(2);
            for j in 3..m_large {
                let ti = ((j * 13 + (seed as usize) + ri * 5) % (m_pool - 3)) + 3;
                idxs.push(ti);
            }
            let mut dst_big = vec![-77.0f32; m_large * k_exp];
            let hint_main = HINTS[(m_large + ri) % HINTS.len()];
            exl3_unit128_expert_prefill_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &host_x_sf,
                &idxs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut pscratch_big,
                &mut dst_big,
                hint_main,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w13 large big", e))?;

            let mut dst_small = vec![42.0f32; m_large * k_exp];
            exl3_unit128_expert_prefill_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &host_x_sf,
                &idxs,
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut pscratch_small,
                &mut dst_small,
                HINTS[(m_large + ri + 1) % HINTS.len()],
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w13 large split", e))?;

            if seed == 0 && m_large == 45 {
                for &h in &HINTS {
                    let mut dst_h = vec![0.0f32; m_large * k_exp];
                    exl3_unit128_expert_prefill_into(
                        &g_slices,
                        &u_slices,
                        &d_slices,
                        &host_x_sf,
                        &idxs,
                        &su_g32,
                        &su_idx,
                        &su_u32,
                        &su_idx,
                        &svh_g32,
                        &svh_u32,
                        &suh_d32,
                        &sv_d32,
                        &signs_out_u8,
                        k_exp,
                        n_exp,
                        &mut bscratch,
                        &mut pscratch_big,
                        &mut dst_h,
                        h,
                    )
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "w13 hint eq", e))?;
                    for i in 0..dst_big.len() {
                        if dst_h[i].to_bits() != dst_big[i].to_bits() {
                            hint_bit_ok = false;
                        }
                    }
                }
            }

            for (r, &ti) in idxs.iter().enumerate() {
                for (tag, buf) in [("big", &dst_big[..]), ("split", &dst_small[..])] {
                    let row = &buf[r * k_exp..(r + 1) * k_exp];
                    if ti == 0 {
                        if !row.iter().all(|&v| v == 0.0) {
                            zero_row_ok = false;
                        }
                    } else if ti == 1 {
                        if !row.iter().all(|&v| v.is_finite() && v.abs() <= 1e-30) {
                            denorm_ok = false;
                        }
                    } else {
                        if !row.iter().all(|&v| v.is_finite()) {
                            denorm_ok = false;
                        }
                        let err = rel_l2_f64(&to_f64(row), &oracle_rows[ti]);
                        if err > max_rel_l2 {
                            max_rel_l2 = err;
                            if err > F32_TOL {
                                worst_msg = format!(
                                    "{tag} ri={ri} m={m_large} r={r} ti={ti} err={err:.3e}"
                                );
                            }
                        }
                    }
                }
            }
        }

        if ri == regime_indices[0] {
            let mut bad_dst = vec![0.0f32; k_exp - 1];
            if exl3_unit128_expert_prefill_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &host_x_sf,
                &[0],
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut pscratch_big,
                &mut bad_dst,
                Exlr8PrefetchHint::T0Burst,
            )
            .is_ok()
            {
                reject_ok = false;
            }
            let mut ok_dst = vec![0.0f32; k_exp];
            if exl3_unit128_expert_prefill_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &host_x_sf,
                &[m_pool],
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut pscratch_big,
                &mut ok_dst,
                Exlr8PrefetchHint::T0Burst,
            )
            .is_ok()
            {
                reject_ok = false;
            }
            let mut tiny_ps = Unit128PrefillScratch::new(128, EXL3_UNIT128_MAX_BATCH);
            if exl3_unit128_expert_prefill_into(
                &g_slices,
                &u_slices,
                &d_slices,
                &host_x_sf,
                &[0],
                &su_g32,
                &su_idx,
                &su_u32,
                &su_idx,
                &svh_g32,
                &svh_u32,
                &suh_d32,
                &sv_d32,
                &signs_out_u8,
                k_exp,
                n_exp,
                &mut bscratch,
                &mut tiny_ps,
                &mut ok_dst,
                Exlr8PrefetchHint::T0Burst,
            )
            .is_ok()
            {
                reject_ok = false;
            }
        }
    }

    let zero_growth = bcap0 > 0
        && pcap_big0 > 0
        && pcap_small0 > 0
        && bscratch.allocated_bytes() == bcap0
        && pscratch_big.allocated_bytes() == pcap_big0
        && pscratch_small.allocated_bytes() == pcap_small0
        && pscratch_big.max_panel() == EXL3_PREFILL_DEFAULT_PANEL
        && pscratch_small.max_panel() == EXL3_UNIT128_MAX_BATCH;

    let mut bench_ok = true;
    let mut bench_gbps = 0.0f64;
    if seed == 0 {
        bench_gbps = bench_unit128_prefill_gbps(1, 32, Exlr8PrefetchHint::T0Burst);
        bench_ok = bench_gbps.is_finite()
            && bench_gbps >= 0.0
            && (cfg!(miri) || bench_gbps > 0.0);
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        small_exact_ok
            && hint_bit_ok
            && zero_row_ok
            && denorm_ok
            && reject_ok
            && zero_growth
            && bench_ok
            && max_rel_l2 <= F32_TOL,
        "Wave 13 exl3_unit128_expert_prefill_into (1x scale+quantize subblk-major i16, 12-tok K4 / 24-tok K23 panel GEMM, non-E4M3 fallback, multi-panel split, 0.0 ULP M<=11, zero/denorm/heavy-tail, 0 scratch growth, bench_unit128_prefill_gbps) matches pure-f64 oracle",
        || {
            format!(
                "max_rel_l2={max_rel_l2:.3e} small_eq={small_exact_ok} hint_eq={hint_bit_ok} zero={zero_row_ok} denorm={denorm_ok} reject={reject_ok} growth={zero_growth} bench={bench_gbps:.2} worst={worst_msg}"
            )
        },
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
    checks += run_zero_alloc_into_and_unit128_diff(seed, &mut rng)?;
    checks += run_exlr8_v4_release_e2e_diff(seed, &mut rng)?;
    checks += run_wave5_zero_div_and_batch_unit128_diff(seed, &mut rng)?;
    checks += run_wave6_zero_gather_exact_ulp_diff(seed, &mut rng)?;
    checks += run_wave7_unit_range_and_rare_branch_diff(seed, &mut rng)?;
    checks += run_wave8_l1d_blocked_m1_and_batch_diff(seed, &mut rng)?;
    checks += run_wave9_1x_load_m32_and_bench_diff(seed, &mut rng)?;
    checks += run_wave10_valignd_f32_e4m3_and_all_cb_diff(seed, &mut rng)?;
    checks += run_wave11_m23_i16_and_hint_diff(seed, &mut rng)?;
    checks += run_wave12_prefetch_raw_z_and_m3_diff(seed, &mut rng)?;
    checks += run_wave13_expert_prefill_panel_diff(seed, &mut rng)?;
    Ok(checks)
}
