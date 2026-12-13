use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use ti_cpu::{
    dot_sk_q8_1_row_scalar, dot_sk_r4_q8_1_row_scalar, fp32_to_fp16_bits, fwht64_f32,
    quantize_act_row, quantize_dyn_act_row, quantize_q8_1_g64, quantize_q8_1_g64_scalar,
    repack_sk_matrix_r4_to_row_inplace, repack_sk_matrix_row_to_r4_inplace, residual_blocks_q8_1,
    rows_gemm_dispatch, rows_gemm_dispatch_layout, ActRow, ActSb, BlockQ8_1G64, DynActRow,
    ExpertArenaLayout, PinnedWorkerPool, SkCode, SpinBarrier, WorkerPoolConfig, HY4_D, HY4_NB,
};
use ti_dsv41::cpu_iq::repack_r4::AlignedR4Buf;
use ti_dsv41::cpu_iq::{
    matmul_r4_m1, matmul_r4_m1_ext, matmul_r4_packed, matmul_r4_packed_ext, matmul_r4_scalar,
    matmul_r4_scalar_ext,
};
use ti_dsv41::quants::{
    dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar,
    dot_iq3_s_q8_k_scalar, dot_iq3_xxs_q8_k_scalar, dot_mxfp4_q8_k_scalar,
    quantize_row_q8_k as dsv41_quantize_row_q8_k, BlockQ8K as Dsv41BlockQ8K, QK_K as DSV41_QK_K,
};
use ti_format::gguf::GgmlType;
use ti_format::safetensors::{
    classify_shard_dax_paths, parse_safetensors_header_bytes, parse_safetensors_index_json,
    write_safetensors_bytes, write_safetensors_index_json, SafetensorsDtype, SafetensorsWriteEntry,
};
use ti_format::zstd_dec::{decompress_zstd, decompress_zstd_with_lib};
use ti_glm53::exl3_cpu::{
    exl3_fused_gate_up_silu_swizzled, exl3_trellis_matvec_raw, exl3_trellis_matvec_raw_scalar,
    exl3_trellis_matvec_swizzled, fp8_e4m3_block128_matvec, fwht128_inplace, int8_g64_matvec,
};
use ti_glm53::exl3_loader::{build_tiberius_hxh_manifest, Exlr8Manifest, TiberiusHxhConfig};
use ti_glm53::exl3_math::{
    swizzle_trellis_tiles_8band, unswizzle_trellis_tiles_8band, TrellisCodebook,
};
use ti_glm53::repack_r4::R4Matrix;
use ti_qwen4::cpu_iq::{
    matmul_q8_1_r4_m1_slice, matmul_q8_1_r4_packed_ptr, matmul_q8_1_raw_m1_slice,
    matmul_q8_1_raw_packed_ptr, matmul_q8k_r4_m1_slice, matmul_q8k_r4_packed_ptr,
    matmul_q8k_raw_m1_slice, matmul_q8k_raw_packed_ptr,
};
use ti_qwen4::quants::{
    f32_to_f16, quantize_row_q8_1 as qwen4_quantize_row_q8_1,
    quantize_row_q8_k as qwen4_quantize_row_q8_k, BlockQ8K as Qwen4BlockQ8K,
    BlockQ8_1 as Qwen4BlockQ8_1, QK8_1 as QWEN4_QK8_1, QK_K as QWEN4_QK_K,
};
use ti_qwen4::repack_r4::{r4_matrix_bytes, repack_matrix_to_r4, unrepack_matrix_from_r4};

use crate::harness::{check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng};

pub const SUITE: &str = "miri_unsafe";

const ALL_SK_CODES: [SkCode; 8] = [
    SkCode::S1_25,
    SkCode::S1_5,
    SkCode::S2K,
    SkCode::S3K,
    SkCode::S4K,
    SkCode::S5K,
    SkCode::S6K,
    SkCode::S8K,
];

#[cfg(not(miri))]
const TEST_ZSTD_FRAME: &[u8] = &[
    0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x91, 0x00, 0x00, 0x7b, 0x22, 0x68, 0x65, 0x6c, 0x6c,
    0x6f, 0x22, 0x3a, 0x22, 0x73, 0x74, 0x72, 0x61, 0x74, 0x61, 0x22, 0x7d, 0x9e, 0x99, 0xa6,
    0x87,
];

#[inline]
fn fold_digest(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

#[inline]
fn fold_f32_slice(acc: &mut u64, xs: &[f32]) {
    for &x in xs {
        fold_digest(acc, x.to_bits() as u64);
    }
}

fn rand_f16_scale(rng: &mut SimRng) -> u16 {
    let mag = 0.05f32 + rng.next_f32() * 0.55f32;
    let s = if rng.chance(1, 2) { mag } else { -mag };
    f32_to_f16(s)
}

fn make_sk_matrix(rng: &mut SimRng, code: SkCode, nrows: usize, n_sb: usize) -> Vec<u8> {
    let sb_b = code.superblock_bytes();
    let mut buf = vec![0u8; nrows * n_sb * sb_b];
    for r in 0..nrows {
        for s in 0..n_sb {
            let off = (r * n_sb + s) * sb_b;
            let blk = &mut buf[off..off + sb_b];
            let scale = 0.05f32 + rng.next_f32() * 0.45f32;
            let signed = if rng.chance(1, 2) { scale } else { -scale };
            let d16 = fp32_to_fp16_bits(signed);
            blk[0..2].copy_from_slice(&d16.to_le_bytes());
            for u in &mut blk[2..6] {
                *u = 16u8.wrapping_add((rng.next_u32() % 220) as u8);
            }
            let pl = &mut blk[6..];
            if code == SkCode::S1_5 {
                for b in &mut pl[..51] {
                    *b = (rng.next_u32() % 243) as u8;
                }
                pl[51] = (rng.next_u32() % 3) as u8;
            } else {
                rng.fill_bytes(pl);
            }
        }
    }
    buf
}

fn make_qwen_quant_matrix(rng: &mut SimRng, ty: GgmlType, nrows: usize, k_cols: usize) -> Vec<u8> {
    let rb = ty.nbytes(k_cols).expect("valid quant row bytes");
    let mut buf = vec![0u8; nrows * rb];
    rng.fill_bytes(&mut buf);
    for r in 0..nrows {
        let row = &mut buf[r * rb..(r + 1) * rb];
        match ty {
            GgmlType::Q2_0 | GgmlType::IQ4_NL => {
                for blk in row.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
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
            GgmlType::MXFP4 => {
                for blk in row.chunks_exact_mut(136) {
                    for sb in 0..8 {
                        blk[sb * 17] = 123u8.wrapping_add((rng.next_u32() % 8) as u8);
                    }
                }
            }
            GgmlType::Q8_0 => {
                for blk in row.chunks_exact_mut(34) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            other => panic!("unexpected miri quant type {other:?}"),
        }
    }
    buf
}

#[cfg(not(miri))]
fn encode_zstd_block_header(last: bool, block_type: u8, block_size: usize) -> [u8; 3] {
    let hdr = (last as u32) | (((block_type & 3) as u32) << 1) | ((block_size as u32) << 3);
    [hdr as u8, (hdr >> 8) as u8, (hdr >> 16) as u8]
}

#[cfg(not(miri))]
fn build_zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(9 + payload.len());
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    frame.extend_from_slice(&encode_zstd_block_header(true, 0, payload.len()));
    frame.extend_from_slice(payload);
    frame
}

#[cfg(not(miri))]
fn build_zstd_rle_frame(byte: u8, repeat: usize) -> Vec<u8> {
    let mut frame = Vec::with_capacity(10);
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    frame.extend_from_slice(&encode_zstd_block_header(true, 1, repeat));
    frame.push(byte);
    frame
}

#[cfg(not(miri))]
fn build_zstd_compressed_literals_frame(raw_lits: &[u8], rle_byte: u8, rle_len: usize) -> Vec<u8> {
    assert!(raw_lits.len() <= 31);
    assert!(rle_len <= 31);
    let mut frame = Vec::with_capacity(32 + raw_lits.len());
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    let b0_size = 1 + raw_lits.len() + 1;
    frame.extend_from_slice(&encode_zstd_block_header(false, 2, b0_size));
    frame.push((raw_lits.len() as u8) << 3);
    frame.extend_from_slice(raw_lits);
    frame.push(0x00);
    let b1_size = 3;
    frame.extend_from_slice(&encode_zstd_block_header(true, 2, b1_size));
    frame.push(((rle_len as u8) << 3) | 0x01);
    frame.push(rle_byte);
    frame.push(0x00);
    frame
}

#[cfg(not(miri))]
fn build_zstd_multiblock_frame(p0: &[u8], rle_byte: u8, rle_len: usize, p2: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(16 + p0.len() + p2.len());
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    frame.extend_from_slice(&encode_zstd_block_header(false, 0, p0.len()));
    frame.extend_from_slice(p0);
    frame.extend_from_slice(&encode_zstd_block_header(false, 1, rle_len));
    frame.push(rle_byte);
    frame.extend_from_slice(&encode_zstd_block_header(true, 0, p2.len()));
    frame.extend_from_slice(p2);
    frame
}

pub fn run_miri_ti_cpu_q8_and_gemm(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_ti_cpu_q8_and_gemm";
    let mut rng = SimRng::new(seed ^ 0x51A1_0001);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_1001u64;

    let mut fwht_in = [0.0f32; 128];
    for v in &mut fwht_in {
        *v = rng.signed_f32(2.0);
    }
    let mut fwht_mid = [0.0f32; 128];
    let mut fwht_back = [0.0f32; 128];
    fwht64_f32(&fwht_in, &mut fwht_mid);
    fwht64_f32(&fwht_mid, &mut fwht_back);
    for i in 0..fwht_in.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "fwht64_f32 involution roundtrip",
            fwht_back[i] as f64,
            fwht_in[i] as f64,
            1e-5,
            1e-5,
        )?;
    }
    fold_f32_slice(&mut digest, &fwht_back);
    checks += 1;

    for &ncols in &[256usize, 512usize] {
        let nb = ncols / 64;
        let x: Vec<f32> = (0..ncols).map(|_| rng.signed_f32(1.5)).collect();
        let mut q1 = vec![BlockQ8_1G64::default(); nb];
        let mut q1_sc = vec![BlockQ8_1G64::default(); nb];
        quantize_q8_1_g64(&x, &mut q1);
        quantize_q8_1_g64_scalar(&x, &mut q1_sc);
        let mut q2 = vec![BlockQ8_1G64::default(); nb];
        residual_blocks_q8_1(&x, &q1, &mut q2);
        for b in 0..nb {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (ncols + b) as u64,
                "quantize_q8_1_g64 matches scalar d",
                q1[b].d as f64,
                q1_sc[b].d as f64,
                1e-6,
                1e-6,
            )?;
            fold_digest(&mut digest, q1[b].d.to_bits() as u64);
            fold_digest(&mut digest, q2[b].d.to_bits() as u64);
        }

        for &hi in &[false, true] {
            let mut dyn_row = DynActRow::new(ncols);
            quantize_dyn_act_row(&x, hi, &mut dyn_row);
            let mut aos = vec![ActSb::default(); dyn_row.n_sb];
            dyn_row.pack_aos(hi, &mut aos);
            for s in 0..dyn_row.n_sb {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((ncols << 4) | s) as u64,
                    aos[s].xj == dyn_row.xj[s].0
                        && aos[s].xd == dyn_row.xd[s].0
                        && aos[s].xs4 == dyn_row.xs4[s].0,
                    "DynActRow::pack_aos matches quantize_dyn_act_row lanes",
                    || format!("ncols={ncols} hi={hi} s={s}"),
                )?;
                fold_f32_slice(&mut digest, &aos[s].xd);
                fold_f32_slice(&mut digest, &aos[s].xs4);
                if hi {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((ncols << 4) | s | 0x8000) as u64,
                        aos[s].xjb == dyn_row.xjb[s].0 && aos[s].xdb == dyn_row.xdb[s].0,
                        "DynActRow::pack_aos hi residual lanes match",
                        || format!("ncols={ncols} s={s}"),
                    )?;
                    fold_f32_slice(&mut digest, &aos[s].xdb);
                }
            }
            checks += 1;
        }
    }

    let x0: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(1.2)).collect();
    let x1: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(1.2)).collect();
    let mut q1_0 = [BlockQ8_1G64::default(); HY4_NB];
    let mut q2_0 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64(&x0, &mut q1_0);
    residual_blocks_q8_1(&x0, &q1_0, &mut q2_0);

    let nrows = 8usize;
    let n_sb = 6usize;
    for &hi in &[false, true] {
        let mut act0 = ActRow::default();
        let mut act1 = ActRow::default();
        quantize_act_row(&x0, hi, &mut act0);
        quantize_act_row(&x1, hi, &mut act1);
        let xs_ptrs = [&act0 as *const ActRow, &act1 as *const ActRow];
        let mut out_row = vec![0.0f32; xs_ptrs.len() * nrows];
        let mut out_r4 = vec![0.0f32; xs_ptrs.len() * nrows];

        for (ci, &code) in ALL_SK_CODES.iter().enumerate() {
            let row_w = make_sk_matrix(&mut rng, code, nrows, n_sb);
            let mut r4_w = row_w.clone();
            repack_sk_matrix_row_to_r4_inplace(code, nrows, n_sb, &mut r4_w);
            let mut roundtrip = r4_w.clone();
            repack_sk_matrix_r4_to_row_inplace(code, nrows, n_sb, &mut roundtrip);
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((hi as u64) << 8) | (ci as u64),
                roundtrip == row_w,
                "SkCode R4 inplace repack/unrepack roundtrip bit-exact",
                || format!("code={code:?} hi={hi}"),
            )?;

            rows_gemm_dispatch(code, &row_w, nrows, &xs_ptrs, &mut out_row, hi, 2);
            rows_gemm_dispatch_layout(
                code,
                ExpertArenaLayout::InterleavedR4,
                &r4_w,
                nrows,
                &xs_ptrs,
                &mut out_r4,
                hi,
                2,
            );
            let row_b = n_sb * code.superblock_bytes();
            for r in 0..nrows {
                let ref_row = dot_sk_q8_1_row_scalar(
                    &row_w[r * row_b..(r + 1) * row_b],
                    code,
                    &q1_0,
                    if hi { Some(&q2_0) } else { None },
                );
                let ref_r4 = dot_sk_r4_q8_1_row_scalar(
                    &r4_w,
                    code,
                    n_sb,
                    r,
                    &q1_0,
                    if hi { Some(&q2_0) } else { None },
                );
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ci << 8) | r) as u64,
                    &format!("{code:?} hi={hi} rows_gemm_dispatch vs scalar"),
                    out_row[r] as f64,
                    ref_row as f64,
                    1e-4,
                    1e-4,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ci << 8) | r | 0x40) as u64,
                    &format!("{code:?} hi={hi} rows_gemm_dispatch_layout(R4) vs scalar"),
                    out_r4[r] as f64,
                    ref_r4 as f64,
                    1e-4,
                    1e-4,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ci << 8) | r | 0x80) as u64,
                    &format!("{code:?} hi={hi} row vs r4 parity token 1"),
                    out_row[nrows + r] as f64,
                    out_r4[nrows + r] as f64,
                    1e-4,
                    1e-4,
                )?;
            }
            fold_f32_slice(&mut digest, &out_r4);
            checks += 1;
        }
    }

    Ok((checks, digest))
}

pub fn run_miri_r4_repack_and_matmul(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_r4_repack_and_matmul";
    let mut rng = SimRng::new(seed ^ 0x51A1_0002);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_2002u64;

    let qwen_q8k_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
    ];
    let n_rows = 4usize;
    let k_256 = QWEN4_QK_K;
    let nb_qwen = k_256 / QWEN4_QK_K;
    let m = 2usize;
    let mut y_q8k = vec![Qwen4BlockQ8K::default(); m * nb_qwen];
    for t in 0..m {
        let x: Vec<f32> = (0..k_256).map(|_| rng.signed_f32(1.0)).collect();
        qwen4_quantize_row_q8_k(&x, &mut y_q8k[t * nb_qwen..(t + 1) * nb_qwen]);
    }
    for (ti, &ty) in qwen_q8k_types.iter().enumerate() {
        let raw = make_qwen_quant_matrix(&mut rng, ty, n_rows, k_256);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_256).expect("valid qwen4 r4 bytes");
        let mut r4_storage = vec![0u8; r4_bytes + 2];
        let align_off = (r4_storage.as_ptr() as usize) & 1;
        let r4 = &mut r4_storage[align_off..align_off + r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_256, r4);
        let mut unrepacked = vec![0u8; raw.len()];
        unrepack_matrix_from_r4(ty, r4, n_rows, k_256, &mut unrepacked);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            unrepacked == raw,
            "ti-qwen4 R4 repack/unrepack roundtrip bit-exact",
            || format!("ty={ty:?}"),
        )?;

        let mut out_r4 = vec![0.0f32; m * n_rows];
        let mut out_raw = vec![0.0f32; m * n_rows];
        let mut out_m1_r4 = vec![0.0f32; n_rows];
        let mut out_m1_raw = vec![0.0f32; n_rows];
        matmul_q8k_r4_packed_ptr(
            ty,
            r4.as_ptr(),
            k_256,
            0,
            n_rows,
            y_q8k.as_ptr(),
            m,
            out_r4.as_mut_ptr(),
            n_rows,
        );
        matmul_q8k_raw_packed_ptr(
            ty,
            &raw,
            k_256,
            0,
            n_rows,
            y_q8k.as_ptr(),
            m,
            out_raw.as_mut_ptr(),
            n_rows,
        );
        matmul_q8k_r4_m1_slice(
            ty,
            r4.as_ptr(),
            k_256,
            0,
            n_rows,
            &y_q8k[..nb_qwen],
            &mut out_m1_r4,
        );
        matmul_q8k_raw_m1_slice(
            ty,
            &raw,
            k_256,
            0,
            n_rows,
            &y_q8k[..nb_qwen],
            &mut out_m1_raw,
        );
        for i in 0..(m * n_rows) {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((ti << 8) | i) as u64,
                &format!("ti-qwen4 {ty:?} r4 vs raw packed_ptr"),
                out_r4[i] as f64,
                out_raw[i] as f64,
                1e-4,
                1e-4,
            )?;
        }
        for r in 0..n_rows {
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((ti << 8) | r | 0x80) as u64,
                out_m1_r4[r].to_bits() == out_r4[r].to_bits()
                    && out_m1_raw[r].to_bits() == out_raw[r].to_bits(),
                "ti-qwen4 Q8K M=1 slice matches packed_ptr bit-exact",
                || format!("ty={ty:?} r={r}"),
            )?;
        }
        fold_f32_slice(&mut digest, &out_r4);
        checks += 1;
    }

    let k_128 = 128usize;
    let nb_q8_1 = k_128 / QWEN4_QK8_1;
    let mut y_q8_1 = vec![Qwen4BlockQ8_1::default(); m * nb_q8_1];
    for t in 0..m {
        let x: Vec<f32> = (0..k_128).map(|_| rng.signed_f32(1.0)).collect();
        qwen4_quantize_row_q8_1(&x, &mut y_q8_1[t * nb_q8_1..(t + 1) * nb_q8_1]);
    }
    for (ti, &ty) in [GgmlType::IQ4_NL, GgmlType::Q2_0].iter().enumerate() {
        let raw = make_qwen_quant_matrix(&mut rng, ty, n_rows, k_128);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_128).expect("valid q8_1 r4 bytes");
        let mut r4_storage = vec![0u8; r4_bytes + 2];
        let align_off = (r4_storage.as_ptr() as usize) & 1;
        let r4 = &mut r4_storage[align_off..align_off + r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_128, r4);
        let mut unrepacked = vec![0u8; raw.len()];
        unrepack_matrix_from_r4(ty, r4, n_rows, k_128, &mut unrepacked);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (0x1000 + ti) as u64,
            unrepacked == raw,
            "ti-qwen4 Q8_1 R4 repack/unrepack roundtrip bit-exact",
            || format!("ty={ty:?}"),
        )?;

        let mut out_r4 = vec![0.0f32; m * n_rows];
        let mut out_raw = vec![0.0f32; m * n_rows];
        let mut out_m1_r4 = vec![0.0f32; n_rows];
        let mut out_m1_raw = vec![0.0f32; n_rows];
        matmul_q8_1_r4_packed_ptr(
            ty,
            r4.as_ptr(),
            k_128,
            0,
            n_rows,
            y_q8_1.as_ptr(),
            m,
            out_r4.as_mut_ptr(),
            n_rows,
        );
        matmul_q8_1_raw_packed_ptr(
            ty,
            &raw,
            k_128,
            0,
            n_rows,
            y_q8_1.as_ptr(),
            m,
            out_raw.as_mut_ptr(),
            n_rows,
        );
        matmul_q8_1_r4_m1_slice(
            ty,
            r4.as_ptr(),
            k_128,
            0,
            n_rows,
            &y_q8_1[..nb_q8_1],
            &mut out_m1_r4,
        );
        matmul_q8_1_raw_m1_slice(
            ty,
            &raw,
            k_128,
            0,
            n_rows,
            &y_q8_1[..nb_q8_1],
            &mut out_m1_raw,
        );
        for i in 0..(m * n_rows) {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (0x1100 + (ti << 8) + i) as u64,
                &format!("ti-qwen4 {ty:?} Q8_1 r4 vs raw"),
                out_r4[i] as f64,
                out_raw[i] as f64,
                1e-4,
                1e-4,
            )?;
        }
        for r in 0..n_rows {
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x1200 + (ti << 8) + r) as u64,
                out_m1_r4[r].to_bits() == out_r4[r].to_bits()
                    && out_m1_raw[r].to_bits() == out_raw[r].to_bits(),
                "ti-qwen4 Q8_1 M=1 slice matches packed_ptr bit-exact",
                || format!("ty={ty:?} r={r}"),
            )?;
        }
        fold_f32_slice(&mut digest, &out_r4);
        checks += 1;
    }

    let dsv_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::MXFP4,
    ];
    let nb_dsv = 1usize;
    let mut dsv_y_vecs = Vec::with_capacity(m);
    for _ in 0..m {
        let x: Vec<f32> = (0..DSV41_QK_K).map(|_| rng.signed_f32(1.0)).collect();
        let mut q = vec![Dsv41BlockQ8K::default(); nb_dsv];
        dsv41_quantize_row_q8_k(&x, &mut q);
        dsv_y_vecs.push(q);
    }
    let mut dsv_packed = vec![Dsv41BlockQ8K::default(); nb_dsv * m];
    for i in 0..nb_dsv {
        for t in 0..m {
            dsv_packed[i * m + t] = dsv_y_vecs[t][i];
        }
    }
    for &nrows in &[4usize, 5usize] {
        for (ti, &ty) in dsv_types.iter().enumerate() {
            let raw = make_qwen_quant_matrix(&mut rng, ty, nrows, DSV41_QK_K);
            let rb = ty.nbytes(DSV41_QK_K).expect("valid dsv41 row bytes");
            let r4 = AlignedR4Buf::from_raw(ty, &raw, nrows, nb_dsv);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x2000 + (nrows << 8) + ti) as u64,
                !r4.is_empty() && (r4.as_ptr() as usize) % 64 == 0,
                "ti-dsv41 AlignedR4Buf 64-byte aligned",
                || format!("ty={ty:?} nrows={nrows} len={}", r4.len()),
            )?;

            let mut out_m1 = vec![0.0f32; nrows];
            let mut out_packed = vec![0.0f32; m * nrows];
            let mut out_scalar = vec![0.0f32; m * nrows];
            matmul_r4_m1(ty, &r4, nb_dsv, 0, nrows, &dsv_y_vecs[0], &mut out_m1);
            matmul_r4_packed(ty, &r4, nb_dsv, 0, nrows, &dsv_packed, m, &mut out_packed, nrows);
            matmul_r4_scalar(ty, &r4, nb_dsv, 0, nrows, &dsv_packed, m, &mut out_scalar, nrows);
            for t in 0..m {
                for r in 0..nrows {
                    let idx = t * nrows + r;
                    let row = &raw[r * rb..(r + 1) * rb];
                    let ref_dot = match ty {
                        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::IQ3_S => dot_iq3_s_q8_k_scalar(row, &dsv_y_vecs[t]),
                        GgmlType::MXFP4 => dot_mxfp4_q8_k_scalar(row, &dsv_y_vecs[t]),
                        _ => unreachable!(),
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (0x2100 + (ti << 8) + idx) as u64,
                        out_packed[idx].to_bits() == out_scalar[idx].to_bits(),
                        "ti-dsv41 matmul_r4_packed matches matmul_r4_scalar bit-exact",
                        || format!("ty={ty:?} nrows={nrows} t={t} r={r}"),
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        (0x2200 + (ti << 8) + idx) as u64,
                        &format!("ti-dsv41 {ty:?} nrows={nrows} R4 vs raw scalar"),
                        out_packed[idx] as f64,
                        ref_dot as f64,
                        1e-4,
                        1e-4,
                    )?;
                }
            }
            for r in 0..nrows {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (0x2300 + (ti << 8) + r) as u64,
                    out_m1[r].to_bits() == out_packed[r].to_bits(),
                    "ti-dsv41 matmul_r4_m1 matches packed t=0 bit-exact",
                    || format!("ty={ty:?} nrows={nrows} r={r}"),
                )?;
            }

            if ty == GgmlType::IQ1_M {
                let r4_nl = AlignedR4Buf::from_raw_ext(GgmlType::IQ1_M, &raw, nrows, nb_dsv, true);
                let mut out_nl_m1 = vec![0.0f32; nrows];
                let mut out_nl_p = vec![0.0f32; m * nrows];
                let mut out_nl_s = vec![0.0f32; m * nrows];
                matmul_r4_m1_ext(
                    GgmlType::IQ1_M,
                    &r4_nl,
                    nb_dsv,
                    0,
                    nrows,
                    &dsv_y_vecs[0],
                    &mut out_nl_m1,
                    true,
                );
                matmul_r4_packed_ext(
                    GgmlType::IQ1_M,
                    &r4_nl,
                    nb_dsv,
                    0,
                    nrows,
                    &dsv_packed,
                    m,
                    &mut out_nl_p,
                    nrows,
                    true,
                );
                matmul_r4_scalar_ext(
                    GgmlType::IQ1_M,
                    &r4_nl,
                    nb_dsv,
                    0,
                    nrows,
                    &dsv_packed,
                    m,
                    &mut out_nl_s,
                    nrows,
                    true,
                );
                for idx in 0..(m * nrows) {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (0x2400 + idx) as u64,
                        out_nl_p[idx].to_bits() == out_nl_s[idx].to_bits()
                            && out_nl_p[idx].to_bits() == out_packed[idx].to_bits(),
                        "ti-dsv41 IQ1_M NOLUT R4 bit-exact vs compact R4",
                        || format!("nrows={nrows} idx={idx}"),
                    )?;
                }
                for r in 0..nrows {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (0x2480 + r) as u64,
                        out_nl_m1[r].to_bits() == out_nl_p[r].to_bits(),
                        "ti-dsv41 IQ1_M NOLUT M=1 bit-exact",
                        || format!("nrows={nrows} r={r}"),
                    )?;
                }
            }
            fold_f32_slice(&mut digest, &out_packed);
            checks += 1;
        }
    }

    let glm_rows = 5usize;
    let glm_cols = 64usize;
    let glm_raw = make_qwen_quant_matrix(&mut rng, GgmlType::Q8_0, glm_rows, glm_cols);
    let glm_r4 = R4Matrix::from_row_major(GgmlType::Q8_0, &glm_raw, glm_rows, glm_cols)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3000, "R4Matrix::from_row_major", e))?;
    let glm_unrepacked = glm_r4.unrepack_to_row_major();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0x3001,
        glm_unrepacked == glm_raw,
        "ti-glm53 R4Matrix roundtrip bit-exact",
        || "glm53 Q8_0 roundtrip mismatch".to_string(),
    )?;
    let glm_x: Vec<f32> = (0..glm_cols).map(|_| rng.signed_f32(1.0)).collect();
    let mut glm_out = vec![0.0f32; glm_rows];
    glm_r4.matvec(&glm_x, &mut glm_out);
    fold_f32_slice(&mut digest, &glm_out);
    checks += 1;

    let exl3_bits: &[u8] = if cfg!(miri) { &[3] } else { &[2, 3, 4, 6, 8] };
    let exl3_cbs = [
        TrellisCodebook::Mul1E4m3,
        TrellisCodebook::Mul1F16,
        TrellisCodebook::Mcg,
        TrellisCodebook::ThreeInst,
    ];
    for (bi, &bits) in exl3_bits.iter().enumerate() {
        let (k, n) = (32usize, 48usize);
        let cb = exl3_cbs[bi % exl3_cbs.len()];
        let mut raw = vec![0u8; (k / 16) * (n / 16) * 32 * bits as usize];
        rng.fill_bytes(&mut raw);
        let sw = swizzle_trellis_tiles_8band(&raw, k, n, bits)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3100, "swizzle_trellis_tiles_8band", e))?;
        let unsw = unswizzle_trellis_tiles_8band(&sw, k, n, bits)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3101, "unswizzle_trellis_tiles_8band", e))?;
        let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(1.0)).collect();
        let mut z_raw = vec![0.0f32; n];
        let mut z_scalar = vec![0.0f32; n];
        let mut z_sw = vec![0.0f32; n];
        exl3_trellis_matvec_raw(&raw, k, n, bits, cb, &x, &mut z_raw)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3102, "exl3_trellis_matvec_raw", e))?;
        exl3_trellis_matvec_raw_scalar(&raw, k, n, bits, cb, &x, &mut z_scalar)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3103, "exl3_trellis_matvec_raw_scalar", e))?;
        exl3_trellis_matvec_swizzled(&sw, k, n, bits, cb, &x, &mut z_sw)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3104, "exl3_trellis_matvec_swizzled", e))?;
        let close = z_scalar
            .iter()
            .zip(z_raw.iter().zip(z_sw.iter()))
            .all(|(&s, (&r, &w))| {
                let tol = 1e-4 * (1.0 + s.abs());
                s.is_finite() && (s - r).abs() <= tol && (s - w).abs() <= tol
            });
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x3105 + bi as u64,
            unsw == raw && close && exl3_trellis_matvec_raw(&raw[1..], k, n, bits, cb, &x, &mut z_raw).is_err(),
            "ti-glm53 EXL3 trellis raw/scalar/swizzled (partial band) agree and reject truncated input",
            || format!("bits={bits} cb={cb:?}"),
        )?;
        fold_f32_slice(&mut digest, &z_scalar);
        checks += 1;
    }

    let (fk, fn_) = (128usize, 128usize);
    let fbits = if cfg!(miri) { 2u8 } else { 4u8 };
    let mut g_raw = vec![0u8; (fk / 16) * (fn_ / 16) * 32 * fbits as usize];
    let mut u_raw = vec![0u8; g_raw.len()];
    rng.fill_bytes(&mut g_raw);
    rng.fill_bytes(&mut u_raw);
    let g_sw = swizzle_trellis_tiles_8band(&g_raw, fk, fn_, fbits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3200, "swizzle gate", e))?;
    let u_sw = swizzle_trellis_tiles_8band(&u_raw, fk, fn_, fbits)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3201, "swizzle up", e))?;
    let suh: Vec<f32> = (0..fk).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
    let svh_g: Vec<f32> = (0..fn_).map(|i| if i % 5 == 0 { -1.0 } else { 1.0 }).collect();
    let svh_u: Vec<f32> = (0..fn_).map(|i| if i % 7 == 0 { -1.0 } else { 1.0 }).collect();
    let fx: Vec<f32> = (0..fk).map(|_| rng.signed_f32(1.0)).collect();
    let mut fused = vec![0.0f32; fn_];
    exl3_fused_gate_up_silu_swizzled(
        &g_sw,
        &u_sw,
        &suh,
        &svh_g,
        &svh_u,
        fk,
        fn_,
        fbits,
        fbits,
        TrellisCodebook::Mul1E4m3,
        &fx,
        &mut fused,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3202, "exl3_fused_gate_up_silu_swizzled", e))?;
    let mut fw = fx.clone();
    fwht128_inplace(&mut fw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3203, "fwht128_inplace", e))?;
    fwht128_inplace(&mut fw)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3204, "fwht128_inplace twice", e))?;
    let involution = fw.iter().zip(fx.iter()).all(|(&a, &b)| (a - b).abs() <= 1e-5);

    let (qr, qc) = (4usize, 128usize);
    let mut qbytes = vec![0u8; qr * qc];
    rng.fill_bytes(&mut qbytes);
    let q_i8: Vec<i8> = qbytes.iter().map(|&b| b as i8).collect();
    let q_scales: Vec<u16> = vec![0x2000u16; qr * (qc / 64)];
    let mut q_out = vec![0.0f32; qr];
    int8_g64_matvec(&q_i8, &q_scales, qr, qc, &fx, &mut q_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3205, "int8_g64_matvec", e))?;
    let fp8_w: Vec<u8> = qbytes.iter().map(|&b| if (b & 0x7F) == 0x7F { b & 0xF0 } else { b }).collect();
    let fp8_s = vec![0.05f32; 1];
    let mut f_out = vec![0.0f32; qr];
    fp8_e4m3_block128_matvec(&fp8_w, &fp8_s, qr, qc, &fx, &mut f_out)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x3206, "fp8_e4m3_block128_matvec", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0x3207,
        involution
            && fused.iter().all(|v| v.is_finite())
            && q_out.iter().all(|v| v.is_finite())
            && f_out.iter().all(|v| v.is_finite()),
        "ti-glm53 EXL3 fused gate+up+SiLU, FWHT-128 involution, Int8G64 and FP8 scalar paths are UB-free and finite",
        || format!("involution={involution}"),
    )?;
    fold_f32_slice(&mut digest, &fused);
    fold_f32_slice(&mut digest, &q_out);
    fold_f32_slice(&mut digest, &f_out);
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_worker_pool_and_zstd(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_worker_pool_and_zstd";
    let mut rng = SimRng::new(seed ^ 0x51A1_0003);
    let mut checks = 0u64;
    let mut digest = 0xCAFE_3003u64;

    let bar = SpinBarrier::new(1);
    let mut sense = 0usize;
    bar.wait(&mut sense);
    bar.reset(1);
    bar.wait(&mut sense);
    checks += 1;

    struct AtomicCtx {
        slots: Vec<AtomicUsize>,
    }
    fn write_slot(ctx: &AtomicCtx, idx: usize) {
        ctx.slots[idx].store(idx.wrapping_mul(7).wrapping_add(3), Ordering::Release);
    }
    fn team_step(ctx: &AtomicCtx, tid: usize, team: usize, bar: &SpinBarrier) {
        let mut s = 0usize;
        for round in 0..3usize {
            for idx in (tid..ctx.slots.len()).step_by(team) {
                ctx.slots[idx].fetch_add(round + 1, Ordering::AcqRel);
            }
            bar.wait(&mut s);
        }
    }

    let pool1 = PinnedWorkerPool::with_config(WorkerPoolConfig {
        n_threads: 1,
        spin_us: 0,
        pin_main_core0: false,
        idle_poll: None,
    });
    let n_items = 24usize;
    let ctx1 = AtomicCtx {
        slots: (0..n_items).map(|_| AtomicUsize::new(0)).collect(),
    };
    pool1.parallel_for(n_items, &ctx1, write_slot);
    pool1.run_team(&ctx1, team_step);
    pool1.stop_idle();
    pool1.wait_bg();
    for i in 0..n_items {
        let got = ctx1.slots[i].load(Ordering::Acquire);
        let exp = i.wrapping_mul(7).wrapping_add(3) + 6;
        check_invariant(
            SUITE,
            scenario,
            seed,
            i as u64,
            got == exp,
            "PinnedWorkerPool(1) parallel_for + run_team exact",
            || format!("i={i} got={got} exp={exp}"),
        )?;
        fold_digest(&mut digest, got as u64);
    }
    checks += 1;

    #[cfg(not(miri))]
    {
        let pool2 = PinnedWorkerPool::with_config(WorkerPoolConfig {
            n_threads: 2,
            spin_us: 50,
            pin_main_core0: false,
            idle_poll: None,
        });
        let ctx2 = AtomicCtx {
            slots: (0..n_items).map(|_| AtomicUsize::new(0)).collect(),
        };
        pool2.parallel_for(n_items, &ctx2, write_slot);
        pool2.run_team(&ctx2, team_step);
        for i in 0..n_items {
            let got = ctx2.slots[i].load(Ordering::Acquire);
            let exp = i.wrapping_mul(7).wrapping_add(3) + 6;
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x100 + i) as u64,
                got == exp,
                "PinnedWorkerPool(2) parallel_for + run_team exact",
                || format!("i={i} got={got} exp={exp}"),
            )?;
            fold_digest(&mut digest, got as u64);
        }

        let glm_rows = 16usize;
        let glm_cols = 64usize;
        let glm_vals: Vec<f32> = (0..glm_rows * glm_cols)
            .map(|_| rng.signed_f32(1.0))
            .collect();
        let glm_x: Vec<f32> = (0..glm_cols).map(|_| rng.signed_f32(1.0)).collect();
        let glm_mat = R4Matrix::from_f32_slice(&glm_vals, glm_rows, glm_cols)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x180, "R4Matrix::from_f32_slice", e))?;
        let mut out_seq = vec![0.0f32; glm_rows];
        let mut out_par = vec![0.0f32; glm_rows];
        glm_mat.matvec(&glm_x, &mut out_seq);
        glm_mat.matvec_parallel(&glm_x, &mut out_par, Some(&pool2));
        for r in 0..glm_rows {
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x190 + r) as u64,
                out_seq[r].to_bits() == out_par[r].to_bits(),
                "R4Matrix::matvec_parallel matches serial matvec bit-exact",
                || format!("r={r} seq={} par={}", out_seq[r], out_par[r]),
            )?;
        }
        fold_f32_slice(&mut digest, &out_par);
        checks += 1;
    }

    let empty = decompress_zstd(&[])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x200, "zstd empty", e))?;
    let empty_custom = decompress_zstd_with_lib(&[], Some("/nonexistent/libzstd.so"))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x201, "zstd empty custom", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0x202,
        empty.is_empty() && empty_custom.is_empty(),
        "decompress_zstd empty slice returns empty vec",
        || format!("len={} custom_len={}", empty.len(), empty_custom.len()),
    )?;
    checks += 1;

    #[cfg(not(miri))]
    {
        let dec_ref = decompress_zstd(TEST_ZSTD_FRAME)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x210, "TEST_ZSTD_FRAME", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x211,
            dec_ref == br#"{"hello":"strata"}"#,
            "TEST_ZSTD_FRAME decompresses exact payload",
            || format!("got={:?}", String::from_utf8_lossy(&dec_ref)),
        )?;

        let mut raw_payload = vec![0u8; 40 + rng.next_usize(48)];
        rng.fill_bytes(&mut raw_payload);
        let raw_frame = build_zstd_raw_frame(&raw_payload);
        let dec_raw = decompress_zstd(&raw_frame)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x212, "zstd raw frame", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x213,
            dec_raw == raw_payload,
            "zstd single raw block frame roundtrips exact",
            || format!("got_len={} exp_len={}", dec_raw.len(), raw_payload.len()),
        )?;

        let rle_byte = rng.next_u8();
        let rle_len = 17 + rng.next_usize(64);
        let rle_frame = build_zstd_rle_frame(rle_byte, rle_len);
        let dec_rle = decompress_zstd(&rle_frame)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x214, "zstd rle frame", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x215,
            dec_rle.len() == rle_len && dec_rle.iter().all(|&b| b == rle_byte),
            "zstd single RLE block frame roundtrips exact",
            || format!("got_len={} exp_len={rle_len}", dec_rle.len()),
        )?;

        let mut cmp_lits = vec![0u8; 11 + rng.next_usize(16)];
        rng.fill_bytes(&mut cmp_lits);
        let cmp_rle_byte = rng.next_u8();
        let cmp_rle_len = 7 + rng.next_usize(16);
        let cmp_frame = build_zstd_compressed_literals_frame(&cmp_lits, cmp_rle_byte, cmp_rle_len);
        let dec_cmp = decompress_zstd(&cmp_frame)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x216, "zstd compressed block", e))?;
        let mut exp_cmp = cmp_lits.clone();
        exp_cmp.resize(cmp_lits.len() + cmp_rle_len, cmp_rle_byte);
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x217,
            dec_cmp == exp_cmp,
            "zstd compressed raw+RLE literals frame roundtrips exact",
            || format!("got_len={} exp_len={}", dec_cmp.len(), exp_cmp.len()),
        )?;

        let mut p0 = vec![0u8; 19 + rng.next_usize(24)];
        let mut p2 = vec![0u8; 23 + rng.next_usize(24)];
        rng.fill_bytes(&mut p0);
        rng.fill_bytes(&mut p2);
        let mb_frame = build_zstd_multiblock_frame(&p0, rle_byte, 29, &p2);
        let dec_mb = decompress_zstd_with_lib(&mb_frame, Some("/nonexistent/libzstd.so"))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x218, "zstd multi-block", e))?;
        let mut exp_mb = Vec::with_capacity(p0.len() + 29 + p2.len());
        exp_mb.extend_from_slice(&p0);
        exp_mb.resize(p0.len() + 29, rle_byte);
        exp_mb.extend_from_slice(&p2);
        check_invariant(
            SUITE,
            scenario,
            seed,
            0x219,
            dec_mb == exp_mb,
            "zstd multi-block raw+RLE+raw frame roundtrips exact",
            || format!("got_len={} exp_len={}", dec_mb.len(), exp_mb.len()),
        )?;
        for &b in &dec_mb {
            fold_digest(&mut digest, b as u64);
        }

        for cut in 1..mb_frame.len() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x300 + cut) as u64,
                decompress_zstd(&mb_frame[..cut]).is_err(),
                "truncated multi-block ZSTD frame rejected cleanly",
                || format!("cut={cut}/{}", mb_frame.len()),
            )?;
        }

        for trial in 0..16usize {
            let len = 1 + rng.next_usize(64);
            let mut junk = vec![0u8; len];
            rng.fill_bytes(&mut junk);
            if junk.len() >= 4 && junk[..4] == [0x28, 0xb5, 0x2f, 0xfd] {
                junk[0] ^= 0xff;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                (0x400 + trial) as u64,
                decompress_zstd(&junk).is_err(),
                "adversarial non-ZSTD payload rejected cleanly",
                || format!("trial={trial} len={len}"),
            )?;
        }
        checks += 1;
    }

    let mut st_meta = BTreeMap::new();
    st_meta.insert("format".to_string(), "exlr8-e4m3-v4".to_string());
    let mut st_trellis = vec![0u8; 16 * 3 * 2];
    rng.fill_bytes(&mut st_trellis);
    let mut st_suh = vec![0u8; 16 * 2];
    rng.fill_bytes(&mut st_suh);
    let st_raw = write_safetensors_bytes(
        Some(&st_meta),
        &[
            SafetensorsWriteEntry {
                name: "w.trellis",
                dtype: SafetensorsDtype::I16,
                shape: &[1, 1, 48],
                data: &st_trellis,
            },
            SafetensorsWriteEntry {
                name: "w.suh",
                dtype: SafetensorsDtype::F16,
                shape: &[16],
                data: &st_suh,
            },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x500, "write_safetensors_bytes", e))?;
    let (_, st_data_start, st_parsed_meta, st_headers) =
        parse_safetensors_header_bytes(&st_raw, st_raw.len()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 0x501, "parse_safetensors_header_bytes", e.to_string())
        })?;
    let mut st_wm = BTreeMap::new();
    st_wm.insert("w.trellis".to_string(), "shard-00001.safetensors".to_string());
    st_wm.insert("w.suh".to_string(), "shard-00001.safetensors".to_string());
    let st_idx = write_safetensors_index_json(&st_wm, st_raw.len() as u64);
    let (st_wm_rt, st_shards_rt) = parse_safetensors_index_json(&st_idx)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x502, "parse_safetensors_index_json", e))?;
    let dax_cls = classify_shard_dax_paths(
        "10 1 259:1 / /optane-pool rw - ext4 /dev/pmem1 rw,dax=always\n",
        &[PathBuf::from("/optane-pool/a.safetensors")],
    );
    let hxh_cfg = TiberiusHxhConfig {
        first_moe_layer: 3,
        n_moe_layers: 2,
        n_experts: 8,
        vram_hot_slots: 2,
        zone_a_hot_slots: 4,
        cold_hessian_k4_pct: 20,
        cold_hessian_k2_pct: 20,
        include_mtp_layer: Some(5),
    };
    let hxh_counts: Vec<u64> = (0..16).map(|i| (i * 3 + 1) as u64).collect();
    let hxh_hess: Vec<f64> = (0..16).map(|i| (16 - i) as f64 * 0.5).collect();
    let hxh_mf = build_tiberius_hxh_manifest(&hxh_cfg, &hxh_counts, &hxh_hess)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x503, "build_tiberius_hxh_manifest", e))?;
    let hxh_rt = Exlr8Manifest::parse_json(&hxh_mf.to_json_bytes())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0x504, "Exlr8Manifest::parse_json", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0x505,
        st_data_start % 64 == 0
            && st_parsed_meta.get("format").map(String::as_str) == Some("exlr8-e4m3-v4")
            && st_headers.len() == 2
            && st_wm_rt == st_wm
            && st_shards_rt == vec!["shard-00001.safetensors".to_string()]
            && dax_cls == vec![true]
            && hxh_rt == hxh_mf,
        "Miri in-memory safetensors + EXLR8 manifest + HxH planner round-trip cleanly",
        || format!("headers={} data_start={st_data_start}", st_headers.len()),
    )?;
    fold_digest(&mut digest, st_raw.len() as u64);
    fold_digest(&mut digest, hxh_mf.expert_widths.len() as u64);
    checks += 1;

    Ok((checks, digest))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().min(8) };
    let mut first_digest: Option<(u64, u64)> = None;

    for &seed in cfg.seeds.iter().take(max_seeds) {
        let (c1, d1) = run_miri_ti_cpu_q8_and_gemm(seed)?;
        let (c2, d2) = run_miri_r4_repack_and_matmul(seed)?;
        let (c3, d3) = run_miri_worker_pool_and_zstd(seed)?;
        let mut combined = 0u64;
        fold_digest(&mut combined, d1);
        fold_digest(&mut combined, d2);
        fold_digest(&mut combined, d3);
        if first_digest.is_none() {
            first_digest = Some((seed, combined));
        }
        report.seeds_run += 1;
        report.ticks_total += 32;
        report.checks_passed += c1 + c2 + c3;
    }

    if let Some((seed0, exp_digest)) = first_digest {
        let (_, r1) = run_miri_ti_cpu_q8_and_gemm(seed0)?;
        let (_, r2) = run_miri_r4_repack_and_matmul(seed0)?;
        let (_, r3) = run_miri_worker_pool_and_zstd(seed0)?;
        let mut replay = 0u64;
        fold_digest(&mut replay, r1);
        fold_digest(&mut replay, r2);
        fold_digest(&mut replay, r3);
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay == exp_digest,
            "miri_unsafe deterministic replay digest matches bit-exact",
            || format!("replay=0x{replay:016x} exp=0x{exp_digest:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
