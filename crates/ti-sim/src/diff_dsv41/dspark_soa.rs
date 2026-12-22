use std::collections::BTreeSet;
use std::io::Write;
use ti_dsv41::cpu_iq::{matmul_rows_mt, matmul_rows_packed, Dsv41CpuPool};
use ti_dsv41::dspark::{argmax_f32_fast, build_dspark_block_inputs, decode_markov_row_f32, dequantize_row_q2_k, dot_q2_k_q8_k_mt, dot_q2_k_q8_k_mt_scalar, estimate_dspark_vram_reserve_mib_with_flags, eval_confidence_head, eval_dspark_q2_k_layer_raw_and_r4, eval_routed_expert_dspark_mt, f32_to_f16, matmul_q2_k_r4_packed_safe, matmul_q2_k_r4_scalar_safe, plan_dspark_kv_injection, pool_mhc_mean, repack_bf16_to_f16_into, repack_q2_k_r4_safe, repack_q8_0_grouped_to_soa_into, repack_q8_0_to_f16_into, repack_q8_0_to_soa_into, BlockQ2KR4, Dspark1017Config, Dspark1017Runner, DsparkConfidenceScheduler, DsparkGgufManifest, LiveVerifyCostTracker, TargetEntropyGate, BLOCK_Q2_K_BYTES, DSPARK_KV_RING_BYTES, DSPARK_NOISE_TOKEN_ID};
use ti_dsv41::quants::{dequantize_row_q8_0, dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar, dot_iq3_xxs_q8_k_scalar, f16_to_f32, quantize_row_q8_k, BlockQ8K, QK_K};
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use crate::harness::{check_close_f64, check_invariant, SimFailure, SimRng, TempFileGuard};
use crate::oracle_quants::{independent_dequant_iq2_xxs_f64, independent_dequant_mxfp4_f64, independent_dequant_q2_k_f64};
use super::moe_r4::{check_moe_r4_vs_raw_with_tie_slack, MoeRawWeights};
use super::quants::{dot_f64_with_q8k, make_random_iq_mat};
use super::SUITE;

pub(super) fn run_dspark_math_and_q2_k_pure(
    seed: u64,
    run_expert: bool,
) -> Result<(u64, Option<(Vec<u8>, Vec<Vec<BlockQ8K>>, usize)>), SimFailure> {
    let scenario = "dsv41_dspark_traps_and_q2_k_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xD541_0002);
    let mut checks = 0u64;

    let d_mhc = rng.range_usize(4, 32);
    let hc_streams: Vec<f32> = (0..4 * d_mhc).map(|_| rng.signed_f32(5.0)).collect();
    let mut mean_got = vec![0.0f32; d_mhc];
    pool_mhc_mean(&hc_streams, 4, d_mhc, &mut mean_got);
    for j in 0..d_mhc {
        let exp = (0..4).map(|c| hc_streams[c * d_mhc + j] as f64).sum::<f64>() / 4.0;
        check_close_f64(SUITE, scenario, seed, 0, "pool_mhc_mean", mean_got[j] as f64, exp, 1e-5, 1e-5)?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        plan_dspark_kv_injection(0, 4096, 128) == (3968, 3968, 128)
            && plan_dspark_kv_injection(50, 3, 128) == (0, 50, 3)
            && DSPARK_KV_RING_BYTES == 384 * 1024,
        "DSpark Trap #2 KV injection ring plan and exact 384 KiB budget",
        || "KV injection plan mismatch".to_string(),
    )?;

    let anchor = rng.range_i32(1, 50_000);
    let pos0 = rng.range_usize(0, 2000);
    let p0 = pos0 as i32;
    let (ids, pos) = build_dspark_block_inputs(anchor, pos0, DSPARK_NOISE_TOKEN_ID);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        ids == [anchor, DSPARK_NOISE_TOKEN_ID, DSPARK_NOISE_TOKEN_ID, DSPARK_NOISE_TOKEN_ID, DSPARK_NOISE_TOKEN_ID]
            && pos == [p0, p0 + 1, p0 + 2, p0 + 3, p0 + 4],
        "DSpark Trap #3 block input noise mask layout",
        || format!("ids={ids:?} pos={pos:?}"),
    )?;

    let nh = rng.range_usize(2, 16);
    let ne = rng.range_usize(2, 16);
    let w_conf: Vec<f32> = (0..nh + ne).map(|_| rng.signed_f32(1.0)).collect();
    let h_conf: Vec<f32> = (0..nh).map(|_| rng.signed_f32(1.0)).collect();
    let e_conf: Vec<f32> = (0..ne).map(|_| rng.signed_f32(1.0)).collect();
    let conf_got = eval_confidence_head(&w_conf, &h_conf, &e_conf);
    let dot_ref: f64 = h_conf
        .iter()
        .enumerate()
        .map(|(i, &v)| (w_conf[i] as f64) * (v as f64))
        .sum::<f64>()
        + e_conf
            .iter()
            .enumerate()
            .map(|(i, &v)| (w_conf[nh + i] as f64) * (v as f64))
            .sum::<f64>();
    let conf_ref = 1.0 / (1.0 + (-dot_ref).exp());
    check_close_f64(SUITE, scenario, seed, 3, "eval_confidence_head vs f64 oracle", conf_got as f64, conf_ref, 1e-5, 1e-5)?;

    let mut mk_raw = Vec::new();
    for tok in 0..4usize {
        for r in 0..4usize {
            let v = (tok as f32) * 0.5 - (r as f32) * 0.25;
            mk_raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
    }
    let mut mk_row = [0.0f32; 4];
    decode_markov_row_f32(&mk_raw, GgmlType::F16, 4, 4, 2, &mut mk_row).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 4, "decode_markov_row_f32", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        mk_row == [1.0, 0.75, 0.5, 0.25],
        "Markov F16 row decode exact",
        || format!("got={mk_row:?}"),
    )?;
    checks += 5;

    let nb = rng.range_usize(1, 3);
    let k = nb * QK_K;
    let mut raw_row = vec![0u8; nb * BLOCK_Q2_K_BYTES];
    for b in 0..nb {
        let blk = &mut raw_row[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
        for i in 0..80 {
            blk[i] = rng.next_u8();
        }
        let d = f32_to_f16(0.03125 * (b as f32 + 1.0));
        let dmin = f32_to_f16(0.015625 * (b as f32 + 1.0));
        blk[80..82].copy_from_slice(&d.to_le_bytes());
        blk[82..84].copy_from_slice(&dmin.to_le_bytes());
    }
    let mut deq_got = vec![0.0f32; k];
    dequantize_row_q2_k(&raw_row, &mut deq_got);
    let deq_oracle = independent_dequant_q2_k_f64(&raw_row, nb);
    for i in 0..k {
        check_close_f64(SUITE, scenario, seed, 5, "Q2_K dequant vs f64 oracle", deq_got[i] as f64, deq_oracle[i], 1e-6, 1e-6)?;
    }

    let m = rng.range_usize(1, 5);
    let mut ys = vec![vec![BlockQ8K::default(); nb]; m];
    for t in 0..m {
        let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.0)).collect();
        quantize_row_q8_k(&x, &mut ys[t]);
    }
    let y_refs: Vec<&[BlockQ8K]> = ys.iter().map(|v| v.as_slice()).collect();
    let mut got_sc = vec![0.0f32; m];
    let mut got_fast = vec![0.0f32; m];
    dot_q2_k_q8_k_mt_scalar(&raw_row, &y_refs, &mut got_sc);
    dot_q2_k_q8_k_mt(&raw_row, &y_refs, &mut got_fast);
    for t in 0..m {
        let oracle = dot_f64_with_q8k(&deq_oracle, &ys[t]);
        check_close_f64(SUITE, scenario, seed, 6, "Q2_K scalar dot vs f64 oracle", got_sc[t] as f64, oracle, 1e-3, 1e-4)?;
        check_close_f64(SUITE, scenario, seed, 7, "Q2_K fast dot vs scalar", got_fast[t] as f64, got_sc[t] as f64, 1e-4, 1e-5)?;
    }
    checks += 3;

    let payload = if run_expert {
        Some((raw_row, ys, m))
    } else {
        None
    };

    Ok((checks, payload))
}

pub(super) fn run_dspark_math_expert_with_pool(
    seed: u64,
    raw_row: &[u8],
    ys: &[Vec<BlockQ8K>],
    m: usize,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dspark_math_and_q2_k_vs_f64_oracle";
    let n_embd = 256usize;
    let n_ff = 256usize;
    let mat_bytes = n_ff * BLOCK_Q2_K_BYTES;
    let gate_zero = vec![0u8; mat_bytes];
    let mut up_mat = vec![0u8; mat_bytes];
    let mut down_mat = vec![0u8; mat_bytes];
    for r in 0..n_ff {
        up_mat[r * BLOCK_Q2_K_BYTES..(r + 1) * BLOCK_Q2_K_BYTES]
            .copy_from_slice(&raw_row[..BLOCK_Q2_K_BYTES]);
        down_mat[r * BLOCK_Q2_K_BYTES..(r + 1) * BLOCK_Q2_K_BYTES]
            .copy_from_slice(&raw_row[..BLOCK_Q2_K_BYTES]);
    }
    let m_exp = m.min(3);
    let y_sub: Vec<Vec<BlockQ8K>> = ys[..m_exp].iter().map(|v| v[..1].to_vec()).collect();
    let mut out_down = vec![0.0f32; m_exp * n_embd];
    eval_routed_expert_dspark_mt(
        pool,
        n_embd,
        n_ff,
        GgmlType::Q2_K,
        &gate_zero,
        GgmlType::Q2_K,
        &up_mat,
        GgmlType::Q2_K,
        &down_mat,
        10.0,
        &y_sub,
        &mut out_down,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "eval_routed_expert_dspark_mt zero", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        out_down.iter().all(|&v| v.abs() < 1e-6),
        "zero gate yields zero SwiGLU expert output",
        || "non-zero output on zero gate".to_string(),
    )?;

    eval_routed_expert_dspark_mt(
        pool,
        n_embd,
        n_ff,
        GgmlType::Q2_K,
        &up_mat,
        GgmlType::Q2_K,
        &up_mat,
        GgmlType::Q2_K,
        &down_mat,
        10.0,
        &y_sub,
        &mut out_down,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "eval_routed_expert_dspark_mt nonzero", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        out_down.iter().all(|v| v.is_finite()) && out_down.iter().any(|&v| v.abs() > 1e-6),
        "non-zero Q2_K DSpark routed expert produces finite non-zero output",
        || "unexpected non-finite or all-zero output".to_string(),
    )?;
    Ok(2)
}

pub(super) fn make_random_q2_k_bytes(nrows: usize, nb: usize, rng: &mut SimRng) -> Vec<u8> {
    let row_bytes = nb * BLOCK_Q2_K_BYTES;
    let mut raw = vec![0u8; nrows * row_bytes];
    for r in 0..nrows {
        for b in 0..nb {
            let blk = &mut raw[r * row_bytes + b * BLOCK_Q2_K_BYTES
                ..r * row_bytes + (b + 1) * BLOCK_Q2_K_BYTES];
            rng.fill_bytes(&mut blk[0..80]);
            let d = f32_to_f16(0.02 + 0.005 * (rng.next_usize(7) as f32));
            let dmin = f32_to_f16(0.01 + 0.003 * (rng.next_usize(5) as f32));
            blk[80..82].copy_from_slice(&d.to_le_bytes());
            blk[82..84].copy_from_slice(&dmin.to_le_bytes());
        }
    }
    raw
}

fn make_random_dspark_mxfp4_mat(nrows: usize, nb: usize, rng: &mut SimRng) -> (Vec<u8>, usize) {
    let row_bytes = nb * 136;
    let mut raw = vec![0u8; nrows * row_bytes];
    for r in 0..nrows {
        for i in 0..nb {
            let blk = &mut raw[r * row_bytes + i * 136..r * row_bytes + (i + 1) * 136];
            for sb in 0..8 {
                let off = sb * 17;
                blk[off] = 110u8.wrapping_add(rng.next_u8() & 0x0f);
                for j in 0..16 {
                    blk[off + 1 + j] = rng.next_u8();
                }
            }
        }
    }
    (raw, row_bytes)
}

pub(super) fn run_dspark_q2k_r4_and_q8_soa_pure(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<(u64, Option<SimRng>), SimFailure> {
    let scenario = "dspark_q2k_r4_q8_soa_argmax_entropy_diff";
    let mut rng = SimRng::new(seed ^ 0xD594_0007);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        core::mem::size_of::<BlockQ2KR4>() == 336,
        "BlockQ2KR4 exact layout size 336 bytes",
        || format!("got={}", core::mem::size_of::<BlockQ2KR4>()),
    )?;
    checks += 1;

    let n_groups = rng.range_usize(2, 6);
    let blks_per_g = rng.range_usize(2, 5);
    let total_b = n_groups * blks_per_g;
    let mut raw_q8 = vec![0u8; total_b * 34];
    for b in 0..total_b {
        let off = b * 34;
        let d_h = f32_to_f16(0.05 + rng.next_f32() * 1.5);
        raw_q8[off..off + 2].copy_from_slice(&d_h.to_le_bytes());
        rng.fill_bytes(&mut raw_q8[off + 2..off + 34]);
    }
    let mut soa_all = Vec::new();
    repack_q8_0_to_soa_into(&raw_q8, &mut soa_all);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        soa_all.len() == raw_q8.len()
            && (0..total_b).all(|b| {
                soa_all[b * 32..(b + 1) * 32] == raw_q8[b * 34 + 2..(b + 1) * 34]
                    && soa_all[total_b * 32 + b * 2..total_b * 32 + b * 2 + 2]
                        == raw_q8[b * 34..b * 34 + 2]
            }),
        "repack_q8_0_to_soa_into matches exact SoA byte bijection",
        || format!("total_b={total_b}"),
    )?;

    let mut soa_grp = Vec::new();
    repack_q8_0_grouped_to_soa_into(&raw_q8, n_groups, &mut soa_grp);
    let grp_bytes = blks_per_g * 34;
    let mut grp_ok = soa_grp.len() == raw_q8.len();
    for g in 0..n_groups {
        let sub = &soa_grp[g * grp_bytes..(g + 1) * grp_bytes];
        for b in 0..blks_per_g {
            let src = &raw_q8[(g * blks_per_g + b) * 34..(g * blks_per_g + b + 1) * 34];
            if sub[b * 32..(b + 1) * 32] != src[2..34]
                || sub[blks_per_g * 32 + b * 2..blks_per_g * 32 + b * 2 + 2] != src[0..2]
            {
                grp_ok = false;
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        grp_ok,
        "repack_q8_0_grouped_to_soa_into matches per-group SoA layout",
        || format!("n_groups={n_groups} blks_per_g={blks_per_g}"),
    )?;

    let mut f16_buf = Vec::new();
    repack_q8_0_to_f16_into(&raw_q8[..blks_per_g * 34], &mut f16_buf);
    let mut deq_ref = vec![0.0f32; blks_per_g * 32];
    dequantize_row_q8_0(&raw_q8[..blks_per_g * 34], &mut deq_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        f16_buf.len() == blks_per_g * 64,
        "repack_q8_0_to_f16_into output byte length exact",
        || format!("got={} exp={}", f16_buf.len(), blks_per_g * 64),
    )?;
    for i in 0..deq_ref.len() {
        let h = u16::from_le_bytes([f16_buf[2 * i], f16_buf[2 * i + 1]]);
        let got = f16_to_f32(h);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            3,
            "repack_q8_0_to_f16_into vs dequantize_row_q8_0",
            got as f64,
            deq_ref[i] as f64,
            2e-3,
            2e-3,
        )?;
    }
    checks += 3;

    for len in [1usize, 7, 31, 32, 33, 64, 129, 1025] {
        let mut v: Vec<f32> = (0..len).map(|_| rng.signed_f32(10.0)).collect();
        if len > 40 {
            let p1 = rng.range_usize(1, 20);
            let p2 = len - rng.range_usize(1, 10);
            v[p1] = 42.5;
            v[p2] = 42.5;
        }
        let got = argmax_f32_fast(&v);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best_i = i;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            len as u64,
            got == best_i,
            "argmax_f32_fast matches exact scalar first-max oracle including ties",
            || format!("len={len} got={got} exp={best_i}"),
        )?;
    }
    checks += 1;

    let big_n = 2048usize;
    let mut big = vec![-10.0f32; big_n];
    for v in &mut big {
        *v += rng.next_f32() * 1.3;
    }
    let idx0 = rng.next_usize(big_n);
    let idx1 = (idx0 + 777) % big_n;
    let idx2 = (idx0 + 1555) % big_n;
    big[idx0] = 12.0;
    big[idx1] = 11.5 - rng.next_f32();
    big[idx2] = 10.2 - rng.next_f32();
    let temp = 0.5 + rng.next_f32() * 0.8;
    let h = TargetEntropyGate::logits_entropy_nats(&big, temp);
    let inv_t = 1.0f32 / temp;
    let max_l = big.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let cutoff = max_l - 16.0 / inv_t;
    let mut z = 0.0f64;
    let mut wx = 0.0f64;
    for &v in &big {
        if v >= cutoff {
            let x = ((v - max_l) * inv_t) as f64;
            let e = x.exp();
            z += e;
            wx += e * x;
        }
    }
    let h_ref = (z.ln() - wx / z).max(0.0);
    check_close_f64(
        SUITE,
        scenario,
        seed,
        4,
        "AVX2 large-vocab logits_entropy_nats vs independent f64 oracle",
        h as f64,
        h_ref,
        1e-5,
        1e-5,
    )?;
    checks += 1;

    if is_heavy {
        let nb = 4usize;
        let k = nb * QK_K;
        let mut ys = vec![vec![BlockQ8K::default(); nb]; 8];
        for t in 0..8 {
            let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.4)).collect();
            quantize_row_q8_k(&x, &mut ys[t]);
        }

        let nrows_list: &[usize] = if exhaustive { &[1, 3, 5, 13, 16] } else { &[3, 13] };
        let ms_list: &[usize] = if exhaustive { &[1, 2, 3, 4, 5, 6, 7, 8] } else { &[1, 2, 3, 4, 5, 8] };
        for &nrows in nrows_list {
            let row_bytes = nb * BLOCK_Q2_K_BYTES;
            let raw = make_random_q2_k_bytes(nrows, nb, &mut rng);
            let r4 = repack_q2_k_r4_safe(&raw, nrows, nb);

            for &m in ms_list {
                let mut y_packed = vec![BlockQ8K::default(); nb * m];
                for i in 0..nb {
                    for t in 0..m {
                        y_packed[i * m + t] = ys[t][i];
                    }
                }
                let y_refs: Vec<&[BlockQ8K]> = ys[..m].iter().map(|v| v.as_slice()).collect();

                let mut out_r4 = vec![0.0f32; m * nrows];
                let mut out_r4_sc = vec![0.0f32; m * nrows];
                matmul_q2_k_r4_packed_safe(&r4, nb, 0, nrows, &y_packed, m, &mut out_r4, nrows);
                matmul_q2_k_r4_scalar_safe(&r4, nb, 0, nrows, &y_packed, m, &mut out_r4_sc, nrows);

                for r in 0..nrows {
                    let mut ref_row = [0.0f32; 8];
                    let mut fast_raw = [0.0f32; 8];
                    dot_q2_k_q8_k_mt_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &y_refs,
                        &mut ref_row[..m],
                    );
                    dot_q2_k_q8_k_mt(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &y_refs,
                        &mut fast_raw[..m],
                    );
                    for t in 0..m {
                        let got = out_r4[t * nrows + r];
                        let sc_r4 = out_r4_sc[t * nrows + r];
                        let sc = ref_row[t];
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            (t * nrows + r) as u64,
                            "Q2_K_R4 scalar vs raw scalar",
                            sc_r4 as f64,
                            sc as f64,
                            1e-4,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            (t * nrows + r) as u64,
                            "Q2_K_R4 packed vs raw scalar",
                            got as f64,
                            sc as f64,
                            1e-4,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            (t * nrows + r) as u64,
                            "Q2_K raw fast vs scalar",
                            fast_raw[t] as f64,
                            sc as f64,
                            1e-4,
                            1e-4,
                        )?;
                    }
                }

                if nrows == 13 {
                    let mut out_sub = vec![-777.0f32; m * 8];
                    matmul_q2_k_r4_packed_safe(&r4, nb, 3, 11, &y_packed, m, &mut out_sub, 8);
                    for t in 0..m {
                        for local_r in 0..8 {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                (t * 8 + local_r) as u64,
                                out_sub[t * 8 + local_r].to_bits()
                                    == out_r4[t * nrows + (3 + local_r)].to_bits(),
                                "Q2_K_R4 subrange [3..11] matches full output bit-exact",
                                || format!("M={m} t={t} local_r={local_r}"),
                            )?;
                        }
                    }
                }
            }
            checks += 2;
        }
        return Ok((checks, Some(rng)));
    }

    Ok((checks, None))
}

pub(super) fn run_dspark_q2k_r4_layer_with_pool(
    seed: u64,
    mut rng: SimRng,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dspark_q2k_r4_q8_soa_argmax_entropy_diff";
    let d = 512usize;
    let ff = 512usize;
    let n_exp = 6usize;
    let b = 5usize;
    let top_k = 3usize;
    let nb_d = d / QK_K;
    let nb_ff = ff / QK_K;
    let gate_all = make_random_q2_k_bytes(n_exp * ff, nb_d, &mut rng);
    let up_all = make_random_q2_k_bytes(n_exp * ff, nb_d, &mut rng);
    let down_all = make_random_q2_k_bytes(n_exp * d, nb_ff, &mut rng);
    let host_cur: Vec<f32> = (0..b * d).map(|_| rng.signed_f32(1.1)).collect();
    let mut host_ids = Vec::with_capacity(b * top_k);
    let mut host_wts = Vec::with_capacity(b * top_k);
    let mut uniq_set = BTreeSet::new();
    for _ in 0..b {
        let mut chosen = BTreeSet::new();
        while chosen.len() < top_k {
            chosen.insert(rng.next_usize(n_exp) as u32);
        }
        let mut ws = Vec::with_capacity(top_k);
        let mut wsum = 0.0f32;
        for &eid in &chosen {
            host_ids.push(eid);
            uniq_set.insert(eid);
            let w = 0.1 + rng.next_f32();
            ws.push(w);
            wsum += w;
        }
        for w in ws {
            host_wts.push(w / wsum);
        }
    }
    let (uniq, out_raw, out_r4) = eval_dspark_q2_k_layer_raw_and_r4(
        d,
        ff,
        n_exp,
        b,
        top_k,
        10.0,
        &gate_all,
        &up_all,
        &down_all,
        &host_cur,
        &host_ids,
        &host_wts,
        pool,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "eval_dspark_q2_k_layer_raw_and_r4", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        uniq == uniq_set.len() && out_raw.len() == b * d && out_r4.len() == b * d,
        "DSpark Q2_K_R4 layer MoE unique expert count and output length exact",
        || format!("uniq={uniq} exp={}", uniq_set.len()),
    )?;
    let mut q2k_jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_exp);
    for eid in 0..n_exp {
        let mut pairs = Vec::new();
        for t in 0..b {
            for k in 0..top_k {
                if host_ids[t * top_k + k] as usize == eid {
                    pairs.push((t, host_wts[t * top_k + k]));
                }
            }
        }
        if !pairs.is_empty() {
            q2k_jobs.push((eid, pairs));
        }
    }
    let q2k_weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::Q2_K,
        gate_all: &gate_all,
        up_ty: GgmlType::Q2_K,
        up_all: &up_all,
        down_ty: GgmlType::Q2_K,
        down_all: &down_all,
        clamp: 10.0,
    };
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        5,
        "DSpark Q2_K_R4 layer MoE vs raw Q2_K layer MoE",
        &q2k_weights,
        &host_cur,
        b,
        &q2k_jobs,
        &out_r4,
        &out_raw,
        1e-4,
        1e-4,
    )?;

    let (mx_gate_all, mx_g_rb) = make_random_dspark_mxfp4_mat(n_exp * ff, nb_d, &mut rng);
    let (mx_up_all, mx_u_rb) = make_random_dspark_mxfp4_mat(n_exp * ff, nb_d, &mut rng);
    let (mx_down_all, mx_d_rb) = make_random_dspark_mxfp4_mat(n_exp * d, nb_ff, &mut rng);
    let (uniq_mx, out_raw_mx, out_r4_mx) = Dspark1017Runner::eval_mxfp4_layer_raw_and_r4(
        d,
        ff,
        n_exp,
        b,
        top_k,
        10.0,
        &mx_gate_all,
        &mx_up_all,
        &mx_down_all,
        &host_cur,
        &host_ids,
        &host_wts,
        pool,
    )
    .map_err(|e| {
        SimFailure::new(
            SUITE,
            scenario,
            seed,
            6,
            "Dspark1017Runner::eval_mxfp4_layer_raw_and_r4",
            e,
        )
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        uniq_mx == uniq_set.len() && out_raw_mx.len() == b * d && out_r4_mx.len() == b * d,
        "DSpark MXFP4_R4 layer MoE unique expert count and output length exact",
        || format!("uniq_mx={uniq_mx} exp={}", uniq_set.len()),
    )?;
    let mx_weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::MXFP4,
        gate_all: &mx_gate_all,
        up_ty: GgmlType::MXFP4,
        up_all: &mx_up_all,
        down_ty: GgmlType::MXFP4,
        down_all: &mx_down_all,
        clamp: 10.0,
    };
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        6,
        "DSpark MXFP4_R4 layer MoE vs raw MXFP4 layer MoE",
        &mx_weights,
        &host_cur,
        b,
        &q2k_jobs,
        &out_r4_mx,
        &out_raw_mx,
        1e-4,
        1e-4,
    )?;

    let mut x_q8_all = vec![vec![BlockQ8K::default(); nb_d]; b];
    for t in 0..b {
        quantize_row_q8_k(&host_cur[t * d..(t + 1) * d], &mut x_q8_all[t]);
    }
    let mut oracle_mx = vec![0.0f64; b * d];
    let mut tie_slack_mx = vec![0.0f64; b * d];
    for (eid, pairs) in &q2k_jobs {
        for &(t, wt) in pairs {
            let mut mid_f32 = vec![0.0f32; ff];
            for k in 0..ff {
                let g_off = (*eid * ff + k) * mx_g_rb;
                let u_off = (*eid * ff + k) * mx_u_rb;
                let g_w = independent_dequant_mxfp4_f64(&mx_gate_all[g_off..g_off + mx_g_rb], nb_d);
                let u_w = independent_dequant_mxfp4_f64(&mx_up_all[u_off..u_off + mx_u_rb], nb_d);
                let g = dot_f64_with_q8k(&g_w, &x_q8_all[t]);
                let u = dot_f64_with_q8k(&u_w, &x_q8_all[t]).clamp(-10.0, 10.0);
                let silu_g = (g / (1.0 + (-g).exp())).min(10.0);
                mid_f32[k] = (silu_g * u) as f32;
            }
            let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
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
            for r in 0..d {
                let dn_off = (*eid * d + r) * mx_d_rb;
                let dn_w = independent_dequant_mxfp4_f64(&mx_down_all[dn_off..dn_off + mx_d_rb], nb_ff);
                oracle_mx[t * d + r] += (wt as f64) * dot_f64_with_q8k(&dn_w, &mid_q8);
                for &(k, wt_bd) in &ties {
                    tie_slack_mx[t * d + r] += wt_bd * dn_w[k].abs();
                }
            }
        }
    }
    for idx in 0..b * d {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            7,
            "DSpark MXFP4_R4 layer MoE vs independent f64 MXFP4 SwiGLU oracle",
            out_r4_mx[idx] as f64,
            oracle_mx[idx],
            5e-3 + tie_slack_mx[idx],
            5e-3,
        )?;
    }

    let (iq_gate_all, iq_g_rb) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * ff, nb_d, &mut rng);
    let (iq_up_all, iq_u_rb) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * ff, nb_d, &mut rng);
    let (iq_down_all, iq_d_rb) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * d, nb_ff, &mut rng);
    let (uniq_iq, out_raw_iq, out_r4_iq) = Dspark1017Runner::eval_iq2_xxs_layer_raw_and_r4(
        d,
        ff,
        n_exp,
        b,
        top_k,
        10.0,
        &iq_gate_all,
        &iq_up_all,
        &iq_down_all,
        &host_cur,
        &host_ids,
        &host_wts,
        pool,
    )
    .map_err(|e| {
        SimFailure::new(
            SUITE,
            scenario,
            seed,
            8,
            "Dspark1017Runner::eval_iq2_xxs_layer_raw_and_r4",
            e,
        )
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        uniq_iq == uniq_set.len() && out_raw_iq.len() == b * d && out_r4_iq.len() == b * d,
        "DSpark IQ2_XXS_R4 layer MoE unique expert count and output length exact",
        || format!("uniq_iq={uniq_iq} exp={}", uniq_set.len()),
    )?;
    let iq_weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &iq_gate_all,
        up_ty: GgmlType::IQ2_XXS,
        up_all: &iq_up_all,
        down_ty: GgmlType::IQ2_XXS,
        down_all: &iq_down_all,
        clamp: 10.0,
    };
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        8,
        "DSpark IQ2_XXS_R4 layer MoE vs raw IQ2_XXS layer MoE",
        &iq_weights,
        &host_cur,
        b,
        &q2k_jobs,
        &out_r4_iq,
        &out_raw_iq,
        1e-4,
        1e-4,
    )?;

    let mut oracle_iq = vec![0.0f64; b * d];
    let mut tie_slack_iq = vec![0.0f64; b * d];
    for (eid, pairs) in &q2k_jobs {
        for &(t, wt) in pairs {
            let mut mid_f32 = vec![0.0f32; ff];
            for k in 0..ff {
                let g_off = (*eid * ff + k) * iq_g_rb;
                let u_off = (*eid * ff + k) * iq_u_rb;
                let g_w = independent_dequant_iq2_xxs_f64(&iq_gate_all[g_off..g_off + iq_g_rb], nb_d);
                let u_w = independent_dequant_iq2_xxs_f64(&iq_up_all[u_off..u_off + iq_u_rb], nb_d);
                let g = dot_f64_with_q8k(&g_w, &x_q8_all[t]);
                let u = dot_f64_with_q8k(&u_w, &x_q8_all[t]).clamp(-10.0, 10.0);
                let silu_g = (g / (1.0 + (-g).exp())).min(10.0);
                mid_f32[k] = (silu_g * u) as f32;
            }
            let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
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
            for r in 0..d {
                let dn_off = (*eid * d + r) * iq_d_rb;
                let dn_w = independent_dequant_iq2_xxs_f64(&iq_down_all[dn_off..dn_off + iq_d_rb], nb_ff);
                oracle_iq[t * d + r] += (wt as f64) * dot_f64_with_q8k(&dn_w, &mid_q8);
                for &(k, wt_bd) in &ties {
                    tie_slack_iq[t * d + r] += wt_bd * dn_w[k].abs();
                }
            }
        }
    }
    for idx in 0..b * d {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            9,
            "DSpark IQ2_XXS_R4 layer MoE vs independent f64 IQ2_XXS SwiGLU oracle",
            out_r4_iq[idx] as f64,
            oracle_iq[idx],
            5e-3 + tie_slack_iq[idx],
            5e-3,
        )?;
    }
    Ok(7)
}

fn oracle_repack_q2_k_r4(raw: &[u8], nrows: usize, nb: usize) -> Vec<BlockQ2KR4> {
    let row_bytes = nb * BLOCK_Q2_K_BYTES;
    let n_groups = (nrows + 3) / 4;
    let mut out = vec![BlockQ2KR4::default(); n_groups * nb];
    for rg in 0..n_groups {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        for i in 0..nb {
            let mut b = BlockQ2KR4::default();
            for k in 0..valid_k {
                let off = (r_base + k) * row_bytes + i * BLOCK_Q2_K_BYTES;
                b.scales[k].copy_from_slice(&raw[off..off + 16]);
                let qs = &raw[off + 16..off + 80];
                for l in 0..32 {
                    let a = qs[l];
                    let c = qs[32 + l];
                    b.q2[k][l] =
                        (a & 0x03) | ((a & 0x30) >> 2) | ((c & 0x03) << 4) | ((c & 0x30) << 2);
                    b.q2[k][32 + l] =
                        ((a & 0x0C) >> 2) | ((a & 0xC0) >> 4) | ((c & 0x0C) << 2) | (c & 0xC0);
                }
                b.d[k] = u16::from_le_bytes([raw[off + 80], raw[off + 81]]);
                b.dmin[k] = u16::from_le_bytes([raw[off + 82], raw[off + 83]]);
            }
            out[rg * nb + i] = b;
        }
    }
    out
}

pub(super) fn run_dsv41_w3_fused_2row_and_q2k_r4_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w3_fused_2row_and_q2k_r4_avx2_diff";
    let mut rng = SimRng::new(seed ^ 0xD543_000B);
    let mut checks = 0u64;

    let q2_nrows_list: &[usize] = if exhaustive {
        &[1, 3, 4, 5, 7, 8, 12, 16]
    } else {
        &[1, 3, 5, 8]
    };
    let q2_nb_list: &[usize] = if exhaustive { &[1, 2, 4, 8] } else { &[1, 4] };
    for &nrows in q2_nrows_list {
        for &nb in q2_nb_list {
            let raw = make_random_q2_k_bytes(nrows, nb, &mut rng);
            let got = repack_q2_k_r4_safe(&raw, nrows, nb);
            let exp = oracle_repack_q2_k_r4(&raw, nrows, nb);
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((nrows << 8) | nb) as u64,
                got.len() == exp.len()
                    && got.iter().zip(&exp).all(|(g, e)| {
                        g.q2 == e.q2 && g.scales == e.scales && g.d == e.d && g.dmin == e.dmin
                    }),
                "AVX2 repack_q2_k_r4_safe matches independent scalar BlockQ2KR4 oracle bit-for-bit including zeroed tail lanes",
                || format!("nrows={nrows} nb={nb} got_len={} exp_len={}", got.len(), exp.len()),
            )?;
        }
    }
    checks += 1;

    if is_heavy {
        for &nb in &[1usize, 2, 8] {
            let k = nb * QK_K;
            let mut ys = vec![vec![BlockQ8K::default(); nb]; 5];
            for t in 0..5 {
                let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.1)).collect();
                quantize_row_q8_k(&x, &mut ys[t]);
            }
            let y_refs: Vec<&[BlockQ8K]> = ys.iter().map(|v| v.as_slice()).collect();
            let mut y_packed = vec![BlockQ8K::default(); nb * 5];
            for i in 0..nb {
                for t in 0..5 {
                    y_packed[i * 5 + t] = ys[t][i];
                }
            }
            for &nrows in &[1usize, 4, 7] {
                let row_bytes = nb * BLOCK_Q2_K_BYTES;
                let raw = make_random_q2_k_bytes(nrows, nb, &mut rng);
                let r4 = repack_q2_k_r4_safe(&raw, nrows, nb);
                let mut out_r4 = vec![0.0f32; 5 * nrows];
                matmul_q2_k_r4_packed_safe(&r4, nb, 0, nrows, &y_packed, 5, &mut out_r4, nrows);
                for r in 0..nrows {
                    let mut ref_row = [0.0f32; 5];
                    dot_q2_k_q8_k_mt_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &y_refs,
                        &mut ref_row,
                    );
                    for t in 0..5 {
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((nb << 12) | (nrows << 6) | (t * nrows + r)) as u64,
                            "Q2_K_R4 AVX2-repacked matmul vs scalar across short and long nb",
                            out_r4[t * nrows + r] as f64,
                            ref_row[t] as f64,
                            1e-4,
                            1e-4,
                        )?;
                    }
                }
            }
        }
        checks += 1;

        let nb = 4usize;
        let n = nb * QK_K;
        let max_m = 12usize;
        let mut y_vecs = Vec::with_capacity(max_m);
        for _ in 0..max_m {
            let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.4)).collect();
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_vecs.push(q);
        }

        let nrows = 9usize;
        let m_list: &[usize] = if exhaustive {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 12]
        } else {
            &[1, 2, 3, 5, 8, 9]
        };
        let ranges: [(usize, usize); 7] = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 4),
            (1, 6),
            (2, 9),
            (0, 9),
        ];

        for ty in [
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ1_M,
        ] {
            let (mat, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
            let mut scalar_ref = vec![0.0f32; max_m * nrows];
            for t in 0..max_m {
                for r in 0..nrows {
                    let row = &mat[r * rb..(r + 1) * rb];
                    scalar_ref[t * nrows + r] = match ty {
                        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                        GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &y_vecs[t]),
                        GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &y_vecs[t]),
                        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                        _ => unreachable!(),
                    };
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
                matmul_rows_mt(ty, &mat, rb, 0, nrows, &y_refs, &mut out_mt, nrows);

                for &(r0, r1) in &ranges {
                    let mut out_pack = vec![-777.0f32; m * nrows];
                    matmul_rows_packed(ty, &mat, rb, r0, r1, &packed, nb, m, &mut out_pack, nrows);
                    for t in 0..m {
                        for r in 0..nrows {
                            let idx = t * nrows + r;
                            if (r0..r1).contains(&r) {
                                check_close_f64(
                                    SUITE,
                                    scenario,
                                    seed,
                                    ((m << 10) | (r0 << 6) | (r1 << 3) | r) as u64,
                                    &format!("{ty:?} 2-row fused matmul_rows_packed vs scalar"),
                                    out_pack[idx] as f64,
                                    scalar_ref[idx] as f64,
                                    1e-4,
                                    1e-4,
                                )?;
                                check_close_f64(
                                    SUITE,
                                    scenario,
                                    seed,
                                    ((m << 10) | (r0 << 6) | (r1 << 3) | r) as u64,
                                    &format!("{ty:?} 2-row fused matmul_rows_packed vs matmul_rows_mt"),
                                    out_pack[idx] as f64,
                                    out_mt[idx] as f64,
                                    1e-4,
                                    1e-4,
                                )?;
                            } else {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    ((m << 10) | idx) as u64,
                                    out_pack[idx] == -777.0,
                                    "2-row fused matmul_rows_packed never clobbers rows outside [row_start..row_end)",
                                    || format!("{ty:?} m={m} range={r0}..{r1} t={t} r={r} got={}", out_pack[idx]),
                                )?;
                            }
                        }
                    }
                }
            }
            checks += 2;
        }
    }

    Ok(checks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Dsv41Mt2RowKernel {
    SplitK,
    Mt1Row,
    Mt2Rows,
    M1Only,
}

fn oracle_dsv41_target_q5k_dispatch(m: usize, n_out: usize) -> (Dsv41Mt2RowKernel, u32) {
    if m == 1 {
        (Dsv41Mt2RowKernel::M1Only, ((n_out + 7) / 8) as u32)
    } else if n_out <= 2048 {
        (Dsv41Mt2RowKernel::SplitK, n_out as u32)
    } else if (2..=5).contains(&m) {
        (Dsv41Mt2RowKernel::Mt2Rows, ((n_out + 7) / 8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, ((n_out + 3) / 4) as u32)
    }
}

fn oracle_dsv41_q8_soa_dispatch(m: usize, n_out: usize) -> (Dsv41Mt2RowKernel, u32) {
    if m == 1 {
        (Dsv41Mt2RowKernel::M1Only, ((n_out + 7) / 8) as u32)
    } else if (2..=5).contains(&m) && n_out >= 2048 {
        (Dsv41Mt2RowKernel::Mt2Rows, ((n_out + 7) / 8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, ((n_out + 3) / 4) as u32)
    }
}

fn oracle_dsv41_grouped_q5k_dispatch(
    sub_m: usize,
    ng: usize,
    out_g: usize,
) -> (Dsv41Mt2RowKernel, u32) {
    let total = ng * out_g;
    if sub_m == 1 {
        (
            Dsv41Mt2RowKernel::M1Only,
            ((ng * ((out_g + 1) / 2) + 3) / 4) as u32,
        )
    } else if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {
        (Dsv41Mt2RowKernel::Mt2Rows, ((total + 7) / 8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, ((total + 3) / 4) as u32)
    }
}

fn oracle_dspark_q5k_dispatch(m: usize, n_out: usize) -> (Dsv41Mt2RowKernel, u32) {
    if (2..=5).contains(&m) && n_out >= 2048 {
        (Dsv41Mt2RowKernel::Mt2Rows, ((n_out + 7) / 8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, ((n_out + 3) / 4) as u32)
    }
}

fn parse_const_u64_from_src(src: &str, const_name: &str) -> Option<u64> {
    let pat = format!("const {const_name}: u64 = ");
    let pos = src.find(&pat)?;
    let tail = &src[pos + pat.len()..];
    let end = tail.find(';')?;
    let digits: String = tail[..end].chars().filter(|&c| c != '_').collect();
    digits.trim().parse::<u64>().ok()
}

fn make_extreme_q8k_block(mode: usize, d: f32) -> BlockQ8K {
    let mut blk = BlockQ8K::default();
    blk.d = d;
    for i in 0..QK_K {
        let v: i8 = match mode % 4 {
            0 => 127,
            1 => -128,
            2 => if (i & 1) == 0 { 127 } else { -128 },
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

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_synthetic_micaquant_dspark_gguf(guard: &TempFileGuard) -> Result<(), SimFailure> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());

    let mut tensor_specs: Vec<(String, Vec<u64>, u32, usize)> = vec![
        ("fc.weight".into(), vec![256, 16], 14, 16 * 210),
        ("enc.output_norm.weight".into(), vec![16], 0, 64),
        ("output_norm.weight".into(), vec![16], 0, 64),
        ("markov_w1.weight".into(), vec![8, 64], 30, 8 * 64 * 2),
        ("markov_w2.weight".into(), vec![8, 64], 30, 8 * 64 * 2),
        ("conf_proj.weight".into(), vec![24], 0, 24 * 4),
    ];
    for il in 0..3 {
        for (suf, ty, nelem, nb) in [
            ("attn_norm.weight", 0u32, 16u64, 64usize),
            ("attn_sinks.weight", 0, 4, 16),
            ("attn_q_a.weight", 8, 32, 34),
            ("attn_q_a_norm.weight", 0, 16, 64),
            ("attn_q_b.weight", 14, 256, 210),
            ("attn_kv.weight", 8, 32, 34),
            ("attn_kv_a_norm.weight", 0, 16, 64),
            ("attn_output_a.weight", 14, 256, 210),
            ("attn_output_b.weight", 14, 256, 210),
            ("hc_attn_fn.weight", 0, 16, 64),
            ("hc_attn_base.weight", 0, 4, 16),
            ("hc_attn_scale.weight", 0, 4, 16),
            ("hc_ffn_fn.weight", 0, 16, 64),
            ("hc_ffn_base.weight", 0, 4, 16),
            ("hc_ffn_scale.weight", 0, 4, 16),
            ("ffn_norm.weight", 0, 16, 64),
            ("ffn_gate_inp.weight", 0, 16, 64),
            ("exp_probs_b.bias", 0, 4, 16),
            ("ffn_gate_shexp.weight", 14, 256, 210),
            ("ffn_up_shexp.weight", 14, 256, 210),
            ("ffn_down_shexp.weight", 8, 32, 34),
            ("ffn_gate_exps.weight", 16, 256, 66),
            ("ffn_up_exps.weight", 16, 256, 66),
            ("ffn_down_exps.weight", 16, 256, 66),
        ] {
            tensor_specs.push((format!("blk.{il}.{suf}"), vec![nelem], ty, nb));
        }
    }

    buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
    buf.extend_from_slice(&5u64.to_le_bytes());

    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash");
    write_gguf_str(&mut buf, "dflash.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash.block_size");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash.target_layers");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    for l in [37u32, 38, 39] {
        buf.extend_from_slice(&l.to_le_bytes());
    }
    write_gguf_str(&mut buf, "tokenizer.ggml.mask_token_id");
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&DSPARK_NOISE_TOKEN_ID.to_le_bytes());

    let mut rel_off = 0usize;
    for (name, dims, ty, nb) in &tensor_specs {
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off = (rel_off + nb + 31) & !31;
    }

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad + rel_off, 0u8);

    let mut f = std::fs::File::create(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, "micaquant_dspark_manifest", 0, 0, "create synthetic micaquant gguf", e.to_string())
    })?;
    f.write_all(&buf).map_err(|e| {
        SimFailure::new(SUITE, "micaquant_dspark_manifest", 0, 0, "write synthetic micaquant gguf", e.to_string())
    })?;
    Ok(())
}

pub(super) fn run_dsv41_w6_pure(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<(u64, Option<SimRng>), SimFailure> {
    let scenario = "dsv41_w6_dspark_lut4_direct2bit_m5_and_2row_dispatch_diff";
    let mut rng = SimRng::new(seed ^ 0xD546_C402);
    let mut checks = 0u64;

    if exhaustive {
        let dspark_src = concat!(
            include_str!("../../../ti-dsv41/src/dspark/q2k_kernels.rs"),
            include_str!("../../../ti-dsv41/src/dspark/runner/mod.rs"),
            include_str!("../../../ti-dsv41/src/dspark/runner/ops.rs"),
        );
        let decode_src = include_str!("../../../ti-dsv41/src/runtime/decode.rs");
        let init_src = include_str!("../../../ti-dsv41/src/runtime/init.rs");
        let mod_src = include_str!("../../../ti-dsv41/src/runtime/mod.rs");
        let cu_src = ti_dsv41::ptx::DSV41_CUDA_SRC;

        let parsed_budget = parse_const_u64_from_src(dspark_src, "DSPARK_PRELOAD_SYNC_BUDGET_MS");
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            parsed_budget == Some(8_750)
                && parsed_budget.unwrap_or(u64::MAX) < 9_000,
            "DSPARK_PRELOAD_SYNC_BUDGET_MS equals exact 8750 ms (< 9000 ms startup gate)",
            || format!("parsed_budget={parsed_budget:?}"),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            dspark_src.contains("static LANE_OFF_LUT4: Align64")
                && dspark_src.contains("fn eval_q2k_r4_row_mt_m2")
                && dspark_src.contains("fn eval_q2k_r4_row_mt_lut4")
                && dspark_src.contains("fn hsum1_ymm_i32")
                && dspark_src.contains("if M == 5 {")
                && dspark_src.contains("0x0302_0100u32 as i32")
                && dspark_src.contains("_mm512_ternarylogic_epi32::<0xEA>")
                && dspark_src.contains("else if (2..=5).contains(&m) && n >= 2048")
                && dspark_src.contains("if (2..=5).contains(&m) && n >= 2048")
                && dspark_src.contains("gemv_q8_0_soa_q8_1_mt_2rows")
                && dspark_src.contains("gemv_q5_k_q8_1_mt_2rows"),
            "dspark.rs contains AVX-512 LUT4, direct-2bit M=1/2, fast M==5, and M=2..5 2-row dispatch paths",
            || "missing Wave-6 dspark.rs kernel or dispatch markers".to_string(),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            decode_src.contains("else if (2..=5).contains(&m) {\n                    (&self.kernels.gemv_q5_k_q8_1_mt_2rows, div_ceil(w.n_out, 8))")
                && decode_src.contains("if (2..=5).contains(&m) && w.n_out >= 2048 {\n                        (&self.kernels.gemv_q8_0_soa_q8_1_mt_2rows, div_ceil(w.n_out, 8))")
                && decode_src.contains("else if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {\n                    self.kernels.grouped_gemv_q5_k_q8_1_mt_2rows.launch(\n                        (div_ceil(ng * out_g, 8), 1, 1),")
                && init_src.contains("m.function(\"k_gemv_q5_k_q8_1_mt_2rows\")?")
                && init_src.contains("m.function(\"k_gemv_q8_0_soa_q8_1_mt_2rows\")?")
                && init_src.contains("m.function(\"k_grouped_gemv_q5_k_q8_1_mt_2rows\")?")
                && mod_src.contains("gemv_q5_k_q8_1_mt_2rows: CudaFunction,")
                && mod_src.contains("gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,")
                && mod_src.contains("grouped_gemv_q5_k_q8_1_mt_2rows: CudaFunction,")
                && cu_src.contains("__global__ void __launch_bounds__(128, 4) k_gemv_q5_k_q8_1_mt_2rows(")
                && cu_src.contains("__global__ void __launch_bounds__(128, 4) k_gemv_q8_0_soa_q8_1_mt_2rows(")
                && cu_src.contains("__global__ void __launch_bounds__(128, 4) k_grouped_gemv_q5_k_q8_1_mt_2rows("),
            "target DSv4.1 runtime and dsv41_sm75.cu pin all 3 M=2..5 2-row kernels with __launch_bounds__(128, 4)",
            || "missing Wave-6 target 2-row kernel or launch_bounds contract".to_string(),
        )?;

        let r4_cache_src = include_str!("../../../ti-dsv41/src/dspark/r4_cache.rs");
        let draft_src = include_str!("../../../ti-dsv41/src/dspark/runner/draft.rs");
        let cfg_iq2_off = include_str!("../../../../configs/dsv41-1214-iq2xxs-off.json");
        let cfg_iq2_hyb = include_str!("../../../../configs/dsv41-1214-iq2xxs-hybrid.json");
        let cfg_iq2_ms4 = include_str!("../../../../configs/dsv41-1214-iq2xxs-hybrid-ms4.json");
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            r4_cache_src.contains("Iq2Xxs,")
                && r4_cache_src.contains("repack_iq2_xxs_dspark_r4_range(")
                && r4_cache_src.contains("BLOCK_IQ2_XXS_DSPARK_R4_BYTES")
                && r4_cache_src.contains("unsafe fn dpwssd_epi32(")
                && r4_cache_src.contains("unsafe fn gather8<const GATHER: bool>(")
                && r4_cache_src.contains("unsafe fn xor_q8k_bias_one_avx512(")
                && r4_cache_src.contains("struct Align64AtomicU8(")
                && r4_cache_src.contains("const CHUNK_GU_FULL: usize = QK_K;")
                && dspark_src.contains("BlockIq2XxsDsparkR4")
                && dspark_src.contains("rt.vcache.per_layer_pinned_counts()")
                && dspark_src.contains("rt.moe.non_vram_r4_footprint_bytes(&per_layer_pinned)")
                && dspark_src.contains("m.function(\"k_grouped_gemv_q6_k_q8_1_mt_2rows\")?")
                && dspark_src.contains("m.function(\"k_grouped_gemv_q6_k_q8_1\")?")
                && dspark_src.contains("m.function(\"k_gemv_q6_k_q8_1_m1_splitk\")?")
                && dspark_src.contains("m.function(\"k_dequant_q6_k_f16\")?")
                && dspark_src.contains("matches!(lyr.wq_b.ty, GgmlType::Q8_0 | GgmlType::Q5_K | GgmlType::Q6_K)")
                && draft_src.contains("self.kernels.dequant_q6_k_f16.launch(")
                && draft_src.contains("Self::can_reach_live_roi_from_step(")
                && draft_src.contains("} else if use_lazy_head {")
                && cfg_iq2_off.contains("\"TI_DSV41_BACKING_STORAGE\": \"${TI_DSV41_BACKING_STORAGE:-dax}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_R4_ZONE_A_RESERVE_MIB\": \"${TI_DSV41_R4_ZONE_A_RESERVE_MIB:-3072}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_R4_PREWARM_MS\": \"${TI_DSV41_R4_PREWARM_MS:-60000}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_VRAM_CAP_MIB\": \"${TI_DSV41_VRAM_CAP_MIB:-21150}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_VCACHE_PIN_HOT_FRAC\": \"${TI_DSV41_VCACHE_PIN_HOT_FRAC:-0.0}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_VCACHE_ADMIT_MIN\": \"${TI_DSV41_VCACHE_ADMIT_MIN:-1.5}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_VCACHE_MAX_SWAPS\": \"${TI_DSV41_VCACHE_MAX_SWAPS:-4}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_VCACHE_EMA_DECAY\": \"${TI_DSV41_VCACHE_EMA_DECAY:-0.985}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_DECODE_MT_PCIE_FRAC\": \"${TI_DSV41_DECODE_MT_PCIE_FRAC:-0.0}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_R4_IQ1M_NOLUT\": \"${TI_DSV41_R4_IQ1M_NOLUT:-0}\"")
                && cfg_iq2_off.contains("\"TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS\": \"${TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS:-0}\"")
                && cfg_iq2_off.contains("/optane-pool/dsv41-1214-iq2xxs-expert-profile.bin")
                && cfg_iq2_off.contains("\"--max-slots\", \"4\"")
                && cfg_iq2_hyb.contains("DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf")
                && cfg_iq2_hyb.contains("\"TI_DSV41_R4_ZONE_A_RESERVE_MIB\": \"${TI_DSV41_R4_ZONE_A_RESERVE_MIB:-3072}\"")
                && cfg_iq2_hyb.contains("\"TI_DSV41_R4_DSPARK_RESERVE_MIB\": \"${TI_DSV41_R4_DSPARK_RESERVE_MIB:-4096}\"")
                && cfg_iq2_hyb.contains("\"TI_DSV41_R4_IQ1M_NOLUT\": \"${TI_DSV41_R4_IQ1M_NOLUT:-0}\"")
                && cfg_iq2_hyb.contains("\"TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS\": \"${TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS:-0}\"")
                && cfg_iq2_hyb.contains("/optane-pool/dsv41-1214-iq2xxs-expert-profile.bin")
                && cfg_iq2_hyb.contains("\"TI_DSV41_VCACHE_PIN_HOT_FRAC\": \"${TI_DSV41_VCACHE_PIN_HOT_FRAC:-0.0}\"")
                && cfg_iq2_hyb.contains("\"TI_DSV41_VCACHE_MAX_SWAPS\": \"${TI_DSV41_VCACHE_MAX_SWAPS:-4}\"")
                && cfg_iq2_hyb.contains("\"TI_DSV41_VCACHE_EMA_DECAY\": \"${TI_DSV41_VCACHE_EMA_DECAY:-0.985}\"")
                && cfg_iq2_hyb.contains("\"TI_DSV41_DECODE_MT_PCIE_FRAC\": \"${TI_DSV41_DECODE_MT_PCIE_FRAC:-0.0}\"")
                && cfg_iq2_hyb.contains("\"TI_DSV41_DSPARK_PROFILE\": \"${TI_DSV41_DSPARK_PROFILE:-1}\"")
                && cfg_iq2_hyb.contains("\"--max-slots\", \"1\"")
                && cfg_iq2_ms4.contains("DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf")
                && cfg_iq2_ms4.contains("\"TI_DSV41_R4_ZONE_A_RESERVE_MIB\": \"${TI_DSV41_R4_ZONE_A_RESERVE_MIB:-3072}\"")
                && cfg_iq2_ms4.contains("\"TI_DSV41_R4_IQ1M_NOLUT\": \"${TI_DSV41_R4_IQ1M_NOLUT:-0}\"")
                && cfg_iq2_ms4.contains("\"TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS\": \"${TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS:-0}\"")
                && cfg_iq2_ms4.contains("/optane-pool/dsv41-1214-iq2xxs-expert-profile.bin")
                && cfg_iq2_ms4.contains("\"TI_DSV41_VCACHE_PIN_HOT_FRAC\": \"${TI_DSV41_VCACHE_PIN_HOT_FRAC:-0.0}\"")
                && cfg_iq2_ms4.contains("\"TI_DSV41_VCACHE_MAX_SWAPS\": \"${TI_DSV41_VCACHE_MAX_SWAPS:-4}\"")
                && cfg_iq2_ms4.contains("\"TI_DSV41_VCACHE_EMA_DECAY\": \"${TI_DSV41_VCACHE_EMA_DECAY:-0.985}\"")
                && cfg_iq2_ms4.contains("\"TI_DSV41_DECODE_MT_PCIE_FRAC\": \"${TI_DSV41_DECODE_MT_PCIE_FRAC:-0.0}\"")
                && cfg_iq2_ms4.contains("\"TI_DSV41_DSPARK_PROFILE\": \"${TI_DSV41_DSPARK_PROFILE:-1}\"")
                && cfg_iq2_ms4.contains("\"--max-slots\", \"4\""),
            "Wave D5..D9 pins 512-bit BlockIq2XxsDsparkR4, L1-direct Stage-1, pinned-budget sync, multi-step live-ROI pruning, native IQ2_XXS profile, NOLUT=0 default, and P1_PIN00 configs",
            || "missing Wave D5..D9 DSpark IQ2_XXS/Q6_K or H1 Path A config contract".to_string(),
        )?;

        let mq_guard = TempFileGuard::new("dspark_micaquant_iq2xxs", seed, "gguf");
        build_synthetic_micaquant_dspark_gguf(&mq_guard)?;
        let mq_gguf = GgufModel::open(mq_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 4, "open synthetic micaquant gguf", e.to_string())
        })?;
        let mq_cfg = Dspark1017Config::from_gguf(&mq_gguf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 4, "Dspark1017Config::from_gguf micaquant", e.to_string())
        })?;
        let mq_man = DsparkGgufManifest::from_gguf(&mq_gguf, &mq_cfg).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 4, "DsparkGgufManifest::from_gguf micaquant", e.to_string())
        })?;
        let mib_woa_f16 = estimate_dspark_vram_reserve_mib_with_flags(mq_guard.path(), 0, true).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 4, "estimate_dspark_vram_reserve_mib_with_flags true", e.to_string())
        })?;
        let mib_woa_raw = estimate_dspark_vram_reserve_mib_with_flags(mq_guard.path(), 0, false).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 4, "estimate_dspark_vram_reserve_mib_with_flags false", e.to_string())
        })?;
        let layers_ok = mq_man.layers.len() == 3
            && mq_man.layers.iter().all(|l| {
                l.wo_a.ggml_type == GgmlType::Q6_K
                    && l.wo_b.ggml_type == GgmlType::Q6_K
                    && l.wq_b.ggml_type == GgmlType::Q6_K
                    && l.ffn_gate_shexp.ggml_type == GgmlType::Q6_K
                    && l.ffn_up_shexp.ggml_type == GgmlType::Q6_K
                    && l.wq_a.ggml_type == GgmlType::Q8_0
                    && l.wkv.ggml_type == GgmlType::Q8_0
                    && l.ffn_down_shexp.ggml_type == GgmlType::Q8_0
                    && l.ffn_gate_exps.ggml_type == GgmlType::IQ2_XXS
                    && l.ffn_up_exps.ggml_type == GgmlType::IQ2_XXS
                    && l.ffn_down_exps.ggml_type == GgmlType::IQ2_XXS
            });
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            mq_man.fc.ggml_type == GgmlType::Q6_K
                && mq_man.markov_w1.ggml_type == GgmlType::BF16
                && mq_man.markov_w2.ggml_type == GgmlType::BF16
                && mq_man.routed_quant_type == GgmlType::IQ2_XXS
                && layers_ok
                && mib_woa_f16 == mib_woa_raw
                && (80..2048).contains(&mib_woa_f16),
            "78-tensor MicaQuant DSpark-MRE-IQ2_XXS (16 Q6_K + 9 Q8_0 + 42 F32 + 2 BF16 + 9 IQ2_XXS) manifest and zero-woa-f16 VRAM reserve exact",
            || format!("routed={:?} fc={:?} mib={mib_woa_f16}/{mib_woa_raw}", mq_man.routed_quant_type, mq_man.fc.ggml_type),
        )?;

        for &(ng, out_g) in &[(1usize, 1usize), (4, 3), (8, 1024), (8, 1025), (16, 128)] {
            let total = ng * out_g;
            let pairs_per_group = (out_g + 1) >> 1;
            let grid_x = (ng * pairs_per_group + 3) / 4;
            let mut seen = vec![0u8; total];
            let mut bounds_ok = true;
            for bx in 0..grid_x {
                for warp in 0..4usize {
                    let pair_idx = bx * 4 + warp;
                    if pair_idx >= ng * pairs_per_group {
                        continue;
                    }
                    let g = pair_idx / pairs_per_group;
                    let row0 = (pair_idx - g * pairs_per_group) * 2;
                    let has1 = row0 + 1 < out_g;
                    let idx0 = g * out_g + row0;
                    if idx0 >= total {
                        bounds_ok = false;
                    } else {
                        seen[idx0] += 1;
                    }
                    if has1 {
                        let idx1 = idx0 + 1;
                        if idx1 >= total || (idx1 / out_g) != g {
                            bounds_ok = false;
                        } else {
                            seen[idx1] += 1;
                        }
                    }
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                5 + ((ng << 12) | out_g) as u64,
                bounds_ok && seen.iter().all(|&c| c == 1),
                "grouped_gemv_q6_k_q8_1_mt_2rows bijects 0..ng*out_g including odd out_g with zero cross-group straddle",
                || format!("ng={ng} out_g={out_g} grid_x={grid_x} bounds_ok={bounds_ok}"),
            )?;
        }

        fn oracle_decode_bf16_f64(bits: u16) -> f64 {
            let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
            let exp = ((bits >> 7) & 0xFF) as i32;
            let frac = (bits & 0x7F) as u32;
            if exp == 255 {
                if frac == 0 {
                    sign * f64::INFINITY
                } else {
                    f64::NAN
                }
            } else if exp == 0 {
                sign * (frac as f64) * 2.0f64.powi(-133)
            } else {
                sign * (1.0 + (frac as f64) / 128.0) * 2.0f64.powi(exp - 127)
            }
        }
        fn oracle_decode_f16_f64(bits: u16) -> f64 {
            let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
            let exp = ((bits >> 10) & 0x1F) as i32;
            let frac = (bits & 0x03FF) as u32;
            if exp == 31 {
                if frac == 0 {
                    sign * f64::INFINITY
                } else {
                    f64::NAN
                }
            } else if exp == 0 {
                sign * (frac as f64) * 2.0f64.powi(-24)
            } else {
                sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
            }
        }
        let mut all_bf16 = Vec::with_capacity(65_536 * 2);
        for bf in 0u32..65_536 {
            all_bf16.extend_from_slice(&(bf as u16).to_le_bytes());
        }
        let mut all_f16 = vec![0xA5u8; 17];
        repack_bf16_to_f16_into(&all_bf16, &mut all_f16);
        const F16_MIN_NORMAL: f64 = 1.0 / 16_384.0;
        const F16_MIN_SUBNORMAL: f64 = 1.0 / 16_777_216.0;
        let mut bf16_all_ok = all_f16.len() == all_bf16.len();
        let mut first_bad: Option<(u16, u16)> = None;
        if bf16_all_ok {
            for bf in 0u32..65_536 {
                let bf_u16 = bf as u16;
                let idx = bf as usize;
                let got_h = u16::from_le_bytes([all_f16[2 * idx], all_f16[2 * idx + 1]]);
                let bf_neg = (bf_u16 & 0x8000) != 0;
                let h_neg = (got_h & 0x8000) != 0;
                let src = oracle_decode_bf16_f64(bf_u16);
                let dst = oracle_decode_f16_f64(got_h);
                let ok = if src.is_nan() {
                    dst.is_nan() && (got_h & 0x7C00) == 0x7C00 && (got_h & 0x03FF) != 0
                } else if src.is_infinite() {
                    h_neg == bf_neg && dst.is_infinite() && dst.is_sign_negative() == bf_neg
                } else if src.abs() > 65_504.0 {
                    h_neg == bf_neg
                        && dst.is_finite()
                        && dst == if bf_neg { -65_504.0 } else { 65_504.0 }
                        && (got_h & 0x7FFF) == 0x7BFF
                } else if src.abs() >= F16_MIN_NORMAL {
                    h_neg == bf_neg && dst == src
                } else if src.abs() >= F16_MIN_SUBNORMAL {
                    let sub_mag = (src.abs() * 16_777_216.0).floor() / 16_777_216.0;
                    h_neg == bf_neg && dst == if bf_neg { -sub_mag } else { sub_mag }
                } else {
                    h_neg == bf_neg && (got_h & 0x7FFF) == 0
                };
                if !ok {
                    bf16_all_ok = false;
                    first_bad = Some((bf_u16, got_h));
                    break;
                }
            }
        }
        repack_bf16_to_f16_into(&[], &mut all_f16);
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            bf16_all_ok && all_f16.is_empty(),
            "repack_bf16_to_f16_into matches independent pure-f64 IEEE-754 oracle across all 65536 BF16 bit patterns (normal, subnormal, +-65504 clamp, +-Inf, NaN, +-0) and empty resize",
            || format!("bf16_all_ok={bf16_all_ok} first_bad={first_bad:?} empty_len={}", all_f16.len()),
        )?;
        checks += 7;
    }

    {
        let mut lut4_algebra_ok = true;
        for sc in 0u32..16 {
            let word = sc.wrapping_mul(0x0302_0100u32);
            let bytes = word.to_le_bytes();
            for q in 0u32..4 {
                if bytes[q as usize] as u32 != q * sc {
                    lut4_algebra_ok = false;
                }
            }
        }
        let mut ternlog_ok = true;
        for a in 0u8..2 {
            for b in 0u8..2 {
                for c in 0u8..2 {
                    let bit_idx = (a << 2) | (b << 1) | c;
                    let got = (0xEAu8 >> bit_idx) & 1;
                    let exp = (a & b) | c;
                    if got != exp {
                        ternlog_ok = false;
                    }
                }
            }
        }
        let max_direct2b_dp = 4i32 * 3 * 128;
        let max_lut4_lane = 4i32 * (3 * 15) * 128;
        let max_lut4_sum = max_lut4_lane * 4;
        let non_sat_ok = max_direct2b_dp <= i16::MAX as i32
            && -max_direct2b_dp >= i16::MIN as i32
            && max_lut4_sum < i32::MAX / 256;
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            lut4_algebra_ok && ternlog_ok && non_sat_ok,
            "AVX-512 LUT4 byte-mul, vpternlogd 0xEA=(a&b)|c, and direct-2bit i16 non-saturation bounds hold exactly",
            || format!("lut4={lut4_algebra_ok} ternlog={ternlog_ok} nonsat={non_sat_ok}"),
        )?;
        checks += 1;
    }

    let nb_list: &[usize] = if exhaustive {
        &[1, 2, 5, 6]
    } else if is_heavy {
        &[1, 5]
    } else {
        &[2]
    };
    let nrows_list: &[usize] = if exhaustive {
        &[1, 2, 3, 4, 5, 7, 9, 13]
    } else if is_heavy {
        &[3, 5, 13]
    } else {
        &[5]
    };

    for &nb in nb_list {
        let k = nb * QK_K;
        let mut ys = vec![vec![BlockQ8K::default(); nb]; 8];
        for t in 0..8 {
            let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.3)).collect();
            quantize_row_q8_k(&x, &mut ys[t]);
        }

        for &nrows in nrows_list {
            let row_bytes = nb * BLOCK_Q2_K_BYTES;
            let raw = make_random_q2_k_bytes(nrows, nb, &mut rng);
            let r4 = repack_q2_k_r4_safe(&raw, nrows, nb);
            let mut f64_ref = vec![0.0f64; 8 * nrows];
            for r in 0..nrows {
                let w_f64 =
                    independent_dequant_q2_k_f64(&raw[r * row_bytes..(r + 1) * row_bytes], nb);
                for t in 0..8 {
                    f64_ref[t * nrows + r] = dot_f64_with_q8k(&w_f64, &ys[t]);
                }
            }

            let mut out_m1_t4 = vec![0.0f32; nrows];
            matmul_q2_k_r4_packed_safe(&r4, nb, 0, nrows, &ys[4], 1, &mut out_m1_t4, nrows);
            let mut out_m5_saved = vec![0.0f32; nrows];

            for m in 1usize..=8 {
                let mut y_packed = vec![BlockQ8K::default(); nb * m];
                for i in 0..nb {
                    for t in 0..m {
                        y_packed[i * m + t] = ys[t][i];
                    }
                }
                let y_refs: Vec<&[BlockQ8K]> = ys[..m].iter().map(|v| v.as_slice()).collect();
                let mut out_r4 = vec![0.0f32; m * nrows];
                let mut out_sc = vec![0.0f32; m * nrows];
                matmul_q2_k_r4_packed_safe(&r4, nb, 0, nrows, &y_packed, m, &mut out_r4, nrows);
                matmul_q2_k_r4_scalar_safe(&r4, nb, 0, nrows, &y_packed, m, &mut out_sc, nrows);

                for r in 0..nrows {
                    let mut raw_sc = [0.0f32; 8];
                    dot_q2_k_q8_k_mt_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &y_refs,
                        &mut raw_sc[..m],
                    );
                    for t in 0..m {
                        let idx = t * nrows + r;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((nb << 14) | (nrows << 10) | (m << 6) | idx) as u64,
                            "Wave-6 Q2_K_R4 AVX-512 (M=1,2 direct2b / M=3..8 LUT4 / M=5 fast) vs R4 scalar",
                            out_r4[idx] as f64,
                            out_sc[idx] as f64,
                            1e-4,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((nb << 14) | (nrows << 10) | (m << 6) | idx) as u64,
                            "Wave-6 Q2_K_R4 AVX-512 vs raw Q2_K scalar",
                            out_r4[idx] as f64,
                            raw_sc[t] as f64,
                            1e-4,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((nb << 14) | (nrows << 10) | (m << 6) | idx) as u64,
                            "Wave-6 Q2_K_R4 AVX-512 vs independent f64 oracle",
                            out_r4[idx] as f64,
                            f64_ref[idx],
                            1e-3,
                            1e-4,
                        )?;
                    }
                }

                if m == 5 {
                    for r in 0..nrows {
                        let v5 = out_r4[4 * nrows + r];
                        out_m5_saved[r] = v5;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            2000 + r as u64,
                            "fast M==5 hsum1_ymm_i32 token-4 matches direct-2bit M==1 path",
                            v5 as f64,
                            out_m1_t4[r] as f64,
                            1e-4,
                            1e-5,
                        )?;
                    }
                } else if m == 6 {
                    for r in 0..nrows {
                        let v6 = out_r4[4 * nrows + r];
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            2100 + r as u64,
                            "fast M==5 token-4 matches M==6 SIMD sum_hi token-4",
                            out_m5_saved[r] as f64,
                            v6 as f64,
                            1e-5,
                            1e-5,
                        )?;
                    }
                }

                if nrows >= 5 {
                    let r0 = 1usize;
                    let r1 = nrows - 1;
                    let sub_len = r1 - r0;
                    let stride = sub_len + 3;
                    let sentinel = f32::from_bits(0xDEAD_BEEFu32);
                    let mut out_sub = vec![sentinel; m * stride];
                    matmul_q2_k_r4_packed_safe(&r4, nb, r0, r1, &y_packed, m, &mut out_sub, stride);
                    for t in 0..m {
                        for lr in 0..sub_len {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                3000 + ((m << 8) | (t << 4) | lr) as u64,
                                out_sub[t * stride + lr].to_bits()
                                    == out_r4[t * nrows + (r0 + lr)].to_bits(),
                                "Q2_K_R4 unaligned [r0..r1) subrange matches full matmul bit-exact across M=1..=8",
                                || format!("M={m} r0={r0} r1={r1} t={t} lr={lr}"),
                            )?;
                        }
                        for pad in sub_len..stride {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                3500 + ((m << 8) | (t << 4) | pad) as u64,
                                out_sub[t * stride + pad].to_bits() == sentinel.to_bits(),
                                "Q2_K_R4 store_group4 preserves out_stride padding sentinels with zero OOB writes",
                                || format!("M={m} t={t} pad={pad}"),
                            )?;
                        }
                    }
                }
            }
            checks += 2;
        }
    }

    {
        let nb_ext = 2usize;
        let nrows_ext = 6usize;
        let row_bytes = nb_ext * BLOCK_Q2_K_BYTES;
        let mut raw_ext = vec![0u8; nrows_ext * row_bytes];
        let q_pats: [u8; 4] = [0xFF, 0x00, 0xAA, 0x55];
        for r in 0..nrows_ext {
            for b in 0..nb_ext {
                let blk = &mut raw_ext[r * row_bytes + b * BLOCK_Q2_K_BYTES
                    ..r * row_bytes + (b + 1) * BLOCK_Q2_K_BYTES];
                blk[0..16].fill(if (r & 1) == 0 { 0xFF } else { 0xF0 | ((r as u8) & 0x0F) });
                blk[16..80].fill(q_pats[(r + b) % 4]);
                blk[80..82].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
                blk[82..84].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
            }
        }
        let r4_ext = repack_q2_k_r4_safe(&raw_ext, nrows_ext, nb_ext);
        let ys_ext: Vec<Vec<BlockQ8K>> = (0..8)
            .map(|t| {
                (0..nb_ext)
                    .map(|b| make_extreme_q8k_block(t + b, if (t & 1) == 0 { 0.04 } else { -0.03 }))
                    .collect()
            })
            .collect();
        for m in 1usize..=8 {
            let mut y_packed = vec![BlockQ8K::default(); nb_ext * m];
            for i in 0..nb_ext {
                for t in 0..m {
                    y_packed[i * m + t] = ys_ext[t][i];
                }
            }
            let mut out_r4 = vec![0.0f32; m * nrows_ext];
            let mut out_sc = vec![0.0f32; m * nrows_ext];
            matmul_q2_k_r4_packed_safe(&r4_ext, nb_ext, 0, nrows_ext, &y_packed, m, &mut out_r4, nrows_ext);
            matmul_q2_k_r4_scalar_safe(&r4_ext, nb_ext, 0, nrows_ext, &y_packed, m, &mut out_sc, nrows_ext);
            for t in 0..m {
                for r in 0..nrows_ext {
                    let idx = t * nrows_ext + r;
                    let w_f64 = independent_dequant_q2_k_f64(
                        &raw_ext[r * row_bytes..(r + 1) * row_bytes],
                        nb_ext,
                    );
                    let f64_exp = dot_f64_with_q8k(&w_f64, &ys_ext[t]);
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        4000 + ((m << 8) | idx) as u64,
                        "extreme max-scale/max-q2/+-128 Q8K stress test has zero i16/u8 saturation across M=1..=8",
                        out_r4[idx] as f64,
                        out_sc[idx] as f64,
                        1e-4,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        4500 + ((m << 8) | idx) as u64,
                        "extreme Q2_K_R4 stress test matches f64 oracle",
                        out_r4[idx] as f64,
                        f64_exp,
                        1e-3,
                        1e-4,
                    )?;
                }
            }
        }
        checks += 2;
    }

    {
        let iq_nb_list: &[usize] = if exhaustive { &[1, 4] } else { &[2] };
        let iq_nrows_list: &[usize] = if exhaustive {
            &[1, 3, 4, 5, 13]
        } else if is_heavy {
            &[3, 13]
        } else {
            &[5]
        };
        let iq_m_list: &[usize] = if exhaustive || is_heavy {
            &[1, 2, 3, 4, 5, 6, 7, 8]
        } else {
            &[1, 2, 5]
        };
        for &nb in iq_nb_list {
            let k = nb * QK_K;
            let mut ys = vec![vec![BlockQ8K::default(); nb]; 8];
            for t in 0..8 {
                let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.3)).collect();
                quantize_row_q8_k(&x, &mut ys[t]);
            }
            for &nrows in iq_nrows_list {
                let (raw, rb) = make_random_iq_mat(GgmlType::IQ2_XXS, nrows, nb, &mut rng);
                let mut f64_ref = vec![0.0f64; 8 * nrows];
                for r in 0..nrows {
                    let w_f64 = independent_dequant_iq2_xxs_f64(&raw[r * rb..(r + 1) * rb], nb);
                    for t in 0..8 {
                        f64_ref[t * nrows + r] = dot_f64_with_q8k(&w_f64, &ys[t]);
                    }
                }
                for &m in iq_m_list {
                    let mut y_packed = vec![BlockQ8K::default(); nb * m];
                    for i in 0..nb {
                        for t in 0..m {
                            y_packed[i * m + t] = ys[t][i];
                        }
                    }
                    let (out_sc, out_g, out_s) =
                        Dspark1017Runner::eval_iq2_xxs_dspark_r4_kernel_variants(
                            &raw, nrows, nb, &y_packed, m,
                        )
                        .map_err(|e| {
                            SimFailure::new(
                                SUITE,
                                scenario,
                                seed,
                                4700,
                                "eval_iq2_xxs_dspark_r4_kernel_variants",
                                e,
                            )
                        })?;
                    for t in 0..m {
                        for r in 0..nrows {
                            let idx = t * nrows + r;
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                4700 + ((nb << 12) | (nrows << 8) | (m << 4) | (idx & 0xF)) as u64,
                                out_g[idx].to_bits() == out_sc[idx].to_bits()
                                    && out_s[idx].to_bits() == out_sc[idx].to_bits(),
                                "BlockIq2XxsDsparkR4 AVX-512 GATHER=true/false match portable scalar 0-ULP bit-exact across M=1..=8",
                                || {
                                    format!(
                                        "nb={nb} nrows={nrows} m={m} t={t} r={r} sc={} g={} s={}",
                                        out_sc[idx], out_g[idx], out_s[idx]
                                    )
                                },
                            )?;
                            let raw_sc = dot_iq2_xxs_q8_k_scalar(&raw[r * rb..(r + 1) * rb], &ys[t]);
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                4800 + idx as u64,
                                "BlockIq2XxsDsparkR4 matches raw scalar IQ2_XXS dot",
                                out_g[idx] as f64,
                                raw_sc as f64,
                                1e-4,
                                1e-4,
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                4850 + idx as u64,
                                "BlockIq2XxsDsparkR4 matches independent pure-f64 IQ2_XXS oracle",
                                out_g[idx] as f64,
                                f64_ref[idx],
                                1e-3,
                                1e-4,
                            )?;
                        }
                    }
                }
            }
        }
        let nb_ext = 2usize;
        let nrows_ext = 6usize;
        let (raw_ext, rb_ext) = make_random_iq_mat(GgmlType::IQ2_XXS, nrows_ext, nb_ext, &mut rng);
        let ys_ext: Vec<Vec<BlockQ8K>> = (0..8)
            .map(|t| {
                (0..nb_ext)
                    .map(|b| make_extreme_q8k_block(t + b, if (t & 1) == 0 { 0.04 } else { -0.03 }))
                    .collect()
            })
            .collect();
        for m in 1usize..=8 {
            let mut y_packed = vec![BlockQ8K::default(); nb_ext * m];
            for i in 0..nb_ext {
                for t in 0..m {
                    y_packed[i * m + t] = ys_ext[t][i];
                }
            }
            let (out_sc, out_g, out_s) = Dspark1017Runner::eval_iq2_xxs_dspark_r4_kernel_variants(
                &raw_ext, nrows_ext, nb_ext, &y_packed, m,
            )
            .map_err(|e| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    4900,
                    "eval_iq2_xxs_dspark_r4_kernel_variants extreme",
                    e,
                )
            })?;
            for t in 0..m {
                for r in 0..nrows_ext {
                    let idx = t * nrows_ext + r;
                    let w_f64 = independent_dequant_iq2_xxs_f64(
                        &raw_ext[r * rb_ext..(r + 1) * rb_ext],
                        nb_ext,
                    );
                    let f64_exp = dot_f64_with_q8k(&w_f64, &ys_ext[t]);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        4900 + ((m << 6) | idx) as u64,
                        out_g[idx].to_bits() == out_sc[idx].to_bits()
                            && out_s[idx].to_bits() == out_sc[idx].to_bits(),
                        "extreme +-128 Q8K BlockIq2XxsDsparkR4 offset-binary vpmaddubsw has zero i16 saturation across M=1..=8",
                        || format!("m={m} t={t} r={r} sc={} g={} s={}", out_sc[idx], out_g[idx], out_s[idx]),
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        4950 + ((m << 6) | idx) as u64,
                        "extreme +-128 Q8K BlockIq2XxsDsparkR4 matches pure-f64 IQ2_XXS oracle",
                        out_g[idx] as f64,
                        f64_exp,
                        1e-3,
                        1e-4,
                    )?;
                }
            }
        }
        let mut sched = DsparkConfidenceScheduler::regime_b();
        sched.conf_calib = 0.75 + (rng.next_u32() % 41) as f32 * 0.01;
        let t1 = 22.0 + (rng.next_u32() % 25) as f32;
        let mut lc = LiveVerifyCostTracker::new(t1);
        lc.observe_ms(1, t1);
        for m in 2usize..=6 {
            let mult = 1.0 + (m - 1) as f32 * (0.28 + (rng.next_u32() % 28) as f32 * 0.01);
            lc.observe_ms(m, t1 * mult);
        }
        let n_roi_trials = if exhaustive { 128 } else { 32 };
        for trial in 0..n_roi_trials {
            let mut confs = [0.0f32; 5];
            for c in &mut confs {
                *c = (rng.next_u32() % 1001) as f32 * 0.001;
            }
            let (k_full, _) = sched.select_live_post_draft_k(&confs, &lc);
            let mut surv = 1.0f32;
            let mut exp_so_far = 1.0f32;
            let mut stop_at = 5usize;
            for i in 0..5usize {
                let cal_i = (confs[i] * sched.conf_calib).clamp(0.0, 1.0);
                let next_surv = surv * cal_i;
                let ok = if i == 0 {
                    sched.can_reach_live_roi_from_step0(confs[0], 5, &lc)
                } else {
                    Dspark1017Runner::can_reach_live_roi_from_step(exp_so_far, next_surv, i, 5, &lc)
                };
                if !ok {
                    stop_at = i;
                    break;
                }
                surv = next_surv;
                exp_so_far += surv;
            }
            let (k_pruned, _) = sched.select_live_post_draft_k(&confs[..stop_at], &lc);
            check_invariant(
                SUITE,
                scenario,
                seed,
                4980 + trial as u64,
                k_pruned == k_full,
                "multi-step live-ROI early-stop preserves select_live_post_draft_k output exactly",
                || format!("trial={trial} stop_at={stop_at} k_full={k_full} k_pruned={k_pruned} confs={confs:?}"),
            )?;
        }
        checks += 4;
    }

    let heavy_rng = if is_heavy { Some(rng) } else { None };

    const M_GRID: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 16];
    const N_GRID: [usize; 19] = [
        1, 2, 7, 8, 9, 512, 1024, 1536, 2047, 2048, 2049, 2560, 3072, 4096, 5120, 7168, 16384,
        32768, 129280,
    ];
    for &m in &M_GRID {
        for &n in &N_GRID {
            let (tq5_k, tq5_g) = oracle_dsv41_target_q5k_dispatch(m, n);
            let (q8_k, q8_g) = oracle_dsv41_q8_soa_dispatch(m, n);
            let (dq5_k, dq5_g) = oracle_dspark_q5k_dispatch(m, n);

            let m1_safe = m != 1
                || (tq5_k != Dsv41Mt2RowKernel::Mt2Rows
                    && q8_k != Dsv41Mt2RowKernel::Mt2Rows
                    && dq5_k != Dsv41Mt2RowKernel::Mt2Rows);
            let m_gt5_safe = m <= 5
                || (tq5_k != Dsv41Mt2RowKernel::Mt2Rows
                    && q8_k != Dsv41Mt2RowKernel::Mt2Rows
                    && dq5_k != Dsv41Mt2RowKernel::Mt2Rows);
            let tq5_bound = if m >= 2 {
                if n <= 2048 {
                    tq5_k == Dsv41Mt2RowKernel::SplitK && tq5_g == n as u32
                } else if m <= 5 {
                    tq5_k == Dsv41Mt2RowKernel::Mt2Rows && tq5_g == ((n + 7) / 8) as u32
                } else {
                    tq5_k == Dsv41Mt2RowKernel::Mt1Row && tq5_g == ((n + 3) / 4) as u32
                }
            } else {
                true
            };
            let q8_bound = if m >= 2 {
                if m <= 5 && n >= 2048 {
                    q8_k == Dsv41Mt2RowKernel::Mt2Rows && q8_g == ((n + 7) / 8) as u32
                } else {
                    q8_k == Dsv41Mt2RowKernel::Mt1Row && q8_g == ((n + 3) / 4) as u32
                }
            } else {
                true
            };
            let dq5_bound = if (2..=5).contains(&m) && n >= 2048 {
                dq5_k == Dsv41Mt2RowKernel::Mt2Rows && dq5_g == ((n + 7) / 8) as u32
            } else {
                dq5_k == Dsv41Mt2RowKernel::Mt1Row && dq5_g == ((n + 3) / 4) as u32
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                6000 + ((m << 8) ^ (n & 0xFF)) as u64,
                m1_safe && m_gt5_safe && tq5_bound && q8_bound && dq5_bound,
                "DSv4.1 target & DSpark M=2..5 2-row GPU GEMV dispatch thresholds exact",
                || {
                    format!(
                        "m={m} n={n} tq5=({tq5_k:?},{tq5_g}) q8=({q8_k:?},{q8_g}) dq5=({dq5_k:?},{dq5_g})"
                    )
                },
            )?;
        }
    }

    for &n in &[1usize, 2, 7, 8, 9, 2047, 2048, 2049, 5120] {
        let grid_x = (n + 7) / 8;
        let mut seen = vec![0u8; n];
        for bx in 0..grid_x {
            for warp in 0..4usize {
                let n0 = (bx * 4 + warp) * 2;
                if n0 >= n {
                    continue;
                }
                seen[n0] += 1;
                if n0 + 1 < n {
                    seen[n0 + 1] += 1;
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            6500 + n as u64,
            seen.iter().all(|&c| c == 1),
            "k_gemv_*_mt_2rows grid=(div_ceil(N,8)) covers every row 0..N exactly once including odd N",
            || format!("n={n} grid_x={grid_x}"),
        )?;
    }

    for &sub_m in &M_GRID {
        for &(ng, out_g) in &[(1usize, 1usize), (4, 3), (8, 64), (16, 128), (128, 128), (32, 127), (64, 256)] {
            let (gk, gg) = oracle_dsv41_grouped_q5k_dispatch(sub_m, ng, out_g);
            let total = ng * out_g;
            let odd_blocked = (out_g & 1) == 0 || gk != Dsv41Mt2RowKernel::Mt2Rows;
            let even_2row_ok = if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {
                gk == Dsv41Mt2RowKernel::Mt2Rows && gg == ((total + 7) / 8) as u32
            } else {
                gk != Dsv41Mt2RowKernel::Mt2Rows
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                7000 + ((sub_m << 8) | out_g) as u64,
                odd_blocked && even_2row_ok,
                "grouped_gemv_q5_k_q8_1_mt_2rows requires sub_m in 2..=5 and even out_g",
                || format!("sub_m={sub_m} ng={ng} out_g={out_g} got=({gk:?},{gg})"),
            )?;
            if gk == Dsv41Mt2RowKernel::Mt2Rows && total <= 4096 {
                let mut seen = vec![0u8; total];
                let mut same_group_ok = true;
                for bx in 0..(gg as usize) {
                    for warp in 0..4usize {
                        let out0 = (bx * 4 + warp) * 2;
                        if out0 >= total {
                            continue;
                        }
                        if out0 + 1 >= total || (out0 / out_g) != ((out0 + 1) / out_g) {
                            same_group_ok = false;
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
                    7500 + ((ng << 8) | out_g) as u64,
                    same_group_ok && seen.iter().all(|&c| c == 1),
                    "grouped_gemv_q5_k_q8_1_mt_2rows never straddles group boundary and bijects 0..ng*out_g",
                    || format!("ng={ng} out_g={out_g} same_group={same_group_ok}"),
                )?;
            }
        }
    }
    checks += 3;

    Ok((checks, heavy_rng))
}

pub(super) fn run_dsv41_w6_heavy_with_pool(
    seed: u64,
    mut rng: SimRng,
    pool: &Dsv41CpuPool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w6_dspark_lut4_direct2bit_m5_and_2row_dispatch_diff";
    let d = 512usize;
    let ff = 512usize;
    let n_exp = 8usize;
    let nb_d = d / QK_K;
    let nb_ff = ff / QK_K;
    let gate_all = make_random_q2_k_bytes(n_exp * ff, nb_d, &mut rng);
    let up_all = make_random_q2_k_bytes(n_exp * ff, nb_d, &mut rng);
    let down_all = make_random_q2_k_bytes(n_exp * d, nb_ff, &mut rng);
    let q2k_w = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::Q2_K,
        gate_all: &gate_all,
        up_ty: GgmlType::Q2_K,
        up_all: &up_all,
        down_ty: GgmlType::Q2_K,
        down_all: &down_all,
        clamp: 10.0,
    };

    let host_cur_b5: Vec<f32> = (0..5 * d).map(|_| rng.signed_f32(1.1)).collect();
    let host_ids_b5: Vec<u32> = vec![
        0, 1, 2,
        0, 1, 3,
        0, 4, 5,
        0, 4, 6,
        0, 7, 1,
    ];
    let host_wts_b5: Vec<f32> = vec![
        0.5, 0.3, 0.2,
        0.4, 0.4, 0.2,
        0.6, 0.25, 0.15,
        0.45, 0.35, 0.2,
        0.5, 0.3, 0.2,
    ];
    let (uniq5, out_raw5, out_r45) = eval_dspark_q2_k_layer_raw_and_r4(
        d, ff, n_exp, 5, 3, 10.0,
        &gate_all, &up_all, &down_all,
        &host_cur_b5, &host_ids_b5, &host_wts_b5,
        pool,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5000, "dspark mixed M=1,2,3,5 layer", e))?;
    let mut jobs5: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    for eid in 0..n_exp {
        let mut pairs = Vec::new();
        for t in 0..5usize {
            for k in 0..3usize {
                if host_ids_b5[t * 3 + k] as usize == eid {
                    pairs.push((t, host_wts_b5[t * 3 + k]));
                }
            }
        }
        if !pairs.is_empty() {
            jobs5.push((eid, pairs));
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        5000,
        uniq5 == 8 && out_raw5.len() == 5 * d && out_r45.len() == 5 * d,
        "mixed DSpark MoE batch covers g.m in {1 (tok 0..4), 2, 3, 5} simultaneously",
        || format!("uniq5={uniq5}"),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        5001,
        "DSpark Q2_K_R4 mixed g.m={1,2,3,5} with M=1 q8_packed_x skip & MaybeUninit acc_u vs raw",
        &q2k_w,
        &host_cur_b5,
        5,
        &jobs5,
        &out_r45,
        &out_raw5,
        1e-4,
        1e-4,
    )?;

    let (mx_gate5, _) = make_random_iq_mat(GgmlType::MXFP4, n_exp * ff, nb_d, &mut rng);
    let (mx_up5, _) = make_random_iq_mat(GgmlType::MXFP4, n_exp * ff, nb_d, &mut rng);
    let (mx_down5, _) = make_random_iq_mat(GgmlType::MXFP4, n_exp * d, nb_ff, &mut rng);
    let (uniq_mx5, out_raw_mx5, out_r4_mx5) = Dspark1017Runner::eval_mxfp4_layer_raw_and_r4(
        d,
        ff,
        n_exp,
        5,
        3,
        10.0,
        &mx_gate5,
        &mx_up5,
        &mx_down5,
        &host_cur_b5,
        &host_ids_b5,
        &host_wts_b5,
        pool,
    )
    .map_err(|e| {
        SimFailure::new(
            SUITE,
            scenario,
            seed,
            5002,
            "dspark MXFP4 mixed M=1,2,3,5 layer",
            e,
        )
    })?;
    let mx_w5 = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::MXFP4,
        gate_all: &mx_gate5,
        up_ty: GgmlType::MXFP4,
        up_all: &mx_up5,
        down_ty: GgmlType::MXFP4,
        down_all: &mx_down5,
        clamp: 10.0,
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        5002,
        uniq_mx5 == 8 && out_raw_mx5.len() == 5 * d && out_r4_mx5.len() == 5 * d,
        "mixed DSpark MXFP4_R4 MoE batch covers g.m in {1, 2, 3, 5} simultaneously",
        || format!("uniq_mx5={uniq_mx5}"),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        5003,
        "DSpark MXFP4_R4 mixed g.m={1,2,3,5} vs raw",
        &mx_w5,
        &host_cur_b5,
        5,
        &jobs5,
        &out_r4_mx5,
        &out_raw_mx5,
        1e-4,
        1e-4,
    )?;

    let (iq_gate5, _) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * ff, nb_d, &mut rng);
    let (iq_up5, _) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * ff, nb_d, &mut rng);
    let (iq_down5, _) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * d, nb_ff, &mut rng);
    let (uniq_iq5, out_raw_iq5, out_r4_iq5) = Dspark1017Runner::eval_iq2_xxs_layer_raw_and_r4(
        d,
        ff,
        n_exp,
        5,
        3,
        10.0,
        &iq_gate5,
        &iq_up5,
        &iq_down5,
        &host_cur_b5,
        &host_ids_b5,
        &host_wts_b5,
        pool,
    )
    .map_err(|e| {
        SimFailure::new(
            SUITE,
            scenario,
            seed,
            5004,
            "dspark IQ2_XXS mixed M=1,2,3,5 layer",
            e,
        )
    })?;
    let iq_w5 = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &iq_gate5,
        up_ty: GgmlType::IQ2_XXS,
        up_all: &iq_up5,
        down_ty: GgmlType::IQ2_XXS,
        down_all: &iq_down5,
        clamp: 10.0,
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        5004,
        uniq_iq5 == 8 && out_raw_iq5.len() == 5 * d && out_r4_iq5.len() == 5 * d,
        "mixed DSpark IQ2_XXS_R4 MoE batch covers g.m in {1, 2, 3, 5} simultaneously",
        || format!("uniq_iq5={uniq_iq5}"),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        5005,
        "DSpark IQ2_XXS_R4 mixed g.m={1,2,3,5} vs raw",
        &iq_w5,
        &host_cur_b5,
        5,
        &jobs5,
        &out_r4_iq5,
        &out_raw_iq5,
        1e-4,
        1e-4,
    )?;

    let d_l1 = 256usize;
    let ff_l1 = 2304usize;
    let nb_d_l1 = d_l1 / QK_K;
    let nb_ff_l1 = ff_l1 / QK_K;
    let host_cur_l1: Vec<f32> = (0..5 * d_l1).map(|_| rng.signed_f32(1.1)).collect();
    let (iq_gate_l1, _) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * ff_l1, nb_d_l1, &mut rng);
    let (iq_up_l1, _) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * ff_l1, nb_d_l1, &mut rng);
    let (iq_down_l1, _) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * d_l1, nb_ff_l1, &mut rng);
    let (uniq_l1, out_raw_l1, out_r4_l1) = Dspark1017Runner::eval_iq2_xxs_layer_raw_and_r4(
        d_l1,
        ff_l1,
        n_exp,
        5,
        3,
        10.0,
        &iq_gate_l1,
        &iq_up_l1,
        &iq_down_l1,
        &host_cur_l1,
        &host_ids_b5,
        &host_wts_b5,
        pool,
    )
    .map_err(|e| {
        SimFailure::new(
            SUITE,
            scenario,
            seed,
            5006,
            "dspark IQ2_XXS L1-direct full-block Stage-1 (nb_ff=9, n_groups*nb_ff=72>=36)",
            e,
        )
    })?;
    let iq_w_l1 = MoeRawWeights {
        d: d_l1,
        ff: ff_l1,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &iq_gate_l1,
        up_ty: GgmlType::IQ2_XXS,
        up_all: &iq_up_l1,
        down_ty: GgmlType::IQ2_XXS,
        down_all: &iq_down_l1,
        clamp: 10.0,
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        5006,
        uniq_l1 == 8 && out_raw_l1.len() == 5 * d_l1 && out_r4_l1.len() == 5 * d_l1,
        "DSpark IQ2_XXS L1-direct Stage-1 (nb_ff=9, n_groups*nb_ff=72) unique count and shape exact",
        || format!("uniq_l1={uniq_l1}"),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        5007,
        "DSpark IQ2_XXS L1-direct Stage-1 (nb_ff=9) vs raw",
        &iq_w_l1,
        &host_cur_l1,
        5,
        &jobs5,
        &out_r4_l1,
        &out_raw_l1,
        1e-4,
        1e-4,
    )?;
    Ok(8)
}
